"""Local, content-addressed experiment records; integrity is not scientific approval."""
from __future__ import annotations

import json
import re
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch

from .core import ROOT, digest, environment, run_dir, write_json
from . import quarantine, split
from .ipad import selected_devices

VERSION = "0.3.2"
SCHEMA = "industrial-qa-experiment-record-v1"
HEX = re.compile(r"[0-9a-f]{64}")
SOURCE_SCOPE = ("src", "configs", "tests", "Dockerfile", "requirements.txt",
                "pyproject.toml", "compose.yaml", "compose.yml", "docker-compose.yml",
                "docker-compose.yaml", "upstream.lock.json")


def read_json(path):
    return json.loads(Path(path).read_text())


def checked_sha(value):
    if not isinstance(value,str) or not HEX.fullmatch(value):
        raise ValueError("Expected lowercase SHA-256")
    return value


def safe_name(name):
    if not isinstance(name,str) or not name or name in (".","..") or Path(name).name!=name:
        raise ValueError("Invalid artifact run name")
    return name


def snapshot(folder, exclude=()):
    """Flat immutable artifact inventory, rejecting symlinks and nested directories."""
    folder=Path(folder)
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("Expected real artifact directory")
    rows={}
    for p in sorted(folder.iterdir()):
        if p.is_symlink() or not p.is_file():
            raise ValueError(f"Unsupported artifact entry: {p.name}")
        if p.name in exclude:
            continue
        size=p.stat().st_size
        sha=digest(p)
        if p.stat().st_size!=size:
            raise ValueError("Artifact changed during hashing")
        rows[p.name]=dict(bytes=size,sha256=sha)
    return rows


def git_info(root):
    """Current recorder checkout only; never claim the historical producer revision."""
    root=Path(root)
    def call(*args):
        return subprocess.check_output(["git","-c",f"safe.directory={root}",
                                        "-C",str(root),*args],
                                       text=True,stderr=subprocess.DEVNULL).strip()
    try:
        head=call("rev-parse","HEAD")
        dirty=bool(call("status","--porcelain","--untracked-files=normal"))
        return dict(commit=head,dirty=dirty,status="available")
    except (OSError,subprocess.CalledProcessError):
        return dict(commit=None,dirty=None,status="unavailable")


def code_identity(root=ROOT):
    """Capture actual scoped source bytes in addition to Git HEAD (even if dirty)."""
    root=Path(root)
    rows={}
    for name in SOURCE_SCOPE:
        p=root/name
        if p.is_symlink():
            raise ValueError(f"Symlink in code scope: {name}")
        paths=sorted(p.rglob("*")) if p.is_dir() else [p]
        for f in paths:
            if "__pycache__" in f.parts or f.suffix in (".pyc",".pyo"):
                continue
            if f.is_symlink():
                raise ValueError("Symlink in code scope")
            if f.is_file():
                rows[f.relative_to(root).as_posix()]=digest(f)
    if not rows:
        raise ValueError("Empty source scope")
    return dict(git=git_info(root),scope=list(SOURCE_SCOPE),files=rows,
                content_sha256=split.canonical_hash(rows))


def rss_bytes():
    n=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(n if sys.platform=="darwin" else n*1024)


def source_snapshot(qrun, lock):
    qrun=Path(qrun)
    name=safe_name(lock["source_strict_run"]["run"])
    strict=qrun.parent/name
    if qrun.name==name:
        raise ValueError("Source runs must be distinct")
    return {qrun.name:snapshot(qrun),name:snapshot(strict)}


def validate_quarantine(root,qrun,expected_split):
    """Revalidate the actual derived split and original failure before registration."""
    expected_split=checked_sha(expected_split)
    qrun=Path(qrun)
    gate=read_json(qrun/"gate.json")
    lock=read_json(qrun/"split_manifest.json")
    before=source_snapshot(qrun,lock)
    if (gate.get("status")!="PASS" or gate.get("version")!=quarantine.VERSION
        or gate.get("fit_revalidation_completed") is not True
        or gate.get("near_review_required") is not True
        or gate.get("model_comparison_ready") is not False
        or gate.get("sampling_policy_selected") is not False
        or gate.get("test_hash_informed") is not True
        or gate.get("official_test_unchanged") is not True):
        raise ValueError("Expected derived exact-clean QA gate with review pending")
    if read_json(qrun/"exact_duplicates.json")!=[]:
        raise ValueError("Retained exact evidence not empty")
    audit=read_json(qrun/"split_audit.json")
    if any(gate.get(k)!=v for k,v in audit.items()):
        raise ValueError("Quarantine audit/gate mismatch")
    fit=quarantine.load_partition(root,qrun,"fit",expected_split)
    val=quarantine.load_partition(root,qrun,"validation",expected_split)
    if {k for k,_ in fit}&{k for k,_ in val}:
        raise ValueError("Fit/validation overlap")
    config=read_json(qrun/"experiment.json")
    sampling=read_json(qrun/"fit_sampling.json")
    near=read_json(qrun/"near_duplicates.json")
    if (config.get("manifest_sha256")!=lock["manifest_sha256"]
        or config.get("source_strict_run")!=lock["source_strict_run"]
        or config.get("seed")!=lock["seed"]
        or config.get("validation_fraction")!=lock["validation_fraction"]
        or sampling.get("fit_sequences")!=len(fit)
        or sampling.get("fit_frames")!=sum(len(p) for _,p in fit)
        or sampling.get("validation_sequences_used")!=0
        or sampling.get("test_sequences_used")!=0
        or sampling.get("sampling_policy_selected") is not False
        or gate.get("fit_sequences")!=len(fit)
        or gate.get("fit_frames")!=sum(len(p) for _,p in fit)
        or gate.get("fit_pareto")!=sampling.get("pareto")
        or gate.get("fit_policy_rows")!=len(sampling["policies"])
        or gate.get("fit_sequence_policy_rows")!=sampling.get("sequence_policy_rows")
        or any(near.get(k)!=v for k,v in gate["near_duplicate_audit"].items())
        or len(near["pairs"])!=near["flagged_pairs"]
        or near.get("sampled_test_frames")!=0):
        raise ValueError("Derived config or diagnostic evidence mismatch")
    if before!=source_snapshot(qrun,lock):
        raise ValueError("Source artifacts changed during validation")
    return dict(dataset_manifest_sha256=lock["manifest_sha256"],
                split_manifest_sha256=expected_split,quarantine_run=qrun.name,
                strict_source=lock["source_strict_run"],quarantine_evidence_sha256=lock["quarantine_evidence_sha256"],
                devices=lock["devices"],seed=lock["seed"],validation_fraction=lock["validation_fraction"],
                fit_sequences=len(fit),fit_frames=sum(len(p) for _,p in fit),
                validation_sequences=len(val),validation_frames=sum(len(p) for _,p in val),
                exact_cross_partition_hashes=0,test_hash_informed=True,
                near_review_required=True,model_comparison_ready=False,
                sampling_policy_selected=False,scientific_validation="pending",
                fit_pareto=sampling["pareto"],near_duplicate_audit=gate["near_duplicate_audit"],
                source_elapsed_seconds=gate["elapsed_seconds"] if "elapsed_seconds" in gate else None,
                source_artifacts=before)


def experiment_signature(spec):
    """Deterministic identity of declared inputs, not runtime or output measurements."""
    return split.canonical_hash(spec)


def seal(out,record):
    out=Path(out)
    if (out/"record.json").exists() or (out/"gate.json").exists():
        raise ValueError("Run already sealed")
    payload=dict(record, schema=SCHEMA,version=VERSION,run_id=out.name,
                 local_artifacts=snapshot(out))
    write_json(out/"record.json",payload)
    return digest(out/"record.json")


def verify_record(run,expected_record):
    """Check independently pinned digest, gate, exact artifact inventories and signature."""
    expected_record=checked_sha(expected_record)
    run=Path(run)
    if run.is_symlink() or any((run/name).is_symlink() for name in ("record.json","gate.json")):
        raise ValueError("Symlink record")
    if digest(run/"record.json")!=expected_record:
        raise ValueError("Record digest mismatch")
    record=read_json(run/"record.json")
    gate=read_json(run/"gate.json")
    if (record.get("schema")!=SCHEMA or record.get("version")!=VERSION
        or record.get("run_id")!=run.name or gate.get("status")!="PASS"
        or gate.get("version")!=VERSION or gate.get("record_sha256")!=expected_record):
        raise ValueError("Record or gate mismatch")
    if snapshot(run,("record.json","gate.json"))!=record["local_artifacts"]:
        raise ValueError("Local artifact inventory mismatch")
    if record["input_signature"]!=experiment_signature(record["spec"]):
        raise ValueError("Experiment signature mismatch")
    for name,expected in record["inputs"]["source_artifacts"].items():
        if snapshot(run.parent/safe_name(name))!=expected:
            raise ValueError("Source artifact inventory mismatch")
    if read_json(run/"experiment.json")!=record["spec"]:
        raise ValueError("Experiment config mismatch")
    if digest(run/"record.json")!=expected_record:
        raise ValueError("Record changed during verification")
    return record


def register(args,out):
    qrun=Path(args.quarantine_run).resolve()
    if qrun.parent!=out.resolve().parent:
        raise ValueError("Quarantine and tracking runs must be sibling artifact directories")
    devices=selected_devices(read_json(qrun/"split_manifest.json")["devices"])
    root=Path(args.root or ROOT/"data"/"ipad"/"_".join(devices)).resolve()
    start=time.perf_counter()
    code=code_identity()
    inputs=validate_quarantine(root,qrun,args.split_sha256)
    spec=dict(kind="derived_cohort_registration",dataset_manifest_sha256=inputs["dataset_manifest_sha256"],
              split_manifest_sha256=inputs["split_manifest_sha256"],
              source_strict_run=inputs["strict_source"],quarantine_run=inputs["quarantine_run"],
              seed=inputs["seed"],validation_fraction=inputs["validation_fraction"],
              code_content_sha256=code["content_sha256"],
              recorder_git=code["git"],model=None,model_sha256=None,training_config=None,
              sampling_policy=None,comparison_protocol=None,
              scope="integrity registration only; no model training or comparison")
    write_json(out/"experiment.json",spec)
    write_json(out/"environment.json",environment(torch.device("cpu")))
    write_json(out/"code.json",code)
    if code!=code_identity():
        raise ValueError("Recorder code changed during registration")
    elapsed=time.perf_counter()-start
    metrics=dict(fit_sequences=inputs["fit_sequences"],fit_frames=inputs["fit_frames"],
                 validation_sequences=inputs["validation_sequences"],validation_frames=inputs["validation_frames"],
                 exact_cross_partition_hashes=0,near_flagged_pairs=inputs["near_duplicate_audit"]["flagged_pairs"],
                 near_compared_pairs=inputs["near_duplicate_audit"]["sequence_pairs_compared"],
                 replay_seconds=elapsed,parent_peak_rss_bytes=rss_bytes())
    write_json(out/"metrics.json",metrics)
    (out/"report.md").write_text("# Experiment registration\n\nDerived cohort replay verified.\n"
                                 "Historical producer Git revision not independently established.\n"
                                 "No model training, policy selection or model comparison.\n"
                                 "Perceptual review pending; test hashes informed sanitation.\n")
    record=dict(spec=spec,input_signature=experiment_signature(spec),inputs=inputs,
                recorder_code=code,metrics=metrics,near_review_required=True,
                model_comparison_ready=False,scientific_validation="pending")
    sha=seal(out,record)
    return dict(record_sha256=sha,input_signature=record["input_signature"],
                split_manifest_sha256=inputs["split_manifest_sha256"],
                source_artifact_runs=len(inputs["source_artifacts"]),
                source_artifact_files=sum(len(x) for x in inputs["source_artifacts"].values()),
                recorder_git=code["git"],code_content_sha256=code["content_sha256"],
                metrics=metrics,near_review_required=True,model_comparison_ready=False,
                scientific_validation="pending")


def verify(args,out):
    run=Path(args.record_run).resolve()
    record=verify_record(run,args.record_sha256)
    inputs=record["inputs"]
    devices=selected_devices(inputs["devices"])
    root=Path(args.root or ROOT/"data"/"ipad"/"_".join(devices)).resolve()
    replay=validate_quarantine(root,run.parent/safe_name(inputs["quarantine_run"]),
                               inputs["split_manifest_sha256"])
    if replay!=inputs:
        raise ValueError("Registered cohort evidence does not replay")
    verify_record(run,args.record_sha256)
    result=dict(verified_run=run.name,record_sha256=args.record_sha256,
                input_signature=record["input_signature"],split_manifest_sha256=inputs["split_manifest_sha256"],
                source_artifact_runs=len(inputs["source_artifacts"]),data_replay=True,
                near_review_required=True,model_comparison_ready=False,scientific_validation="pending")
    write_json(out/"verification.json",result)
    (out/"report.md").write_text("# Experiment verification\n\nRecord, source artifacts and cohort replay verified.\n"
                                 "No scientific or model comparison approval.\n")
    return result


def add_parsers(sub):
    p=sub.add_parser("ipad-track",help="Register derived cohort with pinned split digest")
    p.add_argument("--quarantine-run",required=True)
    p.add_argument("--split-sha256",required=True)
    p.add_argument("--root")
    p=sub.add_parser("ipad-track-verify",help="Verify independently pinned record and replay cohort")
    p.add_argument("--record-run",required=True)
    p.add_argument("--record-sha256",required=True)
    p.add_argument("--root")


def execute(args):
    out=run_dir(args.cmd)
    print(f"Artifacts: {out}",flush=True)
    start=time.perf_counter()
    try:
        result=register(args,out) if args.cmd=="ipad-track" else verify(args,out)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,
                                       elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),
                                       traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
