"""Explicit test-hash-informed quarantine; original strict split gate is unchanged."""
from __future__ import annotations

import csv
import json
import time
import traceback
from collections import Counter
from pathlib import Path

import torch

from .core import ROOT, digest, environment, run_dir, write_json
from .ipad import selected_devices
from . import split

VERSION = "0.3.1.1"
ALGORITHM = "test-hash-train-component-quarantine-v1"
SOURCE_FILES = ("experiment.json","gate.json","split_candidate.json",
                "exact_duplicates.json","split_audit.json")


def source_evidence(run, meta, devices, groups, owners):
    """Replay the original failed strict audit rather than trusting a list of IDs."""
    run = Path(run)
    hashes = {name:digest(run/name) for name in SOURCE_FILES}
    cfg,gate,candidate,exact,audit = [
        json.loads((run/name).read_text()) for name in SOURCE_FILES]
    if (cfg.get("version") != split.VERSION or gate.get("version") != split.VERSION
        or gate.get("status") != "FAIL" or audit.get("status") != "FAIL"
        or gate.get("split_manifest_sha256") is not None
        or gate.get("fit_revalidation_completed") is not False
        or cfg.get("split_algorithm") != split.SPLIT_ALGORITHM
        or cfg.get("manifest_sha256") != meta["manifest_sha256"]
        or cfg.get("devices") != devices or gate.get("devices") != devices
        or any(gate.get(k) != v for k,v in audit.items())):
        raise ValueError("Incompatible failed strict split source")
    assignment,components,target = split.grouped_split(groups,owners,devices,
                                                         cfg["seed"],cfg["validation_fraction"])
    if candidate != split.split_payload(meta,devices,groups,assignment,components,
                                       target,cfg["seed"],cfg["validation_fraction"]):
        raise ValueError("Source candidate does not replay")
    actual = split.exact_audit(owners,assignment)
    if not actual or exact != actual or gate.get("exact_cross_partition_hashes") != len(actual):
        raise ValueError("Source exact overlap evidence does not replay")
    if hashes != {name:digest(run/name) for name in SOURCE_FILES}:
        raise ValueError("Source artifacts changed during read")
    return cfg, dict(run=run.name, sha256=hashes, exact_cross_partition_hashes=len(actual))


def quarantine_components(groups, owners):
    """All train components touching a test hash; no test labels or pixel decoding."""
    train = sorted(k for k in groups if k[1]=="train")
    components = split.exact_components(train,owners)
    direct = set()
    overlaps = []
    for sha,counts in sorted(owners.items()):
        tr = sorted(k for k in counts if k[1]=="train")
        te = sorted(k for k in counts if k[1]=="test")
        if tr and te:
            direct.update(tr)
            overlaps.append(dict(sha256=sha,train=[dict(key=list(k),frames=counts[k]) for k in tr],
                                 test=[dict(key=list(k),frames=counts[k]) for k in te]))
    isolated = [c for c in components if direct.intersection(c)]
    excluded = {k for c in isolated for k in c}
    evidence = dict(direct_sequences=[list(k) for k in sorted(direct)],
                    quarantined_sequences=[dict(key=list(k),frames=len(groups[k]),
                                                direct=k in direct,component=split.canonical_hash(c))
                                           for c in isolated for k in c],
                    quarantined_components=len(isolated),original_train_components=len(components),
                    shared_hashes=overlaps,distinct_shared_hashes=len(overlaps),
                    quarantined_frames=sum(len(groups[k]) for k in excluded))
    return excluded,evidence


def derived_groups(groups, owners, excluded):
    retained = {k:v for k,v in groups.items() if k not in excluded}
    filtered = {}
    for sha,counts in owners.items():
        kept = Counter({k:n for k,n in counts.items() if k in retained})
        if kept:
            filtered[sha] = kept
    return retained,filtered


def derive(meta, devices, groups, owners, cfg, source):
    excluded,evidence = quarantine_components(groups,owners)
    if not excluded or evidence["distinct_shared_hashes"] != source["exact_cross_partition_hashes"]:
        raise ValueError("Quarantine does not account for all strict overlaps")
    retained,filtered = derived_groups(groups,owners,excluded)
    assignment,components,target = split.grouped_split(retained,filtered,devices,
                                                         cfg["seed"],cfg["validation_fraction"])
    exact = split.exact_audit(filtered,assignment)
    # Keep the strict gate: zero cross-partition hashes in retained data.
    full_assignment = dict(assignment)
    full_assignment.update({k:"quarantine" for k in excluded})
    all_components = split.exact_components([k for k in groups if k[1]=="train"],owners)
    lock = split.split_payload(meta,devices,groups,full_assignment,all_components,
                               target,cfg["seed"],cfg["validation_fraction"])
    lock.update(version=VERSION,algorithm=ALGORITHM,source_strict_run=source,
                retained_train_components=len(components),
                quarantine_evidence_sha256=split.canonical_hash(evidence),
                test_hash_informed=True,official_test_unchanged=True,
                prior_exposure="v0.2.2-v0.3.0 explored all official train; v0.3.1 observed test hashes")
    return retained,assignment,full_assignment,evidence,exact,lock


def load_partition(root,run,partition,expected_sha256,source_run=None):
    """Replay original and derived locks before returning only retained train groups."""
    if partition not in ("fit","validation"):
        raise ValueError("Only fit and validation available through training API")
    root,run = Path(root),Path(run)
    path = run/"split_manifest.json"
    gate = json.loads((run/"gate.json").read_text())
    if (gate.get("status")!="PASS" or gate.get("version")!=VERSION
        or gate.get("split_manifest_sha256")!=expected_sha256
        or gate.get("exact_cross_partition_hashes")!=0
        or digest(path)!=expected_sha256):
        raise ValueError("Split lock or gate mismatch")
    lock = json.loads(path.read_text())
    if lock.get("version")!=VERSION or lock.get("algorithm")!=ALGORITHM:
        raise ValueError("Unsupported derived split lock")
    devices = selected_devices(lock["devices"])
    meta,_,groups,owners = split.inventory(root,devices)
    name = lock["source_strict_run"]["run"]
    if Path(name).name!=name or name in ("",".",".."):
        raise ValueError("Invalid source run name")
    cfg,source = source_evidence(source_run or run.parent/name,meta,devices,groups,owners)
    retained,assignment,_,evidence,exact,expected = derive(meta,devices,groups,owners,cfg,source)
    if exact or lock!=expected:
        raise ValueError("Derived split assignment does not replay or exact overlap remains")
    if (gate.get("quarantine_evidence_sha256") != split.canonical_hash(evidence)
        or json.loads((run/"quarantine.json").read_text())!=evidence):
        raise ValueError("Quarantine evidence mismatch")
    return [(k,p) for k,p in sorted(retained.items()) if assignment[k]==partition]


def analyze(args,out):
    devices=selected_devices(args.devices)
    root=Path(args.root or ROOT/"data"/"ipad"/"_".join(devices)).resolve()
    meta,verified,groups,owners=split.inventory(root,devices)
    cfg,source=source_evidence(args.source_run,meta,devices,groups,owners)
    # Persist the exclusion decision even if a new split is infeasible.
    excluded,evidence=quarantine_components(groups,owners)
    write_json(out/"quarantine.json",evidence)
    write_json(out/"experiment.json",dict(version=VERSION,algorithm=ALGORITHM,devices=devices,
               manifest_sha256=meta["manifest_sha256"],source_strict_run=source,
               seed=cfg["seed"],validation_fraction=cfg["validation_fraction"],
               near_samples=cfg["near_samples"],hamming_threshold=cfg["hamming_threshold"],
               audit_test_perceptual=False,test_hash_informed=True,
               prior_exposure="all official train explored; test hashes used for sanitation"))
    retained,assignment,full,evidence,exact,lock=derive(meta,devices,groups,owners,cfg,source)
    write_json(out/"split_candidate.json",lock)
    write_json(out/"exact_duplicates.json",exact)
    near,near_info=split.perceptual_audit(retained,assignment,cfg["near_samples"],
                                          cfg["hamming_threshold"],False)
    write_json(out/"near_duplicates.json",dict(**near_info,pairs=near))
    summary={d:{p:dict(sequences=sum(k[0]==d and full[k]==p for k in groups),
                        frames=sum(len(v) for k,v in groups.items() if k[0]==d and full[k]==p))
                 for p in ("fit","validation","locked_test","quarantine")} for d in devices}
    result=dict(devices=devices,manifest_verified_files=verified,summary=summary,
                source_strict_run=source,original_exact_cross_partition_hashes=source["exact_cross_partition_hashes"],
                exact_cross_partition_hashes=len(exact),direct_train_sequences=len(evidence["direct_sequences"]),
                quarantined_sequences=len(excluded),quarantined_components=evidence["quarantined_components"],
                quarantined_frames=evidence["quarantined_frames"],
                quarantine_evidence_sha256=split.canonical_hash(evidence),
                target_validation_sequences=lock["target_validation_sequences"],
                retained_train_components=lock["retained_train_components"],
                near_duplicate_audit=near_info,near_review_required=True,
                test_hash_informed=True,official_test_unchanged=True,
                split_manifest_sha256=None,fit_revalidation_completed=False,
                sampling_policy_selected=False,model_comparison_ready=False,
                scientific_validation="pending",status="FAIL" if exact else "PASS")
    if not exact:
        workshop_path=ROOT/"configs/workshop.json"
        fit,diag=split.fit_revalidation(retained,assignment,json.loads(workshop_path.read_text()))
        fit["workshop_sha256"]=digest(workshop_path)
        write_json(out/"fit_sampling.json",fit)
        write_json(out/"fit_dynamics.json",diag)
        with (out/"fit_policies.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(fit["policies"][0]))
            w.writeheader(); w.writerows(fit["policies"])
        write_json(out/"split_manifest.json",lock)
        result.update(split_manifest_sha256=digest(out/"split_manifest.json"),
                      fit_revalidation_completed=True,fit_sequences=fit["fit_sequences"],
                      fit_frames=fit["fit_frames"],fit_policy_rows=len(fit["policies"]),
                      fit_sequence_policy_rows=fit["sequence_policy_rows"],fit_pareto=fit["pareto"])
    write_json(out/"split_audit.json",result)
    lines=["# IPAD graph-based quarantine — derived cohort","",
           f"Source strict FAIL: {source['run']}; {source['exact_cross_partition_hashes']} hashes.",
           f"Direct train videos: {result['direct_train_sequences']}; quarantined: {len(excluded)}; frames: {result['quarantined_frames']}.",
           f"Retained exact cross-partition hashes: {len(exact)}.","",
           "| Device | Partition | Sequences | Frames |","|---|---|---:|---:|"]
    for d,parts in summary.items():
        for p,row in parts.items():
            lines.append(f"| {d} | {p} | {row['sequences']} | {row['frames']} |")
    lines+=["",f"Perceptual flags: {near_info['flagged_pairs']} / {near_info['sequence_pairs_compared']} pairs.",
            f"Fit-only revalidation: {result['fit_revalidation_completed']}.",
            "Test-hash-informed sanitation; no test pixels, labels or scores used.",
            "Original files and official test unchanged; quarantine is a logical exclusion.",
            "A PASS applies only to the derived cohort and does not establish semantic independence.",
            "Near-duplicate review pending; no model comparison or final sampling policy approved."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    return result


def add_parser(sub):
    p=sub.add_parser("ipad-quarantine",help="Replay failed strict split and quarantine test-connected train components")
    p.add_argument("--devices",nargs="+",default=["S01","R01"])
    p.add_argument("--root")
    p.add_argument("--source-run",required=True,help="Explicit failed v0.3.1 ipad-split artifact directory")


def execute(args):
    out=run_dir("ipad-quarantine")
    print(f"Artifacts: {out}",flush=True)
    start=time.perf_counter()
    try:
        write_json(out/"environment.json",environment(torch.device("cpu")))
        result=analyze(args,out)
        write_json(out/"gate.json",dict(version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print(result["status"],flush=True)
    if result["status"]!="PASS":
        raise SystemExit(1)
