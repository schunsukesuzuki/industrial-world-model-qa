"""Local research release packet: source snapshot, aggregate evidence and pinned replay."""
from __future__ import annotations
import hashlib
import json
import math
import subprocess
import time
import traceback
import zipfile
from pathlib import Path, PurePosixPath

VERSION="1.0.0"
SCHEMA="industrial-qa-research-release-v1"
FIXED=("README.md",".gitignore","Dockerfile","compose.yaml","requirements.txt","pyproject.toml","upstream.lock.json",
       "docs/README.md","docs/ROADMAP.md","docs/ARCHITECTURE.md","docs/RESEARCH_HYPOTHESES.md",
       "docs/DEVELOPMENT_RULES.md","docs/MILESTONES.md","docs/RESEARCH_RELEASE.md","docs/REPRODUCIBILITY.md")
MAX_FILE=2*1024*1024
MAX_TOTAL=32*1024*1024
METHODS=("persistence","mean_displacement","synthetic_only","real_only","real_half","sim_to_real")


def allowed(name):
    if not isinstance(name,str) or "\\" in name or "\x00" in name:
        return False
    p=PurePosixPath(name)
    if p.is_absolute() or str(p)!=name or any(x in (".","..") for x in p.parts):
        return False
    if name in FIXED:return True
    if any(x.startswith(".") or x=="__pycache__" for x in p.parts):return False
    return (len(p.parts)>=2 and p.parts[0] in ("src","tests") and p.suffix==".py"
        or len(p.parts)>=2 and p.parts[0]=="configs" and p.suffix in (".json",".yaml",".yml",".toml")
        or len(p.parts)==3 and p.parts[:2]==("docs","logs") and p.suffix==".md")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def inventory(files):
    if not files or any(not allowed(k) or not isinstance(v,bytes) or len(v)>MAX_FILE for k,v in files.items()):
        raise ValueError("Invalid release source inventory")
    if sum(map(len,files.values()))>MAX_TOTAL:raise ValueError("Source size limit")
    for v in files.values():
        v.decode("utf-8")
        if b"\x00" in v:raise ValueError("Binary source prohibited")
    return {k:dict(bytes=len(v),sha256=sha(v)) for k,v in sorted(files.items())}


def source_files(root):
    root=Path(root)
    def git(*args):
        return subprocess.check_output(["git","-c",f"safe.directory={root}","-C",str(root),*args])
    commit=git("rev-parse","HEAD").decode().strip()
    if len(commit)!=40 or any(c not in "0123456789abcdef" for c in commit):raise ValueError("Invalid source commit")
    if git("status","--porcelain","--untracked-files=normal").strip():
        raise ValueError("Release requires a clean checkout; preserve local changes before retrying")
    names=git("ls-tree","-r","--name-only","-z",commit).decode().split("\x00")
    files={}
    for n in sorted(x for x in names if allowed(x)):
        p=root/n
        if not p.is_file() or p.is_symlink() or any((root/j).is_symlink() for j in PurePosixPath(n).parents if str(j)!="."):
            raise ValueError("Invalid release source path")
        raw=p.read_bytes()
        if raw!=git("show",commit+":"+n):raise ValueError("Source differs from committed bytes")
        files[n]=raw
    check_versions(files)
    inventory(files)
    if git("rev-parse","HEAD").decode().strip()!=commit or git("status","--porcelain","--untracked-files=normal").strip():
        raise ValueError("Source changed during snapshot")
    return commit,files


def check_versions(files):
    if not set(FIXED)<=set(files) or not {"src/industrial_qa/__init__.py","src/industrial_qa/research_release.py","tests/test_research_release.py","docs/logs/v1.0.0.md"}<=set(files):
        raise ValueError("Required release source missing")
    if (files["README.md"].decode().splitlines()[0]!="# Industrial World Model QA — v1.0.0"
        or '__version__ = "1.0.0"' not in files["src/industrial_qa/__init__.py"].decode()
        or 'version = "1.0.0"' not in files["pyproject.toml"].decode().splitlines()):
        raise ValueError("Release version mismatch")


def archive(path,files):
    manifest=inventory(files)
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n in manifest:
            i=zipfile.ZipInfo(n,date_time=(1980,1,1,0,0,0));i.create_system=3;i.external_attr=0o100644<<16
            i.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(i,files[n],compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    return manifest


def verify_archive(path,expected):
    with zipfile.ZipFile(path) as z:
        infos=z.infolist();names=[i.filename for i in infos]
        if len(names)!=len(set(names)) or set(names)!=set(expected) or any(not allowed(n) for n in names):
            raise ValueError("Archive inventory mismatch")
        if sum(i.file_size for i in infos)>MAX_TOTAL:raise ValueError("Archive size limit")
        files={}
        for i in infos:
            n=i.filename
            if i.is_dir() or i.file_size!=expected[n]["bytes"] or i.file_size>MAX_FILE or (i.external_attr>>16)&0o170000!=0o100000:
                raise ValueError("Invalid archive member")
            files[n]=z.read(i)
    if inventory(files)!=expected:raise ValueError("Archive digest mismatch")
    return files


def aggregate_release(data):
    """No images, clip IDs, frame indices, individual scores or labels exported."""
    if (data["version"]!="0.9.0" or data["threshold"] is not None or data["decision"]!="ABSTAIN"
        or data["scientific_validation"]!="pending" or data["locked_test_authorized"]
        or data["normality_verified"] or not data["near_review_required"]):
        raise ValueError("Unexpected dashboard scientific scope")
    names=data["conditions"];configs=data["configs"];ids=[c["id"] for c in configs]
    if (len(names)!=9 or len(set(names))!=9 or len(ids)!=20 or len(set(ids))!=20 or len(data["clips"])!=16
        or data["forecast_rows"]!=11520 or set(data["methods"])!=set(METHODS)
        or set(names)!=set(data["summaries"]) or set(names)!=set(data["resources"])):
        raise ValueError("Release evidence inventory mismatch")
    resource=data["resource_metrics"]
    if resource["scientific_validation"]!="pending" or resource["locked_test_authorized"] or not resource["cpu_float32_parity"]:
        raise ValueError("Resource scope mismatch")
    if any(resource[k]!=0 for k in ("validation_clips","test_clips","quarantine_clips","real_labels_read","raw_images_decoded")):
        raise ValueError("Held-out evidence prohibited")
    rows=[];total=0
    for name in names:
        if set(data["summaries"][name])!=set(ids):raise ValueError("Summary inventory mismatch")
        for cid in ids:
            a=data["summaries"][name][cid];s=a["all"];total+=s["rows"]
            if s["rows"]!=64 or set(s["means"])!=set(METHODS):raise ValueError("Summary count mismatch")
            rows.append(dict(condition=name,config=cid,rows=s["rows"],means=s["means"],
                relative_to_persistence=s["relative_to_persistence"],
                gains={k:v["relative_gain"] for k,v in s["gains"].items()},
                horizons={h:dict(means=v["means"],relative_to_persistence=v["relative_to_persistence"]) for h,v in a["horizons"].items()},
                paired_resampling=a["paired_resampling"]))
    if total!=data["forecast_rows"]:raise ValueError("Aggregate count mismatch")
    efficiency={}
    for k in (3,7,15):
        by={}
        for name in names:
            cs=[r for r in rows if r["condition"]==name and r["config"] in [c["id"] for c in configs if c["family"]=="efficiency" and c["k"]==k]]
            import statistics
            if len(cs)!=(1 if k==15 else 5):raise ValueError("Efficiency replicate count mismatch")
            by[name]={}
            for b in ("real_only","real_half","mean_displacement"):
                vals=[r["gains"][b] for r in cs]
                by[name][b]=statistics.median(vals) if all(v is not None for v in vals) else None
        efficiency[str(k)]=dict(conditions=by,unweighted_means={b:
            math.fsum(v[b] for v in by.values())/len(by) if all(v[b] is not None for v in by.values()) else None
            for b in ("real_only","real_half","mean_displacement")})
    return dict(version=VERSION,scope="aggregate fit-only retrospective research; no anomaly evaluation",
        conditions=names,configs=configs,forecast_rows=total,method_errors=total*len(METHODS),
        threshold=None,decision="ABSTAIN",scientific_validation="pending",locked_test_authorized=False,
        normality_verified=False,near_review_required=True,winner_selected=False,
        real_frame_metrics_available=False,real_event_metrics_available=False,
        summary_rows=rows,efficiency=efficiency,resources=data["resources"],
        resource_scope=dict(mps_status=resource["mps_status"],cpu_float32_parity=resource["cpu_float32_parity"],
            process_peak_rss_bytes=resource["process_peak_rss_bytes"],qa_rows_per_second=data["qa_timing"]["units_per_second"],
            benchmark_config="k15_s17",encoder_included=False),
        source_provenance=data["provenance"],split_sha256=data["split_sha256"])


def packet(args,out):
    import torch
    from . import registry,research_demo as demo
    from .core import ROOT,digest,environment,write_json
    run=Path(args.run).resolve()
    if run.parent!=out.resolve().parent:raise ValueError("Source and output must be siblings")
    parent=demo.verify(run,args.record_sha256,args.model_dir)
    code=registry.code_identity(ROOT)
    commit,files=source_files(ROOT)
    if code["git"]["commit"]!=commit or code["git"]["dirty"] is not False or any(
        n not in files or sha(files[n])!=h for n,h in code["files"].items()):
        raise ValueError("Source archive does not cover scoped code identity")
    data=aggregate_release(registry.read_json(run/"dashboard.json"))
    if data["split_sha256"]!=parent["spec"]["split_sha256"] or data["forecast_rows"]!=parent["metrics"]["forecast_rows"]:
        raise ValueError("Release source mismatch")
    manifest=archive(out/"source.zip",files)
    check_versions(verify_archive(out/"source.zip",manifest))
    spec=dict(kind="local_research_release",source_run=run.name,source_sha256=args.record_sha256,
        split_sha256=data["split_sha256"],source_commit=commit,source_content_sha256=registry.experiment_signature(manifest),
        code_content_sha256=code["content_sha256"],scope=data["scope"],decision="ABSTAIN",threshold=None)
    metrics=dict(source_files=len(manifest),source_archive_bytes=(out/"source.zip").stat().st_size,
        conditions=len(data["conditions"]),configurations=len(data["configs"]),forecast_rows=data["forecast_rows"],
        method_errors=data["method_errors"],aggregate_rows=len(data["summary_rows"]),source_dashboard_replay=True,
        source_archive_verified=True,raw_images_in_bundle=0,model_weights_in_bundle=0,individual_clip_records_in_bundle=0,
        raw_images_decoded=0,encoder_inference_repeated=False,predictor_refitted=False,validation_clips=0,test_clips=0,
        quarantine_clips=0,real_labels_read=0,threshold_calibrated=False,threshold=None,decision="ABSTAIN",
        normality_verified=False,near_review_required=True,model_comparison_ready=False,scientific_validation="pending",
        locked_test_authorized=False,winner_selected=False,native_mps_status=data["resource_scope"]["mps_status"],
        browser_interaction_verified=False,redistribution_rights_certified=False)
    for n,v in (("experiment",spec),("code",code),("environment",environment(torch.device("cpu"))),("metrics",metrics),
                ("source_manifest",manifest),("research_summary",data)):
        write_json(out/(n+".json"),v)
    (out/"REPRODUCIBILITY.md").write_bytes(files["docs/REPRODUCIBILITY.md"])
    (out/"RESEARCH_RELEASE.md").write_bytes(files["docs/RESEARCH_RELEASE.md"])
    lines=["# Research release — v1.0.0","","Local source snapshot and aggregate evidence; not a self-contained data/model distribution.",
           f"Source commit: {commit}",f"Demo source: {run.name}",f"Demo pin: {args.record_sha256}",
           f"Source files: {len(manifest)}; aggregate condition/config rows: {len(data['summary_rows'])}; forecast rows: {data['forecast_rows']}.",
           "No dataset media, model weights, individual clip records or dashboard HTML included. Keep the packet local until rights review.",
           "Scientific validation pending. Official test locked. All decisions ABSTAIN; threshold unset. Native MPS and full browser interaction unverified.",
           "Engineering PASS is not independent scientific validation or a fresh end-to-end reproduction.",
           "","| Real videos | Mean gain vs real-only | Mean gain vs real-half | Mean gain vs mean displacement |","|---|---:|---:|---:|"]
    def fmt(v):return "N/A" if v is None else f"{100*v:.4f}%"
    for k,a in data["efficiency"].items():
        lines.append("| "+k+" | "+" | ".join(fmt(a["unweighted_means"][b]) for b in ("real_only","real_half","mean_displacement"))+" |")
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    if registry.code_identity(ROOT)!=code or demo.verify(run,args.record_sha256,args.model_dir)!=parent:
        raise ValueError("Source changed during release")
    rec=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
        input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",rec)
    return dict(record_sha256=digest(out/"record.json"),metrics=metrics)


def verify(run,pin,model_dir=None):
    from . import registry,research_demo as demo
    from .core import digest
    run=Path(run);registry.checked_sha(pin)
    if run.is_symlink() or any((run/n).is_symlink() for n in ("record.json","gate.json")) or digest(run/"record.json")!=pin:
        raise ValueError("Release record mismatch")
    r=registry.read_json(run/"record.json");g=registry.read_json(run/"gate.json");s=r["spec"]
    if (r["schema"]!=SCHEMA or r["version"]!=VERSION or r["run_id"]!=run.name or g["status"]!="PASS"
        or g["version"]!=VERSION or g["record_sha256"]!=pin or g["metrics"]!=r["metrics"]
        or registry.snapshot(run,("record.json","gate.json"))!=r["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=s or registry.read_json(run/"metrics.json")!=r["metrics"]
        or registry.experiment_signature(s)!=r["input_signature"]):raise ValueError("Release artifact mismatch")
    manifest=registry.read_json(run/"source_manifest.json")
    if registry.experiment_signature(manifest)!=s["source_content_sha256"]:raise ValueError("Source manifest mismatch")
    files=verify_archive(run/"source.zip",manifest);check_versions(files)
    for n in ("REPRODUCIBILITY.md","RESEARCH_RELEASE.md"):
        if (run/n).read_bytes()!=files["docs/"+n]:raise ValueError("Release documentation mismatch")
    code=registry.read_json(run/"code.json")
    if (code["git"]["commit"]!=s["source_commit"] or code["git"]["dirty"] is not False
        or code["content_sha256"]!=s["code_content_sha256"]
        or registry.experiment_signature(code["files"])!=code["content_sha256"]
        or any(n not in manifest or manifest[n]["sha256"]!=h for n,h in code["files"].items())):
        raise ValueError("Archived code identity mismatch")
    parent_run=run.parent/registry.safe_name(s["source_run"])
    parent=demo.verify(parent_run,s["source_sha256"],model_dir)
    data=aggregate_release(registry.read_json(parent_run/"dashboard.json"))
    if (data!=registry.read_json(run/"research_summary.json") or data["split_sha256"]!=s["split_sha256"]
        or parent["metrics"]["forecast_rows"]!=data["forecast_rows"]):
        raise ValueError("Research summary replay mismatch")
    return r


def add_parsers(sub):
    for n in ("ipad-research-release","ipad-research-release-verify"):
        p=sub.add_parser(n);p.add_argument("--run",required=True);p.add_argument("--record-sha256",required=True);p.add_argument("--model-dir")


def execute(args):
    from .core import run_dir,write_json
    out=run_dir(args.cmd);start=time.perf_counter()
    print(f"Artifacts: {out}",flush=True)
    try:
        if args.cmd=="ipad-research-release":result=packet(args,out)
        else:
            r=verify(args.run,args.record_sha256,args.model_dir)
            result=dict(verified_run=r["run_id"],record_sha256=args.record_sha256,artifact_integrity=True,
                        source_archive_verified=True,aggregate_replay=True,fresh_training_reproduction=False,
                        scientific_validation="pending",locked_test_authorized=False)
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
