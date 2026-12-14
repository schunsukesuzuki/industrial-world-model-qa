"""Read-only within/between-device decomposition of sealed v0.4.0 features."""
from __future__ import annotations

import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .core import digest, environment, run_dir, write_json
from . import registry, representation as rep

VERSION = "0.4.0.1"
SCHEMA = "industrial-qa-latent-covariance-v1"


def spectrum(rows, denominator):
    """Scatter spectrum with an explicitly shared sample covariance denominator."""
    rows=np.asarray(rows,dtype=np.float64)
    singular=np.linalg.svd(rows,compute_uv=False)
    eigen=singular**2/denominator
    trace=float(eigen.sum())
    prob=eigen[eigen>0]/trace if trace>0 else np.array([])
    return dict(trace=trace,effective_rank=float(np.exp(-(prob*np.log(prob)).sum())) if len(prob) else 0.,
                first_pc_fraction=float(eigen[0]/trace) if trace>0 else None,
                eigenvalues=eigen.tolist())


def decompose(z, labels):
    """Exact total = within + between sample covariance; no fitted model."""
    z=np.asarray(z,dtype=np.float64)
    labels=np.asarray(labels)
    if z.ndim!=2 or z.shape[0]<4 or z.shape[1]<1 or labels.shape!=(len(z),) or not np.isfinite(z).all():
        raise ValueError("Invalid features or labels")
    groups=sorted(set(labels.tolist()))
    if len(groups)<2 or any(np.sum(labels==g)<2 for g in groups):
        raise ValueError("Need at least two observations per device and two devices")
    n,d=z.shape
    mu=z.mean(axis=0)
    centered=z-mu
    residual=np.empty_like(z)
    weighted=[]
    per_device={}
    for g in groups:
        mask=labels==g
        x=z[mask]
        center=x.mean(axis=0)
        residual[mask]=x-center
        weighted.append(np.sqrt(len(x))*(center-mu))
        diag=rep.diagnostics(x)
        diag["first_pc_fraction"]=(diag["covariance_eigenvalues"][0]/(diag["mean_coordinate_variance"]*d)
                                    if diag["mean_coordinate_variance"]>0 else None)
        per_device[g]=diag
    weighted=np.stack(weighted)
    total=centered.T@centered/(n-1)
    within=residual.T@residual/(n-1)
    between=weighted.T@weighted/(n-1)
    error=float(np.linalg.norm(total-within-between,ord="fro"))
    scale=float(np.linalg.norm(total,ord="fro"))
    if error>1e-10*max(scale,1e-12):
        raise ValueError("Covariance decomposition identity failed")
    t,w,b=[spectrum(rows,n-1) for rows in (centered,residual,weighted)]
    trace=t["trace"]
    _,s,vh=np.linalg.svd(centered,full_matrices=False)
    axis=vh[0]
    pc_total=float(axis@total@axis)
    pc_within=float(axis@within@axis)
    pc_between=float(axis@between@axis)
    # PC1 direction is not unique for a repeated largest eigenvalue.
    pc_unique=bool(s[0]>0 and (len(s)==1 or s[0]-s[1]>1e-10*s[0]))
    result=dict(samples=n,dimension=d,devices=per_device,
                total=t,within=w,between=b,identity_frobenius_error=error,
                identity_relative_error=error/scale if scale>0 else None,
                within_trace_fraction=w["trace"]/trace if trace>0 else None,
                between_trace_fraction=b["trace"]/trace if trace>0 else None,
                pc1=dict(unique=pc_unique,total_variance=pc_total,within_variance=pc_within,
                         between_variance=pc_between,
                         between_fraction=pc_between/pc_total if pc_unique and pc_total>0 else None,
                         within_fraction=pc_within/pc_total if pc_unique and pc_total>0 else None))
    return result,(total,within,between)


def validate_inputs(run, record):
    spec,m=record["spec"],record["metrics"]
    cfg=spec["config"]
    if (m.get("fit_only") is not True or any(m.get(k)!=0 for k in
        ("validation_clips","test_clips","quarantine_clips")) or spec.get("training") is not False
        or record.get("model_comparison_ready") is not False or record.get("near_review_required") is not True):
        raise ValueError("Expected fit-only exploratory representation record")
    rows=registry.read_json(run/"clips.json")
    n,t=cfg["clips"],cfg["length"]
    if len(rows)!=n or [row["index"] for row in rows]!=spec["sampling"]["indices"]:
        raise ValueError("Clip index/order mismatch")
    if len(set(row["index"] for row in rows))!=n or any(
        row["partition"]!="fit" or row["positions"]!=[row["start"]+i*cfg["stride"] for i in range(t)]
        for row in rows):
        raise ValueError("Invalid clip metadata")
    labels=[row["device"] for row in rows]
    if (dict(Counter(labels))!=m["device_clips"] or n!=m["clips"]
        or n*t!=m["frames"] or len({(row["device"],row["sequence"]) for row in rows})!=m["unique_sequences"]):
        raise ValueError("Clip counts mismatch")
    r=np.load(run/"readouts.npy",allow_pickle=False)
    p=np.load(run/"patch_latents.npy",allow_pickle=False)
    if (r.dtype!=np.float32 or p.dtype!=np.float32 or r.shape!=(n,rep.DIM)
        or p.shape!=(n,t,(rep.SIZE//rep.PATCH)**2,rep.DIM)
        or list(r.shape)!=m["readout_shape"] or list(p.shape)!=m["patch_shape"]
        or not np.isfinite(r).all() or not np.isfinite(p).all()):
        raise ValueError("Invalid saved feature contract")
    # Same float32 spatial mean as the parent; decomposition itself is float64.
    f=p.mean(axis=2).reshape(-1,rep.DIM)
    for name,x in (("readout",r),("frame_mean_patch",f)):
        observed=rep.diagnostics(x)
        for key in ("effective_rank","mean_coordinate_variance","covariance_eigenvalues"):
            if not np.allclose(observed[key],m[name][key],rtol=1e-6,atol=1e-9):
                raise ValueError("Parent diagnostic mismatch: "+name+" "+key)
    rev=np.asarray(m["reverse_readout_l2"],dtype=np.float64)
    if rev.shape!=(n,) or not np.isfinite(rev).all() or np.any(rev<0) or not np.isclose(rev.mean(),m["reverse_readout_l2_mean"]):
        raise ValueError("Invalid temporal reversal evidence")
    return r,f,labels,rows,rev


def analyze(args,out):
    run=Path(args.run).resolve()
    if run.parent!=out.resolve().parent:
        raise ValueError("Representation and decomposition runs must be siblings")
    record=rep.verify_record(run,args.record_sha256)
    code=registry.code_identity()
    r,f,labels,rows,rev=validate_inputs(run,record)
    t=record["spec"]["config"]["length"]
    readout,rc=decompose(r,labels)
    patch,fc=decompose(f,np.repeat(labels,t))
    reversal={}
    for g in sorted(set(labels)):
        x=rev[np.asarray(labels)==g]
        reversal[g]=dict(clips=len(x),mean=float(x.mean()),median=float(np.median(x)),
                         min=float(x.min()),max=float(x.max()))
    spec=dict(kind="fit_only_latent_covariance",source_run=run.name,
              source_record_sha256=args.record_sha256,source_input_signature=record["input_signature"],
              source_split_sha256=record["spec"]["split_manifest_sha256"],
              source_features={name:record["local_artifacts"][name] for name in
                  ("readouts.npy","patch_latents.npy","clips.json","metrics.json")},
              code_content_sha256=code["content_sha256"],recorder_git=code["git"],
              estimator="sample scatter / (N-1); observed sample counts; float64",
              patch_aggregation="parent-compatible float32 spatial mean; then float64",
              scope="fit-only descriptive; no inference or raw image decoding")
    result=dict(readout=readout,frame_mean_patch=patch,reversal_by_device=reversal,
                source_clips=len(rows),source_unique_sequences=len({(x["device"],x["sequence"]) for x in rows}),
                inference_repeated=False,raw_images_decoded=0,training=False,
                model_comparison_ready=False,near_review_required=True,scientific_validation="pending",
                parent_peak_rss_bytes=registry.rss_bytes())
    write_json(out/"experiment.json",spec)
    write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")))
    write_json(out/"metrics.json",result)
    np.savez(out/"covariance.npz",readout_total=rc[0],readout_within=rc[1],readout_between=rc[2],
             frame_mean_patch_total=fc[0],frame_mean_patch_within=fc[1],frame_mean_patch_between=fc[2])
    lines=["# Fit-only latent covariance decomposition","",
           "Total sample covariance = within-device + between-device; observed sample weighting.",""]
    for name,v in (("Readout",readout),("Frame-mean patch",patch)):
        lines.append(f"## {name}")
        for k in ("between_trace_fraction","within_trace_fraction"):
            val=v[k]
            lines.append(f"- {k}: {val:.8f}" if val is not None else f"- {k}: undefined (zero variance)")
        val=v["pc1"]["between_fraction"]
        lines.append(f"- PC1 between fraction: {val:.8f}" if val is not None else "- PC1 between fraction: undefined")
        for g,d in v["devices"].items():
            lines.append(f"- {g}: n={d['samples']}, effective rank={d['effective_rank']:.8f}")
        lines.append("")
    for g,d in reversal.items():
        lines.append(f"- {g} reversal mean L2: {d['mean']:.8f}")
    lines.extend(["","No model inference, raw image decoding, training or model comparison.",
                  "Frame observations are dependent; device is not a causal variable; single seed and bounded fit sample."])
    (out/"report.md").write_text("\n".join(lines)+"\n")
    if registry.code_identity()!=code or rep.verify_record(run,args.record_sha256)!=record:
        raise ValueError("Code or parent representation changed")
    payload=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,
                 input_signature=registry.experiment_signature(spec),metrics=result,
                 local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",payload)
    return dict(record_sha256=digest(out/"record.json"),input_signature=payload["input_signature"],
                source_record_sha256=args.record_sha256,metrics=result,
                model_comparison_ready=False,near_review_required=True,scientific_validation="pending")


def verify_record(run,expected):
    run=Path(run)
    registry.checked_sha(expected)
    if digest(run/"record.json")!=expected:
        raise ValueError("Decomposition record digest mismatch")
    record=registry.read_json(run/"record.json")
    gate=registry.read_json(run/"gate.json")
    if (record.get("schema")!=SCHEMA or record.get("version")!=VERSION or record.get("run_id")!=run.name
        or gate.get("status")!="PASS" or gate.get("version")!=VERSION or gate.get("record_sha256")!=expected
        or gate.get("metrics")!=record["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=record["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=record["spec"]
        or registry.read_json(run/"metrics.json")!=record["metrics"]
        or registry.experiment_signature(record["spec"])!=record["input_signature"]):
        raise ValueError("Decomposition artifact mismatch")
    spec=record["spec"]
    parent=rep.verify_record(run.parent/registry.safe_name(spec["source_run"]),spec["source_record_sha256"])
    if (parent["input_signature"]!=spec["source_input_signature"]
        or parent["spec"]["split_manifest_sha256"]!=spec["source_split_sha256"]
        or any(parent["local_artifacts"][k]!=v for k,v in spec["source_features"].items())):
        raise ValueError("Parent feature identity mismatch")
    return record


def add_parsers(sub):
    for name in ("ipad-latent-covariance","ipad-latent-covariance-verify"):
        p=sub.add_parser(name)
        p.add_argument("--run",required=True)
        p.add_argument("--record-sha256",required=True)


def execute(args):
    out=run_dir(args.cmd)
    print(f"Artifacts: {out}",flush=True)
    start=time.perf_counter()
    try:
        if args.cmd=="ipad-latent-covariance":
            result=analyze(args,out)
        else:
            record=verify_record(args.run,args.record_sha256)
            result=dict(verified_run=record["run_id"],record_sha256=args.record_sha256,
                        input_signature=record["input_signature"],artifact_integrity=True,
                        statistics_recomputed=False,inference_repeated=False,
                        near_review_required=True,model_comparison_ready=False)
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
