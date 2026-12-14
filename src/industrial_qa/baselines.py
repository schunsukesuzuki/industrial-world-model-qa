"""Fit-only non-predictive baseline score contract; no anomaly performance claims."""
from __future__ import annotations

import csv
import hashlib
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from .core import ROOT, digest, environment, run_dir, write_json
from . import registry, representation as rep, latent_covariance as lc, quarantine
from .video import VideoClips

VERSION = "0.4.1"
SCHEMA = "industrial-qa-baseline-scores-v1"
METHODS = ("pixel", "motion", "random")
MODES = ("pooled", "device")


def pixel_motion(raw):
    """Fixed 14x14 RGB clip mean and adjacent RGB absolute-difference energy."""
    raw=np.asarray(raw)
    if raw.dtype!=np.uint8 or raw.ndim!=4 or raw.shape[0]<2 or raw.shape[1:]!=(112,112,3):
        raise ValueError("Expected uint8 THWC 112x112 RGB clip")
    x=raw.astype(np.float64)/255.
    pixel=x.reshape(len(x),14,8,14,8,3).mean(axis=(0,2,4)).reshape(-1)
    motion=np.array([np.abs(np.diff(x,axis=0)).mean()],dtype=np.float64)
    return pixel,motion


def replay_pixels(ds, rows, expected_sha):
    """Recompute the exact parent pixel digest; no additional clip selection."""
    registry.checked_sha(expected_sha)
    pixels=[]; motions=[]; h=hashlib.sha256()
    for row in rows:
        idx=row["index"]
        key,start,positions,_=ds.locate(idx)
        if (key!=(row["device"],"train",row["sequence"]) or start!=row["start"]
            or list(positions)!=row["positions"] or row["partition"]!="fit"):
            raise ValueError("Source clip identity mismatch")
        item=ds[idx]
        raw=item["clip"].contiguous().numpy()
        h.update(str(idx).encode()+b":")
        h.update(raw.tobytes())
        h.update(b"\n")
        p,m=pixel_motion(raw)
        pixels.append(p); motions.append(m)
    if h.hexdigest()!=expected_sha:
        raise ValueError("Source pixel replay digest mismatch")
    return np.stack(pixels),np.stack(motions),h.hexdigest()


def score_features(features, rows):
    """Equal-video-weight reference means, excluding the entire query video."""
    n=len(rows)
    if not n or set(features)!=set(METHODS):
        raise ValueError("Expected three baseline feature matrices")
    keys=[(row["device"],row["sequence"]) for row in rows]
    if len(set(row["index"] for row in rows))!=n or any(row["partition"]!="fit" for row in rows):
        raise ValueError("Expected distinct fit clip identities")
    groups=sorted(set(keys))
    by_group={k:np.array([i for i,g in enumerate(keys) if g==k]) for k in groups}
    results=[]
    for method in METHODS:
        x=np.asarray(features[method],dtype=np.float64)
        if x.ndim!=2 or x.shape[0]!=n or x.shape[1]<1 or not np.isfinite(x).all():
            raise ValueError("Invalid baseline feature matrix")
        means={k:x[idx].mean(axis=0) for k,idx in by_group.items()}
        for i,key in enumerate(keys):
            for mode in MODES:
                refs=[k for k in groups if k!=key and (mode=="pooled" or k[0]==key[0])]
                base=dict(index=rows[i]["index"],device=key[0],sequence=key[1],
                          method=method,reference_mode=mode,reference_sequences=len(refs),
                          reference_clips=sum(len(by_group[k]) for k in refs))
                if not refs:
                    results.append(dict(**base,score=None,status="no_reference"))
                    continue
                center=np.mean([means[k] for k in refs],axis=0)
                score=float(np.sqrt(np.mean(np.square(x[i]-center))))
                if not np.isfinite(score):
                    raise ValueError("Non-finite score")
                results.append(dict(**base,score=score,status="ok"))
    return results


def summarize(scores):
    out=[]
    devices=sorted({r["device"] for r in scores})
    for method in METHODS:
        for mode in MODES:
            for device in devices:
                rows=[r for r in scores if (r["method"],r["reference_mode"],r["device"])==(method,mode,device)]
                a=np.array([r["score"] for r in rows if r["status"]=="ok"],dtype=np.float64)
                out.append(dict(method=method,reference_mode=mode,device=device,clips=len(rows),
                                scored=len(a),abstained=len(rows)-len(a),
                                mean=float(a.mean()) if len(a) else None,
                                median=float(np.median(a)) if len(a) else None,
                                min=float(a.min()) if len(a) else None,
                                max=float(a.max()) if len(a) else None))
    return out


def analyze(args,out):
    cov=Path(args.run).resolve()
    if cov.parent!=out.resolve().parent:
        raise ValueError("Covariance and baseline runs must be siblings")
    covrecord=lc.verify_record(cov,args.record_sha256)
    cs=covrecord["spec"]
    run=cov.parent/registry.safe_name(cs["source_run"])
    parent=rep.verify_record(run,cs["source_record_sha256"])
    r,_,labels,rows,_=lc.validate_inputs(run,parent)
    spec0=parent["spec"]; cfg=spec0["config"]
    track=run.parent/registry.safe_name(spec0["parent_record_run"])
    tracking=registry.verify_record(track,spec0["parent_record_sha256"])
    inputs=tracking["inputs"]
    if inputs["split_manifest_sha256"]!=cs["source_split_sha256"]:
        raise ValueError("Source split mismatch")
    code=registry.code_identity()
    root=Path(args.root or ROOT/"data"/"ipad"/"_".join(inputs["devices"])).resolve()
    groups=quarantine.load_partition(root,track.parent/registry.safe_name(inputs["quarantine_run"]),
                                     "fit",inputs["split_manifest_sha256"])
    if len(groups)!=inputs["fit_sequences"] or sum(len(p) for _,p in groups)!=inputs["fit_frames"]:
        raise ValueError("Registered fit cohort mismatch")
    ds=VideoClips(groups,cfg["length"],cfg["stride"],rep.SIZE)
    if len(ds)!=spec0["sampling"]["eligible_windows"]:
        raise ValueError("Source window count mismatch")
    started=time.perf_counter()
    p,m,pixel_sha=replay_pixels(ds,rows,parent["metrics"]["pixel_sha256"])
    features=dict(pixel=p,motion=m,random=r.astype(np.float64))
    scores=score_features(features,rows)
    summary=summarize(scores)
    seconds=time.perf_counter()-started
    spec=dict(kind="fit_only_nonpredictive_baseline_smoke",source_covariance_run=cov.name,
              source_covariance_sha256=args.record_sha256,
              source_representation_run=run.name,source_representation_sha256=cs["source_record_sha256"],
              source_split_sha256=inputs["split_manifest_sha256"],source_pixel_sha256=pixel_sha,
              source_input_signature=parent["input_signature"],config=cfg,
              features=dict(pixel="time and nonoverlapping 8x8 spatial mean RGB /255; 588 dims",
                            motion="mean absolute adjacent sampled-frame RGB difference /255; 1 dim",
                            random="saved frozen upstream readout; 192 dims"),
              score="RMSE to equal-video-weight leave-one-video-out mean; higher means farther",
              reference_modes=list(MODES),threshold=None,comparison_protocol=None,
              code_content_sha256=code["content_sha256"],recorder_git=code["git"],
              scope="fit-only descriptive scores, not verified normality or anomaly accuracy")
    result=dict(clips=len(rows),unique_sequences=len(set((x["device"],x["sequence"]) for x in rows)),
                device_clips=dict(parent["metrics"]["device_clips"]),feature_dimensions={k:v.shape[1] for k,v in features.items()},
                score_rows=len(scores),scored_rows=sum(x["status"]=="ok" for x in scores),
                abstained_rows=sum(x["status"]!="ok" for x in scores),
                summary=summary,decoded_fit_frames=len(rows)*cfg["length"],validation_clips=0,test_clips=0,
                quarantine_clips=0,pixel_replay_sha256=pixel_sha,pixel_replay_match=True,
                inference_repeated=False,training=False,threshold_selected=False,
                labels_used=False,model_comparison_ready=False,near_review_required=True,
                scientific_validation="pending",scoring_seconds=seconds,parent_peak_rss_bytes=registry.rss_bytes())
    write_json(out/"experiment.json",spec)
    write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")))
    write_json(out/"metrics.json",result)
    write_json(out/"clips.json",rows)
    np.savez(out/"features.npz",**features)
    write_json(out/"scores.json",scores)
    with (out/"scores.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(scores[0]))
        writer.writeheader(); writer.writerows(scores)
    lines=["# Fit-only non-predictive baselines","",
           "All scores exclude the entire query video; reference means weight videos equally.",
           "Scores are descriptive distances in different units, not comparable accuracy metrics.","",
           "| Method | Reference | Device | Scored | Mean | Median |","|---|---|---|---:|---:|---:|"]
    for s in summary:
        mean=f"{s['mean']:.8g}" if s["mean"] is not None else "NA"
        median=f"{s['median']:.8g}" if s["median"] is not None else "NA"
        lines.append(f"| {s['method']} | {s['reference_mode']} | {s['device']} | {s['scored']} | {mean} | {median} |")
    lines.extend(["","No held-out evaluation, labels, threshold selection, new inference or training.",
                  "Fit cohort is not an independently verified normal reference; perceptual review pending."])
    (out/"report.md").write_text("\n".join(lines)+"\n")
    if registry.code_identity()!=code or lc.verify_record(cov,args.record_sha256)!=covrecord:
        raise ValueError("Code or parent covariance record changed")
    payload=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,
                 input_signature=registry.experiment_signature(spec),metrics=result,
                 local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",payload)
    return dict(record_sha256=digest(out/"record.json"),input_signature=payload["input_signature"],
                source_covariance_sha256=args.record_sha256,metrics=result,
                model_comparison_ready=False,near_review_required=True,scientific_validation="pending")


def verify_record(run,expected):
    run=Path(run)
    registry.checked_sha(expected)
    if digest(run/"record.json")!=expected:
        raise ValueError("Baseline record digest mismatch")
    record=registry.read_json(run/"record.json")
    gate=registry.read_json(run/"gate.json")
    if (record.get("schema")!=SCHEMA or record.get("version")!=VERSION or record.get("run_id")!=run.name
        or gate.get("status")!="PASS" or gate.get("version")!=VERSION or gate.get("record_sha256")!=expected
        or gate.get("metrics")!=record["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=record["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=record["spec"]
        or registry.read_json(run/"metrics.json")!=record["metrics"]
        or registry.experiment_signature(record["spec"])!=record["input_signature"]):
        raise ValueError("Baseline artifact mismatch")
    spec=record["spec"]
    cov=lc.verify_record(run.parent/registry.safe_name(spec["source_covariance_run"]),spec["source_covariance_sha256"])
    if (cov["spec"]["source_record_sha256"]!=spec["source_representation_sha256"]
        or cov["spec"]["source_run"]!=spec["source_representation_run"]
        or cov["spec"]["source_split_sha256"]!=spec["source_split_sha256"]):
        raise ValueError("Baseline parent identity mismatch")
    return record


def add_parsers(sub):
    p=sub.add_parser("ipad-baselines",help="Fit-only motion/pixel/random-feature score smoke")
    p.add_argument("--run",required=True)
    p.add_argument("--record-sha256",required=True)
    p.add_argument("--root")
    p=sub.add_parser("ipad-baselines-verify")
    p.add_argument("--run",required=True)
    p.add_argument("--record-sha256",required=True)


def execute(args):
    out=run_dir(args.cmd)
    print(f"Artifacts: {out}",flush=True)
    start=time.perf_counter()
    try:
        if args.cmd=="ipad-baselines":
            result=analyze(args,out)
        else:
            record=verify_record(args.run,args.record_sha256)
            result=dict(verified_run=record["run_id"],record_sha256=args.record_sha256,
                        input_signature=record["input_signature"],artifact_integrity=True,
                        scores_recomputed=False,inference_repeated=False,
                        model_comparison_ready=False,near_review_required=True)
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,
                                        elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
