"""Nested video-excluded predictive residual diagnostics (fit only)."""
from __future__ import annotations
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from .core import digest,environment,run_dir,write_json
from . import registry,latent_prediction as lp,lightweight_predictor as lw,assessment as ass,pretrained as pt

VERSION="0.6.2"
SCHEMA="industrial-qa-predictive-residual-v1"
METHODS=("persistence","mean_displacement","ridge")
HORIZONS=lp.HORIZONS
MAD_FACTOR=1.4826
TOP_K=3

def forecast(z,rows):
    z=np.asarray(z,dtype=np.float64)
    records=lp.forecast(z,rows)
    last=z[:,lp.PREFIX-1]
    for i in range(len(rows)):
        fit=lp.fold_indices(rows,i)
        for j,h in enumerate(HORIZONS):
            a=records[i*len(HORIZONS)+j]
            scale=np.sqrt(a["scale2"])
            y=(z[fit,lp.PREFIX+h-1]-last[fit])/scale
            truth=(z[i,lp.PREFIX+h-1]-last[i])/scale
            err=float(np.sum((y.mean(axis=0)-truth)**2))
            if not np.isfinite(err) or err<0: raise ValueError("Invalid mean residual")
            a["errors"]["mean_displacement"]=err
    return records

def require_replay(actual,saved):
    if len(actual)!=len(saved): raise ValueError("Parent residual length mismatch")
    for a,b in zip(actual,saved):
        if any(a[k]!=b[k] for k in ("clip_index","device","sequence","horizon","fit_clip_indices")):
            raise ValueError("Parent residual fold mismatch")
        if not np.isclose(a["scale2"],b["scale2"],rtol=1e-10,atol=1e-12):
            raise ValueError("Parent residual scale mismatch")
        if any(not np.isclose(a["errors"][k],b["errors"][k],rtol=1e-8,atol=1e-10) for k in (*METHODS,"constant_velocity")):
            raise ValueError("Parent residual error mismatch")

def normalize(value,reference):
    a=np.asarray(reference,dtype=np.float64)
    if a.ndim!=1 or len(a)<3 or not np.isfinite(a).all() or np.any(a<0) or not np.isfinite(value) or value<0:
        raise ValueError("Invalid residual reference")
    med=float(np.median(a));mad=float(np.median(np.abs(a-med)));scale=MAD_FACTOR*mad
    q1,q3=np.quantile(a,[.25,.75])
    z=float((value-med)/scale) if scale>np.finfo(np.float64).eps*float(a.max()) else None
    if z is not None and not np.isfinite(z): z=None
    tail=(1+int(np.count_nonzero(a>=value)))/(len(a)+1)
    return dict(reference_count=len(a),median=med,mad=mad,scaled_mad=scale,iqr=float(q3-q1),
                reference_min=float(a.min()),reference_max=float(a.max()),robust_z=z,
                upper_tail_rank=float(tail),rank_score=float(1-tail),degenerate_mad=z is None)

def aggregate(hs):
    if len(hs)!=len(HORIZONS): raise ValueError("Incomplete horizon aggregation")
    zz=[a["robust_z"] for a in hs];rr=[a["rank_score"] for a in hs]
    return dict(mean_robust_z=float(np.mean(zz)) if all(v is not None for v in zz) else None,
                max_robust_z=float(max(zz)) if all(v is not None for v in zz) else None,
                mean_rank_score=float(np.mean(rr)),max_rank_score=float(max(rr)),
                defined_robust_horizons=sum(v is not None for v in zz))

def score_condition(z,rows,saved):
    outer=forecast(z,rows);require_replay(outer,saved)
    results=[];refs=[]
    for i,row in enumerate(rows):
        fit=lp.fold_indices(rows,i);subrows=[rows[j] for j in fit]
        inner=forecast(z[fit],subrows)
        ids=[int(rows[j]["index"]) for j in fit];query=int(row["index"])
        if query in ids or len(set(ids))!=len(ids): raise ValueError("Outer reference leak")
        for a in inner:
            expected=[j for j in ids if j!=a["clip_index"]]
            if a["clip_index"] not in ids or a["fit_clip_indices"]!=expected or query in a["fit_clip_indices"]:
                raise ValueError("Inner reference leak")
        refs.append(dict(clip_index=query,device=row["device"],sequence=row["sequence"],reference_clip_indices=ids,
            residuals=[{**a,"errors":{k:a["errors"][k] for k in METHODS}} for a in inner]))
        scores={}
        for method in METHODS:
            hs=[]
            for j,h in enumerate(HORIZONS):
                a=outer[i*len(HORIZONS)+j];ref=[b["errors"][method] for b in inner if b["horizon"]==h]
                if len(ref)!=len(ids): raise ValueError("Incomplete nested reference")
                value=a["errors"][method]
                hs.append(dict(horizon=h,error=value,scale2=a["scale2"],**normalize(value,ref)))
            scores[method]=dict(horizons=hs,aggregate=aggregate(hs))
        results.append(dict(clip_index=query,device=row["device"],sequence=row["sequence"],fit_clip_indices=ids,methods=scores))
    return results,refs

def top_ids(rows,method,k=TOP_K):
    vals=[(a["methods"][method]["aggregate"]["mean_rank_score"],a["clip_index"]) for a in rows]
    if not vals or k<1: raise ValueError("Invalid display rank")
    cutoff=sorted((v for v,_ in vals),reverse=True)[min(k,len(vals))-1]
    return sorted(i for v,i in vals if v>=cutoff)

def summarize(rows):
    out={}
    for d in sorted({r["device"] for r in rows}):
        subset=[r for r in rows if r["device"]==d];methods={}
        for method in METHODS:
            a=[r["methods"][method] for r in subset]
            rank=[r["aggregate"]["mean_rank_score"] for r in a]
            robust=[r["aggregate"]["mean_robust_z"] for r in a if r["aggregate"]["mean_robust_z"] is not None]
            horizons={}
            for j,h in enumerate(HORIZONS):
                q=[r["horizons"][j] for r in a];err=np.array([r["error"] for r in q])
                horizons[str(h)]=dict(median_error=float(np.median(err)),mean_error=float(err.mean()),
                    mad_error=float(np.median(np.abs(err-np.median(err)))),q90_error=float(np.quantile(err,.9)),
                    max_error=float(err.max()),degenerate_reference_mad=sum(r["degenerate_mad"] for r in q))
            methods[method]=dict(horizons=horizons,median_mean_rank_score=float(np.median(rank)),
                max_mean_rank_score=float(max(rank)),median_mean_robust_z=float(np.median(robust)) if robust else None,
                defined_robust_clips=len(robust),top_display_clip_indices=top_ids(subset,method))
        agreement={}
        for i,m in enumerate(METHODS):
            for n in METHODS[i+1:]:
                a=[r["methods"][m]["aggregate"]["mean_rank_score"] for r in subset]
                b=[r["methods"][n]["aggregate"]["mean_rank_score"] for r in subset]
                u=set(methods[m]["top_display_clip_indices"]);v=set(methods[n]["top_display_clip_indices"])
                agreement[m+"_vs_"+n]=dict(spearman=ass.spearman(a,b),top_overlap=len(u&v),top_union=len(u|v))
        out[d]=dict(clips=len(subset),methods=methods,agreement=agreement)
    return out

def analyze(args,out):
    run=Path(args.run).resolve()
    if run.parent!=out.resolve().parent: raise ValueError("Lightweight and residual runs must be siblings")
    md=Path(args.model_dir or pt.MODEL_DIR)
    parent=lw.verify_record(run,args.record_sha256,md);s,m=parent["spec"],parent["metrics"]
    if (s["prefix"]!=lp.PREFIX or s["horizons"]!=list(HORIZONS) or s["methods"]!=list(lw.METHODS)
        or not m["baseline_replay"] or m["raw_images_decoded"]!=0 or m["encoder_inference_repeated"]
        or m["encoder_training"] or not m["predictor_fitted"] or m["normality_verified"] or m["winner_selected"]
        or m["model_comparison_ready"] or not m["near_review_required"] or m["scientific_validation"]!="pending"
        or any(m[k]!=0 for k in ("validation_clips","test_clips","quarantine_clips"))):
        raise ValueError("Expected verified fit-only lightweight prediction")
    pred=run.parent/registry.safe_name(s["source_prediction_run"])
    pr=lp.verify_record(pred,s["source_prediction_sha256"],md)
    if not pr["metrics"]["causal_prefix_audit"] or not pr["metrics"]["pixel_replay_match"]:
        raise ValueError("Missing causal audit")
    rows=registry.read_json(run/"clips.json");names=s["conditions"]
    if rows!=registry.read_json(pred/"clips.json") or len(rows)!=32 or len({(r["device"],r["sequence"]) for r in rows})!=32 or len({r["index"] for r in rows})!=32 or any(
        sum(r["device"]==d for r in rows)!=16 for d in ("R01","S01")) or any(r["partition"]!="fit" for r in rows) or len(names)!=9 or len(set(names))!=9:
        raise ValueError("Unexpected matched fit cohort")
    saved=registry.read_json(run/"scores.json");dims={a["condition"]:a["dimension"] for a in m["conditions"]}
    if set(saved)!=set(names) or set(dims)!=set(names): raise ValueError("Parent condition mismatch")
    code=registry.code_identity()
    spec=dict(kind="nested_video_excluded_predictive_residual_diagnostics",source_lightweight_run=run.name,
        source_lightweight_sha256=args.record_sha256,source_prediction_sha256=s["source_prediction_sha256"],
        source_assessment_sha256=s["source_assessment_sha256"],source_split_sha256=s["source_split_sha256"],
        source_pixel_sha256=s["source_pixel_sha256"],conditions=names,prefix=lp.PREFIX,horizons=list(HORIZONS),
        methods=list(METHODS),reference_policy="outer query excluded from all inner LOO predictor fits, targets and scales; same device",
        score_policy="scaled squared error; median/MAD z; conservative empirical upper-tail rank; equal horizon mean and max",
        mad_factor=MAD_FACTOR,top_display_budget=TOP_K,selection_policy="none; no normality approval, calibration or anomaly decisions",
        code_content_sha256=code["content_sha256"],recorder_git=code["git"])
    write_json(out/"experiment.json",spec);write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")));write_json(out/"clips.json",rows)
    results=[];scores={};refs={}
    for name in names:
        start=time.perf_counter()
        z=np.load(pred/(registry.safe_name(name)+"_causal_frames.npy"),allow_pickle=False)
        if z.shape!=(32,8,dims[name]) or z.dtype!=np.float64 or not np.isfinite(z).all():
            raise ValueError("Invalid sealed causal array")
        a,b=score_condition(z,rows,saved[name]);scores[name]=a;refs[name]=b
        results.append(dict(condition=name,dimension=dims[name],elapsed_seconds=time.perf_counter()-start,parent_replay=True,by_device=summarize(a)))
        print(f"Scored nested residuals {name}",flush=True)
    metrics=dict(conditions=results,clips=len(rows),horizons=list(HORIZONS),methods=list(METHODS),
        outer_queries=len(rows)*len(names),inner_reference_videos_per_query=15,inner_fit_videos=14,
        nested_reference_rows=len(rows)*len(names)*15*len(HORIZONS),baseline_replay=True,nested_reference_exclusion=True,
        raw_images_decoded=0,encoder_inference_repeated=False,encoder_training=False,predictor_refitted=True,
        validation_clips=0,test_clips=0,quarantine_clips=0,normality_verified=False,near_review_required=True,
        threshold_calibrated=False,anomaly_decisions=0,model_comparison_ready=False,scientific_validation="pending",
        winner_selected=False,parent_peak_rss_bytes=registry.rss_bytes())
    write_json(out/"scores.json",scores);write_json(out/"references.json",refs);write_json(out/"metrics.json",metrics)
    lines=["# Nested predictive residual diagnostics — fit only","",
        "| Condition | Device | Method | Median mean rank | Max mean rank | Median mean robust z | Defined robust clips | Display clip IDs |",
        "|---|---|---|---:|---:|---:|---:|---|"]
    for a in results:
        for d,b in a["by_device"].items():
            for method,c in b["methods"].items():
                lines.append(f"| {a['condition']} | {d} | {method} | {c['median_mean_rank_score']:.6g} | {c['max_mean_rank_score']:.6g} | {c['median_mean_robust_z']} | {c['defined_robust_clips']} | {c['top_display_clip_indices']} |")
    lines+=["","Parent score replay PASS; reference predictors and motion scales exclude the outer query.",
        "Outer predictors use 15 videos, inner reference predictors use 14; residual ranks are descriptive, not calibrated p-values.",
        "Encoder exposure to fit data remains. Rank and robust z are method/device-relative, not anomaly probabilities.",
        "Display IDs are top-three ranks with ties; not anomaly labels. No thresholds, validation/test access or winner."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    if registry.code_identity()!=code or lw.verify_record(run,args.record_sha256,md)!=parent:
        raise ValueError("Code or parent changed")
    rec=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
        input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",rec)
    return dict(record_sha256=digest(out/"record.json"),input_signature=rec["input_signature"],metrics=metrics,
        model_comparison_ready=False,near_review_required=True,scientific_validation="pending")

def verify_record(run,expected,model_dir=pt.MODEL_DIR):
    run=Path(run);registry.checked_sha(expected)
    if digest(run/"record.json")!=expected: raise ValueError("Residual record digest mismatch")
    rec=registry.read_json(run/"record.json");gate=registry.read_json(run/"gate.json")
    if (rec.get("schema")!=SCHEMA or rec.get("version")!=VERSION or rec.get("run_id")!=run.name
        or gate.get("status")!="PASS" or gate.get("version")!=VERSION or gate.get("record_sha256")!=expected
        or gate.get("metrics")!=rec["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=rec["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=rec["spec"] or registry.read_json(run/"metrics.json")!=rec["metrics"]
        or registry.experiment_signature(rec["spec"])!=rec["input_signature"]):
        raise ValueError("Residual artifact mismatch")
    s=rec["spec"]
    p=lw.verify_record(run.parent/registry.safe_name(s["source_lightweight_run"]),s["source_lightweight_sha256"],model_dir)
    if any(p["spec"][k]!=s[k] for k in ("source_prediction_sha256","source_assessment_sha256","source_split_sha256","source_pixel_sha256","conditions","prefix","horizons")):
        raise ValueError("Residual parent mismatch")
    return rec

def add_parsers(sub):
    for name in ("ipad-predictive-residual","ipad-predictive-residual-verify"):
        p=sub.add_parser(name);p.add_argument("--run",required=True);p.add_argument("--record-sha256",required=True);p.add_argument("--model-dir")

def execute(args):
    out=run_dir(args.cmd);print(f"Artifacts: {out}",flush=True);start=time.perf_counter()
    try:
        if args.cmd=="ipad-predictive-residual": result=analyze(args,out)
        else:
            rec=verify_record(args.run,args.record_sha256,args.model_dir or pt.MODEL_DIR)
            result=dict(verified_run=rec["run_id"],record_sha256=args.record_sha256,input_signature=rec["input_signature"],
                artifact_integrity=True,predictor_refitted=False,inference_repeated=False,statistics_recomputed=False,
                model_comparison_ready=False,near_review_required=True)
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
