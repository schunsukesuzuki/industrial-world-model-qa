"""Fold-local bottleneck linear/nonlinear predictors and context controls."""
from __future__ import annotations
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from .core import digest,environment,run_dir,write_json
from . import registry,latent_prediction as lp,concentration as conc,pretrained as pt

VERSION="0.6.1"
SCHEMA="industrial-qa-lightweight-predictor-v1"
RANK=4
ALPHA=.1
HORIZONS=lp.HORIZONS
METHODS=(*lp.METHODS,"mean_displacement","bottleneck_linear","rbf_ridge","rbf_shifted_targets")
SEED_POLICY="deterministic SVD; all nonzero circular shifts of ordered training targets"

def bottleneck(x,q):
    x=np.asarray(x,dtype=np.float64); q=np.asarray(q,dtype=np.float64)
    if x.ndim!=2 or len(x)<2 or q.shape!=(x.shape[1],) or not np.isfinite(x).all() or not np.isfinite(q).all():
        raise ValueError("Invalid bottleneck inputs")
    mu=x.mean(axis=0); xc=x-mu
    _,s,vt=np.linalg.svd(xc,full_matrices=False)
    k=min(RANK,int(np.sum(s>np.finfo(np.float64).eps*max(x.shape)*s[0]))) if s[0]>0 else 0
    basis=vt[:k].T
    return xc@basis,(q-mu)@basis,k

def squared_distances(x,y):
    return np.maximum(np.sum((x[:,None,:]-y[None,:,:])**2,axis=-1),0.)

def rbf_weights(x,q):
    # Kernel centered using training data only; intercept is unpenalized.
    n=len(x)
    d=squared_distances(x,x)
    positive=d[np.triu_indices(n,1)]; positive=positive[positive>0]
    if not len(positive):
        return np.full(n,1/n),None,0.
    width2=float(np.median(positive))
    k=np.exp(-d/(2*width2))
    kq=np.exp(-squared_distances(q[None,:],x)[0]/(2*width2))
    kc=k-k.mean(axis=0)[None,:]-k.mean(axis=1)[:,None]+k.mean()
    qc=kq-k.mean(axis=0)-kq.mean()+k.mean()
    alpha=ALPHA*float(np.trace(kc))/n
    if alpha<=0:
        return np.full(n,1/n),width2,0.
    w=np.linalg.solve(kc+alpha*np.eye(n),qc)
    w=w-w.mean()+1/n
    if not np.isfinite(w).all():
        raise ValueError("Nonfinite kernel weights")
    return w,width2,alpha

def shift_control(w,y,truth):
    # Targets shuffled only inside the training fold. No query target used in fitting.
    if len(w)!=len(y) or len(y)<2:
        raise ValueError("Invalid shifted control")
    preds=np.stack([w@np.roll(y,j,axis=0) for j in range(1,len(y))])
    return np.sum((preds-truth)**2,axis=-1)

def require_replay(actual,saved):
    if len(actual)!=len(saved):
        raise ValueError("Parent score length mismatch")
    for a,b in zip(actual,saved):
        if any(a[k]!=b[k] for k in ("clip_index","device","sequence","horizon","fit_clip_indices")):
            raise ValueError("Parent fold replay mismatch")
        if not np.isclose(a["scale2"],b["scale2"],rtol=1e-10,atol=1e-12):
            raise ValueError("Parent scale replay mismatch")
        if set(a["errors"])!=set(lp.METHODS) or set(b["errors"])!=set(lp.METHODS) or any(
            not np.isclose(a["errors"][k],b["errors"][k],rtol=1e-8,atol=1e-10) for k in lp.METHODS):
            raise ValueError("Parent error replay mismatch")

def forecast(z,rows,saved):
    baseline=lp.forecast(z,rows)
    require_replay(baseline,saved)
    obs=z[:,:lp.PREFIX]; last=obs[:,-1]
    design=lp.context_delta(obs)
    records=[]; folds=[]
    for i,row in enumerate(rows):
        fit=lp.fold_indices(rows,i)
        scale2=baseline[i*len(HORIZONS)]["scale2"]; scale=np.sqrt(scale2)
        x=design[fit]/scale; q=design[i]/scale
        a,b,k=bottleneck(x,q)
        w,width2,alpha=rbf_weights(a,b)
        folds.append(dict(clip_index=int(row["index"]),device=row["device"],sequence=row["sequence"],
            fit_clip_indices=[int(rows[j]["index"]) for j in fit],rank=k,bandwidth_squared=width2,
            kernel_alpha=alpha,scale2=scale2,shift_count=len(fit)-1))
        for j,h in enumerate(HORIZONS):
            y=(z[fit,lp.PREFIX+h-1]-last[fit])/scale
            truth=(z[i,lp.PREFIX+h-1]-last[i])/scale
            predictions={"mean_displacement":y.mean(axis=0),"bottleneck_linear":lp.ridge_predict(a,y,b),
                         "rbf_ridge":w@y}
            error={name:float(np.sum((p-truth)**2)) for name,p in predictions.items()}
            shifted=shift_control(w,y,truth)
            error["rbf_shifted_targets"]=float(shifted.mean())
            if not all(np.isfinite(v) and v>=0 for v in error.values()):
                raise ValueError("Nonfinite predictor error")
            old=baseline[i*len(HORIZONS)+j]
            records.append(dict(old,errors=dict(old["errors"],**error),shift_errors=shifted.tolist()))
    return records,folds

def summarize(records):
    out={}
    for d in sorted({a["device"] for a in records}):
        out[d]={}
        for h in HORIZONS:
            a=[r for r in records if r["device"]==d and r["horizon"]==h]
            if not a: raise ValueError("Missing device/horizon")
            means={k:float(np.mean([r["errors"][k] for r in a])) for k in METHODS}
            out[d][str(h)]=dict(clips=len(a),mean_scaled_squared_error=means,
                relative_to_persistence={k:conc.ratio(v,means["persistence"]) for k,v in means.items()},
                rbf_to_ridge=conc.ratio(means["rbf_ridge"],means["ridge"]),
                rbf_to_mean=conc.ratio(means["rbf_ridge"],means["mean_displacement"]),
                rbf_to_bottleneck_linear=conc.ratio(means["rbf_ridge"],means["bottleneck_linear"]),
                rbf_to_shifted=conc.ratio(means["rbf_ridge"],means["rbf_shifted_targets"]),
                paired_rbf_wins_vs_ridge=sum(r["errors"]["rbf_ridge"]<r["errors"]["ridge"] for r in a),
                paired_rbf_wins_vs_mean=sum(r["errors"]["rbf_ridge"]<r["errors"]["mean_displacement"] for r in a))
    return out

def analyze(args,out):
    run=Path(args.run).resolve()
    if run.parent!=out.resolve().parent: raise ValueError("Prediction and lightweight runs must be siblings")
    md=Path(args.model_dir or pt.MODEL_DIR)
    parent=lp.verify_record(run,args.record_sha256,md); s,m=parent["spec"],parent["metrics"]
    if (s["prefix"]!=lp.PREFIX or s["horizons"]!=list(HORIZONS) or s["ridge_relative"]!=ALPHA
        or s["methods"]!=list(lp.METHODS) or not m["causal_prefix_audit"] or not m["pixel_replay_match"]
        or m["encoder_training"] or not m["predictor_fitted"] or m["normality_verified"] or m["winner_selected"]
        or m["model_comparison_ready"] or not m["near_review_required"]
        or any(m[k]!=0 for k in ("validation_clips","test_clips","quarantine_clips"))):
        raise ValueError("Expected verified fit-only causal prediction")
    rows=registry.read_json(run/"clips.json"); names=s["conditions"]
    if len(rows)!=32 or len({(r["device"],r["sequence"]) for r in rows})!=32 or len({r["index"] for r in rows})!=32 or any(
        sum(r["device"]==d for r in rows)!=16 for d in ("R01","S01")) or len(names)!=9 or len(set(names))!=9:
        raise ValueError("Unexpected matched cohort")
    saved=registry.read_json(run/"scores.json")
    old={a["condition"]:a for a in m["conditions"]}
    if set(saved)!=set(names) or set(old)!=set(names):
        raise ValueError("Parent condition mismatch")
    code=registry.code_identity()
    spec=dict(kind="fold_local_nonlinear_latent_prediction",source_prediction_run=run.name,
        source_prediction_sha256=args.record_sha256,source_assessment_sha256=s["source_assessment_sha256"],
        source_split_sha256=s["source_split_sha256"],source_pixel_sha256=s["source_pixel_sha256"],
        conditions=names,prefix=lp.PREFIX,horizons=list(HORIZONS),methods=list(METHODS),rank_cap=RANK,
        ridge_relative=ALPHA,kernel="Gaussian RBF; median nonzero squared train-pair distance; centered kernel",
        permutation_policy=SEED_POLICY,fold_policy=s["fold_policy"],scale_policy=s["scale_policy"],
        selection_policy="none; fit-only descriptive comparison; no tuning",
        code_content_sha256=code["content_sha256"],recorder_git=code["git"])
    write_json(out/"experiment.json",spec);write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")));write_json(out/"clips.json",rows)
    results=[];scores={};folds={}
    for name in names:
        z=np.load(run/(registry.safe_name(name)+"_causal_frames.npy"),allow_pickle=False)
        if z.shape!=(32,8,old[name]["dimension"]) or z.dtype!=np.float64 or not np.isfinite(z).all():
            raise ValueError("Invalid sealed causal array")
        start=time.perf_counter()
        records,fold=forecast(z,rows,saved[name])
        replay=lp.summarize([{**a,"errors":{k:a["errors"][k] for k in lp.METHODS}} for a in records])
        for d in replay:
            for h in replay[d]:
                if any(not np.isclose(replay[d][h]["mean_scaled_squared_error"][k],
                    old[name]["by_device"][d][h]["mean_scaled_squared_error"][k],rtol=1e-8,atol=1e-10) for k in lp.METHODS):
                    raise ValueError("Parent summary replay mismatch")
        scores[name]=records;folds[name]=fold
        results.append(dict(condition=name,dimension=z.shape[-1],elapsed_seconds=time.perf_counter()-start,
                            by_device=summarize(records),parent_replay=True))
        print(f"Assessed lightweight predictor {name}",flush=True)
    metrics=dict(conditions=results,clips=len(rows),forecast_origins=len(rows),forecast_horizons=list(HORIZONS),
        prediction_rows_per_condition=len(rows)*len(HORIZONS),baseline_replay=True,
        raw_images_decoded=0,encoder_inference_repeated=False,encoder_training=False,predictor_fitted=True,
        validation_clips=0,test_clips=0,quarantine_clips=0,normality_verified=False,near_review_required=True,
        model_comparison_ready=False,scientific_validation="pending",winner_selected=False,
        parent_peak_rss_bytes=registry.rss_bytes())
    write_json(out/"scores.json",scores);write_json(out/"folds.json",folds);write_json(out/"metrics.json",metrics)
    lines=["# Lightweight nonlinear latent prediction — fit-only","",
        "| Condition | Device | Horizon | Mean / P | Ridge / P | Bottleneck linear / P | RBF / P | Shifted RBF / P | RBF / Ridge |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a in results:
        for d,hh in a["by_device"].items():
            for h,b in hh.items():
                q=b["relative_to_persistence"]
                lines.append(f"| {a['condition']} | {d} | {h} | {q['mean_displacement']} | {q['ridge']} | {q['bottleneck_linear']} | {q['rbf_ridge']} | {q['rbf_shifted_targets']} | {b['rbf_to_ridge']} |")
    lines+=["","Parent per-video baseline scores and summaries replay PASS. P = persistence.",
        "PCA and bandwidth use training-fold observed inputs only; targets use other videos only.",
        "Shifted-target control is the mean error over all nonzero circular shifts within each training fold, not a permutation p-value.",
        "Fit-only exploratory screening, no physical-state label, winner or scientific acceptance."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    if registry.code_identity()!=code or lp.verify_record(run,args.record_sha256,md)!=parent:
        raise ValueError("Code or parent changed")
    rec=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
             input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",rec)
    return dict(record_sha256=digest(out/"record.json"),input_signature=rec["input_signature"],metrics=metrics,
        model_comparison_ready=False,near_review_required=True,scientific_validation="pending")

def verify_record(run,expected,model_dir=pt.MODEL_DIR):
    run=Path(run);registry.checked_sha(expected)
    if digest(run/"record.json")!=expected: raise ValueError("Lightweight record digest mismatch")
    rec=registry.read_json(run/"record.json");gate=registry.read_json(run/"gate.json")
    if (rec.get("schema")!=SCHEMA or rec.get("version")!=VERSION or rec.get("run_id")!=run.name
        or gate.get("status")!="PASS" or gate.get("version")!=VERSION or gate.get("record_sha256")!=expected
        or gate.get("metrics")!=rec["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=rec["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=rec["spec"] or registry.read_json(run/"metrics.json")!=rec["metrics"]
        or registry.experiment_signature(rec["spec"])!=rec["input_signature"]):
        raise ValueError("Lightweight artifact mismatch")
    s=rec["spec"]
    p=lp.verify_record(run.parent/registry.safe_name(s["source_prediction_run"]),s["source_prediction_sha256"],model_dir)
    if any(p["spec"][k]!=s[k] for k in ("source_assessment_sha256","source_split_sha256","source_pixel_sha256","conditions","prefix","horizons")):
        raise ValueError("Lightweight parent mismatch")
    return rec

def add_parsers(sub):
    for name in ("ipad-lightweight-predictor","ipad-lightweight-predictor-verify"):
        p=sub.add_parser(name);p.add_argument("--run",required=True);p.add_argument("--record-sha256",required=True);p.add_argument("--model-dir")

def execute(args):
    out=run_dir(args.cmd);print(f"Artifacts: {out}",flush=True);start=time.perf_counter()
    try:
        if args.cmd=="ipad-lightweight-predictor": result=analyze(args,out)
        else:
            rec=verify_record(args.run,args.record_sha256,args.model_dir or pt.MODEL_DIR)
            result=dict(verified_run=rec["run_id"],record_sha256=args.record_sha256,input_signature=rec["input_signature"],
                artifact_integrity=True,training_repeated=False,inference_repeated=False,statistics_recomputed=False,
                model_comparison_ready=False,near_review_required=True)
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
