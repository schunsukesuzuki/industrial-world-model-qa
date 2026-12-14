"""Matched-budget transfer of a small latent displacement predictor, fit only."""
from __future__ import annotations

import time
import traceback
from pathlib import Path

import numpy as np

VERSION="0.7.0"
SCHEMA="industrial-qa-sim-to-real-v1"
PREFIX=4
HORIZONS=(1,2,3,4)
STEPS=64
HALF=32
LR=.2
REG=.01
ARMS=("synthetic_only","real_only","sim_to_real","real_half")
SCHEDULES={
    "synthetic_only":(("S01",STEPS),),
    "real_only":(("R01",STEPS),),
    "sim_to_real":(("S01",HALF),("R01",HALF)),
    "real_half":(("R01",HALF),),
}


def validate_rows(rows):
    if (len(rows)!=32 or len({r["index"] for r in rows})!=32
        or len({(r["device"],r["sequence"]) for r in rows})!=32
        or any(r["partition"]!="fit" or type(r["index"]) is not int or r["index"]<0 for r in rows)
        or any(sum(r["device"]==d for r in rows)!=16 for d in ("R01","S01"))):
        raise ValueError("Expected 16 distinct fit videos per device")
    return {d:sorted((i for i,r in enumerate(rows) if r["device"]==d),
                     key=lambda i:(rows[i]["sequence"],rows[i]["index"])) for d in ("R01","S01")}


def features(z):
    z=np.asarray(z,dtype=np.float64)
    if z.ndim!=3 or z.shape[1]!=8 or z.shape[2]<1 or not np.isfinite(z).all():
        raise ValueError("Invalid causal latent array")
    delta=np.diff(z[:,:PREFIX],axis=1)
    x=delta.reshape(len(z),-1)
    norms=np.linalg.norm(x,axis=1)
    if not np.isfinite(norms).all():
        raise ValueError("Invalid context norm")
    # Per-origin observed-only direction; exactly zero context stays zero.
    x=np.divide(x,norms[:,None],out=np.zeros_like(x),where=norms[:,None]>0)
    x=np.column_stack((x,np.ones(len(z))))
    y=z[:,PREFIX:]-z[:,PREFIX-1:PREFIX]
    if not np.isfinite(y).all():
        raise ValueError("Invalid target displacement")
    return x,y,delta


def fold_indices(rows,order,rank):
    real=order["R01"];synthetic=order["S01"]
    if not 0<=rank<len(real):
        raise ValueError("Invalid fold rank")
    q=real[rank]
    r=[j for j in real if j!=q]
    s=[j for k,j in enumerate(synthetic) if k!=rank]
    if len(r)!=15 or len(s)!=15 or q in r+s or set(r)&set(s):
        raise ValueError("Invalid transfer fold")
    return q,r,s,synthetic[rank]


def train_arm(x,y,query,real,synthetic,arm):
    """Exact full-batch gradient updates in the active training dictionary span.

    The dictionary includes only domains used by this arm. No query target input.
    """
    if arm not in SCHEDULES:
        raise ValueError("Unknown arm")
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64);query=np.asarray(query,dtype=np.float64)
    if (x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or query.shape!=(x.shape[1],)
        or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(query).all()
        or np.any(np.sum(x*x,axis=1)>2+1e-10) or np.dot(query,query)>2+1e-10):
        raise ValueError("Invalid normalized training data")
    if (not real or not synthetic or len(set(real))!=len(real) or len(set(synthetic))!=len(synthetic)
        or set(real)&set(synthetic) or any(type(i) is not int or not 0<=i<len(x) for i in real+synthetic)):
        raise ValueError("Invalid domain inventory")
    domains={"R01":real,"S01":synthetic}
    phases=SCHEDULES[arm]
    used=[i for d,n in phases for i in domains[d]]
    train=x[used];targets=y[used]
    gram=train@train.T
    query_kernel=query@train.T
    c=np.zeros_like(targets)
    lookup={i:j for j,i in enumerate(used)}
    history=[]
    for d,n in phases:
        ix=np.array([lookup[i] for i in domains[d]],dtype=int)
        for step in range(n):
            residual=gram[ix]@c-targets[ix]
            c*=1-LR*REG
            c[ix]-=LR*residual/len(ix)
        err=gram[ix]@c-targets[ix]
        penalty=float(np.sum(c*(gram@c)))
        objective=float(.5*np.sum(err*err)/len(ix)+.5*REG*max(0.,penalty))
        if not np.isfinite(objective) or not np.isfinite(c).all():
            raise ValueError("Nonfinite optimizer state")
        history.append(dict(domain=d,updates=n,video_presentations=n*len(ix),end_objective=objective))
    pred=query_kernel@c
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite transfer prediction")
    return pred,history


def ratio(a,b):
    if not np.isfinite(a) or not np.isfinite(b) or a<0 or b<0:
        raise ValueError("Invalid error")
    return float(a/b) if b>0 else None


def replay_scores(z,rows,saved):
    from . import latent_prediction as lp,lightweight_predictor as lw
    # Exact prior per-origin predictions/folds/scales, no changed reference.
    actual=lp.forecast(z,rows)
    lw.require_replay(actual,saved)
    return {(r["clip_index"],r["horizon"]):r for r in actual}


def evaluate(z,rows,baseline):
    order=validate_rows(rows)
    x,y,delta=features(z)
    n,_,dim=y.shape
    if n!=len(rows):
        raise ValueError("Feature/cohort mismatch")
    flat=y.reshape(n,-1)
    records=[];folds=[]
    for rank in range(16):
        q,r,s,omitted=fold_indices(rows,order,rank)
        row=rows[q];idx=row["index"]
        scale2=float(np.mean(np.sum(delta[r]**2,axis=-1)))
        if not np.isfinite(scale2) or scale2<=0:
            raise ValueError("Degenerate real-fold evaluation scale")
        predictions={};phases={}
        # Pass only the training rows to the optimizer; query target is inaccessible.
        train=r+s
        real=list(range(len(r)));synthetic=list(range(len(r),len(train)))
        for arm in ARMS:
            p,hist=train_arm(x[train],flat[train],x[q],real,synthetic,arm)
            predictions[arm]=p.reshape(4,dim)
            phases[arm]=hist
        folds.append(dict(clip_index=idx,device="R01",sequence=row["sequence"],
            real_train_clip_indices=[rows[i]["index"] for i in r],
            synthetic_train_clip_indices=[rows[i]["index"] for i in s],
            omitted_synthetic_clip_index=rows[omitted]["index"],
            scale2=scale2,zero_context=bool(np.all(x[q,:-1]==0)),phases=phases))
        for h in HORIZONS:
            prev=baseline[(idx,h)]
            if set(prev["fit_clip_indices"])!={rows[i]["index"] for i in r} or not np.isclose(prev["scale2"],scale2,rtol=1e-10,atol=1e-12):
                raise ValueError("Real-fold baseline scale or inventory mismatch")
            err={arm:float(np.sum((p[h-1]-y[q,h-1])**2)/scale2) for arm,p in predictions.items()}
            # Persistence must agree with the sealed baseline.
            persistence=float(np.sum(y[q,h-1]**2)/scale2)
            if not np.isclose(persistence,prev["errors"]["persistence"],rtol=1e-8,atol=1e-10):
                raise ValueError("Persistence replay mismatch")
            err.update(persistence=persistence,constant_velocity=prev["errors"]["constant_velocity"],ridge=prev["errors"]["ridge"])
            if not all(np.isfinite(v) and v>=0 for v in err.values()):
                raise ValueError("Invalid transfer error")
            records.append(dict(clip_index=idx,device="R01",sequence=row["sequence"],horizon=h,
                scale2=scale2,errors=err,transfer_minus_real=err["sim_to_real"]-err["real_only"],
                transfer_minus_real_half=err["sim_to_real"]-err["real_half"]))
    return records,folds


def summarize(records):
    methods=(*ARMS,"persistence","constant_velocity","ridge")
    out={}
    for label in (*HORIZONS,"all"):
        a=[r for r in records if label=="all" or r["horizon"]==label]
        if not a:
            raise ValueError("Missing forecast rows")
        means={k:float(np.mean([r["errors"][k] for r in a])) for k in methods}
        def comparison(base):
            rel=ratio(means["sim_to_real"],means[base])
            diff=[r["errors"][base]-r["errors"]["sim_to_real"] for r in a]
            return dict(relative_error=rel,relative_gain=None if rel is None else 1-rel,
                        mean_absolute_gain=float(np.mean(diff)),
                        positive_rows=sum(v>0 for v in diff),negative_rows=sum(v<0 for v in diff),
                        tied_rows=sum(v==0 for v in diff))
        out[str(label)]=dict(rows=len(a),mean_scaled_squared_error=means,
            relative_to_persistence={k:ratio(v,means["persistence"]) for k,v in means.items()},
            vs_real_only=comparison("real_only"),vs_real_half=comparison("real_half"))
    return out


def ancestry(temporal,pin,pred,pred_pin,model_dir):
    from . import temporal_review,latent_prediction as lp,registry,pretrained
    md=model_dir or pretrained.MODEL_DIR
    t=temporal_review.verify(temporal,pin,md)
    s=t["spec"]
    review=temporal.parent/registry.safe_name(s["source_run"])
    rr=registry.read_json(review/"record.json")
    residual=review.parent/registry.safe_name(rr["spec"]["residual_run"])
    pr=registry.read_json(residual/"record.json")
    light=residual.parent/registry.safe_name(pr["spec"]["source_lightweight_run"])
    lr=registry.read_json(light/"record.json")
    if (lr["spec"]["source_prediction_run"]!=pred.name
        or lr["spec"]["source_prediction_sha256"]!=pred_pin
        or pr["spec"]["source_prediction_sha256"]!=pred_pin):
        raise ValueError("Prediction is not temporal-review ancestor")
    p=lp.verify_record(pred,pred_pin,md)
    if p["spec"]["source_split_sha256"]!=s["split_sha256"]:
        raise ValueError("Transfer split mismatch")
    m=p["metrics"]
    if (not m["causal_prefix_audit"] or not m["pixel_replay_match"] or m["encoder_training"]
        or any(m[k]!=0 for k in ("validation_clips","test_clips","quarantine_clips"))
        or p["spec"]["prefix"]!=PREFIX or p["spec"]["horizons"]!=list(HORIZONS)
        or m["model_comparison_ready"] or not m["near_review_required"]
        or m["scientific_validation"]!="pending" or t["metrics"]["review_decisions"]!=0
        or t["metrics"]["model_comparison_ready"] or not t["metrics"]["near_review_required"]):
        raise ValueError("Unexpected source scientific scope")
    return t,p


def packet(args,out):
    import torch
    from . import registry
    from .core import digest,environment,write_json
    pred,temporal=Path(args.prediction_run).resolve(),Path(args.temporal_run).resolve()
    if any(p.parent!=out.resolve().parent for p in (pred,temporal)):
        raise ValueError("Source and output must be siblings")
    t,p=ancestry(temporal,args.temporal_sha256,pred,args.prediction_sha256,args.model_dir)
    rows=registry.read_json(pred/"clips.json");validate_rows(rows)
    names=p["spec"]["conditions"]
    dims={c["condition"]:c["dimension"] for c in p["metrics"]["conditions"]}
    saved=registry.read_json(pred/"scores.json")
    if len(names)!=9 or len(set(names))!=9 or set(names)!=set(dims) or set(names)!=set(saved):
        raise ValueError("Expected all nine sealed representation conditions")
    code=registry.code_identity()
    spec=dict(kind="frozen_latent_predictor_sim_to_real_fit_only",prediction_run=pred.name,
        prediction_sha256=args.prediction_sha256,temporal_run=temporal.name,temporal_sha256=args.temporal_sha256,
        split_sha256=t["spec"]["split_sha256"],conditions=names,prefix=PREFIX,horizons=list(HORIZONS),
        schedules={k:[list(v) for v in SCHEDULES[k]] for k in ARMS},learning_rate=LR,regularization=REG,
        init="zero; deterministic full-batch gradient descent; no random seed used",
        feature_policy="unit L2 observed context-difference direction plus intercept; zero stays zero; raw future displacement",
        fold_policy="R01 leave-one-video-out; cyclic omit one ordered S01 video by real fold rank; 15 videos per update",
        evaluation_scale="same real-other-video observed motion scale for all arms; not used for fitting",
        selection_policy="none; exploratory predictor transfer only; encoder exposure disclosed",
        code_content_sha256=code["content_sha256"])
    write_json(out/"experiment.json",spec);write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")));write_json(out/"clips.json",rows)
    results=[];all_scores={};all_folds={}
    for name in names:
        z=np.load(pred/(registry.safe_name(name)+"_causal_frames.npy"),allow_pickle=False)
        if z.shape!=(32,8,dims[name]) or z.dtype!=np.float64 or not np.isfinite(z).all():
            raise ValueError("Invalid sealed causal array")
        started=time.perf_counter()
        baseline=replay_scores(z,rows,saved[name])
        scores,folds=evaluate(z,rows,baseline)
        all_scores[name]=scores;all_folds[name]=folds
        results.append(dict(condition=name,dimension=z.shape[-1],elapsed_seconds=time.perf_counter()-started,
                            baseline_replay=True,summary=summarize(scores)))
        print(f"Transfer assessed {name}",flush=True)
    budgets={arm:dict(total_updates=sum(n for _,n in SCHEDULES[arm]),
                real_updates=sum(n for d,n in SCHEDULES[arm] if d=="R01"),
                synthetic_updates=sum(n for d,n in SCHEDULES[arm] if d=="S01"),
                video_presentations=15*sum(n for _,n in SCHEDULES[arm]),
                real_video_presentations=15*sum(n for d,n in SCHEDULES[arm] if d=="R01")) for arm in ARMS}
    metrics=dict(conditions=results,arms=list(ARMS),budgets_per_fold=budgets,real_queries=16,
        synthetic_videos=16,fit_clips=32,folds_per_condition=16,forecast_rows_per_condition=64,
        total_forecast_rows=64*len(names),baseline_replay=True,raw_images_decoded=0,
        encoder_training=False,encoder_inference_repeated=False,predictor_fitted=True,
        validation_clips=0,test_clips=0,quarantine_clips=0,normality_verified=False,
        near_review_required=True,model_comparison_ready=False,threshold_calibrated=False,
        scientific_validation="pending",winner_selected=False,parent_peak_rss_bytes=registry.rss_bytes())
    write_json(out/"scores.json",all_scores);write_json(out/"folds.json",all_folds);write_json(out/"metrics.json",metrics)
    lines=["# Sim-to-real latent predictor transfer — exploratory fit-only","",
           "| Representation | S-only / P | R-only / P | S→R / P | R-half / P | S→R gain vs R-only | S→R gain vs R-half |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for result in results:
        a=result["summary"]["all"];b=a["relative_to_persistence"]
        def show(v): return "null" if v is None else f"{v:.6g}"
        vals=[b[k] for k in ARMS]+[a["vs_real_only"]["relative_gain"],a["vs_real_half"]["relative_gain"]]
        lines.append("| "+result["condition"]+" | "+" | ".join(show(v) for v in vals)+" |")
    lines+=["","P = persistence. Equal-weight mean over 16 real origins × 4 horizons, then ratios.",
        "Positive gain = reduced error; negative gain = worse error. R-half controls real-data exposure, not total compute.",
        "All encoder-trained conditions may already have real and synthetic exposure. Synthetic-only means predictor training only.",
        "No independent held-out generalization, encoder transfer, anomaly validation, or winner claim."]
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    if registry.code_identity()!=code or ancestry(temporal,args.temporal_sha256,pred,args.prediction_sha256,args.model_dir)!=(t,p):
        raise ValueError("Code or parent changed")
    record=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
                input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",record)
    return dict(record_sha256=digest(out/"record.json"),metrics=metrics)


def verify(run,expected,model_dir=None):
    from . import registry
    from .core import digest
    run=Path(run);registry.checked_sha(expected)
    if run.is_symlink() or any((run/n).is_symlink() for n in ("record.json","gate.json")) or digest(run/"record.json")!=expected:
        raise ValueError("Transfer record digest or path mismatch")
    rec=registry.read_json(run/"record.json");gate=registry.read_json(run/"gate.json")
    if (rec["schema"]!=SCHEMA or rec["version"]!=VERSION or rec["run_id"]!=run.name
        or gate["status"]!="PASS" or gate["version"]!=VERSION or gate["record_sha256"]!=expected
        or gate["metrics"]!=rec["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=rec["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=rec["spec"] or registry.read_json(run/"metrics.json")!=rec["metrics"]
        or registry.experiment_signature(rec["spec"])!=rec["input_signature"]):
        raise ValueError("Transfer artifact mismatch")
    s=rec["spec"]
    t,p=ancestry(run.parent/registry.safe_name(s["temporal_run"]),s["temporal_sha256"],
                 run.parent/registry.safe_name(s["prediction_run"]),s["prediction_sha256"],model_dir)
    if t["spec"]["split_sha256"]!=s["split_sha256"] or p["spec"]["conditions"]!=s["conditions"]:
        raise ValueError("Transfer ancestry mismatch")
    return rec


def add_parsers(sub):
    p=sub.add_parser("ipad-sim-to-real")
    for name in ("prediction-run","prediction-sha256","temporal-run","temporal-sha256"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--model-dir")
    p=sub.add_parser("ipad-sim-to-real-verify")
    p.add_argument("--run",required=True);p.add_argument("--record-sha256",required=True);p.add_argument("--model-dir")


def execute(args):
    from .core import run_dir,write_json
    out=run_dir(args.cmd);start=time.perf_counter()
    print(f"Artifacts: {out}",flush=True)
    try:
        if args.cmd=="ipad-sim-to-real":
            result=packet(args,out)
        else:
            rec=verify(args.run,args.record_sha256,args.model_dir)
            result=dict(verified_run=rec["run_id"],record_sha256=args.record_sha256,
                        artifact_integrity=True,predictor_refitted=False,statistics_recomputed=False,
                        model_comparison_ready=False,scientific_validation="pending")
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
