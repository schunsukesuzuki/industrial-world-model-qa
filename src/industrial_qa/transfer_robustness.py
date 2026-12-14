"""Fit-only paired sample-efficiency and robustness of frozen latent predictors."""
from __future__ import annotations
import time
import traceback
from pathlib import Path
import numpy as np
from . import sim_to_real as base

VERSION="0.7.1"
SCHEMA="industrial-qa-transfer-robustness-v1"
SEEDS=(17,29,43,71,101)
ARMS=("synthetic_only","real_only","sim_to_real","real_half")
METHODS=(*ARMS,"persistence","mean_displacement")
HORIZONS=base.HORIZONS


def configurations():
    # One-factor sensitivity at k=7, seed=17, not a factorial search.
    main=[dict(id=f"k{k}_s{seed}",k=k,seed=seed,adapt=32,reg=.01,mode="direction",noise=0.,family="efficiency")
          for k in (3,7,15) for seed in (SEEDS if k<15 else SEEDS[:1])]
    ref=dict(k=7,seed=SEEDS[0],adapt=32,reg=.01,mode="direction",noise=0.,family="sensitivity")
    return main+[dict(ref,id=f"adapt_{n}",adapt=n) for n in (8,16,64)]+[
        dict(ref,id="magnitude",mode="magnitude"),
        dict(ref,id="reg_0",reg=0.),dict(ref,id="reg_01",reg=.1),
        dict(ref,id="noise_01",noise=.1),dict(ref,id="noise_03",noise=.3),
        dict(ref,id="context_none",mode="none")]


def subset(real,k,seed,rank):
    if not 1<=k<=len(real) or len(set(real))!=len(real):
        raise ValueError("Invalid subset")
    if k==len(real):
        return list(real)
    rng=np.random.default_rng(np.random.SeedSequence([seed,rank]))
    return sorted(int(i) for i in rng.permutation(real)[:k])


def design(z,mode):
    x,y,delta=base.features(z)
    if mode=="direction":
        return x,y,delta
    u=delta.reshape(len(z),-1)
    if mode=="magnitude":
        # Bounded monotone amplitude in the original latent units; no learned cross-domain scale.
        n=np.linalg.norm(u,axis=1)
        if not np.isfinite(n).all():
            raise ValueError("Invalid amplitude")
        u=u/np.hypot(1.,n[:,None])
    elif mode=="none":
        u=np.zeros_like(u)
    else:
        raise ValueError("Unknown context mode")
    return np.column_stack((u,np.ones(len(u)))),y,delta


def perturb_query(z,noise,seed,rank):
    a=np.asarray(z,dtype=np.float64).copy()
    if a.ndim!=2 or a.shape[0]!=8 or not np.isfinite(a).all() or noise<0:
        raise ValueError("Invalid query")
    if noise==0:
        return a
    delta=np.diff(a[:4],axis=0)
    rng=np.random.default_rng(np.random.SeedSequence([seed,rank,991]))
    e=rng.normal(size=delta.shape)
    norm=np.linalg.norm(e)
    e*=noise*np.linalg.norm(delta)/norm if norm>0 else 0.
    # Perturb differences, keep last observation and all future targets unchanged.
    a[:3]=a[3]-np.cumsum((delta+e)[::-1],axis=0)[::-1]
    return a


def schedule(arm,adapt):
    if adapt not in (8,16,32,64):
        raise ValueError("Invalid adaptation budget")
    return {"synthetic_only":(("S01",32+adapt),),
            "real_only":(("R01",32+adapt),),
            "sim_to_real":(("S01",32),("R01",adapt)),
            "real_half":(("R01",adapt),)}[arm]


def train(x,y,query,real,synthetic,arm,adapt,reg):
    if not (0<=reg<=.1) or not np.isfinite(reg):
        raise ValueError("Invalid regularization")
    if (x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or query.shape!=(x.shape[1],)
        or not all(np.isfinite(v).all() for v in (x,y,query))
        or np.any(np.sum(x*x,axis=1)>2+1e-10) or np.dot(query,query)>2+1e-10
        or not real or not synthetic or set(real)&set(synthetic)
        or len(set(real))!=len(real) or len(set(synthetic))!=len(synthetic)
        or any(type(i) is not int or not 0<=i<len(x) for i in real+synthetic)):
        raise ValueError("Invalid optimizer input")
    phases=schedule(arm,adapt);domains={"R01":real,"S01":synthetic}
    used=[i for d,_ in phases for i in domains[d]]
    X=x[used];Y=y[used];K=X@X.T;Q=query@X.T
    C=np.zeros_like(Y);lookup={i:j for j,i in enumerate(used)}
    hist=[]
    for d,n in phases:
        ix=np.array([lookup[i] for i in domains[d]],dtype=int)
        for _ in range(n):
            residual=K[ix]@C-Y[ix]
            C*=1-base.LR*reg
            C[ix]-=base.LR*residual/len(ix)
        if not np.isfinite(C).all():
            raise ValueError("Nonfinite optimizer")
        hist.append(dict(domain=d,updates=n,videos=len(ix),presentations=n*len(ix)))
    p=Q@C
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite prediction")
    return p,hist


def replay(actual,saved):
    if len(actual)!=len(saved):
        raise ValueError("Parent row count mismatch")
    for a,b in zip(actual,saved):
        if (any(a[k]!=b[k] for k in ("clip_index","device","sequence","horizon"))
            or set(a["errors"])!=set(b["errors"])
            or not np.isclose(a["scale2"],b["scale2"],rtol=1e-10,atol=1e-12)
            or any(not np.isclose(a["errors"][k],b["errors"][k],rtol=1e-8,atol=1e-10) for k in a["errors"])):
            raise ValueError("Parent score replay mismatch")


def evaluate(z,rows,cfg,baseline):
    order=base.validate_rows(rows);x,y,delta=design(z,cfg["mode"])
    n,_,dim=y.shape;flat=y.reshape(n,-1)
    if n!=len(rows):
        raise ValueError("Cohort mismatch")
    records=[];folds=[]
    for rank in range(16):
        q,real,synthetic,omitted=base.fold_indices(rows,order,rank)
        chosen=subset(real,cfg["k"],cfg["seed"],rank)
        train_ids=chosen+synthetic
        r=list(range(len(chosen)));s=list(range(len(chosen),len(train_ids)))
        # Fixed evaluation reference across all subsets/arms; no fitting uses this scale.
        scale2=float(np.mean(np.sum(delta[real]**2,axis=-1)))
        idx=rows[q]["index"]
        if not np.isfinite(scale2) or scale2<=0:
            raise ValueError("Degenerate scale")
        query=design(perturb_query(z[q],cfg["noise"],cfg["seed"],rank)[None],cfg["mode"])[0][0]
        preds={};hist={}
        for arm in ARMS:
            p,hist[arm]=train(x[train_ids],flat[train_ids],query,r,s,arm,cfg["adapt"],cfg["reg"])
            preds[arm]=p.reshape(4,dim)
        preds["mean_displacement"]=y[chosen].mean(axis=0)
        folds.append(dict(clip_index=idx,sequence=rows[q]["sequence"],
            real_train_clip_indices=[rows[i]["index"] for i in chosen],
            synthetic_train_clip_indices=[rows[i]["index"] for i in synthetic],
            omitted_synthetic_clip_index=rows[omitted]["index"],scale2=scale2,phases=hist))
        for h in HORIZONS:
            old=baseline[(idx,h)]
            if not np.isclose(scale2,old["scale2"],rtol=1e-10,atol=1e-12):
                raise ValueError("Scale replay mismatch")
            err={k:float(np.sum((p[h-1]-y[q,h-1])**2)/scale2) for k,p in preds.items()}
            err["persistence"]=float(np.sum(y[q,h-1]**2)/scale2)
            if not np.isclose(err["persistence"],old["errors"]["persistence"],rtol=1e-8,atol=1e-10):
                raise ValueError("Persistence replay mismatch")
            if not all(np.isfinite(v) and v>=0 for v in err.values()):
                raise ValueError("Invalid error")
            records.append(dict(clip_index=idx,sequence=rows[q]["sequence"],horizon=h,errors=err))
    return records,folds


def summarize(rows):
    out={}
    for h in (*HORIZONS,"all"):
        rr=[r for r in rows if h=="all" or r["horizon"]==h]
        means={k:float(np.mean([r["errors"][k] for r in rr])) for k in METHODS}
        gains={}
        for k in ("real_only","real_half","mean_displacement"):
            rel=base.ratio(means["sim_to_real"],means[k])
            by_video={}
            for r in rr:
                by_video.setdefault(r["clip_index"],[]).append(r["errors"][k]-r["errors"]["sim_to_real"])
            d=[float(np.mean(v)) for v in by_video.values()]
            gains[k]=dict(relative_gain=None if rel is None else 1-rel,
                          video_wins=sum(v>0 for v in d),video_losses=sum(v<0 for v in d),
                          video_ties=sum(v==0 for v in d),median_video_absolute_gain=float(np.median(d)))
        out[str(h)]=dict(rows=len(rr),means=means,relative_to_persistence={k:base.ratio(v,means["persistence"]) for k,v in means.items()},gains=gains)
    return out


def efficiency_summary(results):
    out={}
    for k in (3,7,15):
        rr=[r for r in results if r["config"]["family"]=="efficiency" and r["config"]["k"]==k]
        out[str(k)]={}
        for name in ("real_only","real_half","mean_displacement"):
            values=[r["summary"]["all"]["gains"][name]["relative_gain"] for r in rr]
            valid=[v for v in values if v is not None]
            out[str(k)][name]=dict(replicates=len(rr),valid=len(valid),median=float(np.median(valid)) if valid else None,
                minimum=min(valid) if valid else None,maximum=max(valid) if valid else None)
    return out


def packet(args,out):
    import torch
    from . import registry
    from .core import digest,environment,write_json
    run=Path(args.run).resolve()
    if run.parent!=out.resolve().parent:
        raise ValueError("Source and output must be siblings")
    parent=base.verify(run,args.record_sha256,args.model_dir);s=parent["spec"]
    pred=run.parent/registry.safe_name(s["prediction_run"])
    rows=registry.read_json(run/"clips.json");base.validate_rows(rows)
    if rows!=registry.read_json(pred/"clips.json"):
        raise ValueError("Clip lineage mismatch")
    names=s["conditions"];saved=registry.read_json(run/"scores.json")
    old=registry.read_json(pred/"scores.json")
    dims={c["condition"]:c["dimension"] for c in parent["metrics"]["conditions"]}
    if len(names)!=9 or len(set(names))!=9 or set(names)!=set(saved) or set(names)!=set(old) or set(names)!=set(dims):
        raise ValueError("Condition inventory mismatch")
    configs=configurations();code=registry.code_identity()
    spec=dict(source_run=run.name,source_sha256=args.record_sha256,split_sha256=s["split_sha256"],conditions=names,
        configs=configs,learning_rate=base.LR,synthetic_updates=32,
        synthetic_videos_per_fold=15,subset_policy="paired nested permutations, seed and real fold rank",
        scale_policy="fixed full-other-real motion scale for evaluation only",
        perturbation="query observed differences only; fixed final observed frame; relative Frobenius norm",
        budget_policy="equal total updates vs real_only; equal real updates and presentations vs real_half; synthetic batch 15, real batch k",
        scope="fit-only frozen encoder; no tuning, winner, threshold or independent generalization",
        code_content_sha256=code["content_sha256"])
    write_json(out/"experiment.json",spec);write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")));write_json(out/"clips.json",rows)
    all_results=[];all_scores={};all_folds={}
    for name in names:
        z=np.load(pred/(registry.safe_name(name)+"_causal_frames.npy"),allow_pickle=False)
        if z.shape!=(32,8,dims[name]) or z.dtype!=np.float64 or not np.isfinite(z).all():
            raise ValueError("Invalid sealed array")
        baseline=base.replay_scores(z,rows,old[name]);a,_=base.evaluate(z,rows,baseline)
        replay(a,saved[name])
        results=[];scores={};folds={}
        for cfg in configs:
            rr,ff=evaluate(z,rows,cfg,baseline)
            if cfg["id"]=="k15_s17":
                # New generalized optimizer must reproduce all old transfer-arm scores.
                for u,v in zip(rr,saved[name]):
                    if (u["clip_index"],u["horizon"])!=(v["clip_index"],v["horizon"]) or any(
                        not np.isclose(u["errors"][k],v["errors"][k],rtol=1e-8,atol=1e-10) for k in ARMS):
                        raise ValueError("Full-budget robustness replay mismatch")
            scores[cfg["id"]]=rr;folds[cfg["id"]]=ff
            results.append(dict(config=cfg,summary=summarize(rr)))
        all_scores[name]=scores;all_folds[name]=folds
        all_results.append(dict(condition=name,results=results,efficiency=efficiency_summary(results)))
        print(f"Robustness assessed {name}",flush=True)
    metrics=dict(conditions=all_results,configurations=len(configs),forecast_rows=len(names)*len(configs)*64,
        parent_replay=True,full_budget_replay=True,raw_images_decoded=0,encoder_training=False,
        encoder_inference_repeated=False,predictor_fitted=True,validation_clips=0,test_clips=0,quarantine_clips=0,
        normality_verified=False,near_review_required=True,model_comparison_ready=False,
        threshold_calibrated=False,scientific_validation="pending",winner_selected=False)
    write_json(out/"scores.json",all_scores);write_json(out/"folds.json",all_folds);write_json(out/"metrics.json",metrics)
    lines=["# Transfer robustness — exploratory fit-only","","Median gain across subset replicates; negative = worse. R-only matches updates, R-half matches real exposure; not equal total presentations for k<15.",
           "| Representation | k | Gain vs R-only | Gain vs R-half | Gain vs mean displacement |","|---|---:|---:|---:|---:|"]
    def fmt(v):return "null" if v is None else f"{100*v:.4f}%"
    for c in all_results:
        for k,a in c["efficiency"].items():
            lines.append("| "+c["condition"]+" | "+k+" | "+" | ".join(fmt(a[m]["median"]) for m in ("real_only","real_half","mean_displacement"))+" |")
    lines+=["","## One-factor sensitivities (k=7, seed=17)","","| Representation | Config | Transfer/P | Gain vs R-only | Gain vs R-half |","|---|---|---:|---:|---:|"]
    for c in all_results:
        for r in c["results"]:
            if r["config"]["family"]=="sensitivity" or r["config"]["id"]=="k7_s17":
                a=r["summary"]["all"]
                lines.append(f"| {c['condition']} | {r['config']['id']} | {a['relative_to_persistence']['sim_to_real']} | {fmt(a['gains']['real_only']['relative_gain'])} | {fmt(a['gains']['real_half']['relative_gain'])} |")
    lines+=["","Subset replicates and horizons share videos; no IID inference or winner. Perturbations affect query context only, not targets. See scores.json for video-level errors and folds.json for actual budgets."]
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    if registry.code_identity()!=code or base.verify(run,args.record_sha256,args.model_dir)!=parent:
        raise ValueError("Code or parent changed")
    rec=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
        input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",rec)
    return dict(record_sha256=digest(out/"record.json"),metrics=metrics)


def verify(run,expected,model_dir=None):
    from . import registry
    from .core import digest
    run=Path(run);registry.checked_sha(expected)
    if run.is_symlink() or any((run/n).is_symlink() for n in ("record.json","gate.json")) or digest(run/"record.json")!=expected:
        raise ValueError("Robustness record mismatch")
    r=registry.read_json(run/"record.json");g=registry.read_json(run/"gate.json")
    if (r["schema"]!=SCHEMA or r["version"]!=VERSION or r["run_id"]!=run.name
        or g["status"]!="PASS" or g["version"]!=VERSION or g["record_sha256"]!=expected
        or g["metrics"]!=r["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=r["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=r["spec"] or registry.read_json(run/"metrics.json")!=r["metrics"]
        or registry.experiment_signature(r["spec"])!=r["input_signature"]):
        raise ValueError("Robustness artifact mismatch")
    s=r["spec"];p=base.verify(run.parent/registry.safe_name(s["source_run"]),s["source_sha256"],model_dir)
    if p["spec"]["split_sha256"]!=s["split_sha256"] or p["spec"]["conditions"]!=s["conditions"]:
        raise ValueError("Robustness ancestry mismatch")
    return r


def add_parsers(sub):
    for name in ("ipad-transfer-robustness","ipad-transfer-robustness-verify"):
        p=sub.add_parser(name);p.add_argument("--run",required=True)
        p.add_argument("--record-sha256",required=True);p.add_argument("--model-dir")


def execute(args):
    from .core import run_dir,write_json
    out=run_dir(args.cmd);start=time.perf_counter()
    print(f"Artifacts: {out}",flush=True)
    try:
        if args.cmd=="ipad-transfer-robustness":
            result=packet(args,out)
        else:
            r=verify(args.run,args.record_sha256,args.model_dir)
            result=dict(verified_run=r["run_id"],record_sha256=args.record_sha256,artifact_integrity=True,
                        predictor_refitted=False,statistics_recomputed=False,scientific_validation="pending")
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
