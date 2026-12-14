"""Matched fit-only representation assessment; descriptive proxies, no model promotion."""
from __future__ import annotations
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from .core import digest,environment,run_dir,write_json
from . import registry,representation as rep,latent_covariance as lc,concentration as conc
from . import training as tr,pretrained as pt,baselines as bl,sigreg_ablation as ab,view_ablation as va

VERSION="0.5.1"
SCHEMA="industrial-qa-representation-assessment-v1"
SEED=51001
PERMUTATIONS=256


def features(x,shape):
    x=np.asarray(x)
    if x.shape!=shape or x.dtype.kind!="f" or not np.isfinite(x).all():
        raise ValueError("Invalid matched feature array")
    return x.astype(np.float64)


def ranks(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=1 or not np.isfinite(x).all():
        raise ValueError("Invalid rank input")
    order=np.argsort(x,kind="stable"); out=np.empty(len(x),dtype=float); i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]==x[order[i]]:
            j+=1
        out[order[i:j]]=(i+j-1)/2
        i=j
    return out


def spearman(a,b):
    a=ranks(a); b=ranks(b)
    if a.shape!=b.shape or len(a)<2:
        raise ValueError("Invalid paired rank inputs")
    a-=a.mean(); b-=b.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(a@b/den,-1,1)) if den>0 else None


def distances(x):
    x=np.asarray(x,dtype=np.float64)
    return np.linalg.norm(x[:,None,:]-x[None,:,:],axis=-1)


def device_probe(x,labels,rows):
    # Leave entire video out; no fitted hyperparameters.
    labels=np.asarray(labels); groups=sorted(set(labels.tolist()))
    if len(groups)!=2 or len(rows)!=len(x):
        raise ValueError("Expected two matched devices")
    confusion={d:{k:0 for k in groups} for d in groups}; abstain=0
    for i,row in enumerate(rows):
        keep=np.array([(r["device"],r["sequence"])!=(row["device"],row["sequence"]) for r in rows])
        centers=[]
        for d in groups:
            mask=keep&(labels==d)
            if not mask.any():
                raise ValueError("Empty reference device")
            centers.append(x[mask].mean(axis=0))
        dist=np.linalg.norm(np.stack(centers)-x[i],axis=1)
        if np.isclose(dist[0],dist[1],rtol=1e-12,atol=1e-12):
            abstain+=1; continue
        confusion[labels[i]][groups[int(np.argmin(dist))]]+=1
    recall={d:confusion[d][d]/int((labels==d).sum()) for d in groups}
    return dict(confusion=confusion,abstained=abstain,balanced_accuracy=float(np.mean(list(recall.values()))),
                device_recall=recall,scope="fit-only leave-one-video-out; device identity, not anomaly accuracy")


def motion_proxy(x,motion,labels):
    labels=np.asarray(labels); motion=np.asarray(motion).reshape(-1)
    if len(motion)!=len(x) or not np.isfinite(motion).all():
        raise ValueError("Invalid motion proxy")
    result={}
    for d in sorted(set(labels.tolist())):
        mask=labels==d; a=x[mask]; m=motion[mask]
        i,j=np.triu_indices(len(a),1); u=distances(a)[i,j]; v=np.abs(m[i]-m[j])
        obs=spearman(u,v); rng=np.random.default_rng(SEED)
        null=[]
        # Shuffle clip-level scalar values, not dependent distance pairs.
        for _ in range(PERMUTATIONS):
            p=rng.permutation(m); q=spearman(u,np.abs(p[i]-p[j]))
            if q is not None: null.append(q)
        pval=(1+sum(abs(q)>=abs(obs) for q in null))/(1+len(null)) if obs is not None and null else None
        result[d]=dict(spearman=obs,permutation_p_descriptive=pval,valid_permutations=len(null),pairs=len(i),clips=len(a))
    return result


def temporal(frame):
    # Within each clip: adjacent vs larger-lag frame feature distances.
    n,t,d=frame.shape
    if t<3: raise ValueError("Expected at least three frames")
    i,j=np.triu_indices(t,1); lag=j-i
    correlations=[]; adjacent=[]; distant=[]; ratios=[]
    for x in frame:
        v=distances(x)[i,j]
        a=float(v[lag==1].mean()); b=float(v[lag>=t//2].mean())
        correlations.append(spearman(lag,v)); adjacent.append(a); distant.append(b)
        ratios.append(conc.ratio(b,a))
    return dict(lag_spearman_by_clip=correlations,adjacent_l2_by_clip=adjacent,distant_l2_by_clip=distant,
                distant_adjacent_ratio_by_clip=ratios,scope="descriptive within-clip lag geometry; not order prediction")


def median_defined(x):
    v=[a for a in x if a is not None]
    return float(np.median(v)) if v else None


def assess(r,f,labels,rows,motion,pixel):
    c,_=lc.decompose(r,labels); fc,_=lc.decompose(f.reshape(-1,f.shape[-1]),np.repeat(labels,f.shape[1]))
    label_array=np.asarray(labels); tp=temporal(f)
    # Cross-dimensional CKA is valid because rows, not coordinates, align.
    result=dict(readout=conc.compact(c),frame=conc.compact(fc),
                device_probe=device_probe(r,labels,rows),motion_proxy=motion_proxy(r,motion,labels),
                within_pixel_cka=conc.linear_cka(conc.residual(r,labels),conc.residual(pixel,labels)),
                temporal=tp,temporal_by_device={})
    for d in sorted(set(labels)):
        ix=np.flatnonzero(label_array==d)
        result["temporal_by_device"][d]=dict(lag_spearman_median=median_defined([tp["lag_spearman_by_clip"][i] for i in ix]),
            distant_adjacent_ratio_median=median_defined([tp["distant_adjacent_ratio_by_clip"][i] for i in ix]))
    return result


def load_arm(run,arm,n,t):
    tag=registry.safe_name(arm["tag"])
    with np.load(run/(tag+"_features.npz"),allow_pickle=False) as a:
        if set(a.files)!={"readouts","projected","frame_mean"}:
            raise ValueError("Unexpected arm feature inventory")
        return features(a["readouts"],(n,rep.DIM)),features(a["frame_mean"],(n,t,rep.DIM))


def analyze(args,out):
    vr=Path(args.run).resolve()
    if vr.parent!=out.resolve().parent:
        raise ValueError("View and assessment runs must be siblings")
    md=Path(args.model_dir or pt.MODEL_DIR)
    v=va.verify_record(vr,args.record_sha256,md); vs,vm=v["spec"],v["metrics"]
    if (not vm["baseline_replay"] or not vm["rng_boundaries_match"] or vm["winner_selected"]
        or vm["normality_verified"] or vm["model_comparison_ready"] or not vm["near_review_required"]
        or any(vm[k]!=0 for k in ("validation_clips","test_clips","quarantine_clips"))):
        raise ValueError("Expected verified fit-only view ablation")
    erun=vr.parent/registry.safe_name(vs["source_ecf_run"])
    from . import sigreg_ecf as ecf
    er=ecf.verify_record(erun,vs["source_ecf_sha256"],md)
    arun=vr.parent/registry.safe_name(er["spec"]["source_ablation_run"])
    ar=ab.verify_record(arun,vs["source_ablation_sha256"],md)
    crun=vr.parent/registry.safe_name(ar["spec"]["source_concentration_run"])
    cr=conc.verify_record(crun,vs["source_concentration_sha256"],md)
    train=vr.parent/registry.safe_name(cr["spec"]["source_training_run"])
    trr=tr.verify_record(train,vs["source_training_sha256"],md)
    dino=vr.parent/registry.safe_name(trr["spec"]["source_dino_run"])
    dr=pt.verify_record(dino,trr["spec"]["source_dino_sha256"],md)
    base=vr.parent/registry.safe_name(dr["spec"]["source_baseline_run"])
    br=bl.verify_record(base,dr["spec"]["source_baseline_sha256"])
    source=vr.parent/registry.safe_name(br["spec"]["source_representation_run"])
    rr=rep.verify_record(source,vs["source_representation_sha256"])
    r0,f0,labels,rows,rev0=lc.validate_inputs(source,rr)
    n=len(rows); t=rr["spec"]["config"]["length"]
    if n!=32 or t!=8 or len({(r["device"],r["sequence"]) for r in rows})!=n or any(
        rows!=registry.read_json(p/"clips.json") for p in (vr,erun,arun,crun,train,dino,base)):
        raise ValueError("Matched unique-video cohort mismatch")
    if any(p["spec"][k]!=vs[k] for p in (trr,dr,br) for k in ("source_representation_sha256","source_split_sha256","source_pixel_sha256")):
        raise ValueError("Parent lineage mismatch")
    with np.load(base/"features.npz",allow_pickle=False) as a:
        pixel=features(a["pixel"],(n,588)); motion=features(a["motion"].reshape(n,1),(n,1))
        if not np.array_equal(a["random"],r0.astype(np.float64)):
            raise ValueError("Random reference mismatch")
    dr0=features(np.load(dino/"readouts.npy",allow_pickle=False),(n,pt.DIM))
    df0=features(np.load(dino/"frame_cls.npy",allow_pickle=False),(n,t,pt.DIM))
    if not np.allclose(dr0,df0.mean(axis=1),rtol=1e-6,atol=1e-8):
        raise ValueError("DINO temporal mean mismatch")
    controls=[("random_vit",r0,f0.reshape(n,t,rep.DIM)),("dinov2",dr0,df0)]
    # Include all distinct trained conditions, not only the apparent winners.
    for arm in ar["metrics"]["arms"]:
        r,f=load_arm(arun,arm,n,t)
        controls.append(("weight_"+arm["tag"],r,f))
    for arm in vm["arms"]:
        r,f=load_arm(vr,arm,n,t)
        if arm["condition"]=="baseline":
            if not np.array_equal(r,controls[2][1]) or not np.array_equal(f,controls[2][2]):
                raise ValueError("Duplicate baseline feature mismatch")
        else:
            controls.append(("view_"+arm["condition"],r,f))
    if len(controls)!=9 or len({x[0] for x in controls})!=9:
        raise ValueError("Expected nine distinct representation conditions")
    code=registry.code_identity()
    spec=dict(kind="matched_fit_only_representation_assessment",source_view_run=vr.name,
        source_view_sha256=args.record_sha256,source_ecf_sha256=vs["source_ecf_sha256"],
        source_ablation_sha256=vs["source_ablation_sha256"],source_concentration_sha256=vs["source_concentration_sha256"],
        source_training_sha256=vs["source_training_sha256"],source_representation_sha256=vs["source_representation_sha256"],
        source_split_sha256=vs["source_split_sha256"],source_pixel_sha256=vs["source_pixel_sha256"],
        conditions=[a[0] for a in controls],permutations=PERMUTATIONS,seed=SEED,
        protocol="fixed descriptive device probe, within-device motion proxy and pixel CKA, within-clip lag geometry",
        selection_policy="none; no validated physical-state or anomaly labels",
        code_content_sha256=code["content_sha256"],recorder_git=code["git"])
    write_json(out/"experiment.json",spec);write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")));write_json(out/"clips.json",rows)
    results=[]
    for name,r,f in controls:
        a=assess(r,f,labels,rows,motion,pixel);a["condition"]=name
        a["readout_dimension"]=r.shape[1];a["frame_dimension"]=f.shape[2]
        a["within_random_cka"]=conc.linear_cka(conc.residual(r,labels),conc.residual(r0,labels))
        a["within_dino_cka"]=conc.linear_cka(conc.residual(r,labels),conc.residual(dr0,labels))
        results.append(a)
        print(f"Assessed {name}",flush=True)
    metrics=dict(conditions=results,clips=n,frame_observations=n*t,raw_images_decoded=0,
        inference_repeated=False,training=False,validation_clips=0,test_clips=0,quarantine_clips=0,
        normality_verified=False,near_review_required=True,model_comparison_ready=False,
        scientific_validation="pending",winner_selected=False,parent_peak_rss_bytes=registry.rss_bytes())
    write_json(out/"metrics.json",metrics)
    lines=["# Matched fit-only representation assessment","","| Condition | Device probe balanced accuracy | Within rank | Between fraction | Within pixel CKA | Motion rho R01 | Motion rho S01 | Lag rho R01 | Lag rho S01 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in results:
        lines.append(f"| {a['condition']} | {a['device_probe']['balanced_accuracy']:.6g} | {a['readout']['effective_rank']['within']:.6g} | {a['readout']['between_trace_fraction']:.8g} | {a['within_pixel_cka']} | {a['motion_proxy']['R01']['spearman']} | {a['motion_proxy']['S01']['spearman']} | {a['temporal_by_device']['R01']['lag_spearman_median']} | {a['temporal_by_device']['S01']['lag_spearman_median']} |")
    lines+=["","Device probe measures identity, not anomaly accuracy. Pixel/motion proxies are not physical-state labels.",
        "Frame lag geometry is not temporal direction or prediction. DINO frame mean is order invariant.",
        "Same fit data used in training; no held-out generalization, winner, or scientific acceptance."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    if registry.code_identity()!=code or va.verify_record(vr,args.record_sha256,md)!=v:
        raise ValueError("Code or parent changed")
    rec=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
        input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",rec)
    return dict(record_sha256=digest(out/"record.json"),input_signature=rec["input_signature"],metrics=metrics,
        model_comparison_ready=False,near_review_required=True,scientific_validation="pending")


def verify_record(run,expected,model_dir=pt.MODEL_DIR):
    run=Path(run);registry.checked_sha(expected)
    if digest(run/"record.json")!=expected:
        raise ValueError("Assessment record digest mismatch")
    rec=registry.read_json(run/"record.json");gate=registry.read_json(run/"gate.json")
    if (rec.get("schema")!=SCHEMA or rec.get("version")!=VERSION or rec.get("run_id")!=run.name
        or gate.get("status")!="PASS" or gate.get("version")!=VERSION or gate.get("record_sha256")!=expected
        or gate.get("metrics")!=rec["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=rec["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=rec["spec"] or registry.read_json(run/"metrics.json")!=rec["metrics"]
        or registry.experiment_signature(rec["spec"])!=rec["input_signature"]):
        raise ValueError("Assessment artifact mismatch")
    s=rec["spec"]
    p=va.verify_record(run.parent/registry.safe_name(s["source_view_run"]),s["source_view_sha256"],model_dir)
    if any(p["spec"][k]!=s[k] for k in ("source_ecf_sha256","source_ablation_sha256","source_concentration_sha256",
        "source_training_sha256","source_representation_sha256","source_split_sha256","source_pixel_sha256")):
        raise ValueError("Assessment parent mismatch")
    return rec


def add_parsers(sub):
    for name in ("ipad-representation-assessment","ipad-representation-assessment-verify"):
        p=sub.add_parser(name);p.add_argument("--run",required=True);p.add_argument("--record-sha256",required=True);p.add_argument("--model-dir")


def execute(args):
    out=run_dir(args.cmd);print(f"Artifacts: {out}",flush=True);start=time.perf_counter()
    try:
        if args.cmd=="ipad-representation-assessment":
            result=analyze(args,out)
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
