"""Frozen causal latent prediction baselines on a sealed fit-only video cohort."""
from __future__ import annotations
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from .core import ROOT,digest,environment,run_dir,write_json
from . import registry,assessment as ass,view_ablation as va,sigreg_ecf as ecf
from . import sigreg_ablation as ab,concentration as conc,training as tr
from . import representation as rep,latent_covariance as lc,pretrained as pt,baselines as bl,quarantine
from .video import VideoClips

VERSION="0.6.0"
SCHEMA="industrial-qa-latent-prediction-v1"
PREFIX=4
HORIZONS=(1,2,3,4)
RIDGE=.1
METHODS=("persistence","constant_velocity","ridge")
ATOL=1e-5
RTOL=1e-5


def assert_match(a,b):
    a=np.asarray(a); b=np.asarray(b)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.allclose(a,b,rtol=RTOL,atol=ATOL):
        raise ValueError("Causal prefix replay mismatch")
    return float(np.max(np.abs(a-b)))


def causal_features(enc,raw,saved,batch=4):
    # Every observed input uses only x[:4]; future targets use their own prefix.
    # Audit each prefix against its full-clip counterpart; fail closed.
    n,t=raw.shape[:2]
    if t!=8 or saved.shape!=(n,t,rep.DIM):
        raise ValueError("Unexpected causal feature contract")
    before=rep.state_hash(enc)
    z=[]; errors={str(k):0. for k in range(PREFIX,t+1)}
    with torch.inference_mode():
        for i in range(0,n,batch):
            x=rep.normalize(torch.from_numpy(raw[i:i+batch]))
            _,p=rep.encode(enc,x[:,:PREFIX])
            observed=p.mean(dim=2).numpy()
            errors[str(PREFIX)]=max(errors[str(PREFIX)],assert_match(observed,saved[i:i+len(x),:PREFIX]))
            parts=[observed]
            for k in range(PREFIX+1,t+1):
                _,p=rep.encode(enc,x[:,:k])
                target=p.mean(dim=2).numpy()[:,-1:]
                errors[str(k)]=max(errors[str(k)],assert_match(target,saved[i:i+len(x),k-1:k]))
                parts.append(target)
            z.append(np.concatenate(parts,axis=1))
    if rep.state_hash(enc)!=before:
        raise ValueError("Frozen encoder state changed")
    return np.concatenate(z).astype(np.float64),errors


def fold_indices(rows,i):
    row=rows[i]
    return np.array([j for j,r in enumerate(rows) if r["device"]==row["device"] and r["sequence"]!=row["sequence"]],dtype=int)


def context_delta(z):
    return np.diff(z,axis=1).reshape(len(z),-1)


def ridge_predict(x,y,q):
    # Dual ridge, centered design, fixed relative regularization; no tuning.
    x=np.asarray(x,dtype=np.float64); y=np.asarray(y,dtype=np.float64); q=np.asarray(q,dtype=np.float64)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or len(x)<2 or q.shape!=(x.shape[1],):
        raise ValueError("Invalid ridge inputs")
    if not all(np.isfinite(a).all() for a in (x,y,q)):
        raise ValueError("Nonfinite ridge input")
    xm=x.mean(axis=0); ym=y.mean(axis=0)
    xc=x-xm; yc=y-ym; gram=xc@xc.T
    alpha=RIDGE*float(np.trace(gram))/len(x)
    if alpha<=0:
        return ym
    return ym+(q-xm)@xc.T@np.linalg.solve(gram+alpha*np.eye(len(x)),yc)


def forecast(z,rows):
    z=np.asarray(z,dtype=np.float64)
    if z.ndim!=3 or z.shape[:2]!=(len(rows),8) or not np.isfinite(z).all():
        raise ValueError("Invalid forecast feature array")
    if len({(r["device"],r["sequence"]) for r in rows})!=len(rows):
        raise ValueError("Expected one clip per distinct video")
    obs=z[:,:PREFIX]; last=obs[:,-1]; delta=obs[:,-1]-obs[:,-2]
    design=context_delta(obs); result=[]
    for i,row in enumerate(rows):
        fit=fold_indices(rows,i)
        if len(fit)<2 or i in fit:
            raise ValueError("Invalid video exclusion fold")
        # Training-fold scale from observed adjacent deltas only.
        scale2=float(np.mean(np.sum(np.diff(obs[fit],axis=1)**2,axis=-1)))
        if not np.isfinite(scale2) or scale2<=0:
            raise ValueError("Degenerate training-fold motion scale")
        scale=np.sqrt(scale2)
        for h in HORIZONS:
            train_y=(z[fit,PREFIX+h-1]-last[fit])/scale
            pred={"persistence":last[i],"constant_velocity":last[i]+h*delta[i],
                  "ridge":last[i]+scale*ridge_predict(design[fit]/scale,train_y,design[i]/scale)}
            truth=z[i,PREFIX+h-1]
            err={k:float(np.sum((p-truth)**2)/scale2) for k,p in pred.items()}
            if not all(np.isfinite(v) for v in err.values()):
                raise ValueError("Nonfinite forecast error")
            result.append(dict(clip_index=int(row["index"]),device=row["device"],sequence=row["sequence"],
                horizon=h,fit_clip_indices=[int(rows[j]["index"]) for j in fit],scale2=scale2,errors=err))
    return result


def summarize(rows):
    result={}
    for d in sorted({r["device"] for r in rows}):
        result[d]={}
        for h in HORIZONS:
            a=[r for r in rows if r["device"]==d and r["horizon"]==h]
            if not a: raise ValueError("Missing device/horizon")
            means={k:float(np.mean([r["errors"][k] for r in a])) for k in METHODS}
            base=means["persistence"]
            result[d][str(h)]=dict(clips=len(a),mean_scaled_squared_error=means,
                relative_to_persistence={k:conc.ratio(v,base) for k,v in means.items()})
    return result


def load_encoder(Encoder,checkpoint,expected_state,expected_digest,pc):
    if digest(checkpoint)!=expected_digest:
        raise ValueError("Checkpoint digest mismatch")
    enc=rep.make_encoder(Encoder,pc["length"],pc["seed"])
    saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
    enc.load_state_dict(saved["encoder"],strict=True)
    if rep.state_hash(enc)!=expected_state:
        raise ValueError("Encoder state mismatch")
    return enc


def analyze(args,out):
    source_ass=Path(args.run).resolve()
    if source_ass.parent!=out.resolve().parent:
        raise ValueError("Assessment and prediction runs must be siblings")
    md=Path(args.model_dir or pt.MODEL_DIR)
    parent=ass.verify_record(source_ass,args.record_sha256,md)
    s,m=parent["spec"],parent["metrics"]
    if (m["training"] or m["inference_repeated"] or m["raw_images_decoded"]!=0 or m["winner_selected"]
        or m["normality_verified"] or m["model_comparison_ready"] or not m["near_review_required"]
        or any(m[k]!=0 for k in ("validation_clips","test_clips","quarantine_clips"))):
        raise ValueError("Expected verified fit-only assessment")
    vr=out.parent/registry.safe_name(s["source_view_run"])
    v=va.verify_record(vr,s["source_view_sha256"],md); vs=v["spec"]
    erun=out.parent/registry.safe_name(vs["source_ecf_run"])
    er=ecf.verify_record(erun,vs["source_ecf_sha256"],md)
    arun=out.parent/registry.safe_name(er["spec"]["source_ablation_run"])
    ar=ab.verify_record(arun,s["source_ablation_sha256"],md)
    crun=out.parent/registry.safe_name(ar["spec"]["source_concentration_run"])
    cr=conc.verify_record(crun,s["source_concentration_sha256"],md)
    train=out.parent/registry.safe_name(cr["spec"]["source_training_run"])
    trr=tr.verify_record(train,s["source_training_sha256"],md)
    dino=out.parent/registry.safe_name(trr["spec"]["source_dino_run"])
    dr=pt.verify_record(dino,trr["spec"]["source_dino_sha256"],md)
    base=out.parent/registry.safe_name(dr["spec"]["source_baseline_run"])
    br=bl.verify_record(base,dr["spec"]["source_baseline_sha256"])
    source=out.parent/registry.safe_name(br["spec"]["source_representation_run"])
    rr=rep.verify_record(source,s["source_representation_sha256"])
    _,f0,labels,rows,_=lc.validate_inputs(source,rr)
    pc=rr["spec"]["config"]; n=len(rows); t=pc["length"]
    if n!=32 or t!=8 or len(set((r["device"],r["sequence"]) for r in rows))!=n or any(
        rows!=registry.read_json(p/"clips.json") for p in (source_ass,vr,arun,dino)):
        raise ValueError("Matched unique-video cohort mismatch")
    if any(labels.count(d)!=16 for d in set(labels)) or len(set(labels))!=2:
        raise ValueError("Expected balanced two-device cohort")
    track=out.parent/registry.safe_name(rr["spec"]["parent_record_run"])
    inputs=registry.verify_record(track,rr["spec"]["parent_record_sha256"])["inputs"]
    if inputs["split_manifest_sha256"]!=s["source_split_sha256"] or rr["metrics"]["pixel_sha256"]!=s["source_pixel_sha256"]:
        raise ValueError("Source identity mismatch")
    root=Path(args.root or ROOT/"data"/"ipad"/"_".join(inputs["devices"])).resolve()
    groups=quarantine.load_partition(root,out.parent/registry.safe_name(inputs["quarantine_run"]),"fit",inputs["split_manifest_sha256"])
    if len(groups)!=inputs["fit_sequences"] or sum(len(p) for _,p in groups)!=inputs["fit_frames"]:
        raise ValueError("Fit cohort mismatch")
    ds=VideoClips(groups,pc["length"],pc["stride"],rep.SIZE)
    if len(ds)!=rr["spec"]["sampling"]["eligible_windows"]:
        raise ValueError("Source window count mismatch")
    raw=pt.replay_frames(ds,rows,s["source_pixel_sha256"])
    torch.set_num_threads(4)
    Encoder,_,_,_,up=tr.load_recipe()
    if up!=trr["spec"]["upstream"]:
        raise ValueError("Upstream identity mismatch")
    code=registry.code_identity()
    spec=dict(kind="frozen_causal_prefix_prediction_fit_lovo",source_assessment_run=source_ass.name,
        source_assessment_sha256=args.record_sha256,source_view_sha256=s["source_view_sha256"],
        source_ecf_sha256=s["source_ecf_sha256"],source_ablation_sha256=s["source_ablation_sha256"],
        source_concentration_sha256=s["source_concentration_sha256"],source_training_sha256=s["source_training_sha256"],
        source_representation_sha256=s["source_representation_sha256"],source_split_sha256=s["source_split_sha256"],
        source_pixel_sha256=s["source_pixel_sha256"],upstream=up,conditions=s["conditions"],
        prefix=PREFIX,horizons=list(HORIZONS),ridge_relative=RIDGE,methods=list(METHODS),
        fold_policy="same-device leave-one-entire-video-out; one origin per clip; encoder exposed to fit cohort",
        scale_policy="mean squared norm of observed adjacent differences, training fold only",
        selection_policy="none; fit-only exploratory prediction; no validated anomaly labels",
        code_content_sha256=code["content_sha256"],recorder_git=code["git"])
    write_json(out/"experiment.json",spec);write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")));write_json(out/"clips.json",rows)
    # Random and seven trained encoders; frame targets are re-extracted causally.
    jobs=[("random_vit",source/"checkpoint.pt",rr["metrics"]["state_sha256"],rr["metrics"]["checkpoint_sha256"],f0.reshape(n,t,rep.DIM))]
    for run,arms,prefix in ((arun,ar["metrics"]["arms"],"weight_"),(vr,v["metrics"]["arms"],"view_")):
        for arm in arms:
            if prefix=="view_" and arm["condition"]=="baseline": continue
            name=prefix+(arm["tag"] if prefix=="weight_" else arm["condition"])
            _,f=ass.load_arm(run,arm,n,t)
            jobs.append((name,run/(registry.safe_name(arm["tag"])+"_checkpoint.pt"),
                arm["final_encoder_sha256"],arm["checkpoint_sha256"],f))
    results={}; all_scores={}
    def save(name,z,audit):
        np.save(out/(name+"_causal_frames.npy"),z,allow_pickle=False)
        scores=forecast(z,rows);all_scores[name]=scores
        results[name]=dict(condition=name,dimension=z.shape[-1],causal_audit=audit,by_device=summarize(scores))
        print(f"Predicted {name}",flush=True)
    for name,path,state,pin,f in jobs:
        enc=load_encoder(Encoder,path,state,pin,pc)
        z,err=causal_features(enc,raw,f)
        save(name,z,dict(mode="independent_prefix_forward_all_clips",prefix_max_abs_error=err,state_sha256=state))
        del enc,z
    # DINO has per-image inputs; independently replay every frame with pinned model.
    model=pt.load_model(md)
    z,_,_,_=pt.extract(model,raw,dr["spec"]["batch_size"])
    ref=np.load(dino/"frame_cls.npy",allow_pickle=False)
    err=assert_match(z,ref)
    save("dinov2",z.astype(np.float64),dict(mode="independent_frame_forward_all_clips",max_abs_error=err))
    del model,z
    if set(results)!=set(s["conditions"]) or len(results)!=9:
        raise ValueError("Representation condition mismatch")
    ordered=[results[k] for k in s["conditions"]]
    metrics=dict(conditions=ordered,clips=n,forecast_origins=n,forecast_horizons=list(HORIZONS),
        prediction_rows_per_condition=n*len(HORIZONS),decoded_fit_frames=n*t,encoder_training=False,
        predictor_fitted=True,causal_prefix_audit=True,pixel_replay_match=True,
        validation_clips=0,test_clips=0,quarantine_clips=0,normality_verified=False,near_review_required=True,
        model_comparison_ready=False,scientific_validation="pending",winner_selected=False,
        parent_peak_rss_bytes=registry.rss_bytes())
    write_json(out/"scores.json",all_scores);write_json(out/"metrics.json",metrics)
    lines=["# Causal latent dynamics baselines — fit-only","","| Condition | Device | Horizon | Persistence scaled MSE | Velocity / persistence | Ridge / persistence |","|---|---|---:|---:|---:|---:|"]
    for a in ordered:
        for d,horizons in a["by_device"].items():
            for h,b in horizons.items():
                e=b["mean_scaled_squared_error"];q=b["relative_to_persistence"]
                lines.append(f"| {a['condition']} | {d} | {h} | {e['persistence']:.8g} | {q['constant_velocity']} | {q['ridge']} |")
    lines+=["","All observed representations extracted from four-frame prefixes; DINO uses individual images.",
        "Ridge fitted on other fit videos of the same device only. Encoder exposure to this fit cohort prevents held-out claims.",
        "Relative errors compare predictability in each representation's own geometry, not physical-state accuracy. No winner."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    if registry.code_identity()!=code or ass.verify_record(source_ass,args.record_sha256,md)!=parent or tr.load_recipe()[-1]!=up:
        raise ValueError("Code or parent changed")
    rec=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
        input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",rec)
    return dict(record_sha256=digest(out/"record.json"),input_signature=rec["input_signature"],metrics=metrics,
        model_comparison_ready=False,near_review_required=True,scientific_validation="pending")


def verify_record(run,expected,model_dir=pt.MODEL_DIR):
    run=Path(run);registry.checked_sha(expected)
    if digest(run/"record.json")!=expected: raise ValueError("Prediction record digest mismatch")
    rec=registry.read_json(run/"record.json");gate=registry.read_json(run/"gate.json")
    if (rec.get("schema")!=SCHEMA or rec.get("version")!=VERSION or rec.get("run_id")!=run.name
        or gate.get("status")!="PASS" or gate.get("version")!=VERSION or gate.get("record_sha256")!=expected
        or gate.get("metrics")!=rec["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=rec["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=rec["spec"] or registry.read_json(run/"metrics.json")!=rec["metrics"]
        or registry.experiment_signature(rec["spec"])!=rec["input_signature"]):
        raise ValueError("Prediction artifact mismatch")
    s=rec["spec"]
    p=ass.verify_record(run.parent/registry.safe_name(s["source_assessment_run"]),s["source_assessment_sha256"],model_dir)
    if any(p["spec"][k]!=s[k] for k in ("source_view_sha256","source_ecf_sha256","source_ablation_sha256",
        "source_concentration_sha256","source_training_sha256","source_representation_sha256","source_split_sha256","source_pixel_sha256","conditions")):
        raise ValueError("Prediction parent mismatch")
    return rec


def add_parsers(sub):
    p=sub.add_parser("ipad-latent-prediction");p.add_argument("--run",required=True);p.add_argument("--record-sha256",required=True)
    p.add_argument("--root");p.add_argument("--model-dir")
    p=sub.add_parser("ipad-latent-prediction-verify");p.add_argument("--run",required=True);p.add_argument("--record-sha256",required=True);p.add_argument("--model-dir")


def execute(args):
    out=run_dir(args.cmd);print(f"Artifacts: {out}",flush=True);start=time.perf_counter()
    try:
        if args.cmd=="ipad-latent-prediction": result=analyze(args,out)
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
