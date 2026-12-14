"""Matched fit-only concentration diagnostics, using sealed features."""
from __future__ import annotations
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from .core import digest, environment, run_dir, write_json
from . import training as tr, pretrained as pt, baselines as bl, representation as rep
from . import latent_covariance as lc, registry

VERSION="0.5.0.1"
SCHEMA="industrial-qa-concentration-v1"


def ratio(a,b):
    return float(a/b) if b>0 else None


def residual(x,labels):
    x=np.asarray(x,dtype=np.float64)
    labels=np.asarray(labels)
    if x.ndim!=2 or labels.shape!=(len(x),) or not np.isfinite(x).all():
        raise ValueError("Invalid aligned feature matrix")
    return x-np.stack([x[labels==g].mean(axis=0) for g in labels])


def linear_cka(a,b):
    a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)
    if a.ndim!=2 or b.ndim!=2 or len(a)!=len(b) or len(a)<2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid paired CKA inputs")
    a=a-a.mean(axis=0); b=b-b.mean(axis=0)
    g=a@a.T; h=b@b.T
    denom=float(np.linalg.norm(g)*np.linalg.norm(h))
    return float(np.clip(np.sum(g*h)/denom,0.,1.)) if denom>0 else None


def compact(c):
    return dict(trace={k:c[k]["trace"] for k in ("total","within","between")},
                effective_rank={k:c[k]["effective_rank"] for k in ("total","within","between")},
                between_trace_fraction=c["between_trace_fraction"],pc1_between_fraction=c["pc1"]["between_fraction"],
                devices={d:dict(trace=v["mean_coordinate_variance"]*c["dimension"],
                                effective_rank=v["effective_rank"]) for d,v in c["devices"].items()})


def compare(a,b,labels):
    a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)
    if a.shape!=b.shape:
        raise ValueError("Matched representation shape mismatch")
    ca,_=lc.decompose(a,labels); cb,_=lc.decompose(b,labels)
    labels=np.asarray(labels)
    before,after=compact(ca),compact(cb)
    return dict(before=before,after=after,
                trace_ratio={k:ratio(after["trace"][k],before["trace"][k]) for k in before["trace"]},
                device_trace_ratio={d:ratio(after["devices"][d]["trace"],v["trace"]) for d,v in before["devices"].items()},
                cka_pooled=linear_cka(a,b),cka_within=linear_cka(residual(a,labels),residual(b,labels)),
                cka_by_device={d:linear_cka(a[labels==d],b[labels==d]) for d in sorted(set(labels.tolist()))})


def reversal_scale(mean,trace):
    if not np.isfinite(mean) or mean<0 or not np.isfinite(trace) or trace<0:
        raise ValueError("Invalid reversal or trace")
    return ratio(mean,np.sqrt(trace))


def temporal(before,after,initial_mean,final_mean,initial_by,final_by):
    def entry(a,b,ta,tb):
        na=reversal_scale(a,ta); nb=reversal_scale(b,tb)
        return dict(before_l2=a,after_l2=b,absolute_ratio=ratio(b,a),
                    before_normalized=na,after_normalized=nb,
                    normalized_ratio=ratio(nb,na) if na is not None and nb is not None else None)
    return dict(pooled_within=entry(initial_mean,final_mean,before["trace"]["within"],after["trace"]["within"]),
                by_device={d:entry(initial_by[d],final_by[d],v["trace"],after["devices"][d]["trace"])
                           for d,v in before["devices"].items()},
                denominator="sqrt within sample covariance trace; per device n_g-1",
                scope="mean L2 only; trained per-clip reversal not persisted; no paired temporal inference")


def check_cov(observed,recorded):
    for part in ("total","within","between"):
        for key in ("trace","effective_rank","eigenvalues"):
            if not np.allclose(observed[part][key],recorded[part][key],rtol=1e-6,atol=1e-9):
                raise ValueError("Saved covariance mismatch: "+part+" "+key)
    if set(observed["devices"])!=set(recorded["devices"]):
        raise ValueError("Saved covariance device mismatch")
    for d,v in observed["devices"].items():
        for k in ("effective_rank","mean_coordinate_variance","covariance_eigenvalues"):
            if not np.allclose(v[k],recorded["devices"][d][k],rtol=1e-6,atol=1e-9):
                raise ValueError("Saved covariance device mismatch: "+d+" "+k)


def load_array(path,shape):
    x=np.load(path,allow_pickle=False)
    if x.dtype!=np.float32 or x.shape!=shape or not np.isfinite(x).all():
        raise ValueError("Invalid saved feature: "+path.name)
    return x


def initial_projected(random_readouts,source,parent,ts):
    cfg=ts["config"]
    torch.set_num_threads(cfg["cpu_threads"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg["seed"])
        Encoder,Projector,_,_,up=tr.load_recipe()
        if up!=ts["upstream"]:
            raise ValueError("Upstream recipe identity mismatch")
        pc=parent["spec"]["config"]
        encoder=rep.make_encoder(Encoder,pc["length"],pc["seed"]).requires_grad_(True)
        saved=torch.load(source/"checkpoint.pt",map_location="cpu",weights_only=True)
        encoder.load_state_dict(saved["encoder"],strict=True)
        if rep.state_hash(encoder)!=ts["initial_encoder_sha256"]:
            raise ValueError("Initial encoder identity mismatch")
        projector=Projector(rep.DIM,hidden_dim=1024,output_dim=128)
        if rep.state_hash(projector)!=ts["initial_projector_sha256"]:
            raise ValueError("Initial projector identity mismatch")
        projector.eval()
        with torch.inference_mode():
            z=np.concatenate([projector(torch.from_numpy(random_readouts[i:i+cfg["batch_size"]])).numpy()
                              for i in range(0,len(random_readouts),cfg["batch_size"])])
        if rep.state_hash(projector)!=ts["initial_projector_sha256"] or z.shape!=(len(random_readouts),128) or not np.isfinite(z).all():
            raise ValueError("Initial projector replay failed")
    return z


def analyze(args,out):
    run=Path(args.run).resolve()
    if run.parent!=out.resolve().parent:
        raise ValueError("Training and diagnostics runs must be siblings")
    model_dir=Path(args.model_dir or pt.MODEL_DIR)
    record=tr.verify_record(run,args.record_sha256,model_dir)
    ts,tm=record["spec"],record["metrics"]
    if (tm.get("training") is not True or tm.get("normality_verified") is not False
        or tm.get("model_comparison_ready") is not False or tm.get("near_review_required") is not True
        or tm.get("pixel_replay_match") is not True or any(tm.get(k)!=0 for k in ("validation_clips","test_clips","quarantine_clips"))):
        raise ValueError("Expected exploratory fit-only training record")
    dino=run.parent/registry.safe_name(ts["source_dino_run"])
    dr=pt.verify_record(dino,ts["source_dino_sha256"],model_dir)
    base=run.parent/registry.safe_name(dr["spec"]["source_baseline_run"])
    br=bl.verify_record(base,ts["source_baseline_sha256"])
    source=run.parent/registry.safe_name(br["spec"]["source_representation_run"])
    parent=rep.verify_record(source,ts["source_representation_sha256"])
    r0,f0,labels,rows,rev0=lc.validate_inputs(source,parent)
    n=len(rows); t=parent["spec"]["config"]["length"]
    if (rows!=registry.read_json(run/"clips.json") or rows!=registry.read_json(base/"clips.json")
        or rows!=registry.read_json(dino/"clips.json") or n!=tm["cohort_clips"]
        or tm["initial_encoder_sha256"]!=parent["metrics"]["state_sha256"]
        or ts["initial_encoder_sha256"]!=parent["metrics"]["state_sha256"]
        or ts["source_pixel_sha256"]!=parent["metrics"]["pixel_sha256"]
        or ts["source_split_sha256"]!=parent["spec"]["split_manifest_sha256"]):
        raise ValueError("Matched source identity mismatch")
    r1=load_array(run/"readouts.npy",(n,rep.DIM))
    z1=load_array(run/"projected.npy",(n,128))
    f1=load_array(run/"frame_mean.npy",(n,t,rep.DIM)).reshape(-1,rep.DIM)
    frame_labels=np.repeat(labels,t)
    td=tm["diagnostics"]
    for k,x,l in (("readout_covariance",r1,labels),("projected_covariance",z1,labels),("frame_covariance",f1,frame_labels)):
        c,_=lc.decompose(x,l); check_cov(c,td[k])
    code=registry.code_identity()
    readout=compare(r0,r1,labels); frame=compare(f0,f1,frame_labels)
    labels_array=np.asarray(labels)
    initial_by={d:float(rev0[labels_array==d].mean()) for d in sorted(set(labels))}
    final_by=td["reversal_by_device"]
    if set(initial_by)!=set(final_by) or not np.isclose(np.mean([final_by[d] for d in labels]),td["reverse_readout_l2_mean"],rtol=1e-6,atol=1e-9):
        raise ValueError("Final reversal summary mismatch")
    temporal_metrics=temporal(readout["before"],readout["after"],float(rev0.mean()),
                              td["reverse_readout_l2_mean"],initial_by,final_by)
    projector=dict(after=compact(td["projected_covariance"]),before=None,comparison=None,initial_status="not_requested")
    if args.replay_projector:
        z0=initial_projected(r0,source,parent,ts)
        projector=dict(initial_status="identity_verified_reconstruction",**compare(z0,z1,labels))
        np.save(out/"initial_projected.npy",z0,allow_pickle=False)
    spec=dict(kind="matched_fit_only_concentration",source_training_run=run.name,
              source_training_sha256=args.record_sha256,source_representation_run=source.name,
              source_representation_sha256=ts["source_representation_sha256"],
              source_split_sha256=ts["source_split_sha256"],source_pixel_sha256=ts["source_pixel_sha256"],
              projector_replay=args.replay_projector,code_content_sha256=code["content_sha256"],recorder_git=code["git"],
              metric_policy="absolute trace ratios; centered linear CKA; mean reversal L2 / sqrt within trace; no threshold")
    metrics=dict(clips=n,frame_observations=n*t,readout=readout,frame_mean=frame,projector=projector,
                 temporal=temporal_metrics,raw_images_decoded=0,encoder_inference_repeated=False,
                 projector_inference_repeated=args.replay_projector,checkpoint_deserialized=args.replay_projector,
                 training_repeated=False,validation_clips=0,test_clips=0,quarantine_clips=0,
                 model_comparison_ready=False,near_review_required=True,scientific_validation="pending",
                 parent_peak_rss_bytes=registry.rss_bytes())
    write_json(out/"experiment.json",spec); write_json(out/"metrics.json",metrics)
    write_json(out/"code.json",code); write_json(out/"environment.json",environment(torch.device("cpu")))
    write_json(out/"clips.json",rows)
    lines=["# Matched fit-only concentration diagnostics","",
           "| Space | Within trace ratio | Between trace ratio | Pooled CKA | Within CKA |","|---|---:|---:|---:|---:|"]
    for name,c in (("Readout",readout),("Frame mean",frame),("Projector",projector)):
        if "trace_ratio" in c:
            lines.append(f"| {name} | {c['trace_ratio']['within']} | {c['trace_ratio']['between']} | {c['cka_pooled']} | {c['cka_within']} |")
    lines+=["","| Reversal scope | Absolute ratio | Scale-normalized ratio |","|---|---:|---:|"]
    for name,c in [("Pooled within",temporal_metrics["pooled_within"]),*temporal_metrics["by_device"].items()]:
        lines.append(f"| {name} | {c['absolute_ratio']} | {c['normalized_ratio']} |")
    lines+=["",f"Initial projector: {projector['initial_status']}.",
            "CKA compares geometry, not semantic utility. Fit-only, no causal or held-out claim."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    if registry.code_identity()!=code or tr.verify_record(run,args.record_sha256,model_dir)!=record:
        raise ValueError("Code or parent changed")
    payload=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
                 input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",payload)
    return dict(record_sha256=digest(out/"record.json"),input_signature=payload["input_signature"],metrics=metrics,
                model_comparison_ready=False,near_review_required=True,scientific_validation="pending")


def verify_record(run,expected,model_dir=pt.MODEL_DIR):
    run=Path(run); registry.checked_sha(expected)
    if digest(run/"record.json")!=expected:
        raise ValueError("Concentration record digest mismatch")
    rec=registry.read_json(run/"record.json"); gate=registry.read_json(run/"gate.json")
    if (rec.get("schema")!=SCHEMA or rec.get("version")!=VERSION or rec.get("run_id")!=run.name
        or gate.get("status")!="PASS" or gate.get("version")!=VERSION or gate.get("record_sha256")!=expected
        or gate.get("metrics")!=rec["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=rec["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=rec["spec"] or registry.read_json(run/"metrics.json")!=rec["metrics"]
        or registry.experiment_signature(rec["spec"])!=rec["input_signature"]):
        raise ValueError("Concentration artifact mismatch")
    s=rec["spec"]
    parent=tr.verify_record(run.parent/registry.safe_name(s["source_training_run"]),s["source_training_sha256"],model_dir)
    if any(parent["spec"][k]!=s[k] for k in ("source_representation_sha256","source_split_sha256","source_pixel_sha256")):
        raise ValueError("Concentration source identity mismatch")
    return rec


def add_parsers(sub):
    p=sub.add_parser("ipad-concentration"); p.add_argument("--run",required=True); p.add_argument("--record-sha256",required=True)
    p.add_argument("--model-dir"); p.add_argument("--replay-projector",action="store_true")
    p=sub.add_parser("ipad-concentration-verify"); p.add_argument("--run",required=True)
    p.add_argument("--record-sha256",required=True); p.add_argument("--model-dir")


def execute(args):
    out=run_dir(args.cmd); print(f"Artifacts: {out}",flush=True); start=time.perf_counter()
    try:
        if args.cmd=="ipad-concentration":
            result=analyze(args,out)
        else:
            rec=verify_record(args.run,args.record_sha256,args.model_dir or pt.MODEL_DIR)
            result=dict(verified_run=rec["run_id"],record_sha256=args.record_sha256,
                        input_signature=rec["input_signature"],artifact_integrity=True,
                        statistics_recomputed=False,inference_repeated=False,training_repeated=False,
                        model_comparison_ready=False,near_review_required=True)
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
