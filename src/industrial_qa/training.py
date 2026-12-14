"""Bounded IPAD fit-only LeVJEPA workshop-recipe training, with sealed lineage."""
from __future__ import annotations

import importlib.util
import json
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

from .core import ROOT, UPSTREAM, digest, environment, run_dir, write_json, upstream_commit, finite, gradients
from . import registry, representation as rep, latent_covariance as lc, pretrained as pt, baselines as bl, quarantine
from .video import VideoClips

VERSION="0.5.0"
SCHEMA="industrial-qa-fit-training-v1"


def config(args):
    cfg=dict(steps=args.steps,batch_size=args.batch_size,seed=args.seed,cpu_threads=args.cpu_threads,
             global_size=112,local_size=48,num_locals=4,keep_global=5,keep_local=1,
             sigreg_weight=.06,lr=1e-4,weight_decay=.04)
    if not (1<=cfg["steps"]<=64 and cfg["batch_size"] in (2,4,8)
            and 0<=cfg["seed"]<2**32 and 1<=cfg["cpu_threads"]<=8):
        raise ValueError("Training smoke budget exceeded")
    return cfg


def schedule(rows,steps,batch_size,seed):
    """Equal device counts per batch; shuffled no-repeat cycles within device."""
    keys=[(r["device"],r["sequence"]) for r in rows]
    if (len(set(keys))!=len(rows) or len({r["index"] for r in rows})!=len(rows)
        or any(r["partition"]!="fit" for r in rows)):
        raise ValueError("Expected one unique fit clip per video")
    groups={d:[i for i,r in enumerate(rows) if r["device"]==d] for d in sorted({k[0] for k in keys})}
    if len(groups)!=2 or batch_size%2 or batch_size<2:
        raise ValueError("Expected two devices and even batch size")
    k=batch_size//2
    if len({len(g) for g in groups.values()})!=1 or any(len(g)<k or len(g)%k for g in groups.values()):
        raise ValueError("Balanced cohort must divide into complete batches")
    rng=np.random.default_rng(seed)
    queues={d:[] for d in groups}; result=[]
    for _ in range(steps):
        batch=[]
        for d,indices in groups.items():
            if not queues[d]:
                queues[d]=rng.permutation(indices).tolist()
            batch.extend(queues[d][:k]); del queues[d][:k]
        result.append(rng.permutation(batch).tolist())
    return result


def load_recipe():
    commit=upstream_commit()
    modules={}
    for name in ("model","data","loss"):
        path=UPSTREAM/(name+".py")
        spec=importlib.util.spec_from_file_location("_industrial_train_"+name,path)
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        modules[name]=module
    evidence=dict(commit=commit,model_py_sha256=digest(UPSTREAM/"model.py"),
                  data_py_sha256=digest(UPSTREAM/"data.py"),loss_py_sha256=digest(UPSTREAM/"loss.py"))
    return modules["model"].Encoder,modules["model"].Projector,modules["data"].ViewBuilder,modules["loss"].SIGReg,evidence


def loss_terms(encoder,projector,views,sigreg,raw,cfg):
    g,l=views(raw)
    if not finite(g) or not finite(l):
        raise ValueError("Non-finite view")
    gr,_,_=encoder(g,keep_per_frame=cfg["keep_global"],iid=True)
    lr,_,_=encoder(rearrange(l,"v b t c h w -> (v b) t c h w"),keep_per_frame=cfg["keep_local"],iid=True)
    lr=rearrange(lr,"(v b) d -> b v d",v=cfg["num_locals"])
    z=projector(torch.cat([gr[:,None],lr],dim=1))
    inv=(z[:,:1]-z[:,1:]).square().mean()
    reg=sigreg(rearrange(z,"b v d -> v b d"))
    loss=inv+cfg["sigreg_weight"]*reg
    if not all(finite(x) for x in (z,inv,reg,loss)):
        raise ValueError("Non-finite embedding or loss")
    return loss,inv,reg


def train(encoder,projector,views,sigreg,raw,batches,cfg,out):
    encoder.train(); projector.train()
    params=list(encoder.parameters())+list(projector.parameters())
    opt=torch.optim.AdamW(params,lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    history=[]
    for step,indices in enumerate(batches,1):
        start=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss,inv,reg=loss_terms(encoder,projector,views,sigreg,torch.from_numpy(raw[indices]),cfg)
        loss.backward(); norm=gradients(params); opt.step()
        if not all(finite(p) for p in params):
            raise ValueError("Non-finite parameter")
        row=dict(step=step,loss=float(loss.detach()),invariance=float(inv.detach()),sigreg=float(reg.detach()),
                 grad_norm=norm,seconds=time.perf_counter()-start,clip_row_indices=indices)
        history.append(row)
        with (out/"metrics.jsonl").open("a") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
        print(json.dumps(row,allow_nan=False),flush=True)
    return opt,history


def fit_diagnostics(encoder,projector,raw,labels,batch_size):
    encoder.eval(); projector.eval()
    readouts=[]; projected=[]; frames=[]; reversal=[]
    with torch.inference_mode():
        for i in range(0,len(raw),batch_size):
            x=rep.normalize(torch.from_numpy(raw[i:i+batch_size]))
            r,p=rep.encode(encoder,x)
            rr,_=rep.encode(encoder,x.flip(1))
            z=projector(r)
            if not finite(z):
                raise ValueError("Non-finite projected readout")
            readouts.append(r.numpy()); projected.append(z.numpy())
            frames.append(p.mean(dim=2).numpy())
            reversal.extend(torch.linalg.vector_norm(r-rr,dim=1).tolist())
    r=np.concatenate(readouts); z=np.concatenate(projected); f=np.concatenate(frames)
    cm,_=lc.decompose(r,labels)
    pm,_=lc.decompose(z,labels)
    fm,_=lc.decompose(f.reshape(-1,rep.DIM),np.repeat(labels,raw.shape[1]))
    m=dict(readout_covariance=cm,projected_covariance=pm,frame_covariance=fm,
           reverse_readout_l2_mean=float(np.mean(reversal)),
           reversal_by_device={d:float(np.mean([v for l,v in zip(labels,reversal) if l==d])) for d in sorted(set(labels))})
    return m,r,z,f


def equal_state(a,b):
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(equal_state(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return type(a)==type(b) and len(a)==len(b) and all(equal_state(x,y) for x,y in zip(a,b))
    return a==b


def analyze(args,out):
    cfg=config(args)
    if not args.assume_normal_fit:
        raise ValueError("Explicit --assume-normal-fit required: independent normality review pending")
    dino=Path(args.run).resolve()
    if dino.parent!=out.resolve().parent:
        raise ValueError("DINO and training runs must be siblings")
    model_dir=Path(args.model_dir or pt.MODEL_DIR)
    dr=pt.verify_record(dino,args.record_sha256,model_dir)
    ds0=dr["spec"]
    base=dino.parent/registry.safe_name(ds0["source_baseline_run"])
    br=bl.verify_record(base,ds0["source_baseline_sha256"])
    bs=br["spec"]
    source=base.parent/registry.safe_name(bs["source_representation_run"])
    parent=rep.verify_record(source,bs["source_representation_sha256"])
    _,_,labels,rows,_=lc.validate_inputs(source,parent)
    pc=parent["spec"]["config"]
    if (rows!=registry.read_json(base/"clips.json") or rows!=registry.read_json(dino/"clips.json")
        or len(rows)*pc["length"]>pt.MAX_FRAMES or any(dr["metrics"].get(k)!=0 for k in
        ("validation_clips","test_clips","quarantine_clips")) or dr["metrics"].get("training") is not False):
        raise ValueError("Expected matched bounded fit-only cohort")
    batches=schedule(rows,cfg["steps"],cfg["batch_size"],cfg["seed"])
    track=source.parent/registry.safe_name(parent["spec"]["parent_record_run"])
    inputs=registry.verify_record(track,parent["spec"]["parent_record_sha256"])["inputs"]
    if inputs["split_manifest_sha256"]!=bs["source_split_sha256"]:
        raise ValueError("Source split mismatch")
    code=registry.code_identity()
    root=Path(args.root or ROOT/"data"/"ipad"/"_".join(inputs["devices"])).resolve()
    groups=quarantine.load_partition(root,track.parent/registry.safe_name(inputs["quarantine_run"]),
                                     "fit",inputs["split_manifest_sha256"])
    if len(groups)!=inputs["fit_sequences"] or sum(len(p) for _,p in groups)!=inputs["fit_frames"]:
        raise ValueError("Registered fit cohort mismatch")
    dataset=VideoClips(groups,pc["length"],pc["stride"],rep.SIZE)
    if len(dataset)!=parent["spec"]["sampling"]["eligible_windows"]:
        raise ValueError("Source window count mismatch")
    expected=parent["metrics"]["pixel_sha256"]
    if expected!=bs["source_pixel_sha256"] or expected!=ds0["source_pixel_sha256"]:
        raise ValueError("Source pixel digest mismatch")
    raw=pt.replay_frames(dataset,rows,expected)
    torch.set_num_threads(cfg["cpu_threads"])
    torch.manual_seed(cfg["seed"])
    Encoder,Projector,ViewBuilder,SIGReg,up=load_recipe()
    if any(up[k]!=parent["spec"]["upstream"][k] for k in ("commit","model_py_sha256")):
        raise ValueError("Upstream model identity mismatch")
    encoder=rep.make_encoder(Encoder,pc["length"],pc["seed"]).requires_grad_(True)
    if rep.state_hash(encoder)!=parent["metrics"]["state_sha256"]:
        raise ValueError("Initial encoder differs from random control")
    saved=torch.load(source/"checkpoint.pt",map_location="cpu",weights_only=True)
    encoder.load_state_dict(saved["encoder"],strict=True)
    initial=rep.state_hash(encoder)
    if initial!=parent["metrics"]["state_sha256"]:
        raise ValueError("Initial checkpoint mismatch")
    projector=Projector(rep.DIM,hidden_dim=1024,output_dim=128)
    p_initial=rep.state_hash(projector)
    views=ViewBuilder(num_local=cfg["num_locals"],global_size=112,local_size=48,
                      global_scale=(.8,1.),local_scale=(.02,.4))
    sigreg=SIGReg()
    spec=dict(kind="bounded_fit_only_assumed_normal_training",source_dino_run=dino.name,
              source_dino_sha256=args.record_sha256,source_baseline_sha256=ds0["source_baseline_sha256"],
              source_representation_sha256=bs["source_representation_sha256"],
              source_split_sha256=inputs["split_manifest_sha256"],source_pixel_sha256=expected,
              upstream=up,config=cfg,clip_config=pc,initial_encoder_sha256=initial,
              initial_projector_sha256=p_initial,normality="assumed from official train; independently unverified",
              schedule="two-device balanced shuffled per-device cycles; fixed replayed clips",
              training_scope="fit smoke; no held-out evaluation",comparison_protocol=None,
              code_content_sha256=code["content_sha256"],recorder_git=code["git"])
    write_json(out/"experiment.json",spec); write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")))
    write_json(out/"clips.json",rows); write_json(out/"batches.json",batches)
    start=time.perf_counter()
    opt,history=train(encoder,projector,views,sigreg,raw,batches,cfg,out)
    seconds=time.perf_counter()-start
    final=rep.state_hash(encoder); p_final=rep.state_hash(projector)
    if initial==final or p_initial==p_final:
        raise ValueError("Encoder or projector failed to update")
    diagnostic,r,z,f=fit_diagnostics(encoder,projector,raw,labels,cfg["batch_size"])
    ckpt=out/"checkpoint.pt"
    payload=dict(encoder=encoder.state_dict(),projector=projector.state_dict(),optimizer=opt.state_dict(),
                 rng_state=torch.get_rng_state(),config=cfg,upstream=up,initial_encoder_sha256=initial,
                 final_encoder_sha256=final,final_projector_sha256=p_final)
    torch.save(payload,ckpt)
    restored=torch.load(ckpt,map_location="cpu",weights_only=True)
    if not equal_state(payload,restored):
        raise ValueError("Checkpoint tensor readback mismatch")
    encoder.load_state_dict(restored["encoder"],strict=True); projector.load_state_dict(restored["projector"],strict=True)
    if rep.state_hash(encoder)!=final or rep.state_hash(projector)!=p_final:
        raise ValueError("Checkpoint state restoration mismatch")
    with torch.inference_mode():
        x=rep.normalize(torch.from_numpy(raw[:cfg["batch_size"]]))
        rr,_=rep.encode(encoder,x); zz=projector(rr)
    if not np.allclose(rr.numpy(),r[:len(rr)],atol=1e-5,rtol=1e-5) or not np.allclose(zz.numpy(),z[:len(zz)],atol=1e-5,rtol=1e-5):
        raise ValueError("Checkpoint forward replay mismatch")
    np.save(out/"readouts.npy",r,allow_pickle=False)
    np.save(out/"projected.npy",z,allow_pickle=False)
    np.save(out/"frame_mean.npy",f,allow_pickle=False)
    seen=Counter(i for batch in batches for i in batch)
    metrics=dict(steps_completed=len(history),unique_training_clips=len(seen),cohort_clips=len(rows),
                 training_clip_draws=sum(seen.values()),device_draws=dict(Counter(labels[i] for b in batches for i in b)),
                 decoded_fit_frames=len(rows)*pc["length"],pixel_replay_match=True,
                 training_seconds=seconds,initial_loss=history[0]["loss"],final_loss=history[-1]["loss"],
                 min_loss=min(h["loss"] for h in history),initial_encoder_sha256=initial,final_encoder_sha256=final,
                 final_projector_sha256=p_final,checkpoint_sha256=digest(ckpt),checkpoint_readback=True,
                 forward_replay_max_abs=float(np.max(np.abs(rr.numpy()-r[:len(rr)]))),
                 projected_replay_max_abs=float(np.max(np.abs(zz.numpy()-z[:len(zz)]))),
                 encoder_parameters=sum(p.numel() for p in encoder.parameters()),
                 projector_parameters=sum(p.numel() for p in projector.parameters()),
                 readout_shape=list(r.shape),projected_shape=list(z.shape),frame_shape=list(f.shape),
                 diagnostics=diagnostic,parent_peak_rss_bytes=registry.rss_bytes(),
                 training=True,normality_verified=False,validation_clips=0,test_clips=0,quarantine_clips=0,
                 near_review_required=True,model_comparison_ready=False,scientific_validation="pending")
    write_json(out/"metrics.json",metrics)
    cm=diagnostic["readout_covariance"]
    (out/"report.md").write_text("# Fit-only LeVJEPA training smoke\n\n"
        f"Steps {len(history)}; unique training clips {len(seen)}/{len(rows)}; draws {sum(seen.values())}.\n"
        f"Loss first/last: {history[0]['loss']:.6g} / {history[-1]['loss']:.6g}.\n"
        f"Readout effective rank {cm['total']['effective_rank']:.6g}; within {cm['within']['effective_rank']:.6g}.\n"
        f"Between trace fraction {cm['between_trace_fraction']}.\n"
        f"Training seconds {seconds:.3f}; checkpoint replay PASS.\n"
        "Fit-only diagnostics, presumed-normal cohort; no held-out, accuracy, collapse or generalization claim.\n")
    if registry.code_identity()!=code or pt.verify_record(dino,args.record_sha256,model_dir)!=dr or load_recipe()[-1]!=up:
        raise ValueError("Code, upstream or parent record changed")
    record=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
                input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",record)
    return dict(record_sha256=digest(out/"record.json"),input_signature=record["input_signature"],metrics=metrics,
                near_review_required=True,model_comparison_ready=False,scientific_validation="pending")


def verify_record(run,expected,model_dir=pt.MODEL_DIR):
    run=Path(run); registry.checked_sha(expected)
    if digest(run/"record.json")!=expected:
        raise ValueError("Training record digest mismatch")
    rec=registry.read_json(run/"record.json"); gate=registry.read_json(run/"gate.json")
    if (rec.get("schema")!=SCHEMA or rec.get("version")!=VERSION or rec.get("run_id")!=run.name
        or gate.get("status")!="PASS" or gate.get("version")!=VERSION or gate.get("record_sha256")!=expected
        or gate.get("metrics")!=rec["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=rec["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=rec["spec"] or registry.read_json(run/"metrics.json")!=rec["metrics"]
        or registry.experiment_signature(rec["spec"])!=rec["input_signature"]
        or digest(run/"checkpoint.pt")!=rec["metrics"]["checkpoint_sha256"]):
        raise ValueError("Training artifact mismatch")
    s=rec["spec"]
    parent=pt.verify_record(run.parent/registry.safe_name(s["source_dino_run"]),s["source_dino_sha256"],model_dir)
    if any(parent["spec"][k]!=s[k] for k in ("source_baseline_sha256","source_representation_sha256",
                                             "source_split_sha256","source_pixel_sha256")):
        raise ValueError("Training parent mismatch")
    return rec


def add_parsers(sub):
    p=sub.add_parser("ipad-train"); p.add_argument("--run",required=True); p.add_argument("--record-sha256",required=True)
    p.add_argument("--assume-normal-fit",action="store_true"); p.add_argument("--root"); p.add_argument("--model-dir")
    p.add_argument("--steps",type=int,default=16); p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--seed",type=int,default=42); p.add_argument("--cpu-threads",type=int,default=4)
    p=sub.add_parser("ipad-train-verify"); p.add_argument("--run",required=True)
    p.add_argument("--record-sha256",required=True); p.add_argument("--model-dir")


def execute(args):
    out=run_dir(args.cmd); print(f"Artifacts: {out}",flush=True); start=time.perf_counter()
    try:
        if args.cmd=="ipad-train":
            result=analyze(args,out)
        else:
            rec=verify_record(args.run,args.record_sha256,args.model_dir or pt.MODEL_DIR)
            result=dict(verified_run=rec["run_id"],record_sha256=args.record_sha256,
                        input_signature=rec["input_signature"],artifact_integrity=True,training_repeated=False,
                        checkpoint_deserialized=False,near_review_required=True,model_comparison_ready=False)
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
