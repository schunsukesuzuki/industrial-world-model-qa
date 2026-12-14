"""Bounded fit-only random LeVJEPA-Tiny representation smoke and sealed provenance."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .core import ROOT, UPSTREAM, digest, environment, run_dir, write_json, upstream_commit
from . import registry, quarantine, split
from .video import VideoClips

VERSION = "0.4.0"
SCHEMA = "industrial-qa-random-representation-v1"
DIM = 192
SIZE = 112
PATCH = 16
MEAN = (.485,.456,.406)
STD = (.229,.224,.225)
ATOL = 1e-5
RTOL = 1e-5


def normalize(raw):
    if raw.dtype!=torch.uint8 or raw.ndim!=5 or tuple(raw.shape[-3:])!=(SIZE,SIZE,3):
        raise ValueError("Expected RGB uint8 BTHWC 112x112")
    x=raw.permute(0,1,4,2,3).contiguous().float().div_(255)
    mean=x.new_tensor(MEAN).view(1,1,3,1,1)
    std=x.new_tensor(STD).view(1,1,3,1,1)
    return (x-mean)/std


def sample_indices(ds, count, seed):
    """Device-balanced, sequence-first sampling without replacement, deterministic."""
    if count<2 or count>len(ds) or seed<0:
        raise ValueError("Invalid clip budget or seed")
    rng=np.random.default_rng(seed)
    by_device={}
    offset=0
    for (key,_),end in zip(ds.groups,ds.ends):
        by_device.setdefault(key[0],[]).append((offset,end))
        offset=end
    if count<len(by_device):
        raise ValueError("Budget must cover every eligible device")
    pools={}
    for dev,blocks in sorted(by_device.items()):
        order=rng.permutation(len(blocks))
        pools[dev]=[list(rng.permutation(np.arange(*blocks[i]))) for i in order]
    result=[]
    while len(result)<count:
        progress=False
        for dev in sorted(pools):
            if len(result)==count:
                break
            blocks=pools[dev]
            if not blocks:
                continue
            block=blocks.pop(0)
            result.append(int(block.pop()))
            if block:
                blocks.append(block)
            progress=True
        if not progress:
            raise ValueError("Insufficient unique windows")
    return result


def state_hash(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        t=tensor.detach().cpu().contiguous()
        h.update(json.dumps([name,str(t.dtype),list(t.shape)],separators=(",",":")).encode())
        h.update(b"\0")
        h.update(t.numpy().tobytes())
        h.update(b"\0")
    return h.hexdigest()


def diagnostics(z):
    """Sample covariance spectrum via singular values; descriptive, no collapse threshold."""
    z=np.asarray(z,dtype=np.float64)
    if z.ndim!=2 or len(z)<2 or not np.isfinite(z).all():
        raise ValueError("Invalid embedding matrix")
    n,d=z.shape
    center=z-z.mean(axis=0)
    eigen=np.linalg.svd(center,compute_uv=False)**2/(n-1)
    total=float(eigen.sum())
    p=eigen[eigen>0]/total if total>0 else np.array([])
    rank=float(np.exp(-(p*np.log(p)).sum())) if len(p) else 0.
    norms=np.linalg.norm(z,axis=1)
    valid=z[norms>0]/norms[norms>0,None]
    m=len(valid)
    cosine=float((np.square(valid.sum(axis=0)).sum()-m)/(m*(m-1))) if m>1 else None
    return dict(samples=n,dimension=d,rank_ceiling=min(n-1,d),effective_rank=rank,
                mean_coordinate_variance=total/d,covariance_eigenvalues=eigen.tolist(),
                mean_pairwise_cosine=cosine,zero_norm_samples=int((norms==0).sum()))


def load_encoder_class():
    commit=upstream_commit()
    path=UPSTREAM/"model.py"
    spec=importlib.util.spec_from_file_location("_industrial_locked_levjepa_model",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Encoder,dict(commit=commit,model_py_sha256=digest(path))


def make_encoder(cls,length,seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model=cls(patch_size=PATCH,residual_dim=DIM,depth=12,num_heads=3,
                  attention_window=length)
    return model.cpu().eval().requires_grad_(False)


def encode(model,x):
    r,p,idx=model(x,keep_per_frame=None)
    b,t=x.shape[:2]
    k=(SIZE//PATCH)**2
    if (tuple(r.shape)!=(b,DIM) or tuple(p.shape)!=(b,t,k,DIM)
        or tuple(idx.shape)!=(b,t,k)
        or not torch.equal(idx,torch.arange(k,device=idx.device).expand(b,t,k))
        or not torch.isfinite(r).all() or not torch.isfinite(p).all()):
        raise ValueError("Invalid full-token encoder output")
    return r,p


def extract(model,ds,indices,batch_size):
    loader=DataLoader(Subset(ds,indices),batch_size=batch_size,shuffle=False,num_workers=0)
    readouts=[]; patches=[]; temporal=[]; rows=[]
    h=hashlib.sha256()
    first=None
    started=time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            raw=batch["clip"]
            x=normalize(raw)
            r,p=encode(model,x)
            # Reverse the same frames, not a new sampling policy. Descriptive only.
            rr,_=encode(model,x.flip(1))
            temporal.extend(torch.linalg.vector_norm(r-rr,dim=1).tolist())
            readouts.append(r.cpu().numpy())
            patches.append(p.cpu().numpy())
            if first is None:
                first=(x.clone(),r.clone(),p.clone())
            for i,index in enumerate(batch["index"].tolist()):
                key,start,positions,_=ds.locate(index)
                if (batch["split"][i]!="train" or key[1]!="train"
                    or batch["device"][i]!=key[0] or batch["sequence"][i]!=key[2]
                    or int(batch["start"][i])!=start
                    or batch["positions"][i].tolist()!=list(positions)):
                    raise ValueError("Clip metadata mismatch")
                rows.append(dict(index=index,device=key[0],sequence=key[2],
                                 partition="fit",start=start,positions=list(positions)))
                h.update(str(index).encode()+b":")
                h.update(raw[i].contiguous().numpy().tobytes())
                h.update(b"\n")
    if [r["index"] for r in rows]!=indices:
        raise ValueError("Selected indices do not replay")
    return (np.concatenate(readouts),np.concatenate(patches),rows,temporal,
            h.hexdigest(),first,time.perf_counter()-started)


def config(args):
    cfg=dict(length=args.length,stride=args.stride,clips=args.clips,
             batch_size=args.batch_size,seed=args.seed,cpu_threads=args.cpu_threads)
    if not (cfg["length"] in (4,8) and cfg["stride"] in (1,2)
            and 2<=cfg["clips"]<=128 and 1<=cfg["batch_size"]<=4
            and 0<=cfg["seed"]<2**32 and 1<=cfg["cpu_threads"]<=8):
        raise ValueError("Invalid bounded CPU smoke configuration")
    return cfg


def analyze(args,out,encoder_factory=None):
    cfg=config(args)
    track=Path(args.record_run).resolve()
    if track.parent!=out.resolve().parent:
        raise ValueError("Tracking and representation runs must be siblings")
    record=registry.verify_record(track,args.record_sha256)
    inputs=record["inputs"]
    root=Path(args.root or ROOT/"data"/"ipad"/"_".join(inputs["devices"])).resolve()
    code=registry.code_identity()
    groups=quarantine.load_partition(root,track.parent/registry.safe_name(inputs["quarantine_run"]),
                                     "fit",inputs["split_manifest_sha256"])
    if len(groups)!=inputs["fit_sequences"] or sum(len(p) for _,p in groups)!=inputs["fit_frames"]:
        raise ValueError("Registered fit cohort mismatch")
    ds=VideoClips(groups,cfg["length"],cfg["stride"],SIZE)
    if set(k[0] for k,_ in ds.groups)!=set(inputs["devices"]):
        raise ValueError("No eligible windows for a registered device")
    indices=sample_indices(ds,cfg["clips"],cfg["seed"])
    torch.set_num_threads(cfg["cpu_threads"])
    cls,upstream=(encoder_factory or load_encoder_class)()
    spec=dict(kind="random_representation_smoke",config=cfg,device="cpu",dtype="float32",
              model=dict(architecture="locked LeVJEPA Encoder",residual_dim=DIM,depth=12,
                         heads=3,patch_size=PATCH,attention_window=cfg["length"],
                         initialization="upstream constructor; random seeded; no pretrained weights"),
              upstream=upstream,normalization=dict(mean=list(MEAN),std=list(STD),
                          resize="VideoClips PIL RGB bilinear square 112",augmentation=None),
              sampling=dict(method="device-balanced sequence-first seeded unique windows",indices=indices,
                            eligible_windows=len(ds),policy_selected=False),
              dataset_manifest_sha256=inputs["dataset_manifest_sha256"],
              split_manifest_sha256=inputs["split_manifest_sha256"],
              parent_record_run=track.name,parent_record_sha256=args.record_sha256,
              code_content_sha256=code["content_sha256"],recorder_git=code["git"],
              training=False,comparison_protocol=None,near_review_required=True)
    write_json(out/"experiment.json",spec)
    write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")))
    model=make_encoder(cls,cfg["length"],cfg["seed"])
    initial=state_hash(model)
    r,p,rows,temporal,pixels,first,seconds=extract(model,ds,indices,cfg["batch_size"])
    if initial!=state_hash(model):
        raise ValueError("Frozen model state changed")
    checkpoint=out/"checkpoint.pt"
    torch.save(dict(encoder=model.state_dict(),model=spec["model"],upstream=upstream,
                    config=cfg,state_sha256=initial),checkpoint)
    saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
    restored=make_encoder(cls,cfg["length"],cfg["seed"])
    if state_hash(restored)!=initial:
        raise ValueError("Seeded initialization does not replay")
    restored.load_state_dict(saved["encoder"],strict=True)
    if state_hash(restored)!=initial:
        raise ValueError("Checkpoint restoration mismatch")
    x,ref_r,ref_p=first
    with torch.inference_mode():
        replay_r,replay_p=encode(restored,x)
    if not (torch.allclose(ref_r,replay_r,atol=ATOL,rtol=RTOL)
            and torch.allclose(ref_p,replay_p,atol=ATOL,rtol=RTOL)):
        raise ValueError("Restored forward replay mismatch")
    np.save(out/"readouts.npy",r,allow_pickle=False)
    np.save(out/"patch_latents.npy",p,allow_pickle=False)
    write_json(out/"clips.json",rows)
    devices=Counter(row["device"] for row in rows)
    metrics=dict(clips=len(rows),frames=len(rows)*cfg["length"],device_clips=dict(sorted(devices.items())),
                 unique_sequences=len({(row["device"],row["sequence"]) for row in rows}),
                 readout_shape=list(r.shape),patch_shape=list(p.shape),
                 readout=diagnostics(r),frame_mean_patch=diagnostics(p.mean(axis=2).reshape(-1,DIM)),
                 reverse_readout_l2_mean=float(np.mean(temporal)),reverse_readout_l2=temporal,
                 extraction_seconds=seconds,clips_per_second=len(rows)/max(seconds,1e-12),
                 throughput_scope="decode, original and reverse forward, metadata",
                 parent_peak_rss_bytes=registry.rss_bytes(),parameters=sum(x.numel() for x in model.parameters()),
                 checkpoint_sha256=digest(checkpoint),state_sha256=initial,pixel_sha256=pixels,
                 replay_max_abs_readout=float((ref_r-replay_r).abs().max()),
                 replay_max_abs_patch=float((ref_p-replay_p).abs().max()),
                 replay_atol=ATOL,replay_rtol=RTOL,replay_clips=len(x),
                 fit_only=True,validation_clips=0,test_clips=0,quarantine_clips=0,
                 near_review_required=True,model_comparison_ready=False,
                 scientific_validation="pending",sampling_policy_selected=False)
    write_json(out/"metrics.json",metrics)
    (out/"report.md").write_text("# Frozen random representation smoke\n\n"
        f"Fit-only clips: {len(rows)}; readout {list(r.shape)}; patch {list(p.shape)}.\n"
        f"Readout effective rank: {metrics['readout']['effective_rank']:.6g} "
        f"(sample ceiling {metrics['readout']['rank_ceiling']}).\n"
        f"Checkpoint and first-batch replay verified; {seconds:.3f} s extraction.\n"
        "No training, validation/test decoding, policy selection or model comparison.\n"
        "Temporal reversal and covariance diagnostics are descriptive, not performance gates.\n")
    if registry.code_identity()!=code or registry.verify_record(track,args.record_sha256)!=record:
        raise ValueError("Code or parent record changed during extraction")
    payload=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,
                 input_signature=registry.experiment_signature(spec),metrics=metrics,
                 local_artifacts=registry.snapshot(out),near_review_required=True,
                 model_comparison_ready=False)
    write_json(out/"record.json",payload)
    return dict(record_sha256=digest(out/"record.json"),input_signature=payload["input_signature"],
                parent_record_sha256=args.record_sha256,split_manifest_sha256=inputs["split_manifest_sha256"],
                metrics=metrics,near_review_required=True,model_comparison_ready=False,
                scientific_validation="pending")


def verify_record(run,expected_sha):
    run=Path(run)
    registry.checked_sha(expected_sha)
    if digest(run/"record.json")!=expected_sha:
        raise ValueError("Representation record digest mismatch")
    record=registry.read_json(run/"record.json")
    gate=registry.read_json(run/"gate.json")
    if (record.get("schema")!=SCHEMA or record.get("version")!=VERSION
        or record.get("run_id")!=run.name or gate.get("status")!="PASS"
        or gate.get("version")!=VERSION or gate.get("record_sha256")!=expected_sha
        or gate.get("metrics")!=record["metrics"]
        or registry.snapshot(run,("record.json","gate.json"))!=record["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=record["spec"]
        or registry.experiment_signature(record["spec"])!=record["input_signature"]):
        raise ValueError("Representation record or artifacts mismatch")
    spec=record["spec"]
    registry.verify_record(run.parent/registry.safe_name(spec["parent_record_run"]),
                           spec["parent_record_sha256"])
    return record


def add_parser(sub):
    p=sub.add_parser("ipad-random-vit",help="Bounded fit-only frozen random Encoder smoke")
    p.add_argument("--record-run",required=True)
    p.add_argument("--record-sha256",required=True)
    p.add_argument("--root")
    for name,default in (("length",8),("stride",1),("clips",32),("batch-size",2),
                         ("seed",42),("cpu-threads",4)):
        p.add_argument("--"+name,type=int,default=default)
    p=sub.add_parser("ipad-random-vit-verify",help="Verify sealed representation and parent artifacts")
    p.add_argument("--run",required=True)
    p.add_argument("--record-sha256",required=True)


def execute(args):
    out=run_dir(args.cmd)
    print(f"Artifacts: {out}",flush=True)
    start=time.perf_counter()
    try:
        if args.cmd=="ipad-random-vit":
            result=analyze(args,out)
        else:
            record=verify_record(args.run,args.record_sha256)
            result=dict(verified_run=record["run_id"],record_sha256=args.record_sha256,
                        input_signature=record["input_signature"],artifact_integrity=True,
                        inference_repeated=False,model_comparison_ready=False,near_review_required=True)
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,
                                        elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),
                                        traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
