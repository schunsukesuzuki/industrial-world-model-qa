"""Frozen DINOv2 frame-CLS control; fit-only, bounded and provenance checked."""
from __future__ import annotations

import hashlib
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .core import ROOT, digest, environment, run_dir, write_json
from . import baselines as bl, latent_covariance as lc, representation as rep, registry, quarantine
from .video import VideoClips

VERSION = "0.4.2"
SCHEMA = "industrial-qa-dinov2-fit-v1"
MODEL = "facebook/dinov2-small"
REVISION = "8c0210022ead0e9012784aecff426ff6613bf835"
WEIGHT_SHA = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
MODEL_DIR = ROOT/"data"/"models"/"dinov2-small-8c02100"
DIM = 384
SIZE = 224
MAX_FRAMES = 256


def model_evidence(path):
    path=Path(path)
    files=("config.json","model.safetensors")
    if any(not (path/f).is_file() or (path/f).is_symlink() for f in files):
        raise ValueError("Run fetch-dinov2 first; expected local regular model files")
    hashes={f:digest(path/f) for f in files}
    if hashes["model.safetensors"]!=WEIGHT_SHA:
        raise ValueError("DINOv2 published weight digest mismatch")
    config=registry.read_json(path/"config.json")
    expected=dict(model_type="dinov2",hidden_size=384,patch_size=14,image_size=518,
                  num_hidden_layers=12,num_attention_heads=6,num_channels=3,mlp_ratio=4,
                  hidden_act="gelu",qkv_bias=True,use_swiglu_ffn=False,layer_norm_eps=1e-6,
                  attention_probs_dropout_prob=0.,hidden_dropout_prob=0.,drop_path_rate=0.,
                  layerscale_value=1.)
    if any(config.get(k)!=v for k,v in expected.items()):
        raise ValueError("Unexpected pinned DINOv2 config")
    return dict(repo=MODEL,revision=REVISION,license="Apache-2.0",files=hashes)


def fetch_model(path=MODEL_DIR):
    from huggingface_hub import hf_hub_download
    path=Path(path); path.mkdir(parents=True,exist_ok=True)
    for f in ("config.json","model.safetensors"):
        target=path/f
        if not target.exists():
            cached=hf_hub_download(repo_id=MODEL,filename=f,revision=REVISION)
            tmp=target.with_suffix(target.suffix+".tmp")
            shutil.copyfile(cached,tmp)
            if f=="model.safetensors" and digest(tmp)!=WEIGHT_SHA:
                tmp.unlink()
                raise ValueError("Downloaded weight digest mismatch")
            tmp.replace(target)
    evidence=model_evidence(path)
    write_json(path/"model_identity.json",evidence)
    return evidence


def load_model(path):
    from transformers import Dinov2Model
    model,info=Dinov2Model.from_pretrained(str(path),local_files_only=True,use_safetensors=True,
                                         output_loading_info=True,attn_implementation="eager")
    if any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
        raise ValueError("Unexpected DINOv2 loading diagnostics: "+str(info))
    return model.cpu().float().eval().requires_grad_(False)


def preprocess(raw):
    raw=np.asarray(raw)
    if raw.dtype!=np.uint8 or raw.ndim!=4 or raw.shape[1:]!=(112,112,3) or not len(raw):
        raise ValueError("Expected verified uint8 NHWC 112x112 frames")
    x=torch.from_numpy(raw.copy()).permute(0,3,1,2).float()/255.
    x=F.interpolate(x,size=(SIZE,SIZE),mode="bicubic",align_corners=False,antialias=True).clamp(0,1)
    mean=torch.tensor([.485,.456,.406]).reshape(1,3,1,1)
    std=torch.tensor([.229,.224,.225]).reshape(1,3,1,1)
    return (x-mean)/std


def replay_frames(ds,rows,expected_sha):
    registry.checked_sha(expected_sha)
    h=hashlib.sha256(); clips=[]
    for row in rows:
        idx=row["index"]
        key,start,positions,_=ds.locate(idx)
        if (key!=(row["device"],"train",row["sequence"]) or start!=row["start"]
            or list(positions)!=row["positions"] or row["partition"]!="fit"):
            raise ValueError("Source clip identity mismatch")
        raw=ds[idx]["clip"].contiguous().numpy()
        h.update(str(idx).encode()+b":"); h.update(raw.tobytes()); h.update(b"\n")
        clips.append(raw)
    if h.hexdigest()!=expected_sha:
        raise ValueError("Source pixel replay digest mismatch")
    return np.stack(clips)


def extract(model,raw,batch_size):
    if raw.ndim!=5 or raw.shape[2:]!=(112,112,3) or raw.dtype!=np.uint8:
        raise ValueError("Expected uint8 NTHWC clips")
    n,t=raw.shape[:2]
    if not 1<=batch_size<=16 or not 1<=n*t<=MAX_FRAMES:
        raise ValueError("Frame or batch budget exceeded")
    flat=raw.reshape(-1,112,112,3)
    def forward(x):
        y=model(pixel_values=preprocess(x)).last_hidden_state
        if y.shape!=(len(x),257,DIM) or not torch.isfinite(y).all():
            raise ValueError("Invalid DINOv2 hidden-state contract")
        return y[:,0,:].cpu().numpy().copy()
    with torch.inference_mode():
        vectors=np.concatenate([forward(flat[i:i+batch_size]) for i in range(0,len(flat),batch_size)])
        replay=forward(flat[:batch_size])
    if not np.allclose(vectors[:len(replay)],replay,rtol=1e-5,atol=1e-5):
        raise ValueError("DINOv2 repeated batch mismatch")
    frames=vectors.reshape(n,t,DIM)
    return frames,frames.mean(axis=1,dtype=np.float64),float(np.max(np.abs(vectors[:len(replay)]-replay))),len(replay)


def score_readouts(z,rows,prior):
    # Reuse precisely the v0.4.1 scoring contract, with DINO replacing only the feature slot.
    scores=bl.score_features(dict(pixel=prior["pixel"],motion=prior["motion"],random=z),rows)
    scores=[r for r in scores if r["method"]=="random"]
    summary=[r for r in bl.summarize(scores) if r["method"]=="random"]
    for row in scores+summary:
        row["method"]="dinov2"
    return scores,summary


def analyze(args,out):
    base=Path(args.run).resolve()
    if base.parent!=out.resolve().parent:
        raise ValueError("Baseline and DINO runs must be siblings")
    prior=bl.verify_record(base,args.record_sha256)
    bs=prior["spec"]; bm=prior["metrics"]
    if (bm.get("pixel_replay_match") is not True or bm.get("model_comparison_ready") is not False
        or bm.get("near_review_required") is not True or any(bm.get(k)!=0 for k in
            ("validation_clips","test_clips","quarantine_clips")) or bm.get("training") is not False):
        raise ValueError("Expected fit-only baseline record")
    source=base.parent/registry.safe_name(bs["source_representation_run"])
    parent=rep.verify_record(source,bs["source_representation_sha256"])
    _,_,labels,rows,_=lc.validate_inputs(source,parent)
    cfg=parent["spec"]["config"]
    if rows!=registry.read_json(base/"clips.json") or len(rows)*cfg["length"]>MAX_FRAMES:
        raise ValueError("Clip contract or frame budget mismatch")
    track=source.parent/registry.safe_name(parent["spec"]["parent_record_run"])
    inputs=registry.verify_record(track,parent["spec"]["parent_record_sha256"])["inputs"]
    if inputs["split_manifest_sha256"]!=bs["source_split_sha256"]:
        raise ValueError("Source split mismatch")
    code=registry.code_identity()
    model_path=Path(args.model_dir or MODEL_DIR)
    evidence=model_evidence(model_path)
    root=Path(args.root or ROOT/"data"/"ipad"/"_".join(inputs["devices"])).resolve()
    groups=quarantine.load_partition(root,track.parent/registry.safe_name(inputs["quarantine_run"]),
                                     "fit",inputs["split_manifest_sha256"])
    if len(groups)!=inputs["fit_sequences"] or sum(len(p) for _,p in groups)!=inputs["fit_frames"]:
        raise ValueError("Registered fit cohort mismatch")
    ds=VideoClips(groups,cfg["length"],cfg["stride"],rep.SIZE)
    if len(ds)!=parent["spec"]["sampling"]["eligible_windows"]:
        raise ValueError("Source window count mismatch")
    expected=parent["metrics"]["pixel_sha256"]
    if expected!=bs["source_pixel_sha256"] or expected!=bm["pixel_replay_sha256"]:
        raise ValueError("Parent pixel digest mismatch")
    raw=replay_frames(ds,rows,expected)
    if not 1<=args.cpu_threads<=8 or not 1<=args.batch_size<=16:
        raise ValueError("CPU/batch budget exceeded")
    torch.set_num_threads(args.cpu_threads)
    model=load_model(model_path)
    start=time.perf_counter()
    frames,z,error,replay_count=extract(model,raw,args.batch_size)
    elapsed=time.perf_counter()-start
    with np.load(base/"features.npz",allow_pickle=False) as p:
        scores,summary=score_readouts(z,rows,p)
    cm,cov=lc.decompose(z,labels)
    fm,fcov=lc.decompose(frames.reshape(-1,DIM),np.repeat(labels,cfg["length"]))
    spec=dict(kind="fit_only_frozen_image_control",source_baseline_run=base.name,
              source_baseline_sha256=args.record_sha256,source_representation_sha256=bs["source_representation_sha256"],
              source_pixel_sha256=expected,source_split_sha256=bs["source_split_sha256"],model=evidence,
              config=cfg,batch_size=args.batch_size,cpu_threads=args.cpu_threads,
              preprocessing="verified 112 RGB -> bicubic 224 antialias clamp [0,1] -> ImageNet normalize",
              representation="final layer CLS, arithmetic temporal mean float64; frame-order invariant",
              score=bs["score"],reference_modes=bs["reference_modes"],
              code_content_sha256=code["content_sha256"],recorder_git=code["git"],
              threshold=None,comparison_protocol=None)
    metrics=dict(clips=len(rows),decoded_fit_frames=len(raw)*cfg["length"],frame_shape=list(frames.shape),
                 readout_shape=list(z.shape),parameters=sum(p.numel() for p in model.parameters()),
                 replay_frames=replay_count,replay_max_abs_error=error,inference_seconds=elapsed,
                 frames_per_second=(len(raw)*cfg["length"]+replay_count)/max(elapsed,1e-12),
                 score_rows=len(scores),scored_rows=sum(s["status"]=="ok" for s in scores),
                 abstained_rows=sum(s["status"]!="ok" for s in scores),summary=summary,
                 clip_covariance=cm,frame_covariance=fm,pixel_replay_match=True,
                 validation_clips=0,test_clips=0,quarantine_clips=0,training=False,labels_used=False,
                 threshold_selected=False,model_comparison_ready=False,near_review_required=True,
                 scientific_validation="pending",parent_peak_rss_bytes=registry.rss_bytes())
    write_json(out/"experiment.json",spec); write_json(out/"metrics.json",metrics)
    write_json(out/"clips.json",rows); write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")))
    write_json(out/"scores.json",scores)
    np.save(out/"frame_cls.npy",frames,allow_pickle=False); np.save(out/"readouts.npy",z,allow_pickle=False)
    np.savez(out/"covariance.npz",clip_total=cov[0],clip_within=cov[1],clip_between=cov[2],
             frame_total=fcov[0],frame_within=fcov[1],frame_between=fcov[2])
    lines=["# Frozen DINOv2 fit-only control","",f"Clips: {len(rows)}, frames: {metrics['decoded_fit_frames']}",
           f"Clip between trace fraction: {cm['between_trace_fraction']}",
           f"Frame between trace fraction: {fm['between_trace_fraction']}",
           f"Clip effective rank: {cm['total']['effective_rank']}; within: {cm['within']['effective_rank']}",
           "", "| Method | Reference | Device | Scored | Mean | Median |","|---|---|---|---:|---:|---:|"]
    for s in summary:
        lines.append(f"| dinov2 | {s['reference_mode']} | {s['device']} | {s['scored']} | {s['mean']} | {s['median']} |")
    lines+=["","Frame mean is order-invariant, not a temporal predictor. Fit-only; no accuracy claim."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    if registry.code_identity()!=code or model_evidence(model_path)!=evidence or bl.verify_record(base,args.record_sha256)!=prior:
        raise ValueError("Code, model or parent changed")
    record=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
                input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",record)
    return dict(record_sha256=digest(out/"record.json"),input_signature=record["input_signature"],metrics=metrics,
                model_comparison_ready=False,near_review_required=True,scientific_validation="pending")


def verify_record(run,expected,model_dir=MODEL_DIR):
    run=Path(run); registry.checked_sha(expected)
    if digest(run/"record.json")!=expected:
        raise ValueError("DINO record digest mismatch")
    rec=registry.read_json(run/"record.json"); gate=registry.read_json(run/"gate.json")
    if (rec.get("schema")!=SCHEMA or rec.get("version")!=VERSION or rec.get("run_id")!=run.name
        or gate.get("status")!="PASS" or gate.get("version")!=VERSION or gate.get("record_sha256")!=expected
        or gate.get("metrics")!=rec["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=rec["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=rec["spec"] or registry.read_json(run/"metrics.json")!=rec["metrics"]
        or registry.experiment_signature(rec["spec"])!=rec["input_signature"]):
        raise ValueError("DINO artifact mismatch")
    s=rec["spec"]
    parent=bl.verify_record(run.parent/registry.safe_name(s["source_baseline_run"]),s["source_baseline_sha256"])
    if (model_evidence(model_dir)!=s["model"] or any(parent["spec"][k]!=s[k] for k in
         ("source_representation_sha256","source_pixel_sha256","source_split_sha256"))):
        raise ValueError("DINO source identity mismatch")
    return rec


def add_parsers(sub):
    p=sub.add_parser("fetch-dinov2"); p.add_argument("--model-dir")
    p=sub.add_parser("ipad-dinov2"); p.add_argument("--run",required=True); p.add_argument("--record-sha256",required=True)
    p.add_argument("--root"); p.add_argument("--model-dir"); p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--cpu-threads",type=int,default=4)
    p=sub.add_parser("ipad-dinov2-verify"); p.add_argument("--run",required=True)
    p.add_argument("--record-sha256",required=True); p.add_argument("--model-dir")


def execute(args):
    if args.cmd=="fetch-dinov2":
        print(fetch_model(args.model_dir or MODEL_DIR)); return
    out=run_dir(args.cmd); print(f"Artifacts: {out}",flush=True); start=time.perf_counter()
    try:
        if args.cmd=="ipad-dinov2":
            result=analyze(args,out)
        else:
            rec=verify_record(args.run,args.record_sha256,args.model_dir or MODEL_DIR)
            result=dict(verified_run=rec["run_id"],record_sha256=args.record_sha256,
                        input_signature=rec["input_signature"],artifact_integrity=True,model_identity_verified=True,
                        scores_recomputed=False,inference_repeated=False,near_review_required=True,model_comparison_ready=False)
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
