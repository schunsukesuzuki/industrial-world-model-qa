"""Matched SIGReg weight screening; only lambda varies across four arms."""
from __future__ import annotations
import json
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from .core import ROOT, digest, environment, run_dir, write_json
from . import training as tr, concentration as conc, pretrained as pt, baselines as bl
from . import registry, representation as rep, latent_covariance as lc, quarantine
from .video import VideoClips

VERSION="0.5.0.2"
SCHEMA="industrial-qa-sigreg-ablation-v1"
WEIGHTS=(.06,0.,.18,.6)  # baseline first; fixed, no automatic selection
BASE_CONFIG=dict(steps=16,batch_size=4,seed=42,cpu_threads=4,global_size=112,local_size=48,
                 num_locals=4,keep_global=5,keep_local=1,sigreg_weight=.06,lr=1e-4,weight_decay=.04)


def arm_config(parent,weight):
    if parent!=BASE_CONFIG or weight not in WEIGHTS:
        raise ValueError("Expected original fixed screening configuration")
    return dict(parent,sigreg_weight=weight)


def read_history(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_history(history,batches,weight):
    if len(history)!=len(batches):
        raise ValueError("History length mismatch")
    for i,(row,batch) in enumerate(zip(history,batches),1):
        if row["step"]!=i or row["clip_row_indices"]!=batch:
            raise ValueError("Batch schedule mismatch")
        values=[row[k] for k in ("loss","invariance","sigreg","grad_norm","seconds")]
        if not np.isfinite(values).all() or min(values)<0 or row["grad_norm"]<=0:
            raise ValueError("Invalid training history")
        if not np.isclose(row["loss"],row["invariance"]+weight*row["sigreg"],rtol=1e-6,atol=1e-8):
            raise ValueError("Loss identity mismatch")


def baseline_replay(history,original,states,expected):
    if states!=expected or len(history)!=len(original):
        raise ValueError("Baseline state replay mismatch")
    for a,b in zip(history,original):
        if a["step"]!=b["step"] or a["clip_row_indices"]!=b["clip_row_indices"]:
            raise ValueError("Baseline schedule replay mismatch")
        if not np.allclose([a[k] for k in ("loss","invariance","sigreg","grad_norm")],
                           [b[k] for k in ("loss","invariance","sigreg","grad_norm")],rtol=1e-6,atol=1e-8):
            raise ValueError("Baseline numerical replay mismatch")


def endpoints(a):
    w=a["after"]["trace"]["within"]; b=a["after"]["trace"]["between"]
    return dict(within_retention=a["trace_ratio"]["within"],between_within_ratio=conc.ratio(b,w),
                between_trace_fraction=a["after"]["between_trace_fraction"],within_cka=a["cka_within"])


def run_arm(weight,cfg,raw,batches,labels,r0,z0,f0,rev0,source,parent,ts,out,*,tag=None):
    # Match v0.5.0 initialization order, even for the zero-weight control.
    torch.set_num_threads(cfg["cpu_threads"])
    torch.manual_seed(cfg["seed"])
    Encoder,Projector,ViewBuilder,SIGReg,up=tr.load_recipe()
    if up!=ts["upstream"]:
        raise ValueError("Upstream recipe mismatch")
    pc=parent["spec"]["config"]
    enc=rep.make_encoder(Encoder,pc["length"],pc["seed"]).requires_grad_(True)
    saved=torch.load(source/"checkpoint.pt",map_location="cpu",weights_only=True)
    enc.load_state_dict(saved["encoder"],strict=True)
    proj=Projector(rep.DIM,hidden_dim=1024,output_dim=128)
    initial=(rep.state_hash(enc),rep.state_hash(proj))
    if initial!=(ts["initial_encoder_sha256"],ts["initial_projector_sha256"]):
        raise ValueError("Initial state mismatch")
    views=ViewBuilder(num_local=cfg["num_locals"],global_size=112,local_size=48,
                      global_scale=(.8,1.),local_scale=tuple(cfg.get('local_scale',(.02,.4))))
    sigreg=SIGReg()
    rng_before=torch.get_rng_state().clone()
    tag=tag or "lambda_"+str(int(round(weight*100))).zfill(3)
    temp=out/(tag+"_work"); temp.mkdir()
    start=time.perf_counter()
    opt,history=tr.train(enc,proj,views,sigreg,raw,batches,cfg,temp)
    seconds=time.perf_counter()-start
    rng_after=torch.get_rng_state().clone()
    check_history(history,batches,weight)
    (temp/"metrics.jsonl").rename(out/(tag+"_history.jsonl")); temp.rmdir()
    states=(rep.state_hash(enc),rep.state_hash(proj))
    if any(a==b for a,b in zip(initial,states)):
        raise ValueError("Parameter update missing")
    diag,r,z,f=tr.fit_diagnostics(enc,proj,raw,labels,cfg["batch_size"])
    readout=conc.compare(r0,r,labels)
    projector=conc.compare(z0,z,labels)
    frame=conc.compare(f0,f.reshape(-1,rep.DIM),np.repeat(labels,raw.shape[1]))
    la=np.asarray(labels); initial_by={d:float(rev0[la==d].mean()) for d in sorted(set(labels))}
    temporal=conc.temporal(readout["before"],readout["after"],float(rev0.mean()),
                           diag["reverse_readout_l2_mean"],initial_by,diag["reversal_by_device"])
    ckpt=out/(tag+"_checkpoint.pt")
    payload=dict(encoder=enc.state_dict(),projector=proj.state_dict(),optimizer=opt.state_dict(),
                 rng_state=rng_after,config=cfg,upstream=up,initial_encoder_sha256=initial[0],
                 initial_projector_sha256=initial[1],final_encoder_sha256=states[0],final_projector_sha256=states[1])
    torch.save(payload,ckpt)
    restored=torch.load(ckpt,map_location="cpu",weights_only=True)
    if not tr.equal_state(payload,restored):
        raise ValueError("Checkpoint readback mismatch")
    enc.load_state_dict(restored["encoder"],strict=True); proj.load_state_dict(restored["projector"],strict=True)
    if (rep.state_hash(enc),rep.state_hash(proj))!=states:
        raise ValueError("Checkpoint state mismatch")
    with torch.inference_mode():
        rr,_=rep.encode(enc,rep.normalize(torch.from_numpy(raw[:cfg["batch_size"]])))
        zz=proj(rr)
    if not np.allclose(rr.numpy(),r[:len(rr)],atol=1e-5,rtol=1e-5) or not np.allclose(zz.numpy(),z[:len(zz)],atol=1e-5,rtol=1e-5):
        raise ValueError("Checkpoint forward replay mismatch")
    np.savez(out/(tag+"_features.npz"),readouts=r,projected=z,frame_mean=f)
    result=dict(weight=weight,tag=tag,config=cfg,steps=len(history),training_seconds=seconds,
                initial_encoder_sha256=initial[0],initial_projector_sha256=initial[1],
                final_encoder_sha256=states[0],final_projector_sha256=states[1],
                checkpoint_sha256=digest(ckpt),checkpoint_readback=True,
                first_loss=history[0]["loss"],last_loss=history[-1]["loss"],
                first_invariance=history[0]["invariance"],last_invariance=history[-1]["invariance"],
                first_sigreg=history[0]["sigreg"],last_sigreg=history[-1]["sigreg"],
                primary=endpoints(readout),readout=readout,projector=projector,frame_mean=frame,temporal=temporal,
                replay_max_abs_readout=float(np.max(np.abs(rr.numpy()-r[:len(rr)]))),
                replay_max_abs_projected=float(np.max(np.abs(zz.numpy()-z[:len(zz)]))))
    write_json(out/(tag+"_metrics.json"),result)
    return result,history,states,rng_before,rng_after,(r,z,f)


def analyze(args,out):
    if not args.assume_normal_fit:
        raise ValueError("Explicit --assume-normal-fit required")
    source_conc=Path(args.run).resolve()
    if source_conc.parent!=out.resolve().parent:
        raise ValueError("Concentration and ablation runs must be siblings")
    model_dir=Path(args.model_dir or pt.MODEL_DIR)
    cr=conc.verify_record(source_conc,args.record_sha256,model_dir)
    cs,cm=cr["spec"],cr["metrics"]
    if (cs["projector_replay"] is not True or cm["projector"]["initial_status"]!="identity_verified_reconstruction"
        or cm["model_comparison_ready"] is not False or cm["near_review_required"] is not True
        or any(cm[k]!=0 for k in ("validation_clips","test_clips","quarantine_clips"))):
        raise ValueError("Expected verified fit-only concentration parent")
    train=out.parent/registry.safe_name(cs["source_training_run"])
    trr=tr.verify_record(train,cs["source_training_sha256"],model_dir)
    ts,tm=trr["spec"],trr["metrics"]
    arm_config(ts["config"],.06)
    if (tm["normality_verified"] is not False or tm["pixel_replay_match"] is not True
        or tm["training"] is not True or tm["near_review_required"] is not True
        or tm["model_comparison_ready"] is not False
        or any(tm[k]!=0 for k in ("validation_clips","test_clips","quarantine_clips"))):
        raise ValueError("Expected original fit-only training")
    source=out.parent/registry.safe_name(cs["source_representation_run"])
    parent=rep.verify_record(source,cs["source_representation_sha256"])
    r0,f0,labels,rows,rev0=lc.validate_inputs(source,parent)
    pc=parent["spec"]["config"]
    if (len(rows)!=32 or pc["length"]!=8 or rows!=registry.read_json(train/"clips.json")
        or rows!=registry.read_json(source_conc/"clips.json")
        or ts["initial_encoder_sha256"]!=parent["metrics"]["state_sha256"]):
        raise ValueError("Matched cohort mismatch")
    z0=conc.load_array(source_conc/"initial_projected.npy",(len(rows),128))
    batches=tr.schedule(rows,16,4,42)
    if batches!=registry.read_json(train/"batches.json"):
        raise ValueError("Original batch schedule mismatch")
    original=read_history(train/"metrics.jsonl"); check_history(original,batches,.06)
    track=out.parent/registry.safe_name(parent["spec"]["parent_record_run"])
    inputs=registry.verify_record(track,parent["spec"]["parent_record_sha256"])["inputs"]
    if inputs["split_manifest_sha256"]!=ts["source_split_sha256"] or parent["metrics"]["pixel_sha256"]!=ts["source_pixel_sha256"]:
        raise ValueError("Split or pixel identity mismatch")
    root=Path(args.root or ROOT/"data"/"ipad"/"_".join(inputs["devices"])).resolve()
    groups=quarantine.load_partition(root,out.parent/registry.safe_name(inputs["quarantine_run"]),
                                     "fit",inputs["split_manifest_sha256"])
    if len(groups)!=inputs["fit_sequences"] or sum(len(p) for _,p in groups)!=inputs["fit_frames"]:
        raise ValueError("Registered fit cohort mismatch")
    ds=VideoClips(groups,pc["length"],pc["stride"],rep.SIZE)
    if len(ds)!=parent["spec"]["sampling"]["eligible_windows"]:
        raise ValueError("Source window count mismatch")
    raw=pt.replay_frames(ds,rows,ts["source_pixel_sha256"])
    code=registry.code_identity()
    spec=dict(kind="fixed_seed_sigreg_weight_screening",source_concentration_run=source_conc.name,
              source_concentration_sha256=args.record_sha256,source_training_sha256=cs["source_training_sha256"],
              source_representation_sha256=cs["source_representation_sha256"],
              source_split_sha256=ts["source_split_sha256"],source_pixel_sha256=ts["source_pixel_sha256"],
              weights=list(WEIGHTS),base_config=ts["config"],upstream=ts["upstream"],
              initial_encoder_sha256=ts["initial_encoder_sha256"],initial_projector_sha256=ts["initial_projector_sha256"],
              code_content_sha256=code["content_sha256"],recorder_git=code["git"],
              primary_endpoints=["encoder within trace retention","encoder between/within trace ratio"],
              normality="assumed, independently unverified",selection_policy="none; single seed descriptive screening")
    write_json(out/"experiment.json",spec); write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")))
    write_json(out/"clips.json",rows); write_json(out/"batches.json",batches)
    old=torch.load(train/"checkpoint.pt",map_location="cpu",weights_only=True)
    old_rng=old["rng_state"].clone(); del old
    expected_states=(tm["final_encoder_sha256"],tm["final_projector_sha256"])
    arms=[]; ref_rng=None
    for weight in WEIGHTS:
        print(f"SIGReg weight: {weight}",flush=True)
        a,h,states,rb,ra,features=run_arm(weight,arm_config(ts["config"],weight),raw,batches,labels,r0,z0,f0,rev0,source,parent,ts,out)
        if weight==.06:
            baseline_replay(h,original,states,expected_states)
            for x,name in zip(features,("readouts.npy","projected.npy","frame_mean.npy")):
                if not np.allclose(x,np.load(train/name,allow_pickle=False),rtol=1e-6,atol=1e-7):
                    raise ValueError("Baseline feature replay mismatch")
            ref_rng=rb.clone()
        if not torch.equal(rb,ref_rng) or not torch.equal(ra,old_rng):
            raise ValueError("Random stream boundary mismatch")
        arms.append(a)
    metrics=dict(arms=arms,baseline_replay=True,rng_boundaries_match=True,
                 clips=len(rows),decoded_fit_frames=len(rows)*pc["length"],total_optimizer_steps=64,
                 pixel_replay_match=True,training=True,validation_clips=0,test_clips=0,quarantine_clips=0,
                 normality_verified=False,near_review_required=True,model_comparison_ready=False,
                 scientific_validation="pending",winner_selected=False,parent_peak_rss_bytes=registry.rss_bytes())
    write_json(out/"metrics.json",metrics)
    lines=["# Fixed-seed SIGReg weight screening","","| Weight | Within retention | Between/within | Within CKA | Normalized reversal ratio |","|---:|---:|---:|---:|---:|"]
    for a in arms:
        p=a["primary"]; t=a["temporal"]["pooled_within"]
        lines.append(f"| {a['weight']} | {p['within_retention']} | {p['between_within_ratio']} | {p['within_cka']} | {t['normalized_ratio']} |")
    lines+=["","Baseline state, history, features and RNG boundary replay PASS.",
            "Single seed, fit only. No winner or scientific acceptance. Raw total losses across weights not comparable."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    if registry.code_identity()!=code or conc.verify_record(source_conc,args.record_sha256,model_dir)!=cr or tr.load_recipe()[-1]!=ts["upstream"]:
        raise ValueError("Code, upstream or parent changed")
    rec=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
             input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",rec)
    return dict(record_sha256=digest(out/"record.json"),input_signature=rec["input_signature"],metrics=metrics,
                model_comparison_ready=False,near_review_required=True,scientific_validation="pending")


def verify_record(run,expected,model_dir=pt.MODEL_DIR):
    run=Path(run); registry.checked_sha(expected)
    if digest(run/"record.json")!=expected:
        raise ValueError("Ablation record digest mismatch")
    rec=registry.read_json(run/"record.json"); gate=registry.read_json(run/"gate.json")
    if (rec.get("schema")!=SCHEMA or rec.get("version")!=VERSION or rec.get("run_id")!=run.name
        or gate.get("status")!="PASS" or gate.get("version")!=VERSION or gate.get("record_sha256")!=expected
        or gate.get("metrics")!=rec["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=rec["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=rec["spec"] or registry.read_json(run/"metrics.json")!=rec["metrics"]
        or registry.experiment_signature(rec["spec"])!=rec["input_signature"]):
        raise ValueError("Ablation artifact mismatch")
    s=rec["spec"]
    p=conc.verify_record(run.parent/registry.safe_name(s["source_concentration_run"]),s["source_concentration_sha256"],model_dir)
    if any(p["spec"][k]!=s[k] for k in ("source_training_sha256","source_representation_sha256","source_split_sha256","source_pixel_sha256")):
        raise ValueError("Ablation parent mismatch")
    return rec


def add_parsers(sub):
    p=sub.add_parser("ipad-sigreg-ablation"); p.add_argument("--run",required=True); p.add_argument("--record-sha256",required=True)
    p.add_argument("--assume-normal-fit",action="store_true"); p.add_argument("--root"); p.add_argument("--model-dir")
    p=sub.add_parser("ipad-sigreg-ablation-verify"); p.add_argument("--run",required=True)
    p.add_argument("--record-sha256",required=True); p.add_argument("--model-dir")


def execute(args):
    out=run_dir(args.cmd); print(f"Artifacts: {out}",flush=True); start=time.perf_counter()
    try:
        if args.cmd=="ipad-sigreg-ablation":
            result=analyze(args,out)
        else:
            rec=verify_record(args.run,args.record_sha256,args.model_dir or pt.MODEL_DIR)
            result=dict(verified_run=rec["run_id"],record_sha256=args.record_sha256,
                        input_signature=rec["input_signature"],artifact_integrity=True,training_repeated=False,
                        model_comparison_ready=False,near_review_required=True)
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
