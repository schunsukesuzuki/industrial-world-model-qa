"""Matched view and token sampling ablation with strict baseline replay."""
from __future__ import annotations
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from .core import ROOT,digest,environment,run_dir,write_json
from . import registry,training as tr,sigreg_ablation as ab,sigreg_ecf as ecf
from . import concentration as conc,representation as rep,latent_covariance as lc,pretrained as pt,quarantine
from .video import VideoClips

VERSION="0.5.0.4"
SCHEMA="industrial-qa-view-ablation-v1"
ARMS=("baseline","global_tokens","local_tokens","local_crop")
CHANGES={"baseline":{},"local_crop":{"local_scale":[.20,.6]},
         "local_tokens":{"keep_local":4},"global_tokens":{"keep_global":10}}


def arm_config(parent,tag):
    if parent!=ab.BASE_CONFIG or tag not in ARMS:
        raise ValueError("Expected original fixed configuration and declared arm")
    return dict(parent,**CHANGES[tag])


def token_counts(cfg,length):
    g=(cfg["global_size"]//16)**2
    l=(cfg["local_size"]//16)**2
    if not (1<=cfg["keep_global"]<=g and 1<=cfg["keep_local"]<=l and length>0):
        raise ValueError("Token budget out of range")
    return dict(global_tokens=length*cfg["keep_global"],local_tokens_per_view=length*cfg["keep_local"],
                total_patch_tokens_per_clip=length*(cfg["keep_global"]+cfg["num_locals"]*cfg["keep_local"]))


def check_features(features,expected):
    if len(features)!=3 or len(expected)!=3:
        raise ValueError("Feature replay inventory mismatch")
    for x,y in zip(features,expected):
        if x.shape!=y.shape or not np.allclose(x,y,rtol=1e-6,atol=1e-7):
            raise ValueError("Baseline feature replay mismatch")


def check_rng(before,after,reference_before,reference_after):
    if not torch.equal(before,reference_before) or not torch.equal(after,reference_after):
        raise ValueError("Random stream boundary mismatch")


def analyze(args,out):
    if not args.assume_normal_fit:
        raise ValueError("Explicit --assume-normal-fit required")
    erun=Path(args.run).resolve()
    if erun.parent!=out.resolve().parent:
        raise ValueError("ECF and view ablation runs must be siblings")
    model_dir=Path(args.model_dir or pt.MODEL_DIR)
    er=ecf.verify_record(erun,args.record_sha256,model_dir)
    es,em=er["spec"],er["metrics"]
    if (em["training"] or em["optimizer_steps"]!=0 or not em["upstream_formula_verified"]
        or not em["rng_boundaries_match"] or em["winner_selected"] or em["model_comparison_ready"]
        or not em["near_review_required"] or em["normality_verified"]
        or any(em[k]!=0 for k in ("validation_clips","test_clips","quarantine_clips"))):
        raise ValueError("Expected verified fit-only ECF parent")
    arun=out.parent/registry.safe_name(es["source_ablation_run"])
    ar=ab.verify_record(arun,es["source_ablation_sha256"],model_dir)
    a_s,a_m=ar["spec"],ar["metrics"]
    if (a_s["base_config"]!=ab.BASE_CONFIG or a_s["weights"]!=list(ab.WEIGHTS)
        or not a_m["baseline_replay"] or not a_m["rng_boundaries_match"]
        or a_m["winner_selected"] or a_m["model_comparison_ready"]
        or not a_m["near_review_required"] or a_m["normality_verified"]
        or any(a_m[k]!=0 for k in ("validation_clips","test_clips","quarantine_clips"))):
        raise ValueError("Expected original matched weight ablation")
    crun=out.parent/registry.safe_name(a_s["source_concentration_run"])
    cr=conc.verify_record(crun,a_s["source_concentration_sha256"],model_dir)
    cs=cr["spec"]
    train=out.parent/registry.safe_name(cs["source_training_run"])
    trr=tr.verify_record(train,cs["source_training_sha256"],model_dir)
    ts,tm=trr["spec"],trr["metrics"]
    arm_config(ts["config"],"baseline")
    if (not tm["training"] or not tm["pixel_replay_match"] or tm["normality_verified"]
        or tm["model_comparison_ready"] or not tm["near_review_required"]
        or any(tm[k]!=0 for k in ("validation_clips","test_clips","quarantine_clips"))):
        raise ValueError("Expected original training parent")
    source=out.parent/registry.safe_name(cs["source_representation_run"])
    parent=rep.verify_record(source,cs["source_representation_sha256"])
    r0,f0,labels,rows,rev0=lc.validate_inputs(source,parent)
    pc=parent["spec"]["config"]
    if (len(rows)!=32 or pc["length"]!=8 or ts["initial_encoder_sha256"]!=parent["metrics"]["state_sha256"]
        or any(rows!=registry.read_json(p/"clips.json") for p in (erun,arun,crun,train))):
        raise ValueError("Matched cohort mismatch")
    z0=conc.load_array(crun/"initial_projected.npy",(len(rows),128))
    batches=tr.schedule(rows,16,4,42)
    if any(batches!=registry.read_json(p/"batches.json") for p in (arun,train)):
        raise ValueError("Original schedule mismatch")
    original=ab.read_history(train/"metrics.jsonl")
    ab.check_history(original,batches,.06)
    baseline_arm=next(a for a in a_m["arms"] if a["weight"]==.06)
    expected_states=(tm["final_encoder_sha256"],tm["final_projector_sha256"])
    if expected_states!=(baseline_arm["final_encoder_sha256"],baseline_arm["final_projector_sha256"]):
        raise ValueError("Original baseline state mismatch")
    track=out.parent/registry.safe_name(parent["spec"]["parent_record_run"])
    inputs=registry.verify_record(track,parent["spec"]["parent_record_sha256"])["inputs"]
    if inputs["split_manifest_sha256"]!=ts["source_split_sha256"] or parent["metrics"]["pixel_sha256"]!=ts["source_pixel_sha256"]:
        raise ValueError("Split or pixel mismatch")
    root=Path(args.root or ROOT/"data"/"ipad"/"_".join(inputs["devices"])).resolve()
    groups=quarantine.load_partition(root,out.parent/registry.safe_name(inputs["quarantine_run"]),"fit",inputs["split_manifest_sha256"])
    if len(groups)!=inputs["fit_sequences"] or sum(len(p) for _,p in groups)!=inputs["fit_frames"]:
        raise ValueError("Registered fit cohort mismatch")
    ds=VideoClips(groups,pc["length"],pc["stride"],rep.SIZE)
    if len(ds)!=parent["spec"]["sampling"]["eligible_windows"]:
        raise ValueError("Source window count mismatch")
    raw=pt.replay_frames(ds,rows,ts["source_pixel_sha256"])
    code=registry.code_identity()
    spec=dict(kind="fixed_seed_view_token_screening",source_ecf_run=erun.name,
              source_ecf_sha256=args.record_sha256,source_ablation_sha256=es["source_ablation_sha256"],
              source_concentration_sha256=es["source_concentration_sha256"],source_training_sha256=es["source_training_sha256"],
              source_representation_sha256=es["source_representation_sha256"],source_split_sha256=es["source_split_sha256"],
              source_pixel_sha256=es["source_pixel_sha256"],upstream=ts["upstream"],
              base_config=ts["config"],arms=list(ARMS),changes=CHANGES,
              initial_encoder_sha256=ts["initial_encoder_sha256"],initial_projector_sha256=ts["initial_projector_sha256"],
              code_content_sha256=code["content_sha256"],recorder_git=code["git"],
              primary_endpoints=["encoder within trace retention","encoder between/within trace ratio"],
              normality="assumed, independently unverified",selection_policy="none; single seed descriptive screening")
    write_json(out/"experiment.json",spec);write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")))
    write_json(out/"clips.json",rows);write_json(out/"batches.json",batches)
    old=torch.load(train/"checkpoint.pt",map_location="cpu",weights_only=True)
    old_rng=old["rng_state"].clone();del old
    expected_features=tuple(np.load(train/name,allow_pickle=False) for name in ("readouts.npy","projected.npy","frame_mean.npy"))
    results=[];ref_rng=None
    for tag in ARMS:
        cfg=arm_config(ts["config"],tag)
        print(f"View arm: {tag}",flush=True)
        a,h,states,rb,ra,features=ab.run_arm(.06,cfg,raw,batches,labels,r0,z0,f0,rev0,source,parent,ts,out,tag=tag)
        if tag=="baseline":
            ab.baseline_replay(h,original,states,expected_states)
            check_features(features,expected_features)
            ref_rng=rb.clone()
        check_rng(rb,ra,ref_rng,old_rng)
        a["condition"]=tag;a["changes"]=CHANGES[tag];a["token_counts"]=token_counts(cfg,pc["length"])
        write_json(out/(tag+"_metrics.json"),a)
        results.append(a)
    metrics=dict(arms=results,baseline_replay=True,rng_boundaries_match=True,clips=len(rows),
                 decoded_fit_frames=len(rows)*pc["length"],total_optimizer_steps=64,pixel_replay_match=True,
                 training=True,validation_clips=0,test_clips=0,quarantine_clips=0,normality_verified=False,
                 near_review_required=True,model_comparison_ready=False,scientific_validation="pending",
                 winner_selected=False,parent_peak_rss_bytes=registry.rss_bytes())
    write_json(out/"metrics.json",metrics)
    lines=["# Fixed-seed view / token sampling ablation","","| Condition | Patch tokens/clip | Within retention | Between/within | Within CKA | Normalized reversal ratio |","|---|---:|---:|---:|---:|---:|"]
    for a in results:
        p=a["primary"];t=a["temporal"]["pooled_within"]
        lines.append(f"| {a['condition']} | {a['token_counts']['total_patch_tokens_per_clip']} | {p['within_retention']} | {p['between_within_ratio']} | {p['within_cka']} | {t['normalized_ratio']} |")
    lines+=["","Baseline replay and RNG boundary checks PASS.",
            "One factor per arm; token arms increase compute, not compute-matched. Single seed, fit only; no winner or scientific acceptance."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    if registry.code_identity()!=code or ecf.verify_record(erun,args.record_sha256,model_dir)!=er or tr.load_recipe()[-1]!=ts["upstream"]:
        raise ValueError("Code, upstream or parent changed")
    rec=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
             input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",rec)
    return dict(record_sha256=digest(out/"record.json"),input_signature=rec["input_signature"],metrics=metrics,
                model_comparison_ready=False,near_review_required=True,scientific_validation="pending")


def verify_record(run,expected,model_dir=pt.MODEL_DIR):
    run=Path(run);registry.checked_sha(expected)
    if digest(run/"record.json")!=expected:
        raise ValueError("View ablation record digest mismatch")
    rec=registry.read_json(run/"record.json");gate=registry.read_json(run/"gate.json")
    if (rec.get("schema")!=SCHEMA or rec.get("version")!=VERSION or rec.get("run_id")!=run.name
        or gate.get("status")!="PASS" or gate.get("version")!=VERSION or gate.get("record_sha256")!=expected
        or gate.get("metrics")!=rec["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=rec["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=rec["spec"] or registry.read_json(run/"metrics.json")!=rec["metrics"]
        or registry.experiment_signature(rec["spec"])!=rec["input_signature"]):
        raise ValueError("View ablation artifact mismatch")
    s=rec["spec"]
    p=ecf.verify_record(run.parent/registry.safe_name(s["source_ecf_run"]),s["source_ecf_sha256"],model_dir)
    if any(p["spec"][k]!=s[k] for k in ("source_ablation_sha256","source_concentration_sha256","source_training_sha256",
                                           "source_representation_sha256","source_split_sha256","source_pixel_sha256")):
        raise ValueError("View ablation parent mismatch")
    return rec


def add_parsers(sub):
    p=sub.add_parser("ipad-view-ablation");p.add_argument("--run",required=True);p.add_argument("--record-sha256",required=True)
    p.add_argument("--assume-normal-fit",action="store_true");p.add_argument("--root");p.add_argument("--model-dir")
    p=sub.add_parser("ipad-view-ablation-verify");p.add_argument("--run",required=True)
    p.add_argument("--record-sha256",required=True);p.add_argument("--model-dir")


def execute(args):
    out=run_dir(args.cmd);print(f"Artifacts: {out}",flush=True);start=time.perf_counter()
    try:
        if args.cmd=="ipad-view-ablation":
            result=analyze(args,out)
        else:
            rec=verify_record(args.run,args.record_sha256,args.model_dir or pt.MODEL_DIR)
            result=dict(verified_run=rec["run_id"],record_sha256=args.record_sha256,input_signature=rec["input_signature"],
                        artifact_integrity=True,training_repeated=False,model_comparison_ready=False,near_review_required=True)
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
