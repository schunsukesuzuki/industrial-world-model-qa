"""v1.0.2: matched real-only crop x training horizon ablation."""
from __future__ import annotations
import time
import traceback
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .core import ROOT, digest, environment, run_dir, write_json
from . import registry, representation as rep, training as tr, pretrained as pt
from . import latent_covariance as lc, real_only_training as ro
from . import baselines as bl, quarantine, concentration as conc
from .video import VideoClips

VERSION = "1.0.2"
SCHEMA = "industrial-qa-real-crop-v1"
CROPS = {"original": (.02,.4), "medium": (.2,.6), "wide": (.6,1.)}
HORIZONS = (8,16)
SEEDS = (42,17,73)
ENDPOINTS = ("real_motion_rho","real_trace_retention","real_effective_rank",
             "real_pixel_cka","real_reverse_l2","real_ridge_over_persistence","between_fraction")


def conditions(seeds):
    if tuple(seeds) not in ((42,), SEEDS):
        raise ValueError("Use seed 42 replay or prespecified three-seed protocol")
    return [(seed,tag,steps) for seed in seeds for tag in CROPS for steps in HORIZONS]


def check_prefix(short,long):
    def clean(rows):
        return [{k:v for k,v in row.items() if k!="seconds"} for row in rows]
    if len(short)!=8 or len(long)!=16 or clean(short)!=clean(long[:8]):
        raise ValueError("8/16-step training prefix mismatch")


def check_replay(actual,expected):
    if actual["state_sha256"]!=expected["state_sha256"]:
        raise ValueError("v1.0.1 seed42 Real32 state did not exactly replay")
    for key in ENDPOINTS:
        a,b=actual[key],expected[key]
        if a is None or b is None:
            if a!=b: raise ValueError("Baseline metric missingness differs: "+key)
        elif not np.isclose(a,b,rtol=1e-5,atol=1e-6):
            raise ValueError("Baseline metric replay mismatch: "+key)


def paired_summary(results,seeds):
    """Descriptive paired deltas, not IID confidence intervals."""
    out={}
    for crop in ("medium","wide"):
        for steps in HORIZONS:
            cells={}
            for metric in ENDPOINTS:
                pairs=[]
                for seed in seeds:
                    a=results[f"s{seed}_{crop}_{steps}"][metric]
                    b=results[f"s{seed}_original_{steps}"][metric]
                    pairs.append(None if a is None or b is None else float(a-b))
                valid=[v for v in pairs if v is not None]
                cells[metric]=dict(deltas=pairs,median=float(np.median(valid)) if valid else None,
                                   min=min(valid) if valid else None,max=max(valid) if valid else None)
            out[f"{crop}_{steps}"]=cells
    return out


def analyze(args,out):
    if not args.assume_normal_fit:
        raise ValueError("Explicit --assume-normal-fit required")
    seeds=(42,) if args.replay_only else SEEDS
    plan=conditions(seeds)
    md=Path(args.model_dir or pt.MODEL_DIR)
    v101=Path(args.run).resolve()
    if v101.parent!=out.resolve().parent:
        raise ValueError("Expected sibling artifact runs")
    ro.verify(v101,args.record_sha256,md)
    previous=registry.read_json(v101/"record.json")
    ps=previous["spec"]
    parent=v101.parent/registry.safe_name(ps["source_training_run"])
    old=tr.verify_record(parent,ps["source_training_sha256"],md)
    s=old["spec"]
    cfg=tr.config(SimpleNamespace(steps=16,batch_size=4,seed=42,cpu_threads=4))
    if s["config"]!=cfg or ps["config"]!=cfg:
        raise ValueError("Historical matched recipe differs")
    dino = parent.parent/registry.safe_name(s["source_dino_run"])
    dr = pt.verify_record(dino, s["source_dino_sha256"], md)
    base = dino.parent/registry.safe_name(dr["spec"]["source_baseline_run"])
    br = bl.verify_record(base, s["source_baseline_sha256"])
    source = base.parent/registry.safe_name(br["spec"]["source_representation_run"])
    rr = rep.verify_record(source, s["source_representation_sha256"])
    pc = rr["spec"]["config"]
    _, _, labels, rows, _ = lc.validate_inputs(source, rr)
    if len(rows) != 32 or Counter(labels) != {"R01":16,"S01":16} or pc["length"] != 8 or pc["stride"] != 1:
        raise ValueError("Unexpected historical cohort")
    if rows != registry.read_json(parent/"clips.json"):
        raise ValueError("Historical training cohort mismatch")
    track = source.parent/registry.safe_name(rr["spec"]["parent_record_run"])
    inputs = registry.verify_record(track, rr["spec"]["parent_record_sha256"])["inputs"]
    if inputs["split_manifest_sha256"] != s["source_split_sha256"]:
        raise ValueError("Split mismatch")
    root = Path(args.root or ROOT/"data"/"ipad"/"_".join(inputs["devices"])).resolve()
    groups = quarantine.load_partition(root, track.parent/registry.safe_name(inputs["quarantine_run"]),
                                       "fit", inputs["split_manifest_sha256"])
    if len(groups) != inputs["fit_sequences"] or sum(len(p) for _,p in groups) != inputs["fit_frames"]:
        raise ValueError("Registered fit inventory mismatch")
    ds = VideoClips(groups, 8, 1, rep.SIZE)
    raw = pt.replay_frames(ds, rows, s["source_pixel_sha256"])
    realrows = [r for r in rows if r["device"] == "R01"]
    expanded = registry.read_json(v101/"real32_clips.json")
    if expanded!=ro.expanded_rows(ds,realrows):
        raise ValueError("Frozen Real32 selection differs")
    raw16, sha16 = ro.decode_rows(ds, realrows)
    raw32, sha32 = ro.decode_rows(ds, expanded)
    if not np.array_equal(raw16, raw[np.asarray(labels)=="R01"]) or not np.array_equal(raw32[:16], raw16):
        raise ValueError("Matched real pixels changed")
    if (rows!=registry.read_json(v101/"evaluation_clips.json") or
        realrows!=registry.read_json(v101/"real16_clips.json") or
        sha16!=ps["real16_pixel_sha256"] or sha32!=ps["real32_pixel_sha256"] or
        ps["source_split_sha256"]!=s["source_split_sha256"] or
        ps["source_pixel_sha256"]!=s["source_pixel_sha256"]):
        raise ValueError("v1.0.1 cohort lineage mismatch")
    if len(expanded)!=32 or len({r["sequence"] for r in expanded})!=27:
        raise ValueError("Expected 32 clips from 27 videos")
    proxies=[bl.pixel_motion(x) for x in raw]
    pixel=np.stack([p for p,m in proxies]); motion=np.stack([m for p,m in proxies])
    code=registry.code_identity()
    torch.set_num_threads(4)
    Encoder,Projector,ViewBuilder,SIGReg,up=tr.load_recipe()
    if up!=s["upstream"] or up!=ps["upstream"]:
        raise ValueError("Upstream recipe changed")
    def initial(seed):
        # Keep weights identical across seeds; vary only data order and training RNG.
        torch.manual_seed(42)
        enc=rep.make_encoder(Encoder,8,pc["seed"]).requires_grad_(True)
        enc.load_state_dict(torch.load(source/"checkpoint.pt",map_location="cpu",weights_only=True)["encoder"],strict=True)
        proj=Projector(rep.DIM,hidden_dim=1024,output_dim=128)
        if rep.state_hash(enc)!=s["initial_encoder_sha256"] or rep.state_hash(proj)!=s["initial_projector_sha256"]:
            raise ValueError("Initial weights differ")
        if seed!=42:
            torch.manual_seed(seed)
        return enc,proj
    spec=dict(source_real_only_run=v101.name,source_real_only_sha256=args.record_sha256,
              source_training_sha256=ps["source_training_sha256"],source_split_sha256=ps["source_split_sha256"],
              source_pixel_sha256=ps["source_pixel_sha256"],real32_pixel_sha256=sha32,
              base_config=cfg,crops={k:list(v) for k,v in CROPS.items()},seeds=list(seeds),steps=list(HORIZONS),
              primary_endpoint="paired R01 motion rho at 16 steps versus original crop",
              scope="fit-only exploratory; no independent encoder holdout",
              code_content_sha256=code["content_sha256"],upstream=up)
    write_json(out/"experiment.json",spec); write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")))
    write_json(out/"evaluation_clips.json",rows); write_json(out/"real32_clips.json",expanded)
    ref=previous["metrics"]["conditions"]["random_vit"]["real_trace"]
    results={}; histories={}
    for seed,crop,steps in plan:
        tag=f"s{seed}_{crop}_{steps}"
        armcfg=dict(cfg,steps=steps,seed=seed,local_scale=list(CROPS[crop]))
        batches=ro.real_schedule(expanded,steps,seed)
        if seed==42 and batches!=registry.read_json(v101/"real32_batches.json")[:steps]:
            raise ValueError("Historical batch schedule differs")
        write_json(out/(tag+"_batches.json"),batches)
        enc,proj=initial(seed)
        views=ViewBuilder(num_local=4,global_size=112,local_size=48,
                          global_scale=(.8,1.),local_scale=CROPS[crop])
        sigreg=SIGReg()
        t=time.perf_counter()
        opt,history=tr.train(enc,proj,views,sigreg,raw32,batches,armcfg,out)
        seconds=time.perf_counter()-t
        (out/"metrics.jsonl").rename(out/(tag+"_history.jsonl"))
        if len(history)!=steps or [h["clip_row_indices"] for h in history]!=batches:
            raise ValueError("Training schedule mismatch")
        histories[tag]=history
        if steps==16:
            check_prefix(histories[f"s{seed}_{crop}_8"],history)
        state=rep.state_hash(enc); pstate=rep.state_hash(proj)
        if state==s["initial_encoder_sha256"] or pstate==s["initial_projector_sha256"]:
            raise ValueError("Training did not update weights")
        ckpt=out/(tag+"_checkpoint.pt")
        payload=dict(encoder=enc.state_dict(),projector=proj.state_dict(),optimizer=opt.state_dict(),
                     rng_state=torch.get_rng_state(),config=armcfg,upstream=up)
        torch.save(payload,ckpt)
        restored=torch.load(ckpt,map_location="cpu",weights_only=True)
        if not tr.equal_state(payload,restored):
            raise ValueError("Checkpoint readback mismatch")
        enc.load_state_dict(restored["encoder"],strict=True); proj.load_state_dict(restored["projector"],strict=True)
        if rep.state_hash(enc)!=state or rep.state_hash(proj)!=pstate:
            raise ValueError("Restored state mismatch")
        metrics,r,f,scores=ro.evaluate(enc,raw,rows,motion,pixel)
        metrics.update(real_trace_retention=conc.ratio(metrics["real_trace"],ref),
                       state_sha256=state,projector_sha256=pstate,checkpoint_sha256=digest(ckpt),
                       training_seconds=seconds,steps=steps,seed=seed,crop=crop,real_draws=steps*4,
                       synthetic_draws=0,first_loss=history[0]["loss"],last_loss=history[-1]["loss"])
        if tag=="s42_original_16":
            check_replay(metrics,previous["metrics"]["conditions"]["real32"])
            with np.load(v101/"real32_features.npz",allow_pickle=False) as a:
                if not np.allclose(r,a["readouts"],rtol=1e-5,atol=1e-5) or not np.allclose(f,a["frame_mean"],rtol=1e-5,atol=1e-5):
                    raise ValueError("Historical feature replay mismatch")
        np.savez(out/(tag+"_features.npz"),readouts=r,frame_mean=f)
        write_json(out/(tag+"_forecast.json"),scores)
        results[tag]=metrics
        print(tag,metrics["real_motion_rho"],flush=True)
    paired=paired_summary(results,seeds)
    metrics=dict(conditions=results,paired_crop_deltas=paired,baseline_replay=True,prefix_replay=True,
                 training_clips=32,training_videos=27,primary_real_evaluation_clips=16,
                 validation_clips=0,test_clips=0,quarantine_clips=0,normality_verified=False,
                 near_review_required=True,scientific_validation="pending",winner_selected=False)
    write_json(out/"metrics.json",metrics)
    lines=["# v1.0.2 Real32 crop and training horizon ablation","",
           "| Seed | Crop | Steps | R01 trace retention | R01 rank | R01 motion rho | Pixel CKA | Reverse L2 | Ridge/persistence | Between fraction |",
           "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in results.values():
        lines.append("| "+" | ".join(str(a[k]) for k in ("seed","crop","steps","real_trace_retention","real_effective_rank",
            "real_motion_rho","real_pixel_cka","real_reverse_l2","real_ridge_over_persistence","between_fraction"))+" |")
    lines+=["","## Paired crop minus original (median across seeds)","",
            "| Crop / steps | Motion rho delta | Trace retention delta | Ridge/persistence delta |",
            "|---|---:|---:|---:|"]
    for tag,a in paired.items():
        lines.append("| "+" | ".join([tag]+[str(a[k]["median"]) for k in ("real_motion_rho","real_trace_retention","real_ridge_over_persistence")])+" |")
    lines+=["","Historical Real32 seed42 state and features replay PASS; 8-step prefixes match 16-step histories.",
            "All arms use identical initial weights, real clips and fixed token/crop output sizes. Seeds vary order and RNG.",
            "Identical seed does not guarantee identical random draws across crop geometries; this is the full crop policy effect.",
            "Larger crop does not guarantee physical state preservation. Motion proxy is not physical-state ground truth.",
            "Common fit-exposed R01 evaluation; paired seed deltas are descriptive, not independent data or confidence intervals.",
            "No validation/test decoding, no automatic winner or scientific acceptance."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    if registry.code_identity()!=code or tr.load_recipe()[-1]!=up:
        raise ValueError("Code or upstream changed")
    ro.verify(v101,args.record_sha256,md)
    rec=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
             input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",rec)
    return dict(record_sha256=digest(out/"record.json"),metrics=metrics)


def verify(run,expected,md):
    run=Path(run); registry.checked_sha(expected)
    if digest(run/"record.json")!=expected:
        raise ValueError("Record digest mismatch")
    rec=registry.read_json(run/"record.json"); gate=registry.read_json(run/"gate.json")
    if (rec["schema"]!=SCHEMA or rec["version"]!=VERSION or rec["run_id"]!=run.name
        or gate["status"]!="PASS" or gate["version"]!=VERSION or gate["record_sha256"]!=expected
        or gate["metrics"]!=rec["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=rec["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=rec["spec"] or registry.read_json(run/"metrics.json")!=rec["metrics"]
        or registry.experiment_signature(rec["spec"])!=rec["input_signature"]):
        raise ValueError("Artifact mismatch")
    s=rec["spec"]
    ro.verify(run.parent/registry.safe_name(s["source_real_only_run"]),s["source_real_only_sha256"],md)
    return dict(record_sha256=expected,verified_run=run.name,artifact_integrity=True,training_repeated=False)


def add_parsers(sub):
    p=sub.add_parser("ipad-real-crop")
    p.add_argument("--run",required=True); p.add_argument("--record-sha256",required=True)
    p.add_argument("--assume-normal-fit",action="store_true")
    p.add_argument("--replay-only",action="store_true",help="Six arms at seed42; default is 18 arms across 3 seeds")
    p.add_argument("--root"); p.add_argument("--model-dir")
    p=sub.add_parser("ipad-real-crop-verify")
    p.add_argument("--run",required=True); p.add_argument("--record-sha256",required=True)
    p.add_argument("--model-dir")


def execute(args):
    out=run_dir(args.cmd); print(f"Artifacts: {out}",flush=True)
    t=time.perf_counter()
    try:
        result=analyze(args,out) if args.cmd=="ipad-real-crop" else verify(args.run,args.record_sha256,args.model_dir or pt.MODEL_DIR)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-t,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
