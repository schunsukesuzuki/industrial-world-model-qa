"""v1.0.1: real-only encoder training, matched fit-only exploratory comparison."""
from __future__ import annotations
import hashlib
import time
import traceback
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .core import ROOT, digest, environment, run_dir, write_json
from . import registry, representation as rep, training as tr, pretrained as pt
from . import latent_covariance as lc, latent_prediction as lp, assessment as ass
from . import baselines as bl, quarantine, concentration as conc
from .video import VideoClips

VERSION = "1.0.1"
SCHEMA = "industrial-qa-real-only-v1"


def row_at(ds, index):
    key, start, positions, _ = ds.locate(index)
    if key[:2] != ("R01", "train"):
        raise ValueError("Expected real fit video")
    return dict(index=int(index), device=key[0], sequence=key[2],
                partition="fit", start=start, positions=list(positions))


def expanded_rows(ds, original, seed=42):
    """Preserve original 16 real clips; cover 27 videos then add five disjoint windows."""
    if len(original) != 16 or len({r["sequence"] for r in original}) != 16:
        raise ValueError("Expected 16 original real videos")
    groups = {}
    start = 0
    for (key, _), end in zip(ds.groups, ds.ends):
        if key[0] == "R01":
            groups[key[2]] = (start, end)
        start = end
    if len(groups) != 27:
        raise ValueError("Expected 27 eligible real fit videos")
    rows = [dict(r) for r in original]
    used = {}
    for r in rows:
        if r != row_at(ds, r["index"]):
            raise ValueError("Original real clip identity mismatch")
        used[r["sequence"]] = set(r["positions"])
    rng = np.random.default_rng(seed)
    def add(seq):
        a, b = groups[seq]
        for idx in rng.permutation(np.arange(a, b)):
            r = row_at(ds, int(idx))
            if not (used.get(seq, set()) & set(r["positions"])):
                rows.append(r)
                used.setdefault(seq, set()).update(r["positions"])
                return True
        return False
    for seq in sorted(groups):
        if seq not in used and not add(seq):
            raise ValueError("Cannot cover real video")
    for seq in rng.permutation(sorted(groups)):
        if len(rows) == 32:
            break
        add(str(seq))
    if len(rows) != 32:
        raise ValueError("Insufficient disjoint real windows")
    return rows


def real_schedule(rows, steps, seed):
    if len(rows) not in (16, 32) or steps not in (8, 16):
        raise ValueError("Unexpected experiment budget")
    if any(r["device"] != "R01" or r["partition"] != "fit" for r in rows):
        raise ValueError("Real-only training requires R01 fit clips")
    if len({r["index"] for r in rows}) != len(rows):
        raise ValueError("Duplicate training clip")
    seen = {}
    for r in rows:
        p = set(r["positions"])
        if seen.get(r["sequence"], set()) & p:
            raise ValueError("Overlapping clips within video")
        seen.setdefault(r["sequence"], set()).update(p)
    rng = np.random.default_rng(seed)
    result = []
    while len(result) < steps:
        order = rng.permutation(len(rows)).tolist()
        result.extend(order[i:i+4] for i in range(0, len(order), 4))
    return result[:steps]


def decode_rows(ds, rows):
    h = hashlib.sha256()
    clips = []
    for row in rows:
        if row_at(ds, row["index"]) != row:
            raise ValueError("Real clip metadata mismatch")
        x = ds[row["index"]]["clip"].contiguous().numpy()
        h.update(str(row["index"]).encode()+b":")
        h.update(x.tobytes())
        h.update(b"\n")
        clips.append(x)
    return np.stack(clips), h.hexdigest()


def evaluate(enc, raw, rows, motion, pixel):
    """Same original 32 observations for all arms; primary metrics on original R01."""
    enc.eval().requires_grad_(False)
    labels = [r["device"] for r in rows]
    keep = np.asarray(labels) == "R01"
    state = rep.state_hash(enc)
    readouts, frames, reverse = [], [], []
    with torch.inference_mode():
        for i in range(0, len(raw), 4):
            x = rep.normalize(torch.from_numpy(raw[i:i+4]))
            r, p = rep.encode(enc, x)
            rr, _ = rep.encode(enc, x.flip(1))
            readouts.append(r.numpy())
            frames.append(p.mean(dim=2).numpy())
            reverse.extend(torch.linalg.vector_norm(r-rr, dim=1).tolist())
    r, f = np.concatenate(readouts), np.concatenate(frames)
    covariance, _ = lc.decompose(r, labels)
    real = r[keep].astype(np.float64)
    diag = rep.diagnostics(real)
    z, audit = lp.causal_features(enc, raw[keep], f[keep])
    realrows = [row for row in rows if row["device"] == "R01"]
    scores = lp.forecast(z, realrows)
    summary = lp.summarize(scores)["R01"]
    e = {m: float(np.mean([s["errors"][m] for s in scores])) for m in lp.METHODS}
    if rep.state_hash(enc) != state:
        raise ValueError("Evaluation changed encoder")
    metrics = dict(real_trace=float(sum(diag["covariance_eigenvalues"])),
                   real_effective_rank=diag["effective_rank"],
                   real_motion_rho=ass.motion_proxy(r, motion, labels)["R01"]["spearman"],
                   real_pixel_cka=conc.linear_cka(real-real.mean(axis=0),
                       pixel[keep]-pixel[keep].mean(axis=0)),
                   real_reverse_l2=float(np.mean(np.asarray(reverse)[keep])),
                   between_fraction=covariance["between_trace_fraction"],
                   real_forecast_errors=e, real_ridge_over_persistence=conc.ratio(e["ridge"],e["persistence"]),
                   forecast_by_horizon=summary, causal_prefix_audit=audit)
    return metrics, r, f, scores


def analyze(args, out):
    if not args.assume_normal_fit:
        raise ValueError("Explicit --assume-normal-fit required")
    parent = Path(args.run).resolve()
    if parent.parent != out.resolve().parent:
        raise ValueError("Expected sibling artifact runs")
    md = Path(args.model_dir or pt.MODEL_DIR)
    old = tr.verify_record(parent, args.record_sha256, md)
    s = old["spec"]
    cfg = tr.config(SimpleNamespace(steps=16, batch_size=4, seed=42, cpu_threads=4))
    if s["config"] != cfg:
        raise ValueError("Expected historical matched training recipe")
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
    expanded = expanded_rows(ds, realrows)
    raw16, sha16 = decode_rows(ds, realrows)
    raw32, sha32 = decode_rows(ds, expanded)
    if not np.array_equal(raw16, raw[np.asarray(labels)=="R01"]) or not np.array_equal(raw32[:16], raw16):
        raise ValueError("Matched real pixels changed")
    proxies = [bl.pixel_motion(x) for x in raw]
    pixel = np.stack([p for p,m in proxies])
    motion = np.stack([m for p,m in proxies])
    code = registry.code_identity()
    torch.set_num_threads(4)
    Encoder, Projector, ViewBuilder, SIGReg, up = tr.load_recipe()
    if up != s["upstream"]:
        raise ValueError("Upstream recipe changed")
    def initial():
        torch.manual_seed(42)
        enc = rep.make_encoder(Encoder, 8, pc["seed"]).requires_grad_(True)
        enc.load_state_dict(torch.load(source/"checkpoint.pt",map_location="cpu",weights_only=True)["encoder"],strict=True)
        proj = Projector(rep.DIM,hidden_dim=1024,output_dim=128)
        if rep.state_hash(enc)!=s["initial_encoder_sha256"] or rep.state_hash(proj)!=s["initial_projector_sha256"]:
            raise ValueError("Historical initial weights differ")
        return enc,proj
    spec = dict(source_training_run=parent.name,source_training_sha256=args.record_sha256,
                source_split_sha256=s["source_split_sha256"],source_pixel_sha256=s["source_pixel_sha256"],
                real16_pixel_sha256=sha16,real32_pixel_sha256=sha32,config=cfg,upstream=up,
                code_content_sha256=code["content_sha256"],scope="fit-only exploratory; no independent encoder holdout")
    write_json(out/"experiment.json",spec)
    write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")))
    write_json(out/"evaluation_clips.json",rows)
    write_json(out/"real16_clips.json",realrows)
    write_json(out/"real32_clips.json",expanded)
    results={}
    def assess(name,enc,extra):
        metrics,r,f,scores=evaluate(enc,raw,rows,motion,pixel)
        np.savez(out/(name+"_features.npz"),readouts=r,frame_mean=f)
        write_json(out/(name+"_forecast.json"),scores)
        results[name]=dict(metrics,**extra)
        print(name, results[name]["real_motion_rho"],flush=True)
    enc,_=initial()
    assess("random_vit",enc,{})
    enc=lp.load_encoder(Encoder,parent/"checkpoint.pt",old["metrics"]["final_encoder_sha256"],
                        old["metrics"]["checkpoint_sha256"],pc)
    assess("mixed16_16",enc,{"training_clips":32,"training_videos":32,"steps":16,"real_draws":32,"synthetic_draws":32})
    with np.load(out/"mixed16_16_features.npz",allow_pickle=False) as a:
        if not np.allclose(a["readouts"],np.load(parent/"readouts.npy",allow_pickle=False),rtol=1e-5,atol=1e-5):
            raise ValueError("Historical mixed readout replay mismatch")
    for name,cohort,x,steps in (("real16",realrows,raw16,16),("real16_exposure",realrows,raw16,8),
                                ("real32",expanded,raw32,16)):
        armcfg=dict(cfg,steps=steps)
        batches=real_schedule(cohort,steps,42)
        write_json(out/(name+"_batches.json"),batches)
        enc,proj=initial()
        views=ViewBuilder(num_local=4,global_size=112,local_size=48,global_scale=(.8,1.),local_scale=(.02,.4))
        sigreg=SIGReg()
        # Existing trainer writes metrics.jsonl; move each arm log to its own flat file.
        t=time.perf_counter()
        opt,history=tr.train(enc,proj,views,sigreg,x,batches,armcfg,out)
        seconds=time.perf_counter()-t
        (out/"metrics.jsonl").rename(out/(name+"_history.jsonl"))
        state=rep.state_hash(enc)
        if state==s["initial_encoder_sha256"] or rep.state_hash(proj)==s["initial_projector_sha256"]:
            raise ValueError("Training did not update weights")
        ckpt=out/(name+"_checkpoint.pt")
        payload=dict(encoder=enc.state_dict(),projector=proj.state_dict(),optimizer=opt.state_dict(),
                     rng_state=torch.get_rng_state(),config=armcfg,upstream=up)
        torch.save(payload,ckpt)
        restored=torch.load(ckpt,map_location="cpu",weights_only=True)
        if not tr.equal_state(payload,restored):
            raise ValueError("Checkpoint readback mismatch")
        enc.load_state_dict(restored["encoder"],strict=True)
        if rep.state_hash(enc)!=state:
            raise ValueError("Restored encoder state mismatch")
        assess(name,enc,dict(training_clips=len(cohort),training_videos=len({r["sequence"] for r in cohort}),
                            steps=len(history),real_draws=steps*4,synthetic_draws=0,
                            training_seconds=seconds,checkpoint_sha256=digest(ckpt),state_sha256=state))
    ref=results["random_vit"]["real_trace"]
    for a in results.values():
        a["real_trace_retention"]=conc.ratio(a["real_trace"],ref)
    metrics=dict(conditions=results,evaluation_clips=32,primary_real_evaluation_clips=16,
                 validation_clips=0,test_clips=0,quarantine_clips=0,normality_verified=False,
                 near_review_required=True,scientific_validation="pending",winner_selected=False)
    write_json(out/"metrics.json",metrics)
    lines=["# v1.0.1 Real-only encoder comparison","",
           "| Condition | R01 trace retention | R01 effective rank | R01 motion rho | Ridge / persistence | Between fraction (mixed probe) |",
           "|---|---:|---:|---:|---:|---:|"]
    for name,a in results.items():
        lines.append("| "+ " | ".join(str(v) for v in (name,a["real_trace_retention"],a["real_effective_rank"],
                     a["real_motion_rho"],a["real_ridge_over_persistence"],a["between_fraction"]))+" |")
    lines += ["","All comparisons use the original matched fit cohort. All trained encoders have seen R01 evaluation clips.",
              "Real32 covers 27 videos; five additional nonoverlapping windows. No physical-state labels or independent generalization.",
              "Latent prediction ratios are within representation, not physical accuracy. No scientific acceptance or automatic winner."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    if registry.code_identity()!=code or tr.verify_record(parent,args.record_sha256,md)!=old or tr.load_recipe()[-1]!=up:
        raise ValueError("Code, upstream or parent changed")
    rec=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
             input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",rec)
    return dict(record_sha256=digest(out/"record.json"),metrics=metrics)


def verify(run, expected, model_dir):
    run=Path(run)
    registry.checked_sha(expected)
    if digest(run/"record.json")!=expected:
        raise ValueError("Record digest mismatch")
    rec=registry.read_json(run/"record.json")
    gate=registry.read_json(run/"gate.json")
    if (rec["schema"]!=SCHEMA or rec["version"]!=VERSION or rec["run_id"]!=run.name
        or gate["status"]!="PASS" or gate["version"]!=VERSION or gate["record_sha256"]!=expected
        or gate["metrics"]!=rec["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=rec["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=rec["spec"]
        or registry.read_json(run/"metrics.json")!=rec["metrics"]
        or registry.experiment_signature(rec["spec"])!=rec["input_signature"]):
        raise ValueError("Artifact mismatch")
    s=rec["spec"]
    tr.verify_record(run.parent/registry.safe_name(s["source_training_run"]),s["source_training_sha256"],model_dir)
    return dict(record_sha256=expected,verified_run=run.name,artifact_integrity=True,training_repeated=False)


def add_parsers(sub):
    p=sub.add_parser("ipad-real-only")
    p.add_argument("--run",required=True)
    p.add_argument("--record-sha256",required=True)
    p.add_argument("--assume-normal-fit",action="store_true")
    p.add_argument("--root")
    p.add_argument("--model-dir")
    p=sub.add_parser("ipad-real-only-verify")
    p.add_argument("--run",required=True)
    p.add_argument("--record-sha256",required=True)
    p.add_argument("--model-dir")


def execute(args):
    out=run_dir(args.cmd)
    print(f"Artifacts: {out}",flush=True)
    t=time.perf_counter()
    try:
        result=analyze(args,out) if args.cmd=="ipad-real-only" else verify(args.run,args.record_sha256,args.model_dir or pt.MODEL_DIR)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-t,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
