"""Frozen masked-view SIGReg finite-cohort estimator diagnostics."""
from __future__ import annotations
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from einops import rearrange
from .core import ROOT,digest,environment,run_dir,write_json
from . import registry,training as tr,sigreg_ablation as ab,concentration as conc
from . import representation as rep,latent_covariance as lc,pretrained as pt,quarantine
from .video import VideoClips

VERSION="0.5.0.3"
SCHEMA="industrial-qa-sigreg-ecf-v1"
SIZES=(4,8,16,32)
REPEATS=64
DRAW_SEED=20261214
VIEW_SEED=42003
DIRECTION_SEED=42004


def balanced_draws(labels,repeats=REPEATS,seed=DRAW_SEED):
    labels=np.asarray(labels)
    groups=[np.flatnonzero(labels==d) for d in sorted(set(labels.tolist()))]
    if len(groups)!=2 or any(len(g)!=16 for g in groups) or repeats<1:
        raise ValueError("Expected balanced 32-clip cohort")
    rng=np.random.default_rng(seed)
    out={str(b):[] for b in SIZES}
    for _ in range(repeats):
        p=[rng.permutation(g) for g in groups]
        for b in SIZES:
            out[str(b)].append(sorted(np.concatenate([x[:b//2] for x in p]).tolist()))
    return out


def directions(dim,num_proj,seed=DIRECTION_SEED):
    gen=torch.Generator(device="cpu").manual_seed(seed)
    a=torch.randn(dim,num_proj,generator=gen)
    return a/a.norm(p=2,dim=0)


def phasors(z,a,t):
    if z.ndim!=3 or a.ndim!=2 or z.shape[-1]!=a.shape[0] or not torch.isfinite(z).all():
        raise ValueError("Invalid frozen embeddings")
    x=(z@a).unsqueeze(-1)*t
    return torch.stack((x.cos(),x.sin()))  # 2,V,N,P,K


def integrated_square(x,weights):
    return float((x.square().sum(dim=0)@weights).mean())


def discrepancy(ecf,phi,weights):
    target=torch.stack((phi,torch.zeros_like(phi)))[:,None,None,:]
    return integrated_square(ecf-target,weights)


def expected_ecf_error(q,labels,b,weights):
    # Stratified SRS without replacement, 1/2 weight per device.
    labels=np.asarray(labels); m=b//2
    total=0.
    for d in sorted(set(labels.tolist())):
        g=q[:,:,np.flatnonzero(labels==d)]
        n=g.shape[2]
        if not 1<=m<=n or n<2:
            raise ValueError("Invalid stratum draw")
        v=g.var(dim=2,unbiased=True)
        total+=.25*(1-m/n)/m*float((v.sum(dim=0)@weights).mean())
    return total


def summarize(values):
    x=np.asarray(values,dtype=np.float64)
    return dict(mean=float(x.mean()),sd=float(x.std(ddof=0)),p05=float(np.quantile(x,.05)),p95=float(np.quantile(x,.95)))


def study(z,a,sig,labels,draws):
    q=phasors(z,a,sig.t)
    ref=q.mean(dim=2)
    reference=discrepancy(ref,sig.phi,sig.weights)
    result={}
    for b in SIZES:
        errors=[]; normalized=[]
        for idx in draws[str(b)]:
            e=q[:,:,idx].mean(dim=2)
            errors.append(integrated_square(e-ref,sig.weights))
            normalized.append(discrepancy(e,sig.phi,sig.weights))
        theory=expected_ecf_error(q,labels,b,sig.weights)
        result[str(b)]=dict(normalized=summarize(normalized),raw=summarize(np.asarray(normalized)*b),
            ecf_error=summarize(errors),expected_ecf_error=theory,
            expected_normalized=reference+theory,observed_bias=float(np.mean(normalized)-reference),
            draws_normalized=normalized,draws_ecf_error=errors)
    if result["32"]["ecf_error"]["mean"]>1e-12 or not np.isclose(result["32"]["normalized"]["mean"],reference,atol=1e-7,rtol=1e-6):
        raise ValueError("Full cohort reference identity failed")
    return dict(reference_normalized=reference,by_batch=result)


def check_upstream(z,a,SIGReg,idx):
    # Actual locked implementation, same direction RNG, single CPU process.
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        raise ValueError("Distributed execution unsupported")
    x=z[:,idx]
    s=SIGReg(normalize_by_n=True); raw=SIGReg(normalize_by_n=False)
    ours=discrepancy(phasors(x,a,s.t).mean(dim=2),s.phi,s.weights)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(DIRECTION_SEED); actual=float(s(x))
        torch.manual_seed(DIRECTION_SEED); actual_raw=float(raw(x))
    if not np.isclose(ours,actual,rtol=2e-6,atol=1e-7) or not np.isclose(actual_raw,len(idx)*actual,rtol=2e-6,atol=1e-7):
        raise ValueError("Locked SIGReg identity failed")
    return dict(batch=len(idx),normalized=actual,raw=actual_raw,formula=ours)


def frozen_views(raw,enc,proj,ViewBuilder,cfg):
    enc.eval().requires_grad_(False); proj.eval().requires_grad_(False)
    views=ViewBuilder(num_local=cfg["num_locals"],global_size=cfg["global_size"],local_size=cfg["local_size"],
                      global_scale=(.8,1.),local_scale=(.02,.4))
    before=(rep.state_hash(enc),rep.state_hash(proj))
    zs=[]
    with torch.random.fork_rng(devices=[]),torch.inference_mode():
        torch.manual_seed(VIEW_SEED)
        start=torch.get_rng_state().clone()
        for i in range(0,len(raw),4):
            g,l=views(torch.from_numpy(raw[i:i+4]))
            gr,_,_=enc(g,keep_per_frame=cfg["keep_global"],iid=True)
            lr,_,_=enc(rearrange(l,"v b t c h w -> (v b) t c h w"),keep_per_frame=cfg["keep_local"],iid=True)
            lr=rearrange(lr,"(v b) d -> b v d",v=cfg["num_locals"])
            z=proj(torch.cat([gr[:,None],lr],dim=1)).transpose(0,1).contiguous()
            zs.append(z)
        end=torch.get_rng_state().clone()
    result=torch.cat(zs,dim=1)
    if before!=(rep.state_hash(enc),rep.state_hash(proj)) or result.shape!=(5,len(raw),128) or not torch.isfinite(result).all():
        raise ValueError("Frozen model or feature contract mismatch")
    return result,start,end


def analyze(args,out):
    parent_run=Path(args.run).resolve()
    if parent_run.parent!=out.resolve().parent:
        raise ValueError("Ablation and ECF runs must be siblings")
    model_dir=Path(args.model_dir or pt.MODEL_DIR)
    ar=ab.verify_record(parent_run,args.record_sha256,model_dir)
    s,m=ar["spec"],ar["metrics"]
    if (s["weights"]!=list(ab.WEIGHTS) or s["base_config"]!=ab.BASE_CONFIG
        or not m["baseline_replay"] or not m["rng_boundaries_match"] or m["winner_selected"]
        or m["model_comparison_ready"] or not m["near_review_required"]
        or m["normality_verified"] or any(m[k]!=0 for k in ("validation_clips","test_clips","quarantine_clips"))):
        raise ValueError("Expected verified matched fit-only ablation")
    crun=out.parent/registry.safe_name(s["source_concentration_run"])
    cr=conc.verify_record(crun,s["source_concentration_sha256"],model_dir)
    source=out.parent/registry.safe_name(cr["spec"]["source_representation_run"])
    rr=rep.verify_record(source,s["source_representation_sha256"])
    _,_,labels,rows,_=lc.validate_inputs(source,rr)
    pc=rr["spec"]["config"]
    if len(rows)!=32 or pc["length"]!=8 or rows!=registry.read_json(parent_run/"clips.json"):
        raise ValueError("Matched cohort mismatch")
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
    torch.set_num_threads(s["base_config"]["cpu_threads"])
    Encoder,Projector,ViewBuilder,SIGReg,up=tr.load_recipe()
    if up!=s["upstream"]:
        raise ValueError("Locked upstream mismatch")
    sig=SIGReg(normalize_by_n=True)
    a=directions(128,sig.num_proj)
    draws=balanced_draws(labels)
    code=registry.code_identity()
    spec=dict(kind="frozen_masked_view_ecf_screening",source_ablation_run=parent_run.name,
        source_ablation_sha256=args.record_sha256,source_concentration_sha256=s["source_concentration_sha256"],
        source_training_sha256=s["source_training_sha256"],source_representation_sha256=s["source_representation_sha256"],
        source_split_sha256=s["source_split_sha256"],source_pixel_sha256=s["source_pixel_sha256"],
        upstream=up,weights=s["weights"],batch_sizes=list(SIZES),repeats=REPEATS,draw_seed=DRAW_SEED,
        view_seed=VIEW_SEED,direction_seed=DIRECTION_SEED,num_proj=sig.num_proj,knots=len(sig.t),
        embedding_policy="five masked recipe views per clip, frozen encoder and projector in eval mode, chunk size four",
        sampling_policy="balanced nested stratified draws without replacement; shared across checkpoints",
        reference_policy="finite 32-clip cohort; not population or held-out reference",
        code_content_sha256=code["content_sha256"],recorder_git=code["git"])
    write_json(out/"experiment.json",spec); write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")))
    write_json(out/"clips.json",rows); write_json(out/"draws.json",draws)
    np.save(out/"directions.npy",a.numpy(),allow_pickle=False)
    arms=[]; rng_ref=None
    for arm in m["arms"]:
        w=arm["weight"]; tag=arm["tag"]; cfg=ab.arm_config(s["base_config"],w)
        ckpt=parent_run/(tag+"_checkpoint.pt")
        if digest(ckpt)!=arm["checkpoint_sha256"]:
            raise ValueError("Checkpoint pin mismatch")
        saved=torch.load(ckpt,map_location="cpu",weights_only=True)
        enc=rep.make_encoder(Encoder,pc["length"],pc["seed"])
        proj=Projector(rep.DIM,hidden_dim=1024,output_dim=128)
        enc.load_state_dict(saved["encoder"],strict=True); proj.load_state_dict(saved["projector"],strict=True)
        if saved["config"]!=cfg or saved["upstream"]!=up or (rep.state_hash(enc),rep.state_hash(proj))!=(arm["final_encoder_sha256"],arm["final_projector_sha256"]):
            raise ValueError("Frozen checkpoint identity mismatch")
        del saved
        z,rb,ra=frozen_views(raw,enc,proj,ViewBuilder,cfg)
        if rng_ref is None:
            rng_ref=(rb,ra)
        elif not (torch.equal(rb,rng_ref[0]) and torch.equal(ra,rng_ref[1])):
            raise ValueError("Frozen view RNG boundary mismatch")
        np.save(out/(tag+"_masked_views.npy"),z.numpy(),allow_pickle=False)
        checks=[check_upstream(z,a,SIGReg,draws[str(b)][0]) for b in SIZES]
        result=study(z,a,sig,labels,draws)
        result.update(weight=w,tag=tag,upstream_checks=checks,checkpoint_sha256=arm["checkpoint_sha256"],
                      encoder_sha256=arm["final_encoder_sha256"],projector_sha256=arm["final_projector_sha256"])
        arms.append(result)
        print(f"Frozen ECF weight {w}: reference={result['reference_normalized']:.8g}",flush=True)
        del enc,proj,z
    metrics=dict(arms=arms,clips=len(rows),decoded_fit_frames=len(rows)*pc["length"],views_per_clip=5,
                 upstream_formula_verified=True,rng_boundaries_match=True,training=False,optimizer_steps=0,
                 batchnorm_mode="eval",pixel_replay_match=True,validation_clips=0,test_clips=0,quarantine_clips=0,
                 normality_verified=False,near_review_required=True,model_comparison_ready=False,
                 scientific_validation="pending",winner_selected=False,parent_peak_rss_bytes=registry.rss_bytes())
    write_json(out/"metrics.json",metrics)
    lines=["# Frozen masked-view SIGReg finite-cohort ECF study","",
           "| Weight | B | Ref normalized | Mean normalized | Mean raw | ECF error | Expected ECF error |","|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in arms:
        for b in SIZES:
            x=arm["by_batch"][str(b)]
            lines.append(f"| {arm['weight']} | {b} | {arm['reference_normalized']:.8g} | {x['normalized']['mean']:.8g} | {x['raw']['mean']:.8g} | {x['ecf_error']['mean']:.8g} | {x['expected_ecf_error']:.8g} |")
    lines+=["","Frozen eval-mode BatchNorm; no optimizer steps. Reference is the same 32 fit clips, not a population.",
            "64 nested balanced draws per B, shared across arms. B=32 repeats the same cohort; no independent replicates.",
            "No threshold, winner, or scientific validation."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    if registry.code_identity()!=code or ab.verify_record(parent_run,args.record_sha256,model_dir)!=ar or tr.load_recipe()[-1]!=up:
        raise ValueError("Code, upstream or parent changed")
    rec=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
             input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",rec)
    return dict(record_sha256=digest(out/"record.json"),input_signature=rec["input_signature"],metrics=metrics,
                model_comparison_ready=False,near_review_required=True,scientific_validation="pending")


def verify_record(run,expected,model_dir=pt.MODEL_DIR):
    run=Path(run); registry.checked_sha(expected)
    if digest(run/"record.json")!=expected:
        raise ValueError("ECF record digest mismatch")
    rec=registry.read_json(run/"record.json"); gate=registry.read_json(run/"gate.json")
    if (rec.get("schema")!=SCHEMA or rec.get("version")!=VERSION or rec.get("run_id")!=run.name
        or gate.get("status")!="PASS" or gate.get("version")!=VERSION or gate.get("record_sha256")!=expected
        or gate.get("metrics")!=rec["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=rec["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=rec["spec"] or registry.read_json(run/"metrics.json")!=rec["metrics"]
        or registry.experiment_signature(rec["spec"])!=rec["input_signature"]):
        raise ValueError("ECF artifact mismatch")
    s=rec["spec"]
    p=ab.verify_record(run.parent/registry.safe_name(s["source_ablation_run"]),s["source_ablation_sha256"],model_dir)
    if any(p["spec"][k]!=s[k] for k in ("source_concentration_sha256","source_training_sha256","source_representation_sha256","source_split_sha256","source_pixel_sha256")):
        raise ValueError("ECF parent mismatch")
    return rec


def add_parsers(sub):
    p=sub.add_parser("ipad-sigreg-ecf"); p.add_argument("--run",required=True); p.add_argument("--record-sha256",required=True)
    p.add_argument("--root"); p.add_argument("--model-dir")
    p=sub.add_parser("ipad-sigreg-ecf-verify"); p.add_argument("--run",required=True)
    p.add_argument("--record-sha256",required=True); p.add_argument("--model-dir")


def execute(args):
    out=run_dir(args.cmd); print(f"Artifacts: {out}",flush=True); start=time.perf_counter()
    try:
        if args.cmd=="ipad-sigreg-ecf":
            result=analyze(args,out)
        else:
            rec=verify_record(args.run,args.record_sha256,args.model_dir or pt.MODEL_DIR)
            result=dict(verified_run=rec["run_id"],record_sha256=args.record_sha256,
                        input_signature=rec["input_signature"],artifact_integrity=True,inference_repeated=False,
                        statistics_recomputed=False,training_repeated=False,model_comparison_ready=False,near_review_required=True)
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
