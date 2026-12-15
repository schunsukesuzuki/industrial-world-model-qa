from __future__ import annotations
import argparse
import json
import sys
import time
import traceback
from pathlib import Path
import torch
from .core import (ROOT, UPSTREAM, fetch_upstream, upstream_commit, device_for, sync,
                   environment, run_dir, write_json, finite, require, gradients, synthetic_frames, clips, digest)

def smoke(args, out, device):
    torch.manual_seed(0)
    model=torch.nn.Sequential(torch.nn.Linear(8,16),torch.nn.GELU(),torch.nn.Linear(16,4)).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
    x=torch.randn(4,8,device=device)
    before=[p.detach().cpu().clone() for p in model.parameters()]
    loss=model(x).square().mean()
    require(finite(loss),'Non-finite loss')
    loss.backward(); norm=gradients(list(model.parameters())); optimizer.step(); sync(device)
    require(all(finite(p) for p in model.parameters()),'Non-finite parameter')
    require(any(not torch.equal(a,b.detach().cpu()) for a,b in zip(before,model.parameters())), 'Parameters did not update')
    ckpt=out/'checkpoint.pt'; torch.save(model.state_dict(),ckpt)
    saved=torch.load(ckpt,map_location='cpu',weights_only=True)
    require(all(torch.equal(v.detach().cpu(),saved[k]) for k,v in model.state_dict().items()),'Checkpoint mismatch')
    return {'loss':float(loss.detach().cpu()),'gradient_norm':norm,'checkpoint_sha256':digest(ckpt)}

def workshop(args,out,device):
    from einops import rearrange
    commit=upstream_commit()
    sys.path.insert(0,str(UPSTREAM))
    from model import Encoder, Projector
    from loss import SIGReg
    from data import ViewBuilder
    cfg=json.loads((ROOT/'configs/workshop.json').read_text())
    for key in ('steps','batch_size','seed','cpu_threads'):
        if getattr(args,key) is not None: cfg[key]=getattr(args,key)
    require(cfg['steps']>=1 and cfg['batch_size']>=2 and cfg['cpu_threads']>=1,'Invalid steps, batch size or threads')
    torch.set_num_threads(cfg['cpu_threads']); torch.manual_seed(cfg['seed'])
    gen=torch.Generator().manual_seed(cfg['seed'])
    data_path=None; dataset_revision=None
    if args.source=='synthetic': frames=synthetic_frames()
    else:
        if args.frames:
            data_path=Path(args.frames).resolve()
        else:
            from huggingface_hub import HfApi, hf_hub_download
            repo='galilai-group/levjepa-workshop'
            dataset_revision=HfApi().dataset_info(repo,revision=args.dataset_revision or 'main').sha
            data_path=Path(hf_hub_download(repo,'workshop_frames.pt',repo_type='dataset',revision=dataset_revision))
        frames=torch.load(data_path,map_location='cpu',weights_only=True)
    require(isinstance(frames,torch.Tensor) and frames.ndim==4 and frames.shape[1]==3 and frames.dtype==torch.uint8,'Invalid frame cache')
    meta={'upstream_commit':commit,'config':cfg,'source':args.source,'data_sha256':digest(data_path) if data_path else None,
          'dataset_revision':dataset_revision,'frames_shape':list(frames.shape),'view_device':args.view_device or str(device)}
    write_json(out/'experiment.json',meta)
    # Keep ROIAlign and the entire official augmentation on CPU by default on MPS;
    # transfer only the finished views. No hidden GPU fallback.
    vd=device_for(args.view_device or str(device))
    vb=ViewBuilder(num_local=cfg['num_locals'],global_size=cfg['global_size'],local_size=cfg['local_size'],
                   global_scale=(0.8,1.0),local_scale=(0.02,0.4)).to(vd)
    encoder=Encoder(patch_size=16,residual_dim=192,depth=12,num_heads=3,attention_window=cfg['num_frames']).to(device)
    projector=Projector(192,hidden_dim=1024,output_dim=128).to(device)
    sigreg=SIGReg().to(device)
    params=list(encoder.parameters())+list(projector.parameters())
    opt=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    encoder.train(); projector.train()
    before=encoder.patch_embed.proj.weight.detach().cpu().clone()
    history=[]
    for step in range(1,cfg['steps']+1):
        start=time.perf_counter()
        raw=clips(frames,cfg['batch_size'],cfg['num_frames'],cfg['frame_stride'],gen)
        g,l=vb(raw.to(vd)); g,l=g.to(device),l.to(device)
        require(finite(g) and finite(l),'Non-finite view')
        gr,_,_=encoder(g,keep_per_frame=cfg['keep_global'],iid=True)
        lr,_,_=encoder(rearrange(l,'v b t c h w -> (v b) t c h w'),keep_per_frame=cfg['keep_local'],iid=True)
        lr=rearrange(lr,'(v b) d -> b v d',v=cfg['num_locals'])
        emb=projector(torch.cat([gr[:,None],lr],dim=1))
        inv=(emb[:,:1]-emb[:,1:]).square().mean()
        reg=sigreg(rearrange(emb,'b v d -> v b d'))
        loss=inv+cfg['sigreg_weight']*reg
        require(all(finite(x) for x in (emb,inv,reg,loss)),'Non-finite embedding or loss')
        opt.zero_grad(set_to_none=True); loss.backward(); norm=gradients(params); opt.step(); sync(device)
        require(all(finite(p) for p in params),'Non-finite parameter')
        row={'step':step,'loss':float(loss.detach().cpu()),'invariance':float(inv.detach().cpu()),
             'sigreg':float(reg.detach().cpu()),'grad_norm':norm,'seconds':time.perf_counter()-start}
        history.append(row)
        with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row),flush=True)
    require(not torch.equal(before,encoder.patch_embed.proj.weight.detach().cpu()),'Encoder weight did not update')
    # Full-token eval on a small batch; diagnostics only, not a collapse or performance claim.
    encoder.eval(); projector.eval()
    with torch.no_grad():
        g,_=vb(clips(frames,min(cfg['batch_size'],4),cfg['num_frames'],cfg['frame_stride'],gen).to(vd))
        r,patches,_=encoder(g.to(device)); z=projector(r)
        require(finite(z) and finite(patches),'Non-finite eval embeddings')
    ckpt=out/'checkpoint.pt'
    torch.save({'encoder':encoder.state_dict(),'projector':projector.state_dict(),'optimizer':opt.state_dict(),'config':cfg,'upstream_commit':commit},ckpt)
    saved=torch.load(ckpt,map_location='cpu',weights_only=True)
    for name,module in [('encoder',encoder),('projector',projector)]:
        require(set(saved[name])==set(module.state_dict()),'Checkpoint key mismatch')
        require(all(torch.equal(v.detach().cpu(),saved[name][k]) for k,v in module.state_dict().items()),'Checkpoint tensor mismatch')
    import matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,3))
    for ax,key in zip(axes,['invariance','sigreg']):
        ax.plot([m['step'] for m in history],[m[key] for m in history],marker='.' if len(history)<20 else None); ax.set(xlabel='step',title=key); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out/'loss.png'); plt.close(fig)
    return {**meta,'steps_completed':len(history),'encoder_parameters':sum(p.numel() for p in encoder.parameters()),
            'eval_readout_shape':list(r.shape),'eval_patch_shape':list(patches.shape),'eval_projected_shape':list(z.shape),
            'checkpoint_sha256':digest(ckpt),'scope':'workshop recipe adaptation; no downstream or collapse claim'}

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    f=sub.add_parser('fetch-upstream'); f.add_argument('--ref')
    s=sub.add_parser('smoke'); s.add_argument('--device',choices=['cpu','mps'],default='cpu')
    w=sub.add_parser('workshop'); w.add_argument('--device',choices=['cpu','mps'],default='cpu'); w.add_argument('--view-device',choices=['cpu','mps'])
    w.add_argument('--source',choices=['synthetic','walking-tours'],default='synthetic'); w.add_argument('--frames'); w.add_argument('--dataset-revision')
    for name in ('steps','batch-size','seed','cpu-threads'): w.add_argument('--'+name,type=int)
    from .ipad import add_parsers, execute
    add_parsers(sub)
    from . import dynamics
    dynamics.add_parser(sub)
    from . import sampling
    sampling.add_parser(sub)
    from . import video
    video.add_parser(sub)
    from . import split
    split.add_parser(sub)
    from . import quarantine
    quarantine.add_parser(sub)
    from . import registry
    registry.add_parsers(sub)
    from . import representation
    representation.add_parser(sub)
    from . import latent_covariance
    latent_covariance.add_parsers(sub)
    from . import baselines
    baselines.add_parsers(sub)
    from . import pretrained
    pretrained.add_parsers(sub)
    from . import training
    training.add_parsers(sub)
    from . import concentration
    concentration.add_parsers(sub)
    from . import sigreg_ablation
    sigreg_ablation.add_parsers(sub)
    from . import sigreg_ecf
    sigreg_ecf.add_parsers(sub)
    from . import view_ablation
    view_ablation.add_parsers(sub)
    from . import assessment
    assessment.add_parsers(sub)
    from . import latent_prediction
    latent_prediction.add_parsers(sub)
    from . import lightweight_predictor
    lightweight_predictor.add_parsers(sub)
    from . import predictive_residual
    predictive_residual.add_parsers(sub)
    from . import data_review
    data_review.add_parsers(sub)
    from . import temporal_review
    temporal_review.add_parsers(sub)
    from . import sim_to_real
    sim_to_real.add_parsers(sub)
    from . import transfer_robustness
    transfer_robustness.add_parsers(sub)
    from . import independent_qa
    independent_qa.add_parsers(sub)
    from . import resource_eval
    resource_eval.add_parsers(sub)
    from . import research_demo
    research_demo.add_parsers(sub)
    from . import research_release
    research_release.add_parsers(sub)
    from . import real_only_training
    real_only_training.add_parsers(sub)
    from . import real_crop_ablation
    real_crop_ablation.add_parsers(sub)
    a=p.parse_args()
    if a.cmd in ('ipad-real-crop','ipad-real-crop-verify'): real_crop_ablation.execute(a); return
    if a.cmd in ('ipad-real-only','ipad-real-only-verify'): real_only_training.execute(a); return
    if a.cmd in ('ipad-research-release','ipad-research-release-verify'): research_release.execute(a); return
    if a.cmd in ('ipad-research-demo','ipad-research-demo-verify'): research_demo.execute(a); return
    if a.cmd in ('ipad-resource','ipad-resource-verify'): resource_eval.execute(a); return
    if a.cmd in ('ipad-independent-qa','ipad-independent-qa-verify'): independent_qa.execute(a); return
    if a.cmd in ('ipad-transfer-robustness','ipad-transfer-robustness-verify'): transfer_robustness.execute(a); return
    if a.cmd in ('ipad-sim-to-real','ipad-sim-to-real-verify'): sim_to_real.execute(a); return
    if a.cmd in ('ipad-temporal-review','ipad-temporal-review-verify'): temporal_review.execute(a); return
    if a.cmd in ('ipad-data-review','ipad-data-review-verify'): data_review.execute(a); return
    if a.cmd in ('ipad-predictive-residual','ipad-predictive-residual-verify'): predictive_residual.execute(a); return
    if a.cmd in ('ipad-lightweight-predictor','ipad-lightweight-predictor-verify'): lightweight_predictor.execute(a); return
    if a.cmd in ('ipad-latent-prediction','ipad-latent-prediction-verify'): latent_prediction.execute(a); return
    if a.cmd in ('ipad-representation-assessment','ipad-representation-assessment-verify'): assessment.execute(a); return
    if a.cmd in ('ipad-view-ablation','ipad-view-ablation-verify'): view_ablation.execute(a); return
    if a.cmd in ('ipad-sigreg-ecf','ipad-sigreg-ecf-verify'): sigreg_ecf.execute(a); return
    if a.cmd in ('ipad-sigreg-ablation','ipad-sigreg-ablation-verify'): sigreg_ablation.execute(a); return
    if a.cmd in ('ipad-concentration','ipad-concentration-verify'): concentration.execute(a); return
    if a.cmd in ('ipad-train','ipad-train-verify'): training.execute(a); return
    if a.cmd in ('fetch-dinov2','ipad-dinov2','ipad-dinov2-verify'): pretrained.execute(a); return
    if a.cmd in ('ipad-baselines','ipad-baselines-verify'): baselines.execute(a); return
    if a.cmd in ('ipad-latent-covariance','ipad-latent-covariance-verify'): latent_covariance.execute(a); return
    if a.cmd in ('ipad-random-vit','ipad-random-vit-verify'): representation.execute(a); return
    if a.cmd in ('ipad-track','ipad-track-verify'): registry.execute(a); return
    if a.cmd=='ipad-quarantine': quarantine.execute(a); return
    if a.cmd=='ipad-split': split.execute(a); return
    if a.cmd=='ipad-loader': video.execute(a); return
    if a.cmd=='ipad-sampling': sampling.execute(a); return
    if a.cmd=='ipad-dynamics': dynamics.execute(a); return
    if a.cmd in ('ipad-fetch','ipad-profile'): execute(a); return
    if a.cmd=='fetch-upstream': print(fetch_upstream(a.ref)); return
    if a.cmd=='workshop' and a.device=='mps' and a.view_device is None: a.view_device='cpu'
    if a.cmd=='workshop' and a.source=='synthetic' and (a.frames or a.dataset_revision): p.error('Frame options require walking-tours source')
    out=run_dir(a.cmd); print(f'Artifacts: {out}',flush=True)
    try:
        dev=device_for(a.device); write_json(out/'environment.json',environment(dev))
        start=time.perf_counter(); result=smoke(a,out,dev) if a.cmd=='smoke' else workshop(a,out,dev)
        write_json(out/'gate.json',{'status':'PASS','version':'0.1.0' if a.cmd=='smoke' else '0.1.1','elapsed_seconds':time.perf_counter()-start,**result})
    except Exception as e:
        write_json(out/'gate.json',{'status':'FAIL','error':str(e),'traceback':traceback.format_exc()}); raise
    print('PASS',flush=True)

if __name__=='__main__': main()
