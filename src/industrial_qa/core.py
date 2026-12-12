from __future__ import annotations
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / 'vendor' / 'LeVJEPA'
URL = 'https://github.com/MLO-lab/LeVJEPA.git'
LOCK = ROOT / 'upstream.lock.json'

def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def git(*args):
    return subprocess.check_output(['git', *map(str,args)], text=True).strip()

def fetch_upstream(ref=None):
    locked = json.loads(LOCK.read_text()) if LOCK.exists() else None
    if locked and ref and ref != locked['commit']:
        raise ValueError('Already locked. Use a separate checkout for a different revision.')
    if not UPSTREAM.exists():
        subprocess.run(['git','clone','--no-checkout',URL,str(UPSTREAM)], check=True)
        subprocess.run(['git','-C',str(UPSTREAM),'checkout','--detach',ref or (locked or {}).get('commit','origin/main')], check=True)
    commit = git('-C',UPSTREAM,'rev-parse','HEAD')
    if locked and commit != locked['commit']:
        raise RuntimeError('Upstream HEAD differs from lock; restore locked revision.')
    if ref and git('-C',UPSTREAM,'rev-parse',ref) != commit:
        raise RuntimeError('Existing checkout differs from requested ref.')
    if git('-C',UPSTREAM,'status','--porcelain','--untracked-files=no'):
        raise RuntimeError('Upstream tracked files modified; restore them first.')
    for name in ('model.py','loss.py','data.py','notebooks/training_workshop.ipynb'):
        if not (UPSTREAM/name).is_file():
            raise RuntimeError(f'Unsupported upstream layout: {name} missing')
    if not locked:
        write_json(LOCK, {'url':URL,'commit':commit})
    return commit

def upstream_commit():
    if not LOCK.exists() or not UPSTREAM.exists():
        raise RuntimeError('Run fetch-upstream first.')
    return fetch_upstream()

def device_for(name):
    if name == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable: use native arm64 macOS Python, not Docker.')
    return torch.device(name)

def sync(device):
    if device.type == 'mps':
        torch.mps.synchronize()

def environment(device):
    return {'python':sys.version,'torch':str(torch.__version__), 'platform':platform.platform(),
            'machine':platform.machine(),'device':str(device),'mps_available':torch.backends.mps.is_available(),
            'mps_fallback':os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK','0'),
            'pip_freeze':subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines()}

def run_dir(kind):
    p = ROOT / 'artifacts' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + kind)
    p.mkdir(parents=True,exist_ok=False)
    return p

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def finite(x):
    return bool(torch.isfinite(x.detach()).all().cpu().item())

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def gradients(params):
    grads = [p.grad for p in params if p.requires_grad]
    require(bool(grads) and all(g is not None for g in grads), 'Missing gradient')
    require(all(finite(g) for g in grads), 'Non-finite gradient')
    norm = sum(float(g.detach().float().square().sum().cpu()) for g in grads)**0.5
    require(norm > 0, 'Zero aggregate gradient')
    return norm

def synthetic_frames(n=64):
    # Deterministic moving square, no external dataset. NCHW uint8.
    frames = torch.zeros(n,3,128,160,dtype=torch.uint8)
    for i in range(n):
        x = 8+(i*3)%120
        y = 24+(i*2)%64
        frames[i,:,y:y+24,x:x+24] = torch.tensor([210,160,80],dtype=torch.uint8)[:,None,None]
        frames[i,1,96:100,:] = 100
    return frames

def clips(frames, batch, length, stride, generator):
    span=(length-1)*stride+1
    require(frames.ndim==4 and frames.shape[1]==3 and frames.dtype==torch.uint8, 'Expected NCHW uint8 frames')
    require(len(frames)>=span, 'Not enough frames')
    start=torch.randint(0,len(frames)-span+1,(batch,),generator=generator)
    indices=start[:,None]+torch.arange(length)[None,:]*stride
    return frames[indices].permute(0,1,3,4,2).contiguous()
