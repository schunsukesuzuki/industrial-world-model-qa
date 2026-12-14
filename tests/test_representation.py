"""Fast fixture tests; the real locked upstream Encoder is exercised by the CLI."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn

from industrial_qa import representation as rep, registry
from industrial_qa.core import write_json
from industrial_qa.video import VideoClips
from test_registry import registered


class FixtureEncoder(nn.Module):
    """Cheap shape-compatible stand-in; never presented as the upstream architecture."""
    def __init__(self,patch_size,residual_dim,depth,num_heads,attention_window):
        super().__init__()
        self.proj=nn.Linear(3,residual_dim)

    def forward(self,x,keep_per_frame=None):
        b,t=x.shape[:2]
        p=x.reshape(b,t,3,7,16,7,16).mean(dim=(4,6)).permute(0,1,3,4,2)
        p=self.proj(p.reshape(b,t,49,3))
        r=p[:,-1].mean(dim=1)
        return r,p,torch.arange(49).expand(b,t,49)


def factory():
    return FixtureEncoder,dict(commit="fixture-only",model_py_sha256="fixture-only")


def test_normalize_contract():
    x=torch.zeros(2,4,112,112,3,dtype=torch.uint8)
    y=rep.normalize(x)
    assert y.shape==(2,4,3,112,112) and y.dtype==torch.float32
    assert torch.allclose(y[0,0,:,0,0],-torch.tensor(rep.MEAN)/torch.tensor(rep.STD))
    with pytest.raises(ValueError,match="Expected RGB"):
        rep.normalize(x.float())


def test_sample_balance_and_unique():
    groups=[((d,"train",str(i)),list(range(20))) for d in ("R01","S01") for i in range(3)]
    ds=VideoClips(groups,4,1)
    indices=rep.sample_indices(ds,6,42)
    assert indices==rep.sample_indices(ds,6,42)
    assert len(set(indices))==6
    keys=[ds.locate(i)[0] for i in indices]
    assert len(set(keys))==6
    assert sum(k[0]=="R01" for k in keys)==3
    assert sum(k[0]=="S01" for k in keys)==3


def test_budget_rejected():
    ds=VideoClips([(("R01","train","1"),list(range(4)))],4,1)
    with pytest.raises(ValueError,match="Invalid clip budget"):
        rep.sample_indices(ds,2,42)


def test_rank_known_spectrum():
    x=np.array([[1,0],[-1,0],[0,1],[0,-1]])
    m=rep.diagnostics(x)
    assert m["effective_rank"]==pytest.approx(2)
    assert m["rank_ceiling"]==2
    assert m["mean_coordinate_variance"]==pytest.approx(2/3)
    assert m["mean_pairwise_cosine"]==pytest.approx(-1/3)


def test_constant_rank_and_zero_norm():
    m=rep.diagnostics(np.zeros((4,192)))
    assert m["effective_rank"]==0 and m["mean_pairwise_cosine"] is None
    assert m["zero_norm_samples"]==4
    with pytest.raises(ValueError,match="Invalid embedding"):
        rep.diagnostics(np.array([[0.,1.],[float("nan"),0.]]))


def test_seeded_frozen_state():
    a=rep.make_encoder(FixtureEncoder,4,42)
    b=rep.make_encoder(FixtureEncoder,4,42)
    c=rep.make_encoder(FixtureEncoder,4,43)
    assert rep.state_hash(a)==rep.state_hash(b)!=rep.state_hash(c)
    assert not a.training and all(not p.requires_grad for p in a.parameters())


def test_full_token_shape_contract():
    model=rep.make_encoder(FixtureEncoder,4,42)
    with torch.inference_mode():
        r,p=rep.encode(model,torch.zeros(1,4,3,112,112))
    assert r.shape==(1,192) and p.shape==(1,4,49,192)


def test_fit_only_sealed_representation(registered,tmp_path):
    root,source,derived,track,parent=registered
    out=tmp_path/"representation"; out.mkdir()
    args=SimpleNamespace(record_run=str(track),record_sha256=parent["record_sha256"],
                         root=str(root),length=4,stride=1,clips=4,batch_size=2,
                         seed=42,cpu_threads=2)
    result=rep.analyze(args,out,encoder_factory=factory)
    write_json(out/"gate.json",dict(status="PASS",version=rep.VERSION,**result))
    m=result["metrics"]
    assert m["clips"]==4 and m["device_clips"]=={"R01":2,"S01":2}
    assert m["readout_shape"]==[4,192] and m["patch_shape"]==[4,4,49,192]
    assert m["validation_clips"]==m["test_clips"]==m["quarantine_clips"]==0
    assert m["replay_max_abs_readout"]==0 and m["replay_max_abs_patch"]==0
    assert not result["model_comparison_ready"]
    record=rep.verify_record(out,result["record_sha256"])
    assert record["spec"]["parent_record_sha256"]==parent["record_sha256"]
    assert np.load(out/"patch_latents.npy",allow_pickle=False).shape==(4,4,49,192)
    (out/"report.md").write_text("tampered")
    with pytest.raises(ValueError,match="record or artifacts mismatch"):
        rep.verify_record(out,result["record_sha256"])


def test_invalid_config():
    a=SimpleNamespace(length=16,stride=1,clips=32,batch_size=2,seed=42,cpu_threads=4)
    with pytest.raises(ValueError,match="Invalid bounded"):
        rep.config(a)
