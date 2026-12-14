"""Offline training recipe smoke tests (synthetic fixtures, not scientific evidence)."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from industrial_qa import training as tr


def rows():
    return [dict(index=i,device="A" if i<4 else "B",sequence=str(i),partition="fit") for i in range(8)]


def cfg(**kw):
    x=dict(steps=4,batch_size=4,seed=42,cpu_threads=2); x.update(kw)
    return tr.config(SimpleNamespace(**x))


def test_balanced_cycles():
    rr=rows(); b=tr.schedule(rr,4,4,42)
    assert b==tr.schedule(rr,4,4,42)
    for batch in b:
        assert len(set(batch))==4 and sum(i<4 for i in batch)==2
    assert sorted(b[0]+b[1])==list(range(8))
    assert sorted(b[2]+b[3])==list(range(8))


def test_nonfit_rejected():
    rr=rows(); rr[0]["partition"]="validation"
    with pytest.raises(ValueError,match="unique fit"):
        tr.schedule(rr,1,4,42)


def test_duplicate_video_rejected():
    rr=rows(); rr[1]["sequence"]=rr[0]["sequence"]
    with pytest.raises(ValueError,match="unique fit"):
        tr.schedule(rr,1,4,42)


def test_budget():
    with pytest.raises(ValueError,match="budget"):
        cfg(steps=65)


def test_assumed_normal_ack_required(tmp_path):
    with pytest.raises(ValueError,match="assume-normal-fit"):
        tr.analyze(SimpleNamespace(steps=1,batch_size=4,seed=42,cpu_threads=2,assume_normal_fit=False),tmp_path)


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.fc=torch.nn.Linear(3,4)
    def forward(self,x,**kw):
        return self.fc(x.mean(dim=(1,3,4))),None,None


class Views(torch.nn.Module):
    def forward(self,x):
        g=x.permute(0,1,4,2,3).float()/255
        return g,torch.stack([g*.8]*4)


class Reg(torch.nn.Module):
    def forward(self,z):
        return (z.square().mean()-1).square()


def test_training_updates_and_loss(tmp_path):
    torch.manual_seed(0)
    enc=Encoder(); proj=torch.nn.Linear(4,3)
    raw=np.random.default_rng(0).integers(0,256,(8,4,8,8,3),dtype=np.uint8)
    before=enc.fc.weight.detach().clone()
    opt,h=tr.train(enc,proj,Views(),Reg(),raw,[[0,1,4,5],[2,3,6,7]],cfg(),tmp_path)
    assert len(h)==2 and not torch.equal(before,enc.fc.weight)
    assert h[0]["loss"]==pytest.approx(h[0]["invariance"]+.06*h[0]["sigreg"],rel=1e-6)
    assert len((tmp_path/"metrics.jsonl").read_text().splitlines())==2
    assert opt.state_dict()["state"]


def test_checkpoint_equal_state():
    a={"x":[torch.tensor([1.,2.]),{"y":3}]}
    assert tr.equal_state(a,{"x":[torch.tensor([1.,2.]),{"y":3}]})
    assert not tr.equal_state(a,{"x":[torch.tensor([1.,3.]),{"y":3}]})


def test_wrong_pin(tmp_path):
    (tmp_path/"record.json").write_text("{}")
    with pytest.raises(ValueError,match="Training record digest mismatch"):
        tr.verify_record(tmp_path,"0"*64)
