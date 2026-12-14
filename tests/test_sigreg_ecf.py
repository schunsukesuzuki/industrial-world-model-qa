import numpy as np
import pytest
import torch
from industrial_qa import sigreg_ecf as e, registry
from industrial_qa.core import write_json,digest

def labels():
    return ["A"]*16+["B"]*16

def test_draws_balanced_nested():
    d=e.balanced_draws(labels(),3)
    assert d==e.balanced_draws(labels(),3)
    for i in range(3):
        prev=set()
        for b in e.SIZES:
            s=set(d[str(b)][i])
            assert len(s)==b and len(s&set(range(16)))==b//2
            assert prev<=s
            prev=s

def test_draws_reject():
    with pytest.raises(ValueError): e.balanced_draws(["A"]*32)
    with pytest.raises(ValueError): e.balanced_draws(labels(),0)

def test_directions():
    a=e.directions(8,16)
    torch.testing.assert_close(a.norm(dim=0),torch.ones(16))
    assert torch.equal(a,e.directions(8,16))

def test_phasor_shape():
    q=e.phasors(torch.zeros(5,32,8),e.directions(8,16),torch.linspace(0,3,17))
    assert q.shape==(2,5,32,16,17)
    assert torch.all(q[0]==1) and torch.all(q[1]==0)

def test_phasor_invalid():
    with pytest.raises(ValueError): e.phasors(torch.zeros(5,32,8),e.directions(7,16),torch.ones(17))

def test_discrepancy_zero():
    phi=torch.tensor([1.,.5])
    ecf=torch.stack((phi,torch.zeros_like(phi)))[:,None,None,:]
    assert e.discrepancy(ecf,phi,torch.ones(2))==0.

def test_finite_population_formula():
    q=torch.zeros(2,1,32,1,1)
    q[0,0,:,0,0]=torch.arange(16).repeat(2)
    expected=.5*(1-2/16)/2*float(torch.arange(16,dtype=torch.float32).var())
    assert e.expected_ecf_error(q,labels(),4,torch.ones(1))==pytest.approx(expected)
    assert e.expected_ecf_error(q,labels(),32,torch.ones(1))==0.

def test_study_full_reference():
    class S:
        t=torch.linspace(0,3,5)
        phi=torch.exp(-t.square()/2)
        weights=torch.ones_like(t)
    z=torch.randn(5,32,4,generator=torch.Generator().manual_seed(1))
    result=e.study(z,e.directions(4,8),S(),labels(),e.balanced_draws(labels(),4))
    b=result["by_batch"]["32"]
    assert b["ecf_error"]["mean"]==0.
    assert b["normalized"]["mean"]==pytest.approx(result["reference_normalized"])
    assert b["raw"]["mean"]==pytest.approx(32*result["reference_normalized"])

def test_wrong_pin(tmp_path):
    (tmp_path/"record.json").write_text("{}")
    with pytest.raises(ValueError,match="record digest mismatch"):
        e.verify_record(tmp_path,"0"*64)

def test_seal_tamper(tmp_path,monkeypatch):
    s=dict(source_ablation_run="parent",source_ablation_sha256="a"*64,
           source_concentration_sha256="b"*64,source_training_sha256="c"*64,
           source_representation_sha256="d"*64,source_split_sha256="e"*64,source_pixel_sha256="f"*64)
    m=dict(winner_selected=False)
    write_json(tmp_path/"experiment.json",s); write_json(tmp_path/"metrics.json",m)
    rec=dict(schema=e.SCHEMA,version=e.VERSION,run_id=tmp_path.name,spec=s,metrics=m,
             input_signature=registry.experiment_signature(s),local_artifacts=registry.snapshot(tmp_path))
    write_json(tmp_path/"record.json",rec); pin=digest(tmp_path/"record.json")
    write_json(tmp_path/"gate.json",dict(status="PASS",version=e.VERSION,record_sha256=pin,metrics=m))
    monkeypatch.setattr(e.ab,"verify_record",lambda *args:{"spec":s})
    assert e.verify_record(tmp_path,pin)==rec
    write_json(tmp_path/"metrics.json",dict(winner_selected=True))
    with pytest.raises(ValueError,match="artifact mismatch"):
        e.verify_record(tmp_path,pin)
