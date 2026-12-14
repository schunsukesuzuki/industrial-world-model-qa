"""Offline tests; fake encoder only for fixtures, never production inference."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from industrial_qa import pretrained as pt, baselines as bl
from industrial_qa.core import write_json
from test_registry import registered
from test_latent_covariance import source
from test_baselines import covariance

class Fake(torch.nn.Module):
    def forward(self,pixel_values):
        a=pixel_values.mean(dim=(1,2,3))
        z=a[:,None,None].expand(-1,257,384)
        return SimpleNamespace(last_hidden_state=z)

def test_preprocess():
    x=pt.preprocess(np.zeros((2,112,112,3),dtype=np.uint8))
    assert x.shape==(2,3,224,224)
    assert float(x[0,0,0,0])==pytest.approx(-.485/.229)

def test_bad_preprocess():
    with pytest.raises(ValueError):
        pt.preprocess(np.zeros((1,112,112,3)))

def test_extract_order_invariance():
    x=np.zeros((2,4,112,112,3),dtype=np.uint8); x[:,1]=200
    f,z,err,count=pt.extract(Fake(),x,2)
    assert f.shape==(2,4,384) and z.shape==(2,384)
    assert err==0 and count==2
    _,rev,_,_=pt.extract(Fake(),x[:,::-1].copy(),2)
    np.testing.assert_allclose(z,rev,atol=1e-8)

def test_budget():
    with pytest.raises(ValueError,match="budget"):
        pt.extract(Fake(),np.zeros((1,257,112,112,3),dtype=np.uint8),2)

def test_weight_mismatch(tmp_path):
    (tmp_path/"config.json").write_text("{}")
    (tmp_path/"model.safetensors").write_bytes(b"wrong")
    with pytest.raises(ValueError,match="digest mismatch"):
        pt.model_evidence(tmp_path)

@pytest.fixture
def baseline(covariance,registered,tmp_path):
    cov,parent=covariance; root,*_=registered
    out=tmp_path/"baselines"; out.mkdir()
    res=bl.analyze(SimpleNamespace(run=str(cov),record_sha256=parent["record_sha256"],root=str(root)),out)
    write_json(out/"gate.json",dict(status="PASS",version=bl.VERSION,**res))
    return out,res

def test_sealed_integration(baseline,registered,tmp_path,monkeypatch):
    base,parent=baseline; root,*_=registered
    monkeypatch.setattr(pt,"model_evidence",lambda path:{"fixture":True})
    monkeypatch.setattr(pt,"load_model",lambda path:Fake())
    out=tmp_path/"dino"; out.mkdir()
    res=pt.analyze(SimpleNamespace(run=str(base),record_sha256=parent["record_sha256"],root=str(root),
                                    model_dir=None,cpu_threads=2,batch_size=2),out)
    write_json(out/"gate.json",dict(status="PASS",version=pt.VERSION,**res))
    m=res["metrics"]
    assert m["frame_shape"]==[4,4,384] and m["score_rows"]==8 and m["scored_rows"]==8
    assert m["pixel_replay_match"] and not m["model_comparison_ready"]
    assert pt.verify_record(out,res["record_sha256"])["spec"]["source_baseline_sha256"]==parent["record_sha256"]
    (out/"report.md").write_text("changed")
    with pytest.raises(ValueError,match="artifact mismatch"):
        pt.verify_record(out,res["record_sha256"])

def test_wrong_pin(baseline,tmp_path):
    base,_=baseline; out=tmp_path/"bad"; out.mkdir()
    with pytest.raises(ValueError,match="Baseline record digest mismatch"):
        pt.analyze(SimpleNamespace(run=str(base),record_sha256="0"*64),out)
