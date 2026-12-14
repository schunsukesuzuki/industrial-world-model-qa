"""Matched geometry, scaling and provenance tests."""
import numpy as np
import pytest
from industrial_qa import concentration as c, latent_covariance as lc
from industrial_qa.core import write_json, digest
from industrial_qa import registry


def test_scale_and_translation_invariant_cka():
    x=np.array([[1,2],[2,5],[4,3],[0,1]],float)
    assert c.linear_cka(x,3*x+10)==pytest.approx(1)
    assert c.linear_cka(x,x[:,::-1])==pytest.approx(1)


def test_cka_degenerate_and_mismatched():
    assert c.linear_cka(np.ones((4,2)),np.eye(4)) is None
    with pytest.raises(ValueError):
        c.linear_cka(np.ones((4,2)),np.ones((3,2)))


def test_domain_residual():
    x=np.array([[0,2],[2,2],[10,5],[12,5]],float)
    np.testing.assert_allclose(c.residual(x,["A","A","B","B"]),[[-1,0],[1,0],[-1,0],[1,0]])


def test_separate_trace_and_geometry():
    x=np.array([[0,0],[2,0],[0,4],[2,4]],float)
    y=x*np.array([.1,2.])
    m=c.compare(x,y,["A","A","B","B"])
    assert m["trace_ratio"]["within"]==pytest.approx(.01)
    assert m["trace_ratio"]["between"]==pytest.approx(4)
    assert m["cka_within"]==pytest.approx(1)


def test_temporal_normalization():
    x=np.array([[0,0],[2,0],[0,4],[2,4]],float)
    m=c.compare(x,x*.1,["A","A","B","B"])
    t=c.temporal(m["before"],m["after"],2.,.2,{"A":2.,"B":2.},{"A":.2,"B":.2})
    assert t["pooled_within"]["absolute_ratio"]==pytest.approx(.1)
    assert t["pooled_within"]["normalized_ratio"]==pytest.approx(1)
    assert t["by_device"]["A"]["normalized_ratio"]==pytest.approx(1)
    assert c.reversal_scale(0.,0.) is None


def test_covariance_replay_rejects_mismatch():
    x=np.array([[0,0],[2,0],[0,4],[2,4]],float)
    a,_=lc.decompose(x,["A","A","B","B"])
    b,_=lc.decompose(x*2,["A","A","B","B"])
    c.check_cov(a,a)
    with pytest.raises(ValueError,match="covariance mismatch"):
        c.check_cov(a,b)


def test_saved_feature_contract(tmp_path):
    p=tmp_path/"x.npy"; np.save(p,np.zeros((4,2),dtype=np.float32))
    assert c.load_array(p,(4,2)).shape==(4,2)
    with pytest.raises(ValueError):
        c.load_array(p,(4,3))


def test_sealed_child_and_tamper(tmp_path,monkeypatch):
    run=tmp_path/"child"; run.mkdir()
    s=dict(source_training_run="train",source_training_sha256="a"*64,
           source_representation_sha256="b"*64,source_split_sha256="c"*64,source_pixel_sha256="d"*64)
    m={"test_clips":0}
    write_json(run/"experiment.json",s); write_json(run/"metrics.json",m)
    rec=dict(schema=c.SCHEMA,version=c.VERSION,run_id=run.name,spec=s,metrics=m,
             input_signature=registry.experiment_signature(s),local_artifacts=registry.snapshot(run))
    write_json(run/"record.json",rec); pin=digest(run/"record.json")
    write_json(run/"gate.json",dict(status="PASS",version=c.VERSION,record_sha256=pin,metrics=m))
    monkeypatch.setattr(c.tr,"verify_record",lambda *a:{"spec":s})
    assert c.verify_record(run,pin)==rec
    write_json(run/"metrics.json",{"test_clips":1})
    with pytest.raises(ValueError,match="artifact mismatch"):
        c.verify_record(run,pin)


def test_wrong_pin(tmp_path):
    (tmp_path/"record.json").write_text("{}")
    with pytest.raises(ValueError,match="record digest mismatch"):
        c.verify_record(tmp_path,"0"*64)
