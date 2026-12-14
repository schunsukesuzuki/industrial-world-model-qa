import numpy as np
import pytest
from industrial_qa import lightweight_predictor as p, latent_prediction as lp, registry
from industrial_qa.core import digest,write_json

def fixture():
    rng=np.random.default_rng(42)
    rows=[dict(index=i,device="A" if i<4 else "B",sequence=str(i)) for i in range(8)]
    z=rng.normal(size=(8,8,3)).cumsum(axis=1)
    return z,rows

def test_bottleneck_rank():
    rng=np.random.default_rng(1);x=rng.normal(size=(15,12))
    a,b,k=p.bottleneck(x,x[0])
    assert a.shape==(15,4) and b.shape==(4,) and k==4
    np.testing.assert_allclose(a[0],b,atol=1e-12)

def test_bottleneck_constant():
    a,b,k=p.bottleneck(np.ones((3,2)),np.ones(2))
    assert k==0 and a.shape==(3,0) and b.shape==(0,)

def test_rbf_constant():
    w,width,alpha=p.rbf_weights(np.zeros((3,0)),np.zeros(0))
    np.testing.assert_allclose(w,np.ones(3)/3)
    assert width is None and alpha==0

def test_rbf_weights():
    x=np.arange(5.)[:,None];w,width,alpha=p.rbf_weights(x,x[2])
    assert w.sum()==pytest.approx(1.)
    assert width>0 and alpha>0 and w[2]>w[0]

def test_shift_control():
    np.testing.assert_allclose(p.shift_control(np.array([1.,0.,0.]),np.array([[0.],[1.],[2.]]),np.array([0.])),[4.,1.])

def test_forecast_replay():
    z,rows=fixture();old=lp.forecast(z,rows)
    records,folds=p.forecast(z,rows,old)
    assert len(records)==32 and len(folds)==8
    for a,b in zip(records,old):
        assert all(a["errors"][k]==b["errors"][k] for k in lp.METHODS)
        assert len(a["shift_errors"])==2
    assert folds[0]["fit_clip_indices"]==[1,2,3]

def test_parent_tampering():
    z,rows=fixture();old=lp.forecast(z,rows)
    old[0]["errors"]["ridge"]+=1
    with pytest.raises(ValueError,match="Parent error replay"): p.forecast(z,rows,old)

def test_query_future_does_not_change_fold():
    z,rows=fixture();a,fa=p.forecast(z,rows,lp.forecast(z,rows))
    z[0,4:]+=3
    b,fb=p.forecast(z,rows,lp.forecast(z,rows))
    assert fa[0]==fb[0]
    assert a[0]["errors"]["rbf_ridge"]!=b[0]["errors"]["rbf_ridge"]

def test_summary():
    z,rows=fixture();a,_=p.forecast(z,rows,lp.forecast(z,rows))
    b=p.summarize(a)["A"]["1"]
    assert b["clips"]==4 and b["relative_to_persistence"]["persistence"]==1
    assert b["rbf_to_mean"]>=0 and 0<=b["paired_rbf_wins_vs_ridge"]<=4

def test_wrong_pin(tmp_path):
    (tmp_path/"record.json").write_text("{}")
    with pytest.raises(ValueError,match="record digest mismatch"): p.verify_record(tmp_path,"0"*64)

def test_seal_tamper(tmp_path,monkeypatch):
    s=dict(source_prediction_run="parent",source_prediction_sha256="a"*64,
        source_assessment_sha256="b"*64,source_split_sha256="c"*64,source_pixel_sha256="d"*64,
        conditions=["random_vit"],prefix=4,horizons=[1,2,3,4])
    m=dict(winner_selected=False)
    write_json(tmp_path/"experiment.json",s);write_json(tmp_path/"metrics.json",m)
    rec=dict(schema=p.SCHEMA,version=p.VERSION,run_id=tmp_path.name,spec=s,metrics=m,
        input_signature=registry.experiment_signature(s),local_artifacts=registry.snapshot(tmp_path))
    write_json(tmp_path/"record.json",rec);pin=digest(tmp_path/"record.json")
    write_json(tmp_path/"gate.json",dict(status="PASS",version=p.VERSION,record_sha256=pin,metrics=m))
    monkeypatch.setattr(p.lp,"verify_record",lambda *args:{"spec":s})
    assert p.verify_record(tmp_path,pin)==rec
    write_json(tmp_path/"metrics.json",dict(winner_selected=True))
    with pytest.raises(ValueError,match="artifact mismatch"): p.verify_record(tmp_path,pin)
