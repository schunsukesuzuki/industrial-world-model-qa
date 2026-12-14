import numpy as np
import pytest
import torch
from industrial_qa import resource_eval as r, transfer_robustness as tr, sim_to_real as b

def data():
    z=np.cumsum(np.random.default_rng(21).normal(size=(32,8,3)),axis=1)
    x,y,_=b.features(z)
    return x,y.reshape(32,-1)

def test_factors_replay():
    x,y=data()
    real=list(range(1,16));syn=list(range(16,31))
    X,C=r.factors(x,y,real,syn)
    expected,_=tr.train(x[real+syn],y[real+syn],x[0],list(range(15)),list(range(15,30)),"sim_to_real",32,.01)
    np.testing.assert_allclose(r.predict_numpy(x[0:1],X[None],C[None])[0],expected,rtol=1e-10,atol=1e-10)

def test_factors_leak():
    x,y=data()
    with pytest.raises(ValueError):r.factors(x,y,[1],[1])

def test_timing():
    calls=[]
    a=r.timer(lambda:calls.append(1),lambda:None,2,5,16)
    assert len(calls)==7 and len(a["samples_ms"])==5
    assert a["median_ms"]<=a["p95_ms"]<=a["p99_ms"]
    assert a["units_per_second"]>0

@pytest.mark.parametrize("warmup,repeats,units",[(-1,2,1),(1,0,1),(1,2,0)])
def test_invalid_timing(warmup,repeats,units):
    with pytest.raises(ValueError):r.timer(lambda:None,lambda:None,warmup,repeats,units)

def test_parity():
    p=np.arange(12,dtype=float).reshape(1,12);y=np.zeros((1,4,3));s=np.ones(1)
    assert r.parity(p,p.astype(np.float32),y,s)["passed"]
    with pytest.raises(ValueError):r.parity(p,p+1,y,s)

def test_cpu_measure():
    x,y=data();X,C=r.factors(x,y,[1,2],[16,17])
    q=x[0:1];X=X[None];C=C[None];p=r.predict_numpy(q,X,C)
    a=r.torch_measure(torch,q,X,C,y[0:1].reshape(1,4,3),np.ones(1),p,"cpu")
    assert a["parity"]["passed"] and a["mps_allocation_after"] is None
    assert a["resident"]["1"]["repeats"]==r.REPEATS

def test_mps_off():
    assert r.device_policy(torch,"off")== (False,"SKIPPED_BY_REQUEST")

def test_mps_unavailable(monkeypatch):
    monkeypatch.setattr(torch.backends.mps,"is_available",lambda:False)
    assert r.device_policy(torch,"auto")== (False,"UNAVAILABLE")
    with pytest.raises(ValueError):r.device_policy(torch,"required")

def test_workload():
    from industrial_qa import latent_prediction as lp
    rows=[dict(index=i,device="R01" if i<16 else "S01",sequence=str(i),partition="fit") for i in range(32)]
    z=np.cumsum(np.random.default_rng(21).normal(size=(32,8,3)),axis=1)
    baseline=b.replay_scores(z,rows,lp.forecast(z,rows))
    cfg=next(c for c in tr.configurations() if c["id"]==r.CONFIG)
    scores,folds=tr.evaluate(z,rows,cfg,baseline)
    q,X,C,y,s,p=r.workload(z,rows,folds,scores)
    assert p.shape==(16,12) and X.shape==(16,30,10)
    scores[0]["errors"]["sim_to_real"]+=1
    with pytest.raises(ValueError):r.workload(z,rows,folds,scores)
