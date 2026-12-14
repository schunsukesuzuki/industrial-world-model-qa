import numpy as np
import pytest
from industrial_qa import transfer_robustness as t, sim_to_real as b, latent_prediction as lp

def fixture():
    rows=[dict(index=i,device=d,sequence=str(j),partition="fit")
          for i,(d,j) in enumerate((d,j) for d in ("R01","S01") for j in range(16))]
    z=np.cumsum(np.random.default_rng(5).normal(size=(32,8,3)),axis=1)
    return z,rows

def test_configurations():
    c=t.configurations()
    assert len(c)==20 and len({r["id"] for r in c})==20
    assert sum(r["family"]=="efficiency" for r in c)==11

def test_subset_nested():
    real=list(range(15))
    a=t.subset(real,3,17,2);b=t.subset(real,7,17,2)
    assert len(a)==3 and len(b)==7 and set(a)<set(b)
    assert a==t.subset(real,3,17,2)
    assert t.subset(real,15,17,2)==real

@pytest.mark.parametrize("mode",["direction","magnitude","none"])
def test_design_causal(mode):
    z,_=fixture();x,y,d=t.design(z,mode)
    z[:,4:]+=50
    xx,yy,_=t.design(z,mode)
    np.testing.assert_array_equal(x,xx)
    assert not np.array_equal(y,yy)
    assert np.max(np.sum(x*x,axis=1))<=2+1e-10

def test_magnitude_distinguishes_scale():
    z,_=fixture()
    assert np.allclose(t.design(z,"direction")[0],t.design(2*z,"direction")[0])
    assert not np.allclose(t.design(z,"magnitude")[0],t.design(2*z,"magnitude")[0])

def test_perturbation():
    z,_=fixture();q=z[0];p=t.perturb_query(q,.3,17,0)
    np.testing.assert_array_equal(p[3:],q[3:])
    assert np.linalg.norm(np.diff(p[:4],axis=0)-np.diff(q[:4],axis=0))==pytest.approx(.3*np.linalg.norm(np.diff(q[:4],axis=0)))
    np.testing.assert_array_equal(p,t.perturb_query(q,.3,17,0))

@pytest.mark.parametrize("arm",t.ARMS)
def test_primal_and_budget(arm):
    z,_=fixture();x,y,_=t.design(z,"magnitude");y=y.reshape(32,-1)
    r=[1,2,3];s=list(range(16,31))
    p,h=t.train(x,y,x[0],r,s,arm,8,.1)
    w=np.zeros((x.shape[1],y.shape[1]))
    for d,n in t.schedule(arm,8):
        ix=r if d=="R01" else s
        for _ in range(n):
            w-=b.LR*(x[ix].T@(x[ix]@w-y[ix])/len(ix)+.1*w)
    np.testing.assert_allclose(p,x[0]@w,rtol=1e-10,atol=1e-10)
    assert all(a["presentations"]==a["updates"]*a["videos"] for a in h)

def test_full_budget_replay():
    z,rows=fixture();baseline=b.replay_scores(z,rows,lp.forecast(z,rows))
    a,_=b.evaluate(z,rows,baseline)
    cfg=next(c for c in t.configurations() if c["id"]=="k15_s17")
    r,f=t.evaluate(z,rows,cfg,baseline)
    assert len(r)==64 and len(f)==16
    for x,y in zip(r,a):
        assert x["clip_index"]==y["clip_index"]
        for k in t.ARMS:
            assert x["errors"][k]==pytest.approx(y["errors"][k],rel=1e-8,abs=1e-10)
    assert all(v["clip_index"] not in v["real_train_clip_indices"] for v in f)

def test_replay_rejects_tamper():
    z,rows=fixture();baseline=b.replay_scores(z,rows,lp.forecast(z,rows))
    a,_=b.evaluate(z,rows,baseline);c,_=b.evaluate(z,rows,baseline)
    c[0]["errors"]["real_only"]+=1
    with pytest.raises(ValueError):
        t.replay(a,c)

def test_video_summary():
    rr=[dict(clip_index=i,horizon=h,errors={k:2. if k=="sim_to_real" else 1. for k in t.METHODS}) for i in range(16) for h in t.HORIZONS]
    g=t.summarize(rr)["all"]["gains"]["real_only"]
    assert g["relative_gain"]==-1 and g["video_losses"]==16

def test_efficiency_subsets_and_budgets():
    z,rows=fixture();baseline=b.replay_scores(z,rows,lp.forecast(z,rows))
    cfg=t.configurations()[0];rr,ff=t.evaluate(z,rows,cfg,baseline)
    assert len(rr)==64
    for fold in ff:
        assert len(fold["real_train_clip_indices"])==3
        p=fold["phases"]
        assert sum(x["updates"] for x in p["sim_to_real"])==64
        assert p["sim_to_real"][1]["presentations"]==p["real_half"][0]["presentations"]==96
        assert p["real_only"][0]["presentations"]==192
