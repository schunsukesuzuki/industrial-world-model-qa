import numpy as np
import pytest
from industrial_qa import sim_to_real as s
from industrial_qa import latent_prediction as lp


def fixture():
    rows=[dict(index=i,device=d,sequence=str(j),partition="fit")
          for i,(d,j) in enumerate((d,j) for d in ("R01","S01") for j in range(16))]
    rng=np.random.default_rng(5)
    z=np.cumsum(rng.normal(size=(32,8,3)),axis=1)
    return z,rows


def test_folds_and_cyclic_omission():
    _,rows=fixture();order=s.validate_rows(rows)
    omitted=[]
    for i in range(16):
        q,r,t,o=s.fold_indices(rows,order,i)
        assert q not in r+t and len(r)==len(t)==15 and o not in t
        assert all(rows[j]["device"]=="R01" for j in r)
        assert all(rows[j]["device"]=="S01" for j in t)
        omitted.append(o)
    assert set(omitted)==set(order["S01"])


def test_reject_validation():
    _,rows=fixture();rows[0]["partition"]="validation"
    with pytest.raises(ValueError):
        s.validate_rows(rows)


def test_causal_context_and_zero():
    z,_=fixture()
    x,y,d=s.features(z)
    changed=z.copy();changed[:,4:]+=100
    xx,yy,_=s.features(changed)
    assert np.array_equal(x,xx) and not np.array_equal(y,yy)
    assert np.allclose(np.sum(x*x,axis=1),2)
    a=np.zeros((1,8,2))
    assert np.array_equal(s.features(a)[0],[[0,0,0,0,0,0,1]])


@pytest.mark.parametrize("arm",s.ARMS)
def test_dual_equals_primal(arm):
    z,_=fixture();x,y,_=s.features(z);y=y.reshape(32,-1)
    r=list(range(1,16));t=list(range(16,31))
    actual,hist=s.train_arm(x,y,x[0],r,t,arm)
    w=np.zeros((x.shape[1],y.shape[1]))
    for d,n in s.SCHEDULES[arm]:
        ix=r if d=="R01" else t
        for _ in range(n):
            w-=s.LR*(x[ix].T@(x[ix]@w-y[ix])/len(ix)+s.REG*w)
    np.testing.assert_allclose(actual,x[0]@w,rtol=1e-11,atol=1e-11)
    assert sum(a["updates"] for a in hist)==(32 if arm=="real_half" else 64)
    assert sum(a["video_presentations"] for a in hist)==15*sum(a["updates"] for a in hist)


def test_synthetic_only_no_real_target_effect():
    z,_=fixture();x,y,_=s.features(z);y=y.reshape(32,-1)
    r=list(range(1,16));t=list(range(16,31))
    a,_=s.train_arm(x,y,x[0],r,t,"synthetic_only")
    y[r]+=100
    x[r,:-1]*=-1
    b,_=s.train_arm(x,y,x[0],r,t,"synthetic_only")
    np.testing.assert_array_equal(a,b)


def test_real_only_no_synthetic_effect():
    z,_=fixture();x,y,_=s.features(z);y=y.reshape(32,-1)
    r=list(range(1,16));t=list(range(16,31))
    a,_=s.train_arm(x,y,x[0],r,t,"real_only")
    y[t]+=100
    x[t,:-1]*=-1
    b,_=s.train_arm(x,y,x[0],r,t,"real_only")
    np.testing.assert_array_equal(a,b)


def test_query_target_no_effect_on_other_prediction():
    z,_=fixture();x,y,_=s.features(z);y=y.reshape(32,-1)
    r=list(range(1,16));t=list(range(16,31))
    a,_=s.train_arm(x,y,x[0],r,t,"sim_to_real")
    y[0]+=100
    b,_=s.train_arm(x,y,x[0],r,t,"sim_to_real")
    np.testing.assert_array_equal(a,b)


def test_evaluate_and_budget():
    z,rows=fixture()
    prior=lp.forecast(z,rows)
    base=s.replay_scores(z,rows,prior)
    a,folds=s.evaluate(z,rows,base)
    assert len(a)==64 and len(folds)==16
    assert all(r["device"]=="R01" for r in a)
    assert all(f["clip_index"] not in f["real_train_clip_indices"] for f in folds)
    assert all(sum(x["updates"] for x in f["phases"]["sim_to_real"])==64 for f in folds)
    assert s.summarize(a)["all"]["rows"]==64
    assert all(np.isfinite(v) for r in a for v in r["errors"].values())


def test_negative_transfer_reported():
    errors={k:1. for k in (*s.ARMS,"persistence","constant_velocity","ridge")}
    errors["sim_to_real"]=2.
    rows=[dict(horizon=h,errors=errors) for h in s.HORIZONS]
    q=s.summarize(rows)["all"]["vs_real_only"]
    assert q["relative_gain"]==-1 and q["negative_rows"]==4


def test_zero_denominator():
    assert s.ratio(0.,0.) is None


def test_baseline_tamper():
    z,rows=fixture();prior=lp.forecast(z,rows)
    prior[0]["errors"]["ridge"]+=1
    with pytest.raises(ValueError):
        s.replay_scores(z,rows,prior)


def test_packet_and_verify(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from industrial_qa import registry,core
    pred=tmp_path/"pred";pred.mkdir()
    temporal=tmp_path/"temporal";temporal.mkdir()
    out=tmp_path/"transfer";out.mkdir()
    z,rows=fixture();names=["condition_"+str(i) for i in range(9)]
    scores=lp.forecast(z,rows)
    for name in names:
        np.save(pred/(name+"_causal_frames.npy"),z,allow_pickle=False)
    core.write_json(pred/"clips.json",rows);core.write_json(pred/"scores.json",{n:scores for n in names})
    t=dict(spec=dict(split_sha256="a"*64))
    p=dict(spec=dict(conditions=names),metrics=dict(conditions=[dict(condition=n,dimension=3) for n in names]))
    monkeypatch.setattr(s,"ancestry",lambda *args:(t,p))
    monkeypatch.setattr(registry,"code_identity",lambda:{"content_sha256":"b"*64})
    monkeypatch.setattr(core,"environment",lambda device:{"device":str(device)})
    args=SimpleNamespace(prediction_run=str(pred),prediction_sha256="c"*64,
        temporal_run=str(temporal),temporal_sha256="d"*64,model_dir=None)
    result=s.packet(args,out)
    assert result["metrics"]["total_forecast_rows"]==576
    assert result["metrics"]["test_clips"]==0
    core.write_json(out/"gate.json",dict(status="PASS",version=s.VERSION,**result))
    assert s.verify(out,result["record_sha256"])["metrics"]==result["metrics"]
    (out/"scores.json").write_text("{}")
    with pytest.raises(ValueError,match="artifact mismatch"):
        s.verify(out,result["record_sha256"])
