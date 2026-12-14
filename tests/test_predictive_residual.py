import numpy as np
import pytest
from industrial_qa import predictive_residual as p, registry
from industrial_qa.core import digest,write_json

def fixture():
    rng=np.random.default_rng(42)
    rows=[dict(index=i,device="A" if i<4 else "B",sequence=str(i)) for i in range(8)]
    z=rng.normal(size=(8,8,3)).cumsum(axis=1)
    return z,rows

def test_normalize():
    a=p.normalize(4,[1,2,3])
    assert a["median"]==2 and a["mad"]==1
    assert a["robust_z"]==pytest.approx(2/1.4826)
    assert a["rank_score"]==.75

def test_ties_and_zero_mad():
    a=p.normalize(2,[2,2,2])
    assert a["rank_score"]==0 and a["robust_z"] is None and a["degenerate_mad"]

def test_invalid_reference():
    with pytest.raises(ValueError): p.normalize(2,[1,-1,3])
    with pytest.raises(ValueError): p.normalize(float("nan"),[1,2,3])

def test_aggregate():
    a=p.aggregate([p.normalize(v,[1,2,3]) for v in (1,2,3,4)])
    assert a["mean_rank_score"]==.375 and a["max_rank_score"]==.75
    assert a["defined_robust_horizons"]==4

def test_undefined_aggregate():
    a=p.aggregate([p.normalize(2,[1,1,1])]*4)
    assert a["mean_robust_z"] is None and a["defined_robust_horizons"]==0

def test_forecast_parent():
    z,rows=fixture()
    old=p.forecast(z,rows)
    p.require_replay(old,old)
    old2=p.forecast(z,rows)
    old2[0]["errors"]["mean_displacement"]+=1
    with pytest.raises(ValueError,match="error mismatch"): p.require_replay(old,old2)

def test_nested_exclusion():
    z,rows=fixture()
    a,refs=p.score_condition(z,rows,p.forecast(z,rows))
    assert len(a)==len(refs)==8
    for r in refs:
        assert r["clip_index"] not in r["reference_clip_indices"]
        assert len(r["residuals"])==12
        for b in r["residuals"]:
            assert r["clip_index"] not in b["fit_clip_indices"]
            assert b["clip_index"] not in b["fit_clip_indices"]
            assert len(b["fit_clip_indices"])==2

def test_query_mutation_reference_invariance():
    z,rows=fixture()
    a,refs=p.score_condition(z,rows,p.forecast(z,rows))
    z[0]+=np.arange(8)[:,None]*10
    b,ref2=p.score_condition(z,rows,p.forecast(z,rows))
    assert refs[0]==ref2[0]
    assert a[0]["methods"]["ridge"]["horizons"][0]["error"]!=b[0]["methods"]["ridge"]["horizons"][0]["error"]

def test_summary():
    z,rows=fixture();a,_=p.score_condition(z,rows,p.forecast(z,rows))
    s=p.summarize(a)
    assert s["A"]["clips"]==4
    assert len(s["A"]["agreement"])==3
    assert s["A"]["methods"]["ridge"]["defined_robust_clips"]<=4

def test_top_ties():
    a=[dict(clip_index=i,methods={"ridge":{"aggregate":{"mean_rank_score":v}}}) for i,v in enumerate([.8,.7,.6,.6,.1])]
    assert p.top_ids(a,"ridge")==[0,1,2,3]

def test_wrong_pin(tmp_path):
    (tmp_path/"record.json").write_text("{}")
    with pytest.raises(ValueError,match="record digest mismatch"): p.verify_record(tmp_path,"0"*64)

def test_seal_tamper(tmp_path,monkeypatch):
    s=dict(source_lightweight_run="parent",source_lightweight_sha256="a"*64,source_prediction_sha256="b"*64,
        source_assessment_sha256="c"*64,source_split_sha256="d"*64,source_pixel_sha256="e"*64,
        conditions=["random_vit"],prefix=4,horizons=[1,2,3,4])
    m=dict(winner_selected=False)
    write_json(tmp_path/"experiment.json",s);write_json(tmp_path/"metrics.json",m)
    rec=dict(schema=p.SCHEMA,version=p.VERSION,run_id=tmp_path.name,spec=s,metrics=m,
        input_signature=registry.experiment_signature(s),local_artifacts=registry.snapshot(tmp_path))
    write_json(tmp_path/"record.json",rec);pin=digest(tmp_path/"record.json")
    write_json(tmp_path/"gate.json",dict(status="PASS",version=p.VERSION,record_sha256=pin,metrics=m))
    monkeypatch.setattr(p.lw,"verify_record",lambda *args:{"spec":s})
    assert p.verify_record(tmp_path,pin)==rec
    write_json(tmp_path/"metrics.json",dict(winner_selected=True))
    with pytest.raises(ValueError,match="artifact mismatch"): p.verify_record(tmp_path,pin)
