import numpy as np
import pytest
from industrial_qa import latent_prediction as p, registry
from industrial_qa.core import digest,write_json

def fixture():
    rows=[dict(index=i,device="A" if i<4 else "B",sequence=str(i)) for i in range(8)]
    z=np.stack([np.arange(8,dtype=float)[:,None]*(i+1) for i in range(8)])
    return z,rows

def test_prefix_match():
    assert p.assert_match(np.ones((2,3)),np.ones((2,3)))==0
    with pytest.raises(ValueError,match="prefix replay"): p.assert_match(np.ones(2),np.zeros(2))

def test_fold_excludes_device_and_video():
    _,rows=fixture()
    assert p.fold_indices(rows,0).tolist()==[1,2,3]

def test_ridge_constant():
    np.testing.assert_allclose(p.ridge_predict(np.ones((3,2)),np.array([[1.],[2.],[3.]]),np.ones(2)),[2.])

def test_ridge_linear():
    x=np.arange(5.)[:,None]
    y=2*x
    assert p.ridge_predict(x,y,np.array([2.]))[0]==pytest.approx(4.)

def test_constant_velocity():
    z,rows=fixture()
    s=p.forecast(z,rows)
    assert len(s)==32
    assert all(a["errors"]["constant_velocity"]==0 for a in s)
    assert all(a["errors"]["persistence"]>0 for a in s)

def test_query_future_not_fit():
    z,rows=fixture()
    a=p.forecast(z,rows)
    z[0,4:]+=100
    b=p.forecast(z,rows)
    # Query target changes errors, not its training-fold scale or reference inventory.
    assert a[0]["scale2"]==b[0]["scale2"]
    assert a[0]["fit_clip_indices"]==b[0]["fit_clip_indices"]==[1,2,3]

def test_degenerate_scale():
    z,rows=fixture()
    with pytest.raises(ValueError,match="Degenerate"): p.forecast(z*0,rows)

def test_summary():
    z,rows=fixture()
    s=p.summarize(p.forecast(z,rows))
    assert s["A"]["4"]["relative_to_persistence"]["constant_velocity"]==0
    assert s["B"]["1"]["relative_to_persistence"]["persistence"]==1

def test_wrong_pin(tmp_path):
    (tmp_path/"record.json").write_text("{}")
    with pytest.raises(ValueError,match="record digest mismatch"): p.verify_record(tmp_path,"0"*64)

def test_seal_tamper(tmp_path,monkeypatch):
    s=dict(source_assessment_run="parent",source_assessment_sha256="a"*64,source_view_sha256="b"*64,
           source_ecf_sha256="c"*64,source_ablation_sha256="d"*64,source_concentration_sha256="e"*64,
           source_training_sha256="f"*64,source_representation_sha256="1"*64,
           source_split_sha256="2"*64,source_pixel_sha256="3"*64,conditions=["random_vit"])
    m=dict(winner_selected=False)
    write_json(tmp_path/"experiment.json",s);write_json(tmp_path/"metrics.json",m)
    rec=dict(schema=p.SCHEMA,version=p.VERSION,run_id=tmp_path.name,spec=s,metrics=m,
             input_signature=registry.experiment_signature(s),local_artifacts=registry.snapshot(tmp_path))
    write_json(tmp_path/"record.json",rec);pin=digest(tmp_path/"record.json")
    write_json(tmp_path/"gate.json",dict(status="PASS",version=p.VERSION,record_sha256=pin,metrics=m))
    monkeypatch.setattr(p.ass,"verify_record",lambda *args:{"spec":s})
    assert p.verify_record(tmp_path,pin)==rec
    write_json(tmp_path/"metrics.json",dict(winner_selected=True))
    with pytest.raises(ValueError,match="artifact mismatch"): p.verify_record(tmp_path,pin)
