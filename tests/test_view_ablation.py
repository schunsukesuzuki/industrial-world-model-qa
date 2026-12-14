import numpy as np
import pytest
import torch
from industrial_qa import view_ablation as v, sigreg_ablation as a, registry
from industrial_qa.core import write_json,digest

def test_baseline_config():
    assert v.arm_config(a.BASE_CONFIG,"baseline")==a.BASE_CONFIG

def test_one_factor_per_arm():
    for tag in v.ARMS[1:]:
        cfg=v.arm_config(a.BASE_CONFIG,tag)
        assert {k for k in cfg if cfg[k]!=a.BASE_CONFIG.get(k)}==set(v.CHANGES[tag])
        assert cfg["sigreg_weight"]==.06 and cfg["batch_size"]==4

def test_reject_config():
    with pytest.raises(ValueError): v.arm_config(dict(a.BASE_CONFIG,seed=43),"baseline")
    with pytest.raises(ValueError): v.arm_config(a.BASE_CONFIG,"unknown")

def test_token_counts():
    assert [v.token_counts(v.arm_config(a.BASE_CONFIG,t),8)["total_patch_tokens_per_clip"] for t in v.ARMS]==[72,112,168,72]

def test_invalid_token_budget():
    with pytest.raises(ValueError): v.token_counts(dict(a.BASE_CONFIG,keep_local=10),8)

def test_feature_replay():
    xs=[np.ones((2,3))]*3
    v.check_features(xs,xs)
    with pytest.raises(ValueError,match="feature replay"):
        v.check_features(xs,[np.zeros((2,3))]*3)

def test_feature_shape():
    with pytest.raises(ValueError,match="feature replay"):
        v.check_features([np.ones((2,3))]*3,[np.ones((1,3))]*3)

def test_rng():
    x=torch.tensor([1,2]); y=torch.tensor([3,4])
    v.check_rng(x,y,x,y)
    with pytest.raises(ValueError,match="Random stream"):
        v.check_rng(x,y,y,x)

def test_wrong_pin(tmp_path):
    (tmp_path/"record.json").write_text("{}")
    with pytest.raises(ValueError,match="record digest mismatch"):
        v.verify_record(tmp_path,"0"*64)

def test_seal_tamper(tmp_path,monkeypatch):
    s=dict(source_ecf_run="parent",source_ecf_sha256="a"*64,
           source_ablation_sha256="b"*64,source_concentration_sha256="c"*64,
           source_training_sha256="d"*64,source_representation_sha256="e"*64,
           source_split_sha256="f"*64,source_pixel_sha256="1"*64)
    m=dict(winner_selected=False)
    write_json(tmp_path/"experiment.json",s);write_json(tmp_path/"metrics.json",m)
    rec=dict(schema=v.SCHEMA,version=v.VERSION,run_id=tmp_path.name,spec=s,metrics=m,
             input_signature=registry.experiment_signature(s),local_artifacts=registry.snapshot(tmp_path))
    write_json(tmp_path/"record.json",rec);pin=digest(tmp_path/"record.json")
    write_json(tmp_path/"gate.json",dict(status="PASS",version=v.VERSION,record_sha256=pin,metrics=m))
    monkeypatch.setattr(v.ecf,"verify_record",lambda *args:{"spec":s})
    assert v.verify_record(tmp_path,pin)==rec
    write_json(tmp_path/"metrics.json",dict(winner_selected=True))
    with pytest.raises(ValueError,match="artifact mismatch"):
        v.verify_record(tmp_path,pin)
