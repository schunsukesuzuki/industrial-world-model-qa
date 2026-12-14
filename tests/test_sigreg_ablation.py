import pytest
from industrial_qa import sigreg_ablation as a, registry
from industrial_qa.core import write_json,digest

def history():
    return [dict(step=1,clip_row_indices=[0,1],loss=.32,invariance=.2,sigreg=2.,grad_norm=1.,seconds=.1)]

def test_config_only_weight():
    for w in a.WEIGHTS:
        c=a.arm_config(a.BASE_CONFIG,w)
        assert c["sigreg_weight"]==w
        assert dict(c,sigreg_weight=.06)==a.BASE_CONFIG

def test_config_reject():
    with pytest.raises(ValueError):
        a.arm_config(dict(a.BASE_CONFIG,seed=43),.06)
    with pytest.raises(ValueError):
        a.arm_config(a.BASE_CONFIG,.5)

def test_history():
    a.check_history(history(),[[0,1]],.06)
    h=history(); h[0]["loss"]=.2
    a.check_history(h,[[0,1]],0.)

def test_history_bad_loss():
    with pytest.raises(ValueError,match="Loss identity"):
        a.check_history(history(),[[0,1]],.18)

def test_history_bad_schedule():
    with pytest.raises(ValueError,match="Batch schedule"):
        a.check_history(history(),[[1,0]],.06)

def test_baseline_replay():
    h=history(); x=history(); x[0]["seconds"]=10.
    a.baseline_replay(h,x,("a","b"),("a","b"))
    x[0]["sigreg"]=3.
    with pytest.raises(ValueError,match="numerical replay"):
        a.baseline_replay(h,x,("a","b"),("a","b"))

def test_baseline_state():
    with pytest.raises(ValueError,match="state replay"):
        a.baseline_replay(history(),history(),("a","c"),("a","b"))

def test_endpoints():
    m=dict(after=dict(trace=dict(within=2.,between=8.),between_trace_fraction=.8),trace_ratio=dict(within=.5),cka_within=.7)
    assert a.endpoints(m)==dict(within_retention=.5,between_within_ratio=4.,between_trace_fraction=.8,within_cka=.7)

def test_wrong_pin(tmp_path):
    (tmp_path/"record.json").write_text("{}")
    with pytest.raises(ValueError,match="record digest mismatch"):
        a.verify_record(tmp_path,"0"*64)

def test_seal_tamper(tmp_path,monkeypatch):
    s=dict(source_concentration_run="parent",source_concentration_sha256="a"*64,
           source_training_sha256="b"*64,source_representation_sha256="c"*64,
           source_split_sha256="d"*64,source_pixel_sha256="e"*64)
    m=dict(winner_selected=False)
    write_json(tmp_path/"experiment.json",s); write_json(tmp_path/"metrics.json",m)
    rec=dict(schema=a.SCHEMA,version=a.VERSION,run_id=tmp_path.name,spec=s,metrics=m,
             input_signature=registry.experiment_signature(s),local_artifacts=registry.snapshot(tmp_path))
    write_json(tmp_path/"record.json",rec); pin=digest(tmp_path/"record.json")
    write_json(tmp_path/"gate.json",dict(status="PASS",version=a.VERSION,record_sha256=pin,metrics=m))
    monkeypatch.setattr(a.conc,"verify_record",lambda *args:{"spec":s})
    assert a.verify_record(tmp_path,pin)==rec
    write_json(tmp_path/"metrics.json",dict(winner_selected=True))
    with pytest.raises(ValueError,match="artifact mismatch"):
        a.verify_record(tmp_path,pin)
