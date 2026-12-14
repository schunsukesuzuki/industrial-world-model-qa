import numpy as np
import pytest
from industrial_qa import assessment as a, registry
from industrial_qa.core import digest,write_json

def test_features():
    assert a.features(np.zeros((2,3),dtype=np.float32),(2,3)).dtype==np.float64
    with pytest.raises(ValueError): a.features(np.zeros((2,3)),(3,2))
    with pytest.raises(ValueError): a.features(np.array([[np.nan]]),(1,1))

def test_ranks_ties():
    np.testing.assert_array_equal(a.ranks([3,1,1,2]),[3,.5,.5,2])

def test_spearman():
    assert a.spearman([1,2,3],[3,2,1])==pytest.approx(-1)
    assert a.spearman([1,2,3],[1,1,1]) is None

def test_distances():
    np.testing.assert_allclose(a.distances([[0,0],[3,4]]),[[0,5],[5,0]])

def test_device_probe():
    x=np.array([[0.],[1.],[10.],[11.]])
    labels=["A","A","B","B"]
    rows=[dict(device=d,sequence=str(i)) for i,d in enumerate(labels)]
    assert a.device_probe(x,labels,rows)["balanced_accuracy"]==1.

def test_device_probe_ties():
    labels=["A","A","B","B"]
    rows=[dict(device=d,sequence=str(i)) for i,d in enumerate(labels)]
    r=a.device_probe(np.zeros((4,2)),labels,rows)
    assert r["abstained"]==4 and r["balanced_accuracy"]==0.

def test_motion_proxy():
    labels=["A"]*4+["B"]*4
    x=np.tile(np.arange(4,dtype=float),2)[:,None]
    m=a.motion_proxy(x,x,labels)
    assert m["A"]["spearman"]==pytest.approx(1)
    assert m["A"]["pairs"]==6 and m["A"]["valid_permutations"]==256
    assert m==a.motion_proxy(x,x,labels)

def test_temporal():
    x=np.arange(8,dtype=float)[None,:,None]
    m=a.temporal(x)
    assert m["lag_spearman_by_clip"][0]==pytest.approx(1)
    assert m["distant_adjacent_ratio_by_clip"][0]>1
    assert a.temporal(np.zeros_like(x))["distant_adjacent_ratio_by_clip"]==[None]

def test_wrong_pin(tmp_path):
    (tmp_path/"record.json").write_text("{}")
    with pytest.raises(ValueError,match="record digest mismatch"):
        a.verify_record(tmp_path,"0"*64)

def test_seal_tamper(tmp_path,monkeypatch):
    s=dict(source_view_run="parent",source_view_sha256="a"*64,source_ecf_sha256="b"*64,
           source_ablation_sha256="c"*64,source_concentration_sha256="d"*64,
           source_training_sha256="e"*64,source_representation_sha256="f"*64,
           source_split_sha256="1"*64,source_pixel_sha256="2"*64)
    m=dict(winner_selected=False)
    write_json(tmp_path/"experiment.json",s);write_json(tmp_path/"metrics.json",m)
    rec=dict(schema=a.SCHEMA,version=a.VERSION,run_id=tmp_path.name,spec=s,metrics=m,
             input_signature=registry.experiment_signature(s),local_artifacts=registry.snapshot(tmp_path))
    write_json(tmp_path/"record.json",rec);pin=digest(tmp_path/"record.json")
    write_json(tmp_path/"gate.json",dict(status="PASS",version=a.VERSION,record_sha256=pin,metrics=m))
    monkeypatch.setattr(a.va,"verify_record",lambda *args:{"spec":s})
    assert a.verify_record(tmp_path,pin)==rec
    write_json(tmp_path/"metrics.json",dict(winner_selected=True))
    with pytest.raises(ValueError,match="artifact mismatch"):
        a.verify_record(tmp_path,pin)
