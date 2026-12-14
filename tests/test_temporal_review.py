import numpy as np
import pytest
from PIL import Image
from industrial_qa import temporal_review as t


def test_distributed_anchors_and_boundaries():
    assert t.anchor_starts(48,64,16)==[(0,0,0),(.25,8,12),(.5,16,24),(.75,24,36),(1.,32,48)]
    assert t.anchor_starts(16,16,16)==[(0,0,0)]
    assert t.anchor_starts(15,20,16)==[]
    assert t.feasible_lags(0,20,16)==[0,1,2,3,4]
    assert t.feasible_lags(4,20,16)==[-4,-3,-2,-1,0]


def test_identical_motion_and_background_offset():
    a=np.linspace(0,.5,16,dtype=np.float32)[:,None,None]*np.ones((1,2,2),np.float32)
    m=t.window_metrics(a,a)
    assert m["signed_delta_ratio"]==0 and m["both_motion_supported"]
    b=a+.25
    m=t.window_metrics(a,b)
    assert m["appearance_mae"]==pytest.approx(.25)
    assert m["motion_weighted_mae"]==pytest.approx(.25)
    assert m["signed_delta_ratio"]==pytest.approx(0,abs=1e-6)


def test_reverse_motion_distinguished():
    a=np.linspace(0,1,16,dtype=np.float32)[:,None,None]
    b=a[::-1].copy()
    assert t.window_metrics(a,b)["signed_delta_ratio"]==pytest.approx(1)


def test_static_motion_abstention():
    a=np.zeros((40,2,2),np.float32)
    w=t.compare_pair(a,a)[0]
    assert all(x["best"] is None and x["zero"]["signed_delta_ratio"] is None for x in w["anchors"])
    assert t.summary(w)["selected_motion_supported"]==0


def test_one_static_not_motion_supported():
    a=np.linspace(0,1,16,dtype=np.float32)[:,None,None]
    m=t.window_metrics(a,np.zeros_like(a))
    assert m["signed_delta_ratio"]==pytest.approx(1)
    assert not m["both_motion_supported"]


def test_known_lag():
    rng=np.random.default_rng(7)
    a=rng.random((64,3,3),dtype=np.float32)
    b=np.concatenate([np.zeros_like(a[:2]),a[:-2]])
    w=t.compare_pair(a,b,windows=(16,))[0]
    mid=w["anchors"][2]
    assert mid["best"]["lag"]==2
    assert mid["best"]["signed_delta_ratio"]==0
    assert mid["zero"]["signed_delta_ratio"]>0
    assert t.summary(w)["nonzero_selected_lags"]>=1


@pytest.mark.parametrize("bad",[np.zeros((3,2)),np.full((3,2,2),np.nan),np.full((3,2,2),1.1),np.zeros((0,2,2))])
def test_bad_video(bad):
    with pytest.raises(ValueError):
        t.compare_pair(bad,np.zeros((3,2,2)))


def test_short_window_explicit():
    a=np.zeros((20,2,2))
    w=t.compare_pair(a,a)
    assert w[0]["status"]=="available"
    assert w[1]["status"]=="insufficient_frames"
    assert t.summary(w[1])["zero_delta"]["median"] is None


def candidates():
    a=("R01","train","01");b=("R01","train","02")
    p=dict(a=list(a),b=list(b),partition_a="fit",partition_b="validation",min_hamming=0)
    return a,b,p,dict(p,id="pair_0001",local_mean_mae=.1),{a:[0],b:[1]},{a:"fit",b:"validation"}


def test_candidate_lineage():
    a,b,p,row,g,part=candidates()
    assert t.candidate_rows([row],[p],g,part)==[row]
    with pytest.raises(ValueError):
        t.candidate_rows([dict(row,min_hamming=1)],[p],g,part)
    with pytest.raises(ValueError):
        t.candidate_rows([dict(row,id="../bad")],[p],g,part)
    with pytest.raises(ValueError):
        t.candidate_rows([row,row],[p,p],g,part)


def test_reject_test_partition():
    a,b,p,row,g,part=candidates()
    b2=("R01","test","02")
    g[b2]=g[b];part[b2]="validation"
    with pytest.raises(ValueError):
        t.candidate_rows([dict(row,b=list(b2))],[dict(p,b=list(b2))],g,part)


def test_synthetic_packet_and_verify(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from industrial_qa import data_review,registry,quarantine,core
    a,b,p,row,g,part=candidates()
    root=tmp_path/"data";root.mkdir()
    for k in (a,b):
        g[k]=[]
        for i in range(35):
            path=root/f"{k[2]}_{i}.png"
            Image.new("RGB",(12,12),(i*5,0,0)).save(path);g[k].append(path)
    run=tmp_path/"review";run.mkdir()
    q=tmp_path/"quarantine";q.mkdir()
    track=tmp_path/"track";track.mkdir()
    out=tmp_path/"temporal";out.mkdir()
    core.write_json(run/"pairs.json",[row])
    core.write_json(q/"near_duplicates.json",dict(pairs=[p],flagged_pairs=1,sampled_test_frames=0,test_perceptual_audited=False))
    parent=dict(spec=dict(track_run=track.name,track_sha256="a"*64,quarantine_run=q.name,split_sha256="b"*64),metrics=dict(near_pairs=1))
    reg=dict(inputs=dict(devices=["R01"],fit_sequences=1,validation_sequences=1))
    monkeypatch.setattr(data_review,"verify",lambda *args:parent)
    monkeypatch.setattr(registry,"verify_record",lambda *args:reg)
    monkeypatch.setattr(quarantine,"load_partition",lambda root,q,part,sha:[(a,g[a])] if part=="fit" else [(b,g[b])])
    monkeypatch.setattr(registry,"code_identity",lambda:{"content_sha256":"c"*64})
    monkeypatch.setattr(core,"environment",lambda device:{"device":str(device)})
    args=SimpleNamespace(run=str(run),record_sha256="d"*64,root=str(root),model_dir=None)
    result=t.packet(args,out)
    assert result["metrics"]["near_pairs"]==1
    assert result["metrics"]["candidate_frames_decoded"]==70
    assert result["metrics"]["test_pixels_decoded"]==0
    assert (out/"pair_0001_extended.png").exists()
    core.write_json(out/"gate.json",dict(status="PASS",version=t.VERSION,**result))
    assert t.verify(out,result["record_sha256"])["metrics"]==result["metrics"]
    (out/"pairs.json").write_text("{}")
    with pytest.raises(ValueError,match="artifact mismatch"):
        t.verify(out,result["record_sha256"])
