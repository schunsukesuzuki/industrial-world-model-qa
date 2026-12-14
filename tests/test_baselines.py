"""Baseline score and source replay regression tests."""
from types import SimpleNamespace

import numpy as np
import pytest

from industrial_qa import baselines as bl, latent_covariance as lc
from industrial_qa.core import write_json
from test_registry import registered
from test_latent_covariance import source


def test_pixel_motion_contract():
    x=np.zeros((2,112,112,3),dtype=np.uint8)
    x[1]=255
    p,m=bl.pixel_motion(x)
    assert p.shape==(588,) and m.shape==(1,)
    np.testing.assert_allclose(p,.5)
    np.testing.assert_allclose(m,1.)


def test_static_motion_and_dtype():
    x=np.full((4,112,112,3),128,dtype=np.uint8)
    p,m=bl.pixel_motion(x)
    assert m[0]==0
    np.testing.assert_allclose(p,128/255)
    with pytest.raises(ValueError,match="Expected uint8"):
        bl.pixel_motion(x.astype(float))


def rows(keys):
    return [dict(index=i,device=d,sequence=s,partition="fit") for i,(d,s) in enumerate(keys)]


def features(values):
    x=np.array(values,dtype=float).reshape(-1,1)
    return {k:x for k in bl.METHODS}


def select(scores,index,mode,method="pixel"):
    return next(s for s in scores if (s["index"],s["reference_mode"],s["method"])==(index,mode,method))


def test_excludes_whole_query_sequence_equal_video_weight():
    rr=rows([("A","1"),("A","1"),("A","2"),("B","3"),("B","3"),("B","3")])
    scores=bl.score_features(features([0,100,10,30,30,30]),rr)
    pooled=select(scores,0,"pooled")
    assert pooled["score"]==20 and pooled["reference_sequences"]==2 and pooled["reference_clips"]==4
    assert select(scores,0,"device")["score"]==10
    assert select(scores,1,"pooled")["score"]==80


def test_device_no_reference_abstains():
    rr=rows([("A","1"),("B","2")])
    scores=bl.score_features(features([0,2]),rr)
    assert select(scores,0,"device")["score"] is None
    assert select(scores,0,"device")["status"]=="no_reference"
    assert select(scores,0,"pooled")["score"]==2
    assert sum(s["abstained"] for s in bl.summarize(scores))==6


def test_zero_and_nonfinite():
    rr=rows([("A","1"),("A","2")])
    assert all(s["score"]==0 for s in bl.score_features(features([3,3]),rr))
    with pytest.raises(ValueError,match="Invalid baseline"):
        bl.score_features(features([float("nan"),3]),rr)


def test_nonfit_rejected():
    rr=rows([("A","1"),("A","2")]); rr[1]["partition"]="validation"
    with pytest.raises(ValueError,match="fit clip"):
        bl.score_features(features([1,2]),rr)


@pytest.fixture
def covariance(source,tmp_path):
    run,parent=source
    out=tmp_path/"covariance"; out.mkdir()
    res=lc.analyze(SimpleNamespace(run=str(run),record_sha256=parent["record_sha256"]),out)
    write_json(out/"gate.json",dict(status="PASS",version=lc.VERSION,**res))
    return out,res


def test_sealed_baseline(covariance,registered,tmp_path):
    cov,parent=covariance
    root,*_=registered
    out=tmp_path/"baselines"; out.mkdir()
    res=bl.analyze(SimpleNamespace(run=str(cov),record_sha256=parent["record_sha256"],root=str(root)),out)
    write_json(out/"gate.json",dict(status="PASS",version=bl.VERSION,**res))
    m=res["metrics"]
    assert m["clips"]==4 and m["score_rows"]==24 and m["scored_rows"]==24
    assert m["feature_dimensions"]=={"pixel":588,"motion":1,"random":192}
    assert m["pixel_replay_match"] and not m["inference_repeated"]
    assert m["decoded_fit_frames"]==16 and m["test_clips"]==0
    assert not m["model_comparison_ready"] and not m["threshold_selected"]
    assert bl.verify_record(out,res["record_sha256"])["spec"]["source_covariance_sha256"]==parent["record_sha256"]
    (out/"scores.csv").write_text("modified")
    with pytest.raises(ValueError,match="Baseline artifact mismatch"):
        bl.verify_record(out,res["record_sha256"])


def test_wrong_parent_pin(covariance,tmp_path):
    cov,_=covariance
    out=tmp_path/"bad"; out.mkdir()
    with pytest.raises(ValueError,match="Decomposition record digest mismatch"):
        bl.analyze(SimpleNamespace(run=str(cov),record_sha256="0"*64,root=None),out)
    assert not (out/"record.json").exists()
