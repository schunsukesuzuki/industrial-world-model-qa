"""Covariance identities and sealed fit-only integration."""
from types import SimpleNamespace

import numpy as np
import pytest

from industrial_qa import latent_covariance as lc, representation as rep
from industrial_qa.core import write_json
from test_registry import registered
from test_representation import factory


def test_exact_scatter_decomposition():
    x=np.array([[0,0],[2,0],[0,4],[2,4]],dtype=float)
    m,(total,within,between)=lc.decompose(x,["A","A","B","B"])
    np.testing.assert_allclose(total,within+between,atol=1e-14)
    np.testing.assert_allclose(within,np.diag([4/3,0]),atol=1e-14)
    np.testing.assert_allclose(between,np.diag([0,16/3]),atol=1e-14)
    assert m["between_trace_fraction"]==pytest.approx(.8)
    assert m["pc1"]["between_fraction"]==pytest.approx(1)
    assert m["devices"]["A"]["effective_rank"]==pytest.approx(1)


def test_unequal_group_sizes():
    x=np.array([[0.],[2.],[10.],[12.],[14.]])
    m,(t,w,b)=lc.decompose(x,["A","A","B","B","B"])
    assert t[0,0]==pytest.approx(np.var(x,ddof=1))
    assert w[0,0]==pytest.approx(10/4)
    assert b[0,0]==pytest.approx((2*3/5)*121/4)
    assert m["within_trace_fraction"]+m["between_trace_fraction"]==pytest.approx(1)


def test_zero_variance_and_no_pc():
    m,_=lc.decompose(np.ones((4,3)),["A","A","B","B"])
    assert m["between_trace_fraction"] is None
    assert m["pc1"]["between_fraction"] is None
    assert m["total"]["effective_rank"]==0


def test_tied_pc_direction_undefined():
    m,_=lc.decompose(np.array([[-1,0],[1,0],[0,-1],[0,1]]),["A","A","B","B"])
    assert not m["pc1"]["unique"]
    assert m["pc1"]["between_fraction"] is None


def test_bad_labels_and_nonfinite():
    with pytest.raises(ValueError,match="two observations"):
        lc.decompose(np.ones((4,2)),["A","A","A","B"])
    with pytest.raises(ValueError,match="Invalid"):
        lc.decompose(np.full((4,2),np.nan),["A","A","B","B"])


@pytest.fixture
def source(registered,tmp_path):
    root,_,_,track,parent=registered
    out=tmp_path/"representation"; out.mkdir()
    args=SimpleNamespace(record_run=str(track),record_sha256=parent["record_sha256"],
                         root=str(root),length=4,stride=1,clips=4,batch_size=2,seed=42,cpu_threads=2)
    result=rep.analyze(args,out,encoder_factory=factory)
    write_json(out/"gate.json",dict(status="PASS",version=rep.VERSION,**result))
    return out,result


def test_sealed_decomposition(source,tmp_path):
    run,parent=source
    out=tmp_path/"covariance"; out.mkdir()
    result=lc.analyze(SimpleNamespace(run=str(run),record_sha256=parent["record_sha256"]),out)
    write_json(out/"gate.json",dict(status="PASS",version=lc.VERSION,**result))
    m=result["metrics"]
    assert m["readout"]["samples"]==4
    assert m["frame_mean_patch"]["samples"]==16
    assert m["readout"]["devices"]["R01"]["samples"]==2
    assert m["reversal_by_device"]["S01"]["clips"]==2
    assert m["raw_images_decoded"]==0 and not m["inference_repeated"]
    assert not m["model_comparison_ready"]
    with np.load(out/"covariance.npz",allow_pickle=False) as c:
        np.testing.assert_allclose(c["readout_total"],c["readout_within"]+c["readout_between"],rtol=1e-8,atol=1e-10)
    assert lc.verify_record(out,result["record_sha256"])["spec"]["source_record_sha256"]==parent["record_sha256"]
    (out/"report.md").write_text("modified")
    with pytest.raises(ValueError,match="artifact mismatch"):
        lc.verify_record(out,result["record_sha256"])


def test_source_pin_rejected(source,tmp_path):
    run,_=source
    out=tmp_path/"bad"; out.mkdir()
    with pytest.raises(ValueError,match="Representation record digest mismatch"):
        lc.analyze(SimpleNamespace(run=str(run),record_sha256="0"*64),out)
    assert not (out/"record.json").exists()
