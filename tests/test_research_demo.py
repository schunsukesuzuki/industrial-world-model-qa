import hashlib
import json
import pytest
from industrial_qa import research_demo as d


def cohort():
    return [dict(index=i,device="R01" if i<16 else "S01",sequence=f"seq{i}",partition="fit",
                 start=2,positions=list(range(2,18,2))) for i in range(32)]


def test_clip_inventory():
    rows=cohort();review=[dict(r,image=f"clip_{r['index']}.png") for r in rows]
    a=d.clip_inventory(rows,review)
    assert len(a)==16 and all(r["device"]=="R01" and r["decision"]=="ABSTAIN" and r["threshold"] is None for r in a)
    assert a[0]["origin"]==8 and a[0]["stride"]==2


@pytest.mark.parametrize("kind",["heldout","positions","image","mismatch","missing"])
def test_clip_inventory_rejects(kind):
    rows=cohort();review=[dict(r,image=f"clip_{r['index']}.png") for r in rows]
    if kind=="heldout":rows[0]["partition"]="test"
    if kind=="positions":rows[0]["positions"]=[2,4,6,8,10,12,14,17];review[0]["positions"]=rows[0]["positions"]
    if kind=="image":review[0]["image"]="../clip_0.png"
    if kind=="mismatch":review[0]["sequence"]="other"
    if kind=="missing":review.pop()
    with pytest.raises(ValueError):d.clip_inventory(rows,review)


def test_sheet(tmp_path):
    p=tmp_path/"clip_0.png";raw=d.PNG+b"fixture";p.write_bytes(raw)
    expected=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    assert d.encode_sheet(p,expected).startswith("data:image/png;base64,")
    p.write_bytes(d.PNG+b"changed")
    with pytest.raises(ValueError):d.encode_sheet(p,expected)


def test_script_json():
    v={"sequence":"</script><script>alert(1)</script> & 日本語"}
    s=d.script_json(v)
    assert "</script>" not in s and "<" not in s and "&" not in s and json.loads(s)==v


def test_html_offline_contract():
    s=d.render_html({"sequence":"</script>","decision":"ABSTAIN"})
    assert "connect-src 'none'" in s and "ABSTAIN" in s and "threshold not calibrated" in s
    assert 'src="http' not in s and 'href="http' not in s
    assert r"\u003c/script\u003e" in s


def score_fixture():
    clips=[dict(index=0,sequence="seq0")]
    rows=[dict(clip_index=0,sequence="seq0",horizon=h,errors={m:float(h) for m in d.METHODS}) for h in d.HORIZONS]
    return rows,clips


def test_score_inventory():
    rows,clips=score_fixture()
    a=d.score_inventory(rows,clips)
    assert len(a["0"])==4 and a["0"][3]["sim_to_real"]==4


@pytest.mark.parametrize("kind",["duplicate","negative","missing","wrongclip","nan"])
def test_score_rejects(kind):
    rows,clips=score_fixture()
    if kind=="duplicate":rows[1]=rows[0]
    if kind=="negative":rows[0]["errors"]["sim_to_real"]=-1
    if kind=="missing":rows.pop()
    if kind=="wrongclip":rows[0]["clip_index"]=1
    if kind=="nan":rows[0]["errors"]["sim_to_real"]=float("nan")
    with pytest.raises(ValueError):d.score_inventory(rows,clips)


def test_scope():
    m=dict(scientific_validation="pending",locked_test_authorized=False,threshold_calibrated=False,
        normality_verified=False,model_comparison_ready=False,near_review_required=True,winner_selected=False,
        raw_images_decoded=0,validation_clips=0,test_clips=0,quarantine_clips=0,real_labels_read=0)
    d.scope(m)
    for k in ("locked_test_authorized","threshold_calibrated","normality_verified","winner_selected","test_clips"):
        with pytest.raises(ValueError):d.scope(dict(m,**{k:True}))


def test_compact_resources():
    t=dict(median_ms=.01,p95_ms=.02,p99_ms=.03,units_per_second=100)
    a=dict(resident={"1":t,"16":t})
    out=d.compact_resources([dict(condition="x",dimension=192,numpy_float64=a,torch_cpu_float32=a,torch_mps_float32=None)],["x"])
    assert out["x"]["backends"]["torch_mps_float32"] is None
    assert out["x"]["backends"]["torch_cpu_float32"]["1"]["median_ms"]==.01
