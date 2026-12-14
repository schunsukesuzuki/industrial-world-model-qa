import csv
import numpy as np
import pytest
from PIL import Image
from industrial_qa import data_review as d


def test_local_boundary():
    assert d.local_pairs(0,2,4,4)==[(0,2),(1,3)]


@pytest.mark.parametrize("bad", [[-1],[3],[0,0],[2,1],[True],[]])
def test_invalid_positions(bad):
    with pytest.raises(ValueError):
        d.positions(bad,3)


def test_mae():
    assert d.mae(np.zeros((2,2)),np.ones((2,2)))==1
    assert d.mae(np.ones((2,2)),np.ones((2,2)))==0
    with pytest.raises(ValueError):
        d.mae(np.ones((2,2)),np.ones((1,2)))


def test_motion_abstention_and_correlation():
    a=[np.full((2,2),v) for v in (0.,.1,.4,.8)]
    assert d.motion_correlation(a,a)["motion_correlation"]==pytest.approx(1)
    b=[np.zeros((2,2))]*4
    assert d.motion_correlation(a,b)["motion_correlation"] is None
    assert d.motion_correlation(a[:2],a[:2])["motion_correlation"] is None


def fixture():
    a=("R01","train","01");b=("R01","train","02")
    p=dict(a=list(a),b=list(b),partition_a="fit",partition_b="validation",
           min_hamming=0,frame_a=2,frame_b=2,matching_pairs=3,
           sampled_a=5,sampled_b=5,matched_a=3,matched_b=3)
    return a,b,p,{a:list(range(5)),b:list(range(5))},{a:"fit",b:"validation"}


def test_pair_diagnostics():
    a,b,p,g,part=fixture()
    row=d.pair_diagnostics(p,g,part,read=lambda x:np.full((2,2),x/4))
    assert row["local_positions"]==[[i,i] for i in range(5)]
    assert row["local_mean_mae"]==0
    assert row["anchor_mae"]==0


def test_pair_rejects_partition_mismatch():
    a,b,p,g,part=fixture()
    part[b]="fit"
    with pytest.raises(ValueError):
        d.pair_diagnostics(p,g,part,read=lambda x:pytest.fail("must not decode"))


def test_pair_order():
    a,b,p,g,part=fixture()
    row=d.pair_diagnostics(p,g,part,read=lambda x:np.full((2,2),x/4))
    assert d.pair_order(row)<d.pair_order(dict(row,local_mean_mae=.1))
    assert d.pair_order(row)<d.pair_order(dict(row,matched_a=2))


def test_clip_support():
    key=("S01","train","1")
    row=dict(device="S01",sequence="1",partition="fit",index=9,start=2,positions=list(range(2,18,2)))
    k,pos,pre,post=d.clip_support(row,{key:list(range(20))},{key:"fit"})
    assert k==key and pos==row["positions"] and pre==[0] and post==[18]
    with pytest.raises(ValueError):
        d.clip_support(row,{key:list(range(20))},{key:"validation"})


def score_fixture():
    row=dict(index=5,device="R01",sequence="1")
    hs=[dict(horizon=h,rank_score=.25,robust_z=None,error=1.) for h in range(1,5)]
    s=dict(clip_index=5,device="R01",sequence="1",methods={m:dict(horizons=hs) for m in d.METHODS})
    return row,s


def test_clip_score_join():
    row,s=score_fixture()
    output=d.clip_scores([row],{"random":[s]},["random"])
    assert d.horizon_summary(output[5])=={m:[.25]*4 for m in d.METHODS}
    with pytest.raises(ValueError):
        d.clip_scores([row],{"random":[s,s]},["random"])
    with pytest.raises(ValueError):
        d.clip_scores([row],{"random":[dict(s,sequence="2")]},["random"])


def test_contact_sheet_and_template(tmp_path):
    source=tmp_path/"frame.png"
    Image.new("RGB",(20,12),"red").save(source)
    out=tmp_path/"sheet.png"
    d.sheet([[(source,"A")],[(source,"B")]],out)
    with Image.open(out) as image:
        assert image.size==(160,268)
    template=tmp_path/"review.csv"
    d.review_template(template,[{"id":"pair_0001"}],[{"index":5}])
    with template.open() as f:
        rows=list(csv.DictReader(f))
    assert [r["disposition"] for r in rows]==["unreviewed","unreviewed"]
    assert [r["id"] for r in rows]==["pair_0001","5"]


def test_html_escape_and_report(tmp_path):
    row,s=score_fixture()
    scores={"a<script>":s["methods"]}
    clip=dict(row,priority=None,positions=list(range(8)),image="clip_5.png",
              median_rank_by_horizon=d.horizon_summary(scores),scores=scores)
    d.index_html(tmp_path,[],[clip])
    text=(tmp_path/"index.html").read_text()
    assert "a&lt;script&gt;" in text and "a<script>" not in text
    assert "clip_5.png" in text and "null" in text
