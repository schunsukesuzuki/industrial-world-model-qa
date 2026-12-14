import copy
import pytest
from industrial_qa import independent_qa as q

def test_locked_scope():
    q.require_scope("fit-audit")
    with pytest.raises(ValueError,match="LOCKED"):
        q.require_scope("locked-test")

def test_fixture():
    a=q.fixture()
    assert a["frame"]["coverage"]==.8
    assert a["frame"]["overall_recall"]==.75
    assert a["event"]["tp"]==2

def test_empty_metrics():
    a=q.frame_metrics([0,0],[0.,None],.5)
    assert a["precision"] is None and a["overall_recall"] is None
    b=q.event_metrics([0,0],[0.,None],.5)
    assert b["f1"] is None

def test_abstention_breaks_event():
    a=q.event_metrics([1,1,1],[.9,None,.9],.5)
    assert a["tp"]==0 and a["fp"]==2 and a["fn"]==1

def test_event_one_to_one():
    a=q.event_metrics([1,1,1,1,1],[.9,.9,0.,.9,.9],.5,iou=.3)
    assert a["tp"]==1 and a["fp"]==1 and a["fn"]==0

@pytest.mark.parametrize("labels,scores", [([2],[.5]),([1],[float("nan")]),([1],[True]),([1,0],[.5])])
def test_invalid_metric(labels,scores):
    with pytest.raises(ValueError):
        q.frame_metrics(labels,scores,.5)

def make():
    rows=[dict(index=i,device="R01" if i<16 else "S01",sequence=str(i),partition="fit") for i in range(32)]
    groups=q.validate_cohort(rows);cfg=dict(k=3,adapt=32)
    folds=[];scores=[]
    def phase(d,n,v):return dict(domain=d,updates=n,videos=v,presentations=n*v)
    for rank,r in enumerate(groups["R01"]):
        i=r["index"];om=groups["S01"][rank]["index"]
        folds.append(dict(clip_index=i,sequence=r["sequence"],real_train_clip_indices=[x["index"] for x in groups["R01"] if x["index"]!=i][:3],
            synthetic_train_clip_indices=[x["index"] for x in groups["S01"] if x["index"]!=om],omitted_synthetic_clip_index=om,scale2=1.,
            phases=dict(synthetic_only=[phase("S01",64,15)],real_only=[phase("R01",64,3)],
                sim_to_real=[phase("S01",32,15),phase("R01",32,3)],real_half=[phase("R01",32,3)])))
        for h in q.HORIZONS:
            scores.append(dict(clip_index=i,sequence=r["sequence"],horizon=h,errors={m:1. if m=="sim_to_real" else 2. for m in q.METHODS}))
    return scores,folds,groups,cfg

def test_audit_and_summary():
    t,_=q.audit_config(*make())
    a=q.aggregate(t)
    assert a["all"]["rows"]==64
    assert a["all"]["gains"]["real_only"]["relative_gain"]==.5
    assert a["all"]["gains"]["real_only"]["video_wins"]==16
    q.compare_summary(a,copy.deepcopy(a))
    b=copy.deepcopy(a);b["all"]["means"]["real_only"]=4
    with pytest.raises(ValueError):q.compare_summary(a,b)

def test_resampling():
    t,_=q.audit_config(*make())
    a=q.paired_distribution(t)
    assert a["point"]==.5 and a["interval"]==[.5,.5]
    assert a==q.paired_distribution(t)

def test_failure_cases():
    t,_=q.audit_config(*make())
    a=q.failure_cases(t,{i:str(i) for i in range(16)})
    assert len(a["high_residual"])==3 and not a["negative_transfer"]
    t[0,1]["sim_to_real"]=10
    assert q.failure_cases(t,{i:str(i) for i in range(16)})["negative_transfer"][0]["clip_index"]==0

@pytest.mark.parametrize("kind",["leak","budget","duplicate","negative","missing"])
def test_audit_rejects(kind):
    s,f,g,c=make()
    if kind=="leak":f[0]["real_train_clip_indices"][0]=f[0]["clip_index"]
    if kind=="budget":f[0]["phases"]["real_only"][0]["presentations"]=1
    if kind=="duplicate":s[1]=s[0]
    if kind=="negative":s[0]["errors"]["real_only"]=-1
    if kind=="missing":s.pop()
    with pytest.raises(ValueError):q.audit_config(s,f,g,c)
