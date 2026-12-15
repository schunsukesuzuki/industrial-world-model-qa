import pytest
from industrial_qa.real_crop_ablation import conditions, check_prefix, check_replay, paired_summary, ENDPOINTS, SEEDS

def test_conditions():
    assert len(conditions(SEEDS))==18
    assert len(conditions((42,)))==6
    with pytest.raises(ValueError):
        conditions((17,))

def test_prefix():
    a=[dict(step=i,loss=i/10,seconds=1) for i in range(1,17)]
    b=[dict(x,seconds=2) for x in a[:8]]
    check_prefix(b,a)
    b[0]["loss"]=9
    with pytest.raises(ValueError):
        check_prefix(b,a)

def test_replay():
    a=dict.fromkeys(ENDPOINTS,.5)
    a["state_sha256"]="x"
    check_replay(a,dict(a))
    with pytest.raises(ValueError):
        check_replay(dict(a,state_sha256="y"),a)
    with pytest.raises(ValueError):
        check_replay(dict(a,real_motion_rho=.3),a)

def test_paired_summary():
    results={}
    for seed,crop,steps in conditions(SEEDS):
        results[f"s{seed}_{crop}_{steps}"]=dict.fromkeys(ENDPOINTS,.2 if crop=="original" else .4)
    a=paired_summary(results,SEEDS)
    assert len(a)==4
    assert a["medium_16"]["real_motion_rho"]["median"]==pytest.approx(.2)
    assert len(a["wide_8"]["real_motion_rho"]["deltas"])==3
