import csv
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from industrial_qa.sampling import (LENGTHS,STRIDES,span,windows,signal_proxies,
                                    token_cost,compare,pareto,load_run,analyze)
from industrial_qa.dynamics import analyze as dynamics_analyze
from test_dynamics import fixture

CFG={"global_size":112,"local_size":48,"keep_global":5,"keep_local":1,"num_locals":4}

def test_span_and_windows():
    assert span(8,2)==15
    assert windows(15,8,2)==1
    assert windows(14,8,2)==0
    assert windows(16,8,2)==2

def test_common_support_and_identity():
    x=.5+.2*np.sin(2*np.pi*np.arange(120)/24)
    p=signal_proxies(x)
    assert p[1]["retention"]==1 and p[1]["nmse"]==0
    assert {v["reference_samples"] for v in p.values()}=={106}
    assert p[2]["retention"]>p[8]["retention"]
    assert all(0<=v["retention"]<=1 for v in p.values())

def test_alias_risk():
    x=.5+.2*np.sin(2*np.pi*np.arange(128)/4)
    p=signal_proxies(x)
    assert p[8]["alias_power"]>.99
    assert p[1]["alias_power"]<.01
    assert p[8]["retention"]<p[1]["retention"]

@pytest.mark.parametrize("x,status",[(np.ones(100),"low_variance"),(np.arange(8),"too_short")])
def test_proxy_abstention(x,status):
    p=signal_proxies(x)
    assert all(v["status"]==status and v["retention"] is None for v in p.values())

def test_nonfinite_proxy():
    with pytest.raises(ValueError,match="finite"): signal_proxies([0,np.nan])

def test_token_budget():
    r=token_cost(8,CFG)
    assert r["train_global_tokens"]==41
    assert r["train_local_tokens"]==9
    assert r["train_total_tokens"]==77
    assert r["train_attention_proxy"]==2005
    assert r["full_global_tokens"]==393

def records():
    return [{"device":"S01","sequence":"001","frames":121,"period":24,
             "signal":.5+.2*np.sin(2*np.pi*np.arange(120)/24)},
            {"device":"S01","sequence":"002","frames":21,"period":None,
             "signal":np.ones(20)},
            {"device":"R01","sequence":"001","frames":81,"period":None,
             "signal":.5+.1*np.sin(2*np.pi*np.arange(80)/16)}]

def test_comparison_and_denominators():
    rows,detail=compare(records(),CFG)
    assert len(rows)==32 and len(detail)==48
    by={(r["device"],r["length"],r["stride"]):r for r in rows}
    r=by["S01",8,4]
    assert r["span"]==29 and r["eligible_sequences"]==1 and r["eligible_windows"]==93
    assert r["safe_cycle_fraction"]==1 and r["known_period_sequences"]==1
    assert r["proxy_sequences"]==1 and r["mean_retention"] is not None
    assert by["S01",32,8]["safe_cycle_fraction"]==0
    assert by["R01",8,2]["safe_cycle_fraction"] is None

def test_pareto_and_missing():
    rows,_=compare(records(),CFG)
    for dev in ("R01","S01"):
        r=[v for v in rows if v["device"]==dev]
        f=pareto(r)
        assert f["candidates"] and f["selection_status"]=="no_policy_selected"
        assert {"length":32,"stride":8} not in f["candidates"]
        if dev=="R01": assert "safe_cycle_fraction" in f["excluded_missing_objectives"]
    common={"eligible_sequences":1,"eligible_fraction":1.0,"safe_cycle_fraction":1.0,
            "mean_retention":.9,"mean_alias_power":.01}
    a={**common,"length":4,"stride":1,"train_attention_proxy":50}
    b={**common,"length":8,"stride":1,"train_attention_proxy":100}
    assert pareto([a,b])["candidates"]==[{"length":4,"stride":1}]

@pytest.fixture
def source(tmp_path):
    root=fixture(tmp_path)
    run=tmp_path/"dynamics";run.mkdir()
    args=SimpleNamespace(devices=["S01"],root=str(root),resize=32,min_period=4,max_period=20,
                         min_cycles=3,min_acf=.45,min_spectral_fraction=.15)
    result=dynamics_analyze(args,run)
    (run/"gate.json").write_text(json.dumps({"status":"PASS","version":"0.2.2",**result}))
    return root,run

def test_integration(source,tmp_path):
    root,run=source
    out=tmp_path/"sampling";out.mkdir()
    args=SimpleNamespace(devices=["S01"],root=str(root),dynamics_run=str(run),verify_signals=True)
    result=analyze(args,out)
    assert result["train_frames"]==61 and result["test_sequences_analyzed"]==0
    assert result["policy_rows"]==16 and result["sequence_policy_rows"]==16
    assert result["signal_redecoded"] is True and result["sampling_policy_selected"] is False
    assert all((out/n).is_file() for n in ("experiment.json","sampling.json","decision.json",
                    "policies.csv","sequences.csv","report.md","pareto.png","coverage.png"))

def test_failed_source_gate(source):
    root,run=source
    p=run/"gate.json";g=json.loads(p.read_text());g["status"]="FAIL";p.write_text(json.dumps(g))
    with pytest.raises(ValueError,match="Incompatible"): load_run(run,root,["S01"])

def test_tampered_signal(source):
    root,run=source
    p=run/"signals.jsonl";r=json.loads(p.read_text());r["motion_energy"][0]=2
    p.write_text(json.dumps(r)+"\n")
    with pytest.raises(ValueError,match="Invalid dynamics signal"): load_run(run,root,["S01"])

def test_manifest_mismatch(source):
    root,run=source
    p=root/"provenance.json";m=json.loads(p.read_text());m["source"]="changed";p.write_text(json.dumps(m))
    with pytest.raises(ValueError,match="Incompatible"): load_run(run,root,["S01"])
