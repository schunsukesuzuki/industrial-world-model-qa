import io
import json
import zipfile
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from industrial_qa.ipad import extract_subset
from industrial_qa.dynamics import ordered_train_groups
from industrial_qa.video import VideoClips, audit_index, make_loader, sample_batches, analyze, policy_arg


def fixture(tmp_path, gap=False):
    arc=tmp_path/"fixture.zip"
    with zipfile.ZipFile(arc,"w") as z:
        for dev in ("R01","S01"):
            for seq,n,base in (("01",9,10),("02",6,100),("03",2,200)):
                for i in range(n):
                    b=io.BytesIO()
                    Image.new("RGB",(12,8),(base+i,20,30)).save(b,format="PNG")
                    k=i+1 if gap and i>=2 else i
                    z.writestr(f"IPAD_dataset/{dev}/training/frames/{seq}/{k:04}.png",b.getvalue())
            # Invalid test image must never be decoded by the training loader.
            z.writestr(f"IPAD_dataset/{dev}/testing/frames/01/0000.png",b"not an image")
    root=tmp_path/"subset"
    extract_subset(arc,root,["R01","S01"],{"source":"fixture"})
    return root


def test_boundary_and_exact_pixels(tmp_path):
    root=fixture(tmp_path)
    groups=list(ordered_train_groups(root/"dataset",["R01","S01"]))
    ds=VideoClips(groups,3,2,16)
    # Per device: 5+2+0 windows.
    assert len(ds)==14
    assert len(ds.groups)==4
    assert audit_index(ds,groups)==audit_index(ds,groups)
    for index,seq,start,base in ((0,"01",0,10),(4,"01",4,10),(5,"02",0,100),(6,"02",1,100)):
        item=ds[index]
        assert item["sequence"]==seq and item["start"]==start
        assert item["positions"].tolist()==[start,start+2,start+4]
        assert item["clip"].shape==(3,16,16,3)
        assert item["clip"].dtype==torch.uint8
        assert item["clip"][:,0,0,0].tolist()==[base+start,base+start+2,base+start+4]
    assert ds[7]["device"]=="S01"
    with pytest.raises(IndexError): ds[-1]
    with pytest.raises(IndexError): ds[len(ds)]
    with pytest.raises(TypeError): ds[1.2]


def test_replay_and_last_batch(tmp_path):
    root=fixture(tmp_path)
    groups=list(ordered_train_groups(root/"dataset",["R01","S01"]))
    ds=VideoClips(groups,3,2,16)
    a=sample_batches(ds,4,42,0,20)
    b=sample_batches(ds,4,42,0,20)
    c=sample_batches(ds,4,43,0,20)
    assert a["sha256"]==b["sha256"]!=c["sha256"]
    assert a["clips"]==14 and a["batches"]==4
    ordered=list(make_loader(ds,4,42,shuffle=False))
    assert torch.cat([x["index"] for x in ordered]).tolist()==list(range(14))
    assert ordered[-1]["clip"].shape[0]==2


def test_invalid_and_empty(tmp_path):
    root=fixture(tmp_path)
    groups=list(ordered_train_groups(root/"dataset",["R01","S01"]))
    with pytest.raises(ValueError): VideoClips(groups,0,1)
    with pytest.raises(ValueError): VideoClips(groups+groups,3,1)
    with pytest.raises(ValueError): VideoClips([(("R01","test","01"),groups[0][1])],3,1)
    ds=VideoClips(groups,32,8)
    assert len(ds)==0
    with pytest.raises(ValueError,match="No eligible"): make_loader(ds,4,42)


def test_gap_rejected(tmp_path):
    root=fixture(tmp_path,gap=True)
    with pytest.raises(ValueError,match="Nonconsecutive"):
        list(ordered_train_groups(root/"dataset",["R01","S01"]))


def test_gate_train_only_and_ineligible(tmp_path):
    root=fixture(tmp_path)
    out=tmp_path/"out"; out.mkdir()
    args=SimpleNamespace(devices=["R01","S01"],root=str(root),policies=[(3,2),(32,8)],
                         size=16,batch_size=4,workers=0,batches=2,seed=42)
    result=analyze(args,out)
    assert result["train_sequences"]==6 and result["train_frames"]==34
    assert result["test_sequences_decoded"]==0
    assert result["index_windows_verified"]==14 and result["policy_rows"]==4
    assert result["decoded_clips_first_pass"]==14
    assert [r["status"] for r in result["policies"]]==["verified","no_eligible_windows"]*2
    assert result["sampling_policy_selected"] is False
    for name in ("experiment.json","loader.json","policies.csv","report.md"):
        assert (out/name).is_file()
    assert json.loads((out/"experiment.json").read_text())["split"]=="train"


@pytest.mark.parametrize("value",["0/1","4/0","4","4/2/1","a/2","129/1"])
def test_bad_policy(value):
    with pytest.raises(ValueError): policy_arg(value)


def test_policy():
    assert policy_arg("8/1")== (8,1)


def test_sampling_reference(tmp_path):
    from industrial_qa.video import sampling_reference
    root=fixture(tmp_path)
    meta=json.loads((root/"provenance.json").read_text())
    groups=list(ordered_train_groups(root/"dataset",["R01","S01"]))
    run=tmp_path/"sampling"; run.mkdir()
    result=dict(devices=["R01","S01"],test_sequences_analyzed=0,
                train_sequences=6,train_frames=34,
                policies=[dict(device=d,length=3,stride=2,eligible_windows=7,
                               eligible_sequences=2,sequences=3) for d in ("R01","S01")])
    (run/"experiment.json").write_text(json.dumps(dict(version="0.2.3",config=dict(source=meta,split="train"))))
    (run/"sampling.json").write_text(json.dumps(result))
    (run/"gate.json").write_text(json.dumps(dict(status="PASS",version="0.2.3",**result)))
    index,info=sampling_reference(run,meta,["R01","S01"],groups)
    assert index[("R01",3,2)]["eligible_windows"]==7 and info["run"]=="sampling"
    out=tmp_path/"out"; out.mkdir()
    args=SimpleNamespace(devices=["R01","S01"],root=str(root),policies=[(3,2)],
                         size=16,batch_size=4,workers=0,batches=1,seed=42,sampling_run=str(run))
    assert all(r["sampling_reference_match"] for r in analyze(args,out)["policies"])
    result["policies"][0]["eligible_windows"]=8
    (run/"sampling.json").write_text(json.dumps(result))
    (run/"gate.json").write_text(json.dumps(dict(status="PASS",version="0.2.3",**result)))
    with pytest.raises(ValueError,match="window mismatch"): analyze(args,out)
