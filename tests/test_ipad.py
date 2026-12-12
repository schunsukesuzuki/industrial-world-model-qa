import io
import json
import zipfile
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
from industrial_qa.ipad import extract_subset, profile, verify_manifest, selected_devices

def image_bytes():
    b=io.BytesIO()
    Image.new("RGB",(16,12),(10,20,30)).save(b,format="JPEG")
    return b.getvalue()

def make_zip(path, labels=True, bad_labels=False):
    with zipfile.ZipFile(path,"w") as z:
        for dev in ("S01","R01","S02"):
            for split in ("training","testing"):
                for seq in ("01","02"):
                    for n in range(3):
                        z.writestr(f"IPAD_dataset/{dev}/{split}/frames/{seq}/{n:04}.jpg",image_bytes())
            if labels:
                b=io.BytesIO()
                np.save(b,np.array([[0,1,0,1,0,0] if not bad_labels else [0,1]]))
                z.writestr(f"data/frame_labels_{dev}.npy",b.getvalue())

def setup(tmp_path,labels=True,bad_labels=False):
    archive=tmp_path/"test.zip"
    make_zip(archive,labels,bad_labels)
    root=tmp_path/"subset"
    meta=extract_subset(archive,root,["R01","S01"],{"source":"synthetic fixture"})
    out=tmp_path/"out"; out.mkdir()
    args=SimpleNamespace(root=str(root),devices=["S01","R01"],size_only=False,
                         decode_all=True,labels_dir=None,require_labels=False)
    return root,meta,out,args

def test_selective_extraction_and_profile(tmp_path):
    root,meta,out,args=setup(tmp_path)
    assert meta["files"]==26
    assert not (root/"dataset/IPAD_dataset/S02").exists()
    assert verify_manifest(root,meta)==26
    result=profile(args,out)
    assert result["frames"]==24 and result["sequences"]==8
    assert result["summary"]["S01/test"]["anomaly_frames"]==2
    assert result["summary"]["R01/train"]["normal_frames"]==6
    assert result["missing_labels"]==[]
    assert result["evaluation_ready"] is False
    assert result["fps_status"]=="unknown_from_frame_files"
    assert (out/"sequences.csv").exists() and (out/"report.md").exists()

def test_missing_labels_not_invented(tmp_path):
    _,_,out,args=setup(tmp_path,labels=False)
    result=profile(args,out)
    assert result["missing_labels"]==["R01","S01"]
    assert result["summary"]["S01/test"]["anomaly_frames"] is None
    args.require_labels=True
    with pytest.raises(ValueError,match="Missing test labels"): profile(args,out)

def test_label_length_mismatch(tmp_path):
    _,_,out,args=setup(tmp_path,bad_labels=True)
    with pytest.raises(ValueError,match="label length"): profile(args,out)

def test_manifest_detects_tampering(tmp_path):
    root,meta,_,_=setup(tmp_path)
    p=next((root/"dataset").rglob("*.jpg"))
    b=p.read_bytes()
    p.write_bytes(bytes([b[0]^1])+b[1:])
    with pytest.raises(ValueError,match="SHA-256"): verify_manifest(root,meta)

def test_zip_traversal_rejected(tmp_path):
    archive=tmp_path/"bad.zip"
    with zipfile.ZipFile(archive,"w") as z:
        z.writestr("../escape.txt","bad")
    with pytest.raises(ValueError,match="unsafe"): extract_subset(archive,tmp_path/"subset",["S01"],{})
    assert not (tmp_path/"subset").exists()

def test_invalid_devices():
    with pytest.raises(ValueError): selected_devices(["S99"])

def test_no_overwrite(tmp_path):
    root,_,_,_=setup(tmp_path)
    with pytest.raises(FileExistsError): extract_subset(tmp_path/"test.zip",root,["S01"],{})
