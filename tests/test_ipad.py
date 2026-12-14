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


# Regression: actual IPAD mirror uses 2-digit folders and 3-digit NPY stems.
def make_padded_label_fixture(tmp_path, video_ids=("01", "02"), label_ids=("001", "002")):
    from industrial_qa.ipad import find_sequences, profile_sequence
    dataset = tmp_path / "dataset"
    for dev in ("R01", "S01"):
        for split in ("training", "testing"):
            for seq in video_ids:
                for i in range(3):
                    p = dataset / dev / split / "frames" / seq / f"{i:04}.jpg"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(image_bytes())
        for i, seq in enumerate(label_ids):
            p = dataset / dev / "test_label" / f"{seq}.npy"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, np.array([0, 1, i % 2], dtype=np.uint8))
    groups = find_sequences(dataset, ["R01", "S01"])
    rows = [profile_sequence(k, v, True) for k, v in sorted(groups.items())]
    return dataset, rows

def test_padded_ipad_sequence_labels(tmp_path):
    from industrial_qa.ipad import label_tests
    dataset, rows = make_padded_label_fixture(tmp_path)
    result = label_tests(dataset, rows, ["R01", "S01"])
    for dev in ("R01", "S01"):
        assert result[dev]["missing_sequences"] == []
        assert result[dev]["anomaly_frames"] == 3
        assert result[dev]["sequence_labels"]["01"]["file"] == "001.npy"
        assert result[dev]["sequence_labels"]["01"]["canonical_sequence_id"] == "1"
        assert result[dev]["sequence_labels"]["02"]["label_id"] == "002"
        assert [r["anomaly_frames"] for r in rows if r["device"] == dev and r["split"] == "test"] == [1, 2]

def test_padded_label_collision(tmp_path):
    from industrial_qa.ipad import label_tests
    dataset, rows = make_padded_label_fixture(tmp_path, label_ids=("001", "01"))
    with pytest.raises(ValueError, match="Duplicate sequence label"):
        label_tests(dataset, rows, ["R01", "S01"])

def test_padded_video_collision(tmp_path):
    from industrial_qa.ipad import label_tests
    dataset, rows = make_padded_label_fixture(tmp_path, video_ids=("01", "001"))
    with pytest.raises(ValueError, match="test sequence ID collision"):
        label_tests(dataset, rows, ["R01", "S01"])

def test_padded_label_wrong_length(tmp_path):
    from industrial_qa.ipad import label_tests
    dataset, rows = make_padded_label_fixture(tmp_path)
    np.save(dataset / "R01/test_label/001.npy", np.array([0, 1]))
    with pytest.raises(ValueError, match="label length"):
        label_tests(dataset, rows, ["R01", "S01"])

def test_padded_missing_and_extra_ids(tmp_path):
    from industrial_qa.ipad import label_tests
    dataset, rows = make_padded_label_fixture(tmp_path, label_ids=("001",))
    result = label_tests(dataset, rows, ["R01", "S01"])
    assert result["R01"]["missing_sequences"] == ["02"]
    assert result["R01"]["anomaly_frames"] is None
    np.save(dataset / "R01/test_label/003.npy", np.array([0, 1, 0]))
    with pytest.raises(ValueError, match="without matching test sequences"):
        label_tests(dataset, rows, ["R01", "S01"])

def test_canonical_sequence_id_is_narrow():
    from industrial_qa.ipad import canonical_sequence_id
    assert canonical_sequence_id("001") == "1"
    assert canonical_sequence_id("00") == "0"
    for value in ("cam01", "x/01", "01a", " 01", "０１"):
        assert canonical_sequence_id(value) == value
