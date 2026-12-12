"""Tests for the actual IPAD mirror per-sequence label layout."""
from pathlib import Path
import numpy as np
import pytest
from industrial_qa.ipad import label_tests

def rows():
    return [{"device": dev, "split": "test", "sequence": seq,
             "frames": n, "normal_frames": None, "anomaly_frames": None,
             "label_status": "missing"}
            for dev in ("R01", "S01") for seq, n in (("001", 3), ("002", 2))]

def put(root, dev, seq, values):
    p = root / "IPAD_dataset" / dev / "test_label" / (seq+".npy")
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, np.asarray(values))
    return p

def complete(root):
    for dev in ("R01", "S01"):
        put(root, dev, "001", [0, 1, 0])
        put(root, dev, "002", [[1], [0]])

def test_per_sequence_device_and_id_mapping(tmp_path):
    complete(tmp_path)
    put(tmp_path, "R01", "001", [[1,1,0]])
    r = rows()
    d = label_tests(tmp_path, r, ["R01","S01"])
    assert d["R01"]["anomaly_frames"] == 3
    assert d["S01"]["anomaly_frames"] == 2
    assert d["R01"]["normal_frames"] == 2
    assert d["R01"]["format"] == "per_sequence_npy"
    assert d["R01"]["sequence_labels"]["001"]["shape"] == [1,3]
    assert r[0]["anomaly_frames"] == 2 and r[2]["anomaly_frames"] == 1
    assert d["S01"]["missing_sequences"] == []

def test_incomplete_sequence_labels(tmp_path):
    complete(tmp_path)
    (tmp_path/"IPAD_dataset/R01/test_label/002.npy").unlink()
    r = rows()
    d = label_tests(tmp_path, r, ["R01","S01"])
    assert d["R01"]["status"] == "missing"
    assert d["R01"]["missing_sequences"] == ["002"]
    assert d["R01"]["anomaly_frames"] is None
    assert r[1]["anomaly_frames"] is None

def test_extra_sequence_rejected(tmp_path):
    complete(tmp_path)
    put(tmp_path,"R01","003",[1])
    with pytest.raises(ValueError, match="without matching"):
        label_tests(tmp_path,rows(),["R01","S01"])

def test_wrong_length_rejected(tmp_path):
    complete(tmp_path)
    put(tmp_path,"R01","001",[1,0])
    with pytest.raises(ValueError, match="label length"):
        label_tests(tmp_path,rows(),["R01","S01"])

@pytest.mark.parametrize("bad", [[0,2,1], [0,float("nan"),1], [[0,1],[1,0]], ["0","1","0"]])
def test_nonbinary_or_bad_shape_rejected(tmp_path,bad):
    complete(tmp_path)
    put(tmp_path,"R01","001",bad)
    with pytest.raises(ValueError, match="non-binary or unsupported"):
        label_tests(tmp_path,rows(),["R01","S01"])

def test_duplicate_sequence_rejected(tmp_path):
    dataset = tmp_path/"dataset"; external = tmp_path/"external"
    complete(dataset)
    put(external,"R01","001",[0,1,0])
    with pytest.raises(ValueError,match="Duplicate sequence"):
        label_tests(dataset,rows(),["R01","S01"],external)

def test_aggregate_agreement(tmp_path):
    complete(tmp_path)
    np.save(tmp_path/"frame_labels_R01.npy",np.array([[0,1,0,1,0]]))
    d=label_tests(tmp_path,rows(),["R01","S01"])
    assert d["R01"]["device_wide_label"]["shape"] == [1,5]
    np.save(tmp_path/"frame_labels_R01.npy",np.array([1,0,0,1,0]))
    with pytest.raises(ValueError,match="disagree"):
        label_tests(tmp_path,rows(),["R01","S01"])
