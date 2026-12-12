import zipfile
import io
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
from industrial_qa.dynamics import period_diagnostics, motion_energy, ordered_train_groups, analyze
from industrial_qa.ipad import extract_subset

def test_known_period():
    t=np.arange(240)
    result,acf,f,p=period_diagnostics(.2+.1*np.sin(2*np.pi*t/12))
    assert result["status"]=="candidate"
    assert result["period_candidate_frames"]==12
    assert abs(result["fft_period_frames"]-12)<1

@pytest.mark.parametrize("signal,status",[(np.ones(100),"low_variance"),
    (np.arange(100,dtype=float),"low_variance_after_detrend"),
    (np.arange(5),"too_short")])
def test_abstention(signal,status):
    result,*_=period_diagnostics(signal)
    assert result["status"]==status and result["period_candidate_frames"] is None

def test_nonfinite():
    with pytest.raises(ValueError,match="finite"): period_diagnostics([0,np.nan,1])

def test_motion(tmp_path):
    paths=[]
    for i,v in enumerate([0,255,255,0]):
        p=tmp_path/f"{i:03}.png"; Image.new("L",(8,8),v).save(p); paths.append(p)
    np.testing.assert_allclose(motion_energy(paths),[1,0,1])

def fixture(tmp_path,gap=False):
    arc=tmp_path/"dataset.zip"
    with zipfile.ZipFile(arc,"w") as z:
        for split in ("training","testing"):
            for i in range(61 if split=="training" else 3):
                # Test bytes deliberately invalid: manifest check must not decode test frames.
                b=io.BytesIO()
                if split=="training":
                    Image.new("L",(12,12),int(128+100*np.sin(2*np.pi*i/12))).save(b,format="PNG")
                else: b.write(b"not an image")
                k=i+1 if gap and split=="training" and i>=2 else i
                z.writestr(f"IPAD_dataset/S01/{split}/frames/001/{k:04}.png",b.getvalue())
    root=tmp_path/"subset"; extract_subset(arc,root,["S01"],{"source":"fixture"})
    return root

def test_train_only_integration(tmp_path):
    root=fixture(tmp_path)
    out=tmp_path/"out"; out.mkdir()
    args=SimpleNamespace(devices=["S01"],root=str(root),resize=32,min_period=4,max_period=20,
                         min_cycles=3,min_acf=.45,min_spectral_fraction=.15)
    r=analyze(args,out)
    assert r["train_frames"]==61 and r["motion_samples"]==60
    assert r["test_sequences_analyzed"]==0 and r["fps"] is None
    assert r["sampling_policy_selected"] is False
    assert all((out/name).is_file() for name in ["experiment.json","report.md","signals.jsonl",
                        "dynamics.json","sequences.csv","diagnostics.png","period_distribution.png"])

def test_gap_rejected(tmp_path):
    root=fixture(tmp_path,gap=True)
    with pytest.raises(ValueError,match="Nonconsecutive"):
        list(ordered_train_groups(root/"dataset",["S01"]))
