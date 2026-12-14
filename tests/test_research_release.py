import json
import zipfile
import pytest
from industrial_qa import research_release as r

@pytest.mark.parametrize("name",["README.md","src/industrial_qa/core.py","tests/test_core.py","configs/sampling.json","docs/logs/v1.0.0.md"])
def test_allowed(name):
    assert r.allowed(name)

@pytest.mark.parametrize("name",["../README.md","/README.md","src/../secret.py","src/.secret.py","data/frame.png","artifacts/record.json","vendor/model.py","src/weights.pt"])
def test_excluded(name):
    assert not r.allowed(name)

def test_archive(tmp_path):
    files={"README.md":b"hello","src/a.py":b"print(1)\n"}
    a=tmp_path/"a.zip";b=tmp_path/"b.zip"
    m=r.archive(a,files);assert r.archive(b,files)==m
    assert a.read_bytes()==b.read_bytes()
    assert r.verify_archive(a,m)==files
    m["README.md"]["sha256"]="0"*64
    with pytest.raises(ValueError):r.verify_archive(a,m)

def test_archive_extra(tmp_path):
    p=tmp_path/"x.zip";m=r.archive(p,{"README.md":b"ok"})
    with zipfile.ZipFile(p,"a") as z:z.writestr("data/image.png",b"x")
    with pytest.raises(ValueError):r.verify_archive(p,m)

def test_inventory_binary():
    with pytest.raises(ValueError):r.inventory({"src/a.py":b"\x00"})

def test_versions():
    files={n:b"" for n in r.FIXED}
    files.update({"README.md":"# Industrial World Model QA — v1.0.0\n".encode(),
        "src/industrial_qa/__init__.py":b'__version__ = "1.0.0"\n',
        "pyproject.toml":b'version = "1.0.0"\n',
        "src/industrial_qa/research_release.py":b"", "tests/test_research_release.py":b"","docs/logs/v1.0.0.md":b""})
    r.check_versions(files)
    files["README.md"]=b"old"
    with pytest.raises(ValueError):r.check_versions(files)

def fixture():
    from industrial_qa.transfer_robustness import configurations
    names=[f"c{i}" for i in range(9)];cs=configurations()
    means={m:1. for m in r.METHODS};s=dict(rows=64,means=means,relative_to_persistence=means,
        gains={m:dict(relative_gain=.01) for m in ("real_only","real_half","mean_displacement")})
    a=dict(all=s,horizons={str(h):s for h in (1,2,3,4)},paired_resampling=None)
    resource=dict(scientific_validation="pending",locked_test_authorized=False,cpu_float32_parity=True,
        validation_clips=0,test_clips=0,quarantine_clips=0,real_labels_read=0,raw_images_decoded=0,
        mps_status="UNAVAILABLE",process_peak_rss_bytes=100)
    return dict(version="0.9.0",threshold=None,decision="ABSTAIN",scientific_validation="pending",
        locked_test_authorized=False,normality_verified=False,near_review_required=True,conditions=names,configs=cs,
        clips=[dict(image_data="private") for _ in range(16)],forecast_rows=11520,methods=list(r.METHODS),
        summaries={n:{c["id"]:a for c in cs} for n in names},resources={n:{} for n in names},
        resource_metrics=resource,qa_timing=dict(units_per_second=1),provenance={},split_sha256="0"*64)

def test_aggregate():
    a=r.aggregate_release(fixture())
    assert len(a["summary_rows"])==180 and a["method_errors"]==69120
    assert a["efficiency"]["3"]["unweighted_means"]["real_only"]==pytest.approx(.01)
    assert "private" not in json.dumps(a) and "clips" not in a
    assert a["threshold"] is None and a["decision"]=="ABSTAIN"

def test_scope_rejected():
    a=fixture();a["locked_test_authorized"]=True
    with pytest.raises(ValueError):r.aggregate_release(a)
