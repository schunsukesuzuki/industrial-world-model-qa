import io
import json
import zipfile
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from industrial_qa.core import digest, write_json
from industrial_qa.ipad import extract_subset
from industrial_qa.split import (VERSION, inventory, grouped_split, exact_components,
    exact_audit, dhash, representative_positions, perceptual_audit, analyze, load_partition)


def image_bytes(value):
    # Unique, deterministic grayscale texture with exact reproducible PNG bytes.
    rng=np.random.default_rng(value)
    x=rng.integers(0,256,(18,20,3),dtype=np.uint8)
    b=io.BytesIO(); Image.fromarray(x).save(b,format="PNG")
    return b.getvalue()


def fixture(tmp_path, shared_train=False, shared_test=False, invalid_test=False):
    arc=tmp_path/"fixture.zip"
    with zipfile.ZipFile(arc,"w") as z:
        for d,offset in (("R01",0),("S01",10000)):
            for j in range(5):
                for i in range(20):
                    value=offset+j*100+i
                    if shared_train and j==1 and i==0:
                        value=offset
                    z.writestr(f"IPAD_dataset/{d}/training/frames/{j+1:02}/{i:04}.png",image_bytes(value))
            for i in range(3):
                value=offset+5000+i
                if shared_test and i==0 and d=="R01":
                    value=offset
                b=b"invalid test image" if invalid_test else image_bytes(value)
                z.writestr(f"IPAD_dataset/{d}/testing/frames/01/{i:04}.png",b)
    root=tmp_path/"subset"
    extract_subset(arc,root,["R01","S01"],{"source":"fixture"})
    return root


def args(root,**overrides):
    return SimpleNamespace(**(dict(root=str(root),devices=["R01","S01"],seed=42,
        validation_fraction=.2,near_samples=3,hamming_threshold=4,
        audit_test_perceptual=False)|overrides))


def test_grouped_split_reproducible(tmp_path):
    root=fixture(tmp_path)
    _,_,groups,owners=inventory(root,["R01","S01"])
    a,c,target=grouped_split(groups,owners,["R01","S01"],42,.2)
    b,d,_=grouped_split(dict(reversed(list(groups.items()))),owners,["R01","S01"],42,.2)
    assert a==b and c==d
    assert target=={"R01":1,"S01":1}
    for dev in target:
        assert Counter(a[k] for k in a if k[0]==dev)=={"fit":4,"validation":1,"locked_test":1}
    assert len(c)==10 and not exact_audit(owners,a)


def test_exact_train_component(tmp_path):
    root=fixture(tmp_path,shared_train=True)
    _,_,groups,owners=inventory(root,["R01","S01"])
    a,c,_=grouped_split(groups,owners,["R01","S01"])
    assert len(c)==8
    for d in ("R01","S01"):
        assert a[(d,"train","01")]==a[(d,"train","02")]
    assert not exact_audit(owners,a)


def test_transitive_and_cross_device_components():
    a=("R01","train","01"); b=("S01","train","01"); c=("R01","train","02")
    owners={"x":Counter({a:1,b:1}),"y":Counter({b:1,c:1})}
    assert exact_components([a,b,c],owners)==[tuple(sorted((a,b,c)))]


def test_test_hash_does_not_change_assignment(tmp_path):
    root=fixture(tmp_path,shared_test=True)
    _,_,groups,owners=inventory(root,["R01","S01"])
    a,_,_=grouped_split(groups,owners,["R01","S01"])
    train_only={sha:Counter({k:n for k,n in counts.items() if k[1]=="train"})
                for sha,counts in owners.items()}
    b,_,_=grouped_split(groups,train_only,["R01","S01"])
    assert a==b
    assert len(exact_audit(owners,a))==1


def test_failed_gate_preserves_evidence(tmp_path):
    root=fixture(tmp_path,shared_test=True)
    out=tmp_path/"out"; out.mkdir()
    result=analyze(args(root),out)
    assert result["status"]=="FAIL"
    assert result["exact_cross_partition_hashes"]==1
    assert not result["fit_revalidation_completed"]
    assert not (out/"split_manifest.json").exists()
    for p in ("split_candidate.json","exact_duplicates.json","near_duplicates.json","report.md"):
        assert (out/p).is_file()


def test_train_only_gate_and_locked_loader(tmp_path):
    root=fixture(tmp_path,invalid_test=True)
    out=tmp_path/"out"; out.mkdir()
    result=analyze(args(root),out)
    assert result["status"]=="PASS"
    assert result["fit_sequences"]==8 and result["fit_frames"]==160
    assert result["fit_policy_rows"]==32 and result["fit_sequence_policy_rows"]==128
    assert result["near_duplicate_audit"]["sampled_test_frames"]==0
    assert result["near_duplicate_audit"]["sampled_train_frames"]==30
    assert result["near_review_required"] and not result["model_comparison_ready"]
    sha=result["split_manifest_sha256"]
    assert sha==digest(out/"split_manifest.json")
    write_json(out/"gate.json",dict(version=VERSION,**result))
    fit=load_partition(root,out,"fit",sha)
    val=load_partition(root,out,"validation",sha)
    assert len(fit)==8 and len(val)==2 and not ({k for k,_ in fit}&{k for k,_ in val})
    with pytest.raises(ValueError,match="Only fit"): load_partition(root,out,"locked_test",sha)
    with pytest.raises(ValueError,match="lock or gate"): load_partition(root,out,"fit","0"*64)
    lock=json.loads((out/"split_manifest.json").read_text())
    # Select a fit row explicitly: lexicographic ordering puts test before train.
    row=next(row for row in lock["assignments"] if row["partition"]=="fit")
    assert row["official_split"]=="train"
    row["partition"]="locked_test"
    write_json(out/"split_manifest.json",lock)
    newsha=digest(out/"split_manifest.json")
    assert newsha!=sha  # Ensure this fixture actually changes the locked assignment.
    write_json(out/"gate.json",dict(version=VERSION,**(result|{"split_manifest_sha256":newsha})))
    with pytest.raises(ValueError,match="does not replay"): load_partition(root,out,"fit",newsha)


def test_dhash_and_representative_positions(tmp_path):
    p=tmp_path/"a.png"; p.write_bytes(image_bytes(1))
    q=tmp_path/"b.png"; q.write_bytes(p.read_bytes())
    assert dhash(p)==dhash(q) and 0<=dhash(p)<2**64
    assert representative_positions(20,5)==[0,4,9,14,19]
    assert representative_positions(2,5)==[0,1]
    assert representative_positions(1,5)==[0]
    a=("R01","train","01"); b=("R01","train","02")
    rows,summary=perceptual_audit({a:(p,),b:(q,)},{a:"fit",b:"validation"},2,0)
    assert len(rows)==1 and rows[0]["min_hamming"]==0
    assert summary["sequence_pairs_compared"]==1


def test_all_train_connected_is_not_splittable():
    a=("R01","train","01"); b=("R01","train","02")
    with pytest.raises(ValueError,match="Cannot construct"):
        grouped_split({a:[1],b:[2]},{"x":Counter({a:1,b:1})},["R01"])


@pytest.mark.parametrize("fraction",[0,1,float("nan")])
def test_invalid_fraction(fraction):
    with pytest.raises(ValueError,match="Invalid split"):
        grouped_split({}, {}, ["R01"],42,fraction)
