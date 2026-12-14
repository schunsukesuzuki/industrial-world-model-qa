"""Regression tests for derived quarantine; original strict suite stays unchanged."""
from collections import Counter
import json
from types import SimpleNamespace
import pytest

from industrial_qa import split, quarantine as q
from industrial_qa.core import digest, write_json
from test_split import fixture, args


def source_run(tmp_path,root):
    out=tmp_path/"strict"; out.mkdir()
    result=split.analyze(args(root),out)
    assert result["status"]=="FAIL"
    write_json(out/"gate.json",dict(version=split.VERSION,**result))
    return out


def derived_run(tmp_path,root,source):
    out=tmp_path/"derived"; out.mkdir()
    result=q.analyze(SimpleNamespace(root=str(root),devices=["R01","S01"],
                                    source_run=str(source)),out)
    write_json(out/"gate.json",dict(version=q.VERSION,**result))
    return out,result


def test_transitive_cross_device_quarantine():
    a=("R01","train","01"); b=("S01","train","01")
    c=("S01","train","02"); d=("R01","train","02")
    t=("R01","test","01")
    groups={k:[1,2] for k in (a,b,c,d,t)}
    owners={"shared":Counter({a:1,t:1}),"link1":Counter({a:1,b:1}),
            "link2":Counter({b:1,c:1}),"clean":Counter({d:1})}
    excluded,e=q.quarantine_components(groups,owners)
    assert excluded=={a,b,c}
    assert e["direct_sequences"]==[list(a)]
    assert e["quarantined_components"]==1 and e["quarantined_frames"]==6
    retained,filtered=q.derived_groups(groups,owners,excluded)
    assert set(retained)=={d,t}
    assert all(k not in excluded for counts in filtered.values() for k in counts)
    assert not split.exact_audit(filtered,{d:"fit",t:"locked_test"})


def test_derived_pass_and_strict_failure_unchanged(tmp_path):
    root=fixture(tmp_path,shared_train=True,shared_test=True)
    source=source_run(tmp_path,root)
    source_hashes={p.name:digest(p) for p in source.iterdir()}
    manifest=digest(root/"files.jsonl")
    out,result=derived_run(tmp_path,root,source)
    assert result["status"]=="PASS"
    assert result["original_exact_cross_partition_hashes"]==1
    assert result["exact_cross_partition_hashes"]==0
    # Both train videos contain the very same hash as the test video.
    assert result["direct_train_sequences"]==2
    evidence=json.loads((out/"quarantine.json").read_text())
    assert evidence["direct_sequences"]==[["R01","train","01"],["R01","train","02"]]
    assert all(row["direct"] for row in evidence["quarantined_sequences"])
    assert evidence["quarantined_components"]==1
    assert result["quarantined_sequences"]==2
    assert result["quarantined_frames"]==40
    assert result["summary"]["R01"]["quarantine"]=={"sequences":2,"frames":40}
    assert result["summary"]["R01"]["locked_test"]=={"sequences":1,"frames":3}
    assert result["fit_sequences"]==6 and result["fit_frames"]==120
    assert result["fit_policy_rows"]==32
    assert result["fit_sequence_policy_rows"]==96
    assert result["near_duplicate_audit"]["sampled_test_frames"]==0
    assert result["near_review_required"] and not result["model_comparison_ready"]
    assert result["test_hash_informed"] and result["official_test_unchanged"]
    assert digest(root/"files.jsonl")==manifest
    assert {p.name:digest(p) for p in source.iterdir()}==source_hashes
    sha=result["split_manifest_sha256"]
    fit=q.load_partition(root,out,"fit",sha)
    val=q.load_partition(root,out,"validation",sha)
    keys={k for k,_ in fit+val}
    assert len(keys)==8
    assert ("R01","train","01") not in keys and ("R01","train","02") not in keys
    assert all(k[1]=="train" for k in keys)
    for part in ("quarantine","locked_test"):
        with pytest.raises(ValueError,match="Only fit"):
            q.load_partition(root,out,part,sha)


def test_source_tamper_rejected(tmp_path):
    root=fixture(tmp_path,shared_test=True)
    source=source_run(tmp_path,root)
    rows=json.loads((source/"exact_duplicates.json").read_text())
    rows[0]["sha256"]="0"*64
    write_json(source/"exact_duplicates.json",rows)
    out=tmp_path/"derived"; out.mkdir()
    with pytest.raises(ValueError,match="does not replay"):
        q.analyze(SimpleNamespace(root=str(root),devices=["R01","S01"],source_run=str(source)),out)
    assert not (out/"split_manifest.json").exists()


def test_derived_tamper_rejected(tmp_path):
    root=fixture(tmp_path,shared_test=True)
    source=source_run(tmp_path,root)
    out,result=derived_run(tmp_path,root,source)
    lock=json.loads((out/"split_manifest.json").read_text())
    row=next(x for x in lock["assignments"] if x["partition"]=="quarantine")
    row["partition"]="fit"
    write_json(out/"split_manifest.json",lock)
    sha=digest(out/"split_manifest.json")
    assert sha!=result["split_manifest_sha256"]
    write_json(out/"gate.json",dict(version=q.VERSION,**(result|{"split_manifest_sha256":sha})))
    with pytest.raises(ValueError,match="does not replay"):
        q.load_partition(root,out,"fit",sha)


def test_quarantine_evidence_tamper_rejected(tmp_path):
    root=fixture(tmp_path,shared_test=True)
    source=source_run(tmp_path,root)
    out,result=derived_run(tmp_path,root,source)
    evidence=json.loads((out/"quarantine.json").read_text())
    evidence["quarantined_frames"]+=1
    write_json(out/"quarantine.json",evidence)
    with pytest.raises(ValueError,match="evidence mismatch"):
        q.load_partition(root,out,"fit",result["split_manifest_sha256"])


def test_no_overlap_source_rejected(tmp_path):
    root=fixture(tmp_path)
    source=tmp_path/"strict"; source.mkdir()
    result=split.analyze(args(root),source)
    assert result["status"]=="PASS"
    write_json(source/"gate.json",dict(version=split.VERSION,**result))
    out=tmp_path/"derived"; out.mkdir()
    with pytest.raises(ValueError,match="Incompatible failed"):
        q.analyze(SimpleNamespace(root=str(root),devices=["R01","S01"],source_run=str(source)),out)
    assert not (out/"split_manifest.json").exists()


def test_infeasible_quarantine_preserves_evidence(tmp_path):
    # Explicit component closure can make a device impossible to split.
    a=("R01","train","01"); b=("R01","train","02"); t=("R01","test","01")
    groups={k:[1] for k in (a,b,t)}
    owners={"x":Counter({a:1,t:1}),"y":Counter({b:1})}
    excluded,e=q.quarantine_components(groups,owners)
    assert excluded=={a}
    retained,filtered=q.derived_groups(groups,owners,excluded)
    with pytest.raises(ValueError,match="at least two"):
        split.grouped_split(retained,filtered,["R01"])
