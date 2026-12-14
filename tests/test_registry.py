"""Experiment registration and integrity replay regression tests."""
from types import SimpleNamespace
import json
import pytest

from industrial_qa import registry as reg, quarantine as q
from industrial_qa.core import digest, write_json
from test_split import fixture
from test_quarantine import source_run, derived_run


@pytest.fixture
def registered(tmp_path):
    root=fixture(tmp_path,shared_train=True,shared_test=True)
    source=source_run(tmp_path,root)
    derived,result=derived_run(tmp_path,root,source)
    out=tmp_path/"record"; out.mkdir()
    args=SimpleNamespace(quarantine_run=str(derived),root=str(root),
                         split_sha256=result["split_manifest_sha256"])
    res=reg.register(args,out)
    write_json(out/"gate.json",dict(status="PASS",version=reg.VERSION,**res))
    return root,source,derived,out,res


def test_registration_and_replay(registered,tmp_path):
    root,source,derived,out,res=registered
    record=reg.verify_record(out,res["record_sha256"])
    assert record["spec"]["model"] is None
    assert record["spec"]["sampling_policy"] is None
    assert record["near_review_required"] and not record["model_comparison_ready"]
    assert record["inputs"]["fit_sequences"]==6
    assert record["inputs"]["fit_frames"]==120
    assert record["inputs"]["validation_sequences"]==2
    assert set(record["inputs"]["source_artifacts"])=={source.name,derived.name}
    assert record["inputs"]["exact_cross_partition_hashes"]==0
    assert record["input_signature"]==reg.experiment_signature(record["spec"])
    assert record["recorder_code"]["files"]
    verify_out=tmp_path/"verify"; verify_out.mkdir()
    result=reg.verify(SimpleNamespace(record_run=str(out),root=str(root),
                                      record_sha256=res["record_sha256"]),verify_out)
    assert result["data_replay"] and not result["model_comparison_ready"]


def test_wrong_record_digest_rejected(registered):
    *_,out,res=registered
    with pytest.raises(ValueError,match="Record digest mismatch"):
        reg.verify_record(out,"0"*64)


def test_mutated_record_rejected(registered):
    *_,out,res=registered
    record=json.loads((out/"record.json").read_text())
    record["model_comparison_ready"]=True
    write_json(out/"record.json",record)
    with pytest.raises(ValueError,match="Record digest mismatch"):
        reg.verify_record(out,res["record_sha256"])


def test_local_artifact_mutation_rejected(registered):
    *_,out,res=registered
    (out/"report.md").write_text("changed")
    with pytest.raises(ValueError,match="Local artifact inventory mismatch"):
        reg.verify_record(out,res["record_sha256"])


def test_source_artifact_mutation_rejected(registered):
    root,source,derived,out,res=registered
    (derived/"report.md").write_text("changed")
    with pytest.raises(ValueError,match="Source artifact inventory mismatch"):
        reg.verify_record(out,res["record_sha256"])


def test_added_file_rejected(registered):
    *_,out,res=registered
    (out/"unexpected.txt").write_text("extra")
    with pytest.raises(ValueError,match="Local artifact inventory mismatch"):
        reg.verify_record(out,res["record_sha256"])


def test_bad_split_pin_rejected(registered,tmp_path):
    root,source,derived,out,res=registered
    bad=tmp_path/"bad"; bad.mkdir()
    with pytest.raises(ValueError,match="Split lock or gate mismatch"):
        reg.register(SimpleNamespace(quarantine_run=str(derived),root=str(root),
                                      split_sha256="0"*64),bad)
    assert not (bad/"record.json").exists()


def test_signature_canonical_and_sensitive():
    assert reg.experiment_signature({"a":1,"b":2})==reg.experiment_signature({"b":2,"a":1})
    assert reg.experiment_signature({"seed":42})!=reg.experiment_signature({"seed":43})


def test_symlink_inventory_rejected(tmp_path):
    p=tmp_path/"source.txt"; p.write_text("a")
    folder=tmp_path/"artifacts"; folder.mkdir()
    (folder/"link.txt").symlink_to(p)
    with pytest.raises(ValueError,match="Unsupported artifact"):
        reg.snapshot(folder)


def test_seal_rejects_overwrite(tmp_path):
    reg.seal(tmp_path,{"spec":{},"input_signature":reg.experiment_signature({})})
    with pytest.raises(ValueError,match="already sealed"):
        reg.seal(tmp_path,{"spec":{}})
