"""Offline checks for the repair extension and the E2 archive reader."""
from dataclasses import replace
import gzip
import json

import pytest

from sentinel.eval import e2_recovery as recovery, q
from sentinel.garden import morefixes, quality_repairs as repairs
from sentinel.train import data, trainer
from tests.train_fixtures import CharTokenizer


def test_replay_manifest_is_additive_and_disjoint():
    manifest = repairs.reference()
    proofs = manifest["additions"]
    assert repairs.combined_manifest(proofs) == manifest
    assert manifest["candidate"] == {"total": 2764, "repairs": 740, "repositories": 614,
                                     "languages": ["c", "go", "javascript", "python", "typescript"]}
    assert manifest["training_approved"] is True
    assert len(proofs) == 6 and len(manifest["excluded"]) == 2
    assert all(0 < p["tokens"] <= 4096 for p in proofs.values())
    assert sum(p["failed_before_passed_after"] for p in proofs.values()) == 10
    assert sum(p["unchanged_controls"] for p in proofs.values()) == 14
    assert manifest["v82_dr_reference"]["repair_by_tier"]["C"] == 57


@pytest.mark.parametrize("before,after", [
    ([1, 2], [1, 2]), ([0, 3], [1, 2]), ([0, 2], [1, 3]), ([0], [1, 2]), ([0, 2], [1]),
])
def test_no_admission_without_discriminating_target_and_stable_control(before, after):
    row = {"id": "test", "targets": [([], 1)], "controls": [([], 2)]}
    with pytest.raises(ValueError, match="inconclusive"):
        repairs.verdict(row, before, after)


def test_partial_patch_and_unverified_blobs_are_refused(tmp_path):
    row = {"parent_lines": [2, 2], "source": "a.txt"}
    assert repairs.excerpt(row, "one\ntwo\n", "one\nthree\n")[0] == "two\n"
    with pytest.raises(ValueError, match="partial"):
        repairs.excerpt(row, "one\ntwo\n", "other\nthree\n")
    file = tmp_path / "source"
    file.write_bytes(b"edited")
    with pytest.raises(ValueError, match="unverified"):
        repairs.checked(file, "0" * 64)


def test_jsonl_keeps_unicode_separators_and_refuses_ambiguous_values():
    line = '{"s":"a\u2028b\u0085c"}\r\n'.encode()
    assert data._parse_rows(line, "x") == [{"s": "a\u2028b\u0085c"}]
    for raw in (b'{"x":{"a":1,"a":2}}', b'{"value":1e999}', b'{"k":NaN}', b"[]"):
        with pytest.raises(data.GovernanceError, match="line 1"):
            data._parse_rows(raw, "x")


def test_ambiguous_checksum_inventory(tmp_path):
    (tmp_path / "SHA256SUMS").write_text("a  x\nb  x\n")
    with pytest.raises(data.GovernanceError, match="ambiguous"):
        data._verify_sums(tmp_path, ("x",))


def test_mask_digest_cannot_silently_accept_supervised_prompt():
    example = {"record_id": "test", "task": "patch", "messages": [
        {"role": "user", "content": "question"}, {"role": "assistant", "content": "reply"}]}
    row = data.encode_target(CharTokenizer(), example, "<|im_end|>", verify_boundary=True)
    assert data.encoding_sha256([row])
    for labels in ([row.input_ids[0], *row.labels[1:]], row.labels[:-1]):
        with pytest.raises(ValueError, match="mask"):
            data.encoding_sha256([replace(row, labels=labels)])


def test_checkpoint_uses_posix_names_and_includes_nested_checksums(tmp_path):
    nested = tmp_path / "adapter"
    nested.mkdir()
    (nested / "model").write_bytes(b"weights")
    sums = trainer._file_digests(tmp_path)
    assert list(sums) == ["adapter/model"]
    file = tmp_path / "checksums.json"
    file.write_text(json.dumps(sums))
    trainer.verify_checkpoint_files(tmp_path)
    file.write_text('{"adapter/model":"other",' + json.dumps(sums)[1:])
    with pytest.raises(RuntimeError, match="invalid"):
        trainer.verify_checkpoint_files(tmp_path)
    file.write_text(json.dumps(sums))
    (nested / "checksums.json").write_text("{}")
    with pytest.raises(RuntimeError, match="modified"):
        trainer.verify_checkpoint_files(tmp_path)


def test_recovery_refuses_checksum_consistent_wrong_provenance(tmp_path):
    cfg = replace(recovery.load_train_config(recovery.E2_CONFIG), output_dir=tmp_path)
    folder = tmp_path / "checkpoints/step-000200"
    (folder / "adapter").mkdir(parents=True)
    for name in ("adapter/adapter_config.json", "state.json", "trainer_state.pt", "adapter/adapter_model.safetensors"):
        (folder / name).write_bytes(b"{}")
    (folder / "provenance.json").write_text('{"config_sha256":"different"}')
    (folder / "checksums.json").write_text(json.dumps(trainer._file_digests(folder)))
    with pytest.raises(ValueError, match="provenance"):
        recovery.checkpoint(cfg)


def test_shared_case_and_boolean_scores_are_not_valid_measurements():
    score = {"case_id": "a", "logprob": dict.fromkeys(q.scores.DECISIONS, -1.0)}
    doc = {"rows": {"validation": [score], "development": [dict(score)]}}
    with pytest.raises(ValueError, match="shared"):
        q.e2_consistency(doc, doc)
    doc["rows"]["development"][0]["case_id"] = "b"
    score["logprob"][next(iter(q.scores.DECISIONS))] = False
    with pytest.raises(ValueError, match="score"):
        q.e2_consistency(doc, doc)


def test_truncated_gzip_does_not_publish_success(tmp_path):
    dump = tmp_path / "dump.gz"
    dump.write_bytes(gzip.compress(b"partial\n")[:-4])
    with pytest.raises(EOFError):
        morefixes.extract_index(dump, tmp_path / "index")
    assert not (tmp_path / "index/index_summary.json").exists()


def test_import_updates_training_identity_and_keeps_validation(monkeypatch):
    from types import SimpleNamespace
    from sentinel.eval import dso2_p2

    def row(name):
        return {"messages": [{"content": name}, {"content": "answer"}], "record_id": name}

    base = data.TrainingData([row("train")], [row("valid")], "base", ("train", "valid"), 2,
                             tasks=("detection", "patch"), examples_by_task={"validation": {"detection": 1}},
                             verified_records=SimpleNamespace(manifest_sha256="v6"))
    monkeypatch.setattr(dso2_p2, "governed_inputs", lambda: (base, None))
    manifest = {"base": {"data_sha256": "base", "manifest_sha256": "v6",
                         "train": {"detection": 1, "repositories": 1}},
                "candidate": {"total": 2, "repairs": 1, "repositories": 2},
                "additions": {"extra": {"example_sha256": repairs.canonical_sha256(row("extra"))}}}
    result = repairs.with_base([row("extra")], manifest)
    assert result.sha256 != base.sha256 and result.train == [row("train"), row("extra")]
    assert result.repositories == 3 and result.validation == base.validation and len(base.train) == 1
    assert result.examples_by_task["train"] == {"detection": 1, "patch": 1}
    with pytest.raises(ValueError, match="unexpected"):
        repairs.with_base([row("edited")], manifest)
    duplicate = {**row("valid"), "record_id": "extra"}
    manifest["additions"]["extra"]["example_sha256"] = repairs.canonical_sha256(duplicate)
    with pytest.raises(ValueError, match="duplicate repair prompt"):
        repairs.with_base([duplicate], manifest)


@pytest.mark.parametrize("reason", ["blocked", "license", "revision", "scope"])
def test_scoped_rights_cannot_silently_expand(monkeypatch, reason):
    from sentinel.data import registry
    from sentinel.garden import governance

    path = repairs.MANIFEST
    approvals = governance.load_approvals(path.with_name("approvals.yaml"))
    sources = registry.load_registry(path.with_name("registry.yaml"))
    monkeypatch.setattr(governance, "load_approvals", lambda _: approvals)
    monkeypatch.setattr(registry, "load_registry", lambda _: sources)
    first = next(iter(approvals.values()))
    if reason == "blocked":
        first["decision"] = "blocked"
    elif reason == "license":
        first["license_file_sha256"] = "b" * 64
    elif reason == "revision":
        sources["sources"][0]["revision"] = "c" * 64
    else:
        first["redistribution_status"] = "approved"
    with pytest.raises(ValueError):
        repairs.inventory()
