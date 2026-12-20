"""Composed future preparation, with synthetic sources and the real governance loader."""
import json
import os
from pathlib import Path

import pytest

from sentinel.garden import v7, v7_annotation as annotation
from sentinel.garden._v7_fact_worker import VERSION as FACT_V1, V2_VERSION as FACT_V2, analyze
from tests.test_garden_v7_preflight import composed, snapshot_files


def versioned_parser_fixture(monkeypatch, seen):
    def extract(excerpts, *, fact_version=FACT_V1, **kwargs):
        seen.append(fact_version)
        # All code here is the public synthetic GardenWorkdir fixture, never AWS source.
        packets = {r["case_id"]: analyze({"language": r["language"], "code": r["code"],
                   "start_line": 1, "fact_version": fact_version}) for r in excerpts}
        return packets, {"isolation_available": True, "parser_probe_passed": True,
                         "fixture_only": True, "cases": len(packets), "facts_available_cases": len(packets)}
    monkeypatch.setattr(v7.v7_grounding, "extract_visible_facts", extract)


def test_one_cpu_command_prepares_and_reopens_a_future_private_pilot(composed, monkeypatch):
    seen = []
    versioned_parser_fixture(monkeypatch, seen)
    for key in ("CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(key, "")
    before = snapshot_files(composed.garden.root)
    output = composed.root / "future-annotation"
    status = v7.main(["preflight", "--fact-version", FACT_V2, "--review-policy", "training-balanced-v2",
                      "--annotation-output", str(output)])
    # Pending review/training is explicitly NOT converted into readiness by preparation.
    assert status == 2
    assert seen == [FACT_V2]
    assert (output / "complete.json").is_file()
    loaded = annotation.load_pilot(output)
    data, sidecar, package, public, bindings, worksheets = loaded
    assert package["schema_version"] == "garden-v7-review-package-v2"
    assert {b["record_id"] for b in bindings.values()} <= set(data.record_ids)
    assert {b["record_id"] for b in bindings.values()}.isdisjoint(
        r["record_id"] for r in data.verified_records.validation)
    assert annotation.sem.sidecar_fact_version(sidecar) == FACT_V2
    assert public["training_approved"] is False
    assert all(not w.get("original_label") for w in worksheets.values())
    assert before == snapshot_files(composed.garden.root)
    assert json.loads((output / "instructions.json").read_text())["external_transfer_authorized"] is False


@pytest.mark.parametrize("version", [FACT_V1, FACT_V2])
def test_supplied_sidecars_replay_only_their_recorded_extractor(composed, monkeypatch, version):
    seen = []
    versioned_parser_fixture(monkeypatch, seen)
    _, _, initial = v7.collect(fact_version=version, review_policy="training-balanced-v2")
    path = composed.root / "recorded-sidecar.json"
    path.write_text(json.dumps(initial["candidates.json"]))
    original_bytes = path.read_bytes()
    public, _, replay = v7.collect(sidecar_path=path)
    assert public["checks"]["semantic_sidecar"]["status"] == "verified"
    assert seen == [version, version]
    assert replay["candidates.json"] == initial["candidates.json"]
    other = FACT_V2 if version == FACT_V1 else FACT_V1
    refused, _, _ = v7.collect(sidecar_path=path, fact_version=other)
    assert refused["checks"]["visible_fact_extraction"]["code"] == "fact_version_differs_from_sidecar"
    assert seen == [version, version]  # refuse before extracting a different fact set
    assert path.read_bytes() == original_bytes


@pytest.mark.parametrize("options", [{"fact_version": "unknown"}, {"review_policy": "unknown"}])
def test_unknown_preparation_policy_fails_before_original_data_access(composed, monkeypatch, options):
    def forbidden():
        raise AssertionError("must not load private originals with an unknown policy")
    monkeypatch.setattr(v7, "load_base", forbidden)
    public, _, _ = v7.collect(**options)
    assert public["checks"]["input_path_boundaries"]["code"] == "unsupported_preparation_policy"
    assert public["checks"]["governed_original_v6"]["status"] == "blocked"


def test_existing_annotation_folder_is_preserved_before_preflight(composed, monkeypatch, capsys):
    output = composed.root / "existing"
    output.mkdir()
    (output / "original.txt").write_text("immutable prior output")
    before = snapshot_files(output)
    def forbidden(**kwargs):
        raise AssertionError("must refuse existing output before expensive CPU work")
    monkeypatch.setattr(v7, "collect", forbidden)
    assert v7.main(["preflight", "--review-policy", "training-balanced-v2",
                    "--annotation-output", str(output)]) == 2
    assert "annotation_output_exists" in capsys.readouterr().out
    assert snapshot_files(output) == before


def test_future_preparation_with_actual_sha_pinned_tokenizer(composed, monkeypatch):
    snapshot = os.environ.get("SENTINEL_FOUNDATION_DIR")
    if not snapshot:
        pytest.skip("pinned tokenizer assets unavailable; required by the inference-cpu CI job")
    from sentinel.eval.g1_compatibility import load_tokenizer
    tokenizer = load_tokenizer(Path(snapshot), offline=True)
    monkeypatch.setattr(v7, "pinned_tokenizer", lambda: tokenizer)
    seen = []
    versioned_parser_fixture(monkeypatch, seen)
    public, private, artifacts = v7.collect(fact_version=FACT_V2, review_policy="training-balanced-v2")
    assert public["checks"]["original_tokens_masks_and_parsers"]["status"] == "verified", private
    assert public["evidence"]["original_token_objective_audit"]["failed"] == 0
    destination = v7.publish(public, private, artifacts)
    output = composed.root / "real-tokenizer-worksheets"
    annotation.prepare(destination, v7.GARDEN, output, expected_code_commit=public["code"]["commit"])
    loaded = annotation.load_pilot(output)
    assert loaded[0].sha256 == composed.data.sha256
    assert loaded[2] == artifacts["review-package.json"]
    assert loaded[3]["training_approved"] is False
