"""Prospective semantic-pilot evaluation checks. Legacy E2/G1 contracts are unchanged."""
from __future__ import annotations

import math
import json
import re
from typing import Any

from sentinel.eval.io import case_set_sha256
from sentinel.eval.prompt import PROMPT_VERSION, prompt_sha256
from sentinel.garden.supervision import canonical_sha256
from sentinel.train.config import SEMANTIC_LAYER, NORMALIZED_OBJECTIVE

VERSION = "garden-v7-evaluation-v1"
MAX_NEW_TOKENS = 1024
MAX_FPR = .15


def semantic(training: dict[str, Any] | None) -> bool:
    return ((training or {}).get("supervision_layer") or {}).get("layer") == SEMANTIC_LAYER


def semantic_adapter_hint(adapter: Any) -> bool:
    """Select pre-open path guards without reordering legacy case-role refusals.

    This is only a routing hint; describe_adapter still validates every identity
    and checksum before any model load.
    """
    path = adapter / "training_run.json" if adapter is not None else None
    if path is None or not path.is_file():
        return False
    training = json.loads(path.read_text(encoding="utf-8"))
    return isinstance(training, dict) and semantic(training)


def row_identity(rows: list[dict[str, Any]]) -> str:
    return canonical_sha256(sorted((r["case_id"], r.get("expected", r.get("expected_decision"))) for r in rows))


def score_row_identity(rows: list[dict[str, Any]]) -> str:
    """Bind the non-model score projection, including original source identity."""
    return canonical_sha256([(r["case_id"], r.get("expected", r.get("expected_decision")), r.get("language"),
                                    r.get("pair_id"), r.get("cwe", (r.get("ground_truth") or {}).get("cwe")),
                                    r.get("source", ((r.get("provenance") or {}).get("upstream") or {}).get("source_id")))
                                   for r in rows])


def training_contract(config: Any, data: Any) -> dict[str, Any]:
    from sentinel.eval.decision_scores import calibration_cases

    if data.verified_records is None:
        raise ValueError("semantic evaluation provenance requires verified original records")
    cases = calibration_cases(data.verified_records.validation)
    return {"version": VERSION, "config_sha256": config.sha256,
            "protocol_sha256": config.data.semantic_protocol_sha256,
            "primary_step": 2 * math.ceil(len(data.train) / 16),
            "validation_source_sha256": data.verified_records.validation_export_sha256,
            "validation_cases_sha256": case_set_sha256(cases),
            "validation_score_rows_sha256": score_row_identity(cases),
            "validation_rows_sha256": row_identity(cases), "validation_count": len(cases)}


def validate_training(training: dict[str, Any]) -> None:
    """Require prospective identity, not merely an arm label on arbitrary weights."""
    if not semantic(training):
        return
    contract = training.get("semantic_evaluation") or {}
    hashes = ("config_sha256", "protocol_sha256", "validation_source_sha256", "validation_cases_sha256", "validation_rows_sha256", "validation_score_rows_sha256")
    if contract.get("version") != VERSION or any(not re.fullmatch(r"[0-9a-f]{64}", str(contract.get(k, ""))) for k in hashes):
        raise ValueError("semantic adapter lacks frozen evaluation provenance")
    primary, step = contract.get("primary_step"), training.get("checkpoint_step")
    if (type(primary) is not int or primary < 1 or type(step) is not int or not 1 <= step <= primary
            or contract.get("validation_count") != 146):
        raise ValueError("semantic adapter has invalid checkpoint or original-validation provenance")
    ids = training.get("decision_token_ids") or {}
    if set(ids) != {"finding", "no_finding", "abstain"} or any(type(i) is not int or i < 0 for i in ids.values()) or len(set(ids.values())) != 3:
        raise ValueError("semantic adapter lacks exact decision-token identity")
    if ((training.get("objective") or {}).get("normalization") != NORMALIZED_OBJECTIVE
            or (training.get("objective") or {}).get("decision_group_share") != .2):
        raise ValueError("semantic adapter differs from the frozen normalized objective")
    for key in ("activation_sha256", "readiness_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(training.get(key, ""))):
            raise ValueError("semantic adapter lacks activation/readiness identity")


def settings(training: dict[str, Any] | None, generation: Any, runtime: Any) -> None:
    if not semantic(training):
        return
    validate_training(training)
    if (generation.max_new_tokens != MAX_NEW_TOKENS or generation.do_sample or generation.enable_thinking
            or generation.controlled_reasoning is not None or generation.region_first_budget is not None
            or runtime.dtype != "bfloat16" or runtime.quantization != "none"):
        raise ValueError("semantic evaluation requires greedy non-thinking BF16, no quantization, and exactly 1024 new tokens")


def calibration_contract(adapter: dict[str, Any]) -> dict[str, Any]:
    from sentinel.eval.parse import PARSER_VERSION
    from sentinel.eval.metrics import SCORER_VERSION

    training = adapter["training_run"]
    validate_training(training)
    return {"version": VERSION, "evaluation": training["semantic_evaluation"],
            "base_model": training["base_model"], "base_revision": training["base_revision"],
            "decision_token_ids": training["decision_token_ids"],
            "adapter_weights_sha256": adapter["weights_sha256"],
            "adapter_training_run_sha256": adapter["training_run_sha256"],
            "prompt_version": PROMPT_VERSION, "prompt_sha256": prompt_sha256(PROMPT_VERSION),
            "parser_version": PARSER_VERSION, "scorer_version": SCORER_VERSION}


def check_calibration(document: dict[str, Any], adapter: dict[str, Any]) -> None:
    if not semantic(adapter.get("training_run")):
        return
    expected = calibration_contract(adapter)
    cases = document.get("cases") or {}
    evaluation = expected["evaluation"]
    if (document.get("semantic_contract") != expected or document.get("max_fpr") != MAX_FPR
            or cases.get("kind") != "calibration" or cases.get("count") != evaluation["validation_count"]
            or cases.get("sha256") != evaluation["validation_source_sha256"]):
        raise ValueError("semantic calibration must bind this exact adapter, prompt, tokens and complete original validation at FPR .15")


def check_score_calibration(document: dict[str, Any], max_fpr: float) -> None:
    contract = document.get("semantic_contract")
    if contract is None:
        return
    from sentinel.eval.parse import PARSER_VERSION
    from sentinel.eval.metrics import SCORER_VERSION
    if not isinstance(contract, dict) or not isinstance(contract.get("evaluation"), dict):
        raise ValueError("malformed semantic score contract")
    evaluation = contract["evaluation"]
    cases, rows = document["cases"], document["rows"]
    decisions = {"finding", "no_finding", "abstain"}
    for row in rows:
        probabilities = row.get("logprob")
        if (not isinstance(probabilities, dict) or set(probabilities) != decisions
                or any(type(v) not in (int, float) or not math.isfinite(v) or v > 0 for v in probabilities.values())):
            raise ValueError("semantic calibration requires all finite decision log probabilities")
    if (contract.get("version") != VERSION or contract.get("prompt_version") != PROMPT_VERSION
            or contract.get("prompt_sha256") != prompt_sha256(PROMPT_VERSION)
            or contract.get("parser_version") != PARSER_VERSION or contract.get("scorer_version") != SCORER_VERSION
            or document["model"].get("quantization") != "none" or document["model"].get("dtype") != "bfloat16"
            or document["model"].get("id") != contract.get("base_model")
            or document["model"].get("revision") != contract.get("base_revision")
            or (document["model"].get("adapter") or {}).get("adapter_model_sha256") != contract.get("adapter_weights_sha256")
            or not ((document["model"].get("adapter") or {}).get("verification") or {}).get("ok")
            or (document.get("backend") or {}).get("resolved_revision") != contract.get("base_revision")
            or (document.get("backend") or {}).get("loaded_dtype") != "bfloat16"
            or not (document.get("git") or {}).get("commit") or (document.get("git") or {}).get("dirty") is not False
            or cases.get("kind") != "calibration"
            or max_fpr != MAX_FPR or cases.get("count") != evaluation.get("validation_count")
            or cases.get("sha256") != evaluation["validation_source_sha256"]
            or cases.get("case_set_sha256") != evaluation["validation_cases_sha256"]
            or row_identity(rows) != evaluation["validation_rows_sha256"]
            or score_row_identity(rows) != evaluation["validation_score_rows_sha256"]
            or len(rows) != evaluation["validation_count"]
            or document.get("decision_token_ids") != contract["decision_token_ids"]):
        raise ValueError("semantic calibration scores differ from the frozen validation/token contract")
    from sentinel.eval.g1_compare import Cohort
    from pathlib import Path
    # This projection was bound to governed records by the trainer. It contains no
    # model outputs and lets the existing verifier check recorded rows and summary.
    projection = [{"case_id": r["case_id"], "expected_decision": r["expected"], "language": r["language"],
                   "pair_id": r["pair_id"], "ground_truth": {"cwe": r["cwe"]},
                   "provenance": {"upstream": {"source_id": r["source"]}}} for r in rows]
    verify_score_semantics(document, Cohort("validation", Path(cases["path"]), cases["sha256"], projection))


def verify_score_semantics(document: dict[str, Any], cohort: Any) -> None:
    """Use the existing verifier for complete modern score documents; retain explicit missing rows."""
    from sentinel.eval import dso2, dso2_analysis, decision_scores

    rows = document["rows"]
    if document.get("scores_version") != decision_scores.SCORES_VERSION:
        raise ValueError("unsupported semantic score version")
    if [r["case_id"] for r in rows] != [c["case_id"] for c in cohort.cases]:
        raise ValueError("recorded semantic score order differs from frozen cohort")
    if all(r.get("logprob") is not None for r in rows):
        if dso2.score_source_diagnostics(document, cohort)["layout"] != "v1-source-recorded":
            raise ValueError("semantic score source must use the complete modern recorded layout")
        dso2.verify_score_semantics(document, cohort)
        return
    if document.get("summary") is not None:
        raise ValueError("incomplete semantic scores cannot retain a full-score summary")
    for row, case in zip(rows, cohort.cases, strict=True):
        if row.get("source") != case["provenance"]["upstream"]["source_id"]:
            raise ValueError("semantic score source differs from verified cases")
        if row.get("logprob") is None:
            if (not isinstance(row.get("missing"), str) or not row["missing"].strip()
                    or any(key not in row or row[key] is not None for key in ("decision", "prefix_greedy", "greedy_in_decisions"))):
                raise ValueError("missing semantic score requires a reason and null decision/coverage evidence")
            continue
        dso2_analysis.validate_logits(row["logprob"])
        decision = row.get("decision")
        if (decision not in decision_scores.DECISIONS
                or max(row["logprob"].values()) - row["logprob"][decision] > 1.1e-6):
            raise ValueError("recorded decision contradicts its rounded logits")
        if any(type(row.get(key)) is not bool for key in ("prefix_greedy", "greedy_in_decisions")):
            raise ValueError("missing decision coverage evidence")


def verify_score_inputs(identities: list[dict[str, Any] | None], cases: list[dict[str, Any]], source: Any, *, validation: bool) -> None:
    """Governance and full original-input identity, before model weights load."""
    import hashlib
    from sentinel.eval.g1_compare import load_data, read_cohort
    from sentinel.garden import g1_regions

    semantic_identities = [a for a in identities if semantic((a or {}).get("training_run"))]
    if not semantic_identities:
        return
    data = load_data(None, legacy=True)
    cohort = read_cohort(data.verified_records, "validation" if validation else "development")
    if ((source is not None and hashlib.sha256(source.read_bytes()).hexdigest() != cohort.source_sha256)
            or case_set_sha256(cases) != case_set_sha256(cohort.cases)):
        raise ValueError("semantic scoring requires the complete governed original validation/development export")
    for adapter in semantic_identities:
        training = adapter["training_run"]
        validate_training(training)
        layer = training["supervision_layer"]
        if (layer["base_data_sha256"] != g1_regions.BASE_DATA_SHA256 or layer["manifest_sha256"] != g1_regions.BASE_MANIFEST_SHA256
                or training["semantic_evaluation"]["validation_source_sha256"] != data.verified_records.validation_export_sha256):
            raise ValueError("semantic scoring original-data identity differs")


def check_context(backend: Any, prompt_tokens: int, reply_tokens: int = MAX_NEW_TOKENS) -> None:
    if not semantic((getattr(backend, "adapter_info", None) or {}).get("training_run")):
        return
    model = backend._model.get_base_model() if hasattr(backend._model, "get_base_model") else backend._model
    config = model.config
    config = config.get_text_config() if hasattr(config, "get_text_config") else config
    context = getattr(config, "max_position_embeddings", None)
    if type(context) is not int or prompt_tokens + reply_tokens > context:
        raise ValueError("semantic evaluation original input exceeds verified context; truncation is forbidden")
