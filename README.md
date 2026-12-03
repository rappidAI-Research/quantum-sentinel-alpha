# Quantum Sentinel Alpha

[Quantum Sentinel Alpha](https://www.rappidai-research.com/models/quantum-sentinel-alpha) is rappidAI Research's first trained security-specialized language model. It reviews individual source-code excerpts in Python, JavaScript, TypeScript, and Go. It returns a finding, no finding, or abstention, with a candidate CWE and line span for findings.

The Research Preview candidate is the original full-cohort E2 checkpoint at step 200. E2 uses decision-aware QLoRA on [Ornith-1.5-9B](docs/FOUNDATION.md) with the approved [Sentinel Garden v6](docs/GARDEN_V6.md) cohort. The [versioned public evidence](docs/release/alpha-v0.1.0/evidence.v1.json) records the historical development results, including the increase in false positives. BF16 export, independent qualification and redistribution clearance are pending.

The separately planned Sentinel Engine would add repository indexing, context selection and verification. Garden v7 investigates semantic supervision independently. See [project status](docs/STATUS.md) for the recorded experimental history.

## Local setup

Use Python 3.11 or newer. The default validation runs offline and needs no GPU
or model weights. Model and training extras are documented separately.

```sh
git clone https://github.com/rappidAI-Research/quantum-sentinel-alpha.git
cd quantum-sentinel-alpha
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

For PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. See
[CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

The project-source license and future artifact terms are not declared. The Ornith Foundation metadata and upstream Qwen terms require the separate [redistribution review](docs/release/alpha-v0.1.0/RIGHTS.md).

## Quantum Sentinel Alpha release preparation

The Research Preview targets technical version `v0.1.0`. The [model card](docs/release/alpha-v0.1.0/huggingface/README.md) and [versioned aggregate evidence](docs/release/alpha-v0.1.0/evidence.v1.json) describe the original full-cohort E2 checkpoint on Garden v6. The release workflow is documented in the [release runbook](docs/release/alpha-v0.1.0/RUNBOOK.md). Publication requires [rights clearance](docs/release/alpha-v0.1.0/RIGHTS.md), [preview qualification](docs/release/alpha-v0.1.0/QUALIFICATION.md), and owner approval of the verified artifact.

## Foundation validation

```bash
python -m sentinel.foundation
pytest -q
```

The foundation check validates the versioned finding contract, the Sentinel Garden source registry and repository approvals, the public evaluation case files, the coding-regression reference solutions, the (optional) bake-off config, the selected training foundation and the committed Sentinel Garden manifest. It intentionally does not perform network calls or GPU work. CI (`.github/workflows/ci.yml`) runs both commands on every pull request.

## Evaluation harness

The public repository ships the SentinelBench/QuickEval contract and a small synthetic harness seed, not the private release holdout.

```bash
python -m sentinel.eval.baseline \
  --cases eval/sentinelbench/public_seed.jsonl \
  --output /tmp/qsa-baseline.jsonl

python -m sentinel.eval.quickeval \
  --cases eval/sentinelbench/public_seed.jsonl \
  --predictions /tmp/qsa-baseline.jsonl \
  --json
```

The synthetic seed exists to validate the scorer and model-adapter path. Its scores are not model-quality evidence.

## QuickEval model runs

`eval/sentinelbench/quickeval_v1.jsonl` holds 86 clean-room cases: vulnerable code, hard negatives and abstention cases. Every model goes through the same prompt, strict output parser and scorer. Each run writes one JSON artifact with security metrics, efficiency metrics and per-case outputs.

```bash
# No GPU: full path with the label-blind regex baseline (not a model result)
python -m sentinel.eval.run_model --backend baseline \
  --cases eval/sentinelbench/quickeval_v1.jsonl --output runs/baseline.json

# Real model (Linux/CUDA, pip install -e '.[model]'); --revision must be a 40-char commit SHA
python -m sentinel.eval.run_model --bakeoff configs/model/baseline_ornith15.yaml --candidate ornith15-9b \
  --output runs/eval/ornith15-9b-baseline.json

# Side-by-side comparison of two runs (no automatic winner)
python -m sentinel.eval.compare runs/eval/ornith15-9b-baseline.json runs/eval/ornith15-9b-qlora-v0.json
```

The foundation baseline is configured in `configs/model/baseline_ornith15.yaml` (Qwen3.5-9B as an optional reference). The earlier Qwen3.5 4B vs 9B bake-off is archived (`configs/model/bakeoff_qwen35.yaml`, `docs/BAKEOFF.md`).

## Sentinel Garden (training data)

Sentinel Garden discovers GitHub-reviewed advisories through OSV, resolves each one to its upstream fix commit and parent, and turns single-function fixes into vulnerable / fixed (hard negative) / abstention records with provenance, license evidence, quality checks, deduplication, contamination checks and a repository-level split. Training export is default-deny.

```bash
python -m sentinel.garden discover   # network: OSV metadata
python -m sentinel.garden run        # network: upstream git; then offline curation
python -m sentinel.garden audit      # network: OSV later-fix lookups; stratified manual sample
python -m sentinel.garden review     # network: deps.dev; rights review queue and approval templates
python -m sentinel.garden check      # offline consistency check of the committed manifest
```

Next training dataset: `sentinel-garden-v6` (`configs/garden/seed_v6.yaml`; GHSA/OSV plus MoreFixes CVE fixes and CodeQL tool tests; 5,055 accepted, 2,170 training-approved records after the owner's approvals of 2026-11-25, 2,758 training examples; `docs/GARDEN_V6.md`). Garden v5: `docs/GARDEN_V5.md`; Garden v4: `docs/GARDEN_V4.md`. First training dataset (`sentinel-garden-v3`, `configs/garden/seed_v3.yaml`, frozen split policy `sentinel-garden-split-v1`): 4,200 records, 3,427 accepted (1,566 findings, 1,392 post-fix hard negatives, 469 abstentions; Go, Python, JavaScript, TypeScript; 1,363 verified pairs also serve as patch ground truth), **1,464 training-approved** (`docs/TRAINING_AUTHORIZATION.md`). Every exported training example is bound to the committed manifest by hash (`docs/TRAINING.md`). Garden v1 and v2 stay immutable references (`docs/GARDEN_V2.md`, `docs/GARDEN_V3.md`). Quality audit: `data/garden/seed_v3/AUDIT_REPORT.md`; independent human review packages prepared, not yet reviewed. Rights review: `data/garden/seed_v3/REVIEW_QUEUE.md` and `data/garden/seed_v3/cohort/COHORT_REVIEW.md`, workflow in `docs/RIGHTS_REVIEW.md`. Detection confidence is not supervised (`docs/CALIBRATION.md`); patch generation is a separate task (`docs/PATCH_SUPERVISION.md`).

Upstream code stays in the Git-ignored `artifacts/garden/`; `data/garden/seed_v*/` hold only metadata, statistics and review evidence. See `docs/SENTINEL_GARDEN.md` and `docs/DATA_GOVERNANCE.md`.

## QLoRA training (implemented, not run)

`python -m sentinel.train` fine-tunes the pinned `ornith-ai/Ornith-1.5-9B` with 4-bit QLoRA on governance-approved Sentinel Garden records only, in the official non-thinking chat format (no reasoning text is trained). Its dry run passes on the approved Garden v3 data (1,871 train / 187 validation examples); it refuses (exit code 2) whenever approvals or data hashes do not match. Adapters are evaluated against the unchanged foundation with `run_model --adapter` and `sentinel.eval.compare`. See `docs/TRAINING.md`.

```bash
python -m sentinel.train --dry-run --check-tokens   # governance + data checks + token budget with the pinned tokenizer; no model, no GPU
```
