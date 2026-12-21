# Quantum Sentinel Alpha release runbook

Status: release preparation. The original E2 checkpoint, calibration and exact training manifests stay in controlled storage. Use a separate release checkout and a private staging volume. The existing Garden v7 branch and datasets are outside this runbook.

## Input and AWS setup

Use the exact release commit in a Linux checkout and install the repository's existing dependencies. Install a PyTorch build suitable for the host. The export and evaluation commands also use PEFT.

```bash
python -m pip install -e '.[model]' 'transformers==5.24.1' 'peft>=0.17'
```

Set `QSA_RESEARCH_ROOT` to an authorized private directory with these original, separately scoped files:

- `runs/train/qsa-qlora-ornith15-9b-v6-to1-decision_w10/run.json`.
- Its `checkpoints/step-000200/` with `checksums.json`, `state.json`, `provenance.json` and `adapter/adapter_config.json` and `adapter/adapter_model.safetensors`. The export hashes the checkpoint inputs it consumes. The optimizer state is outside the release.
- `runs/eval/to1/decision_w10/calibration/qsa-qlora-ornith15-9b-v6-to1-decision_w10__step-000200.json`.
- The four approved training and validation exports and `SHA256SUMS` under `artifacts/garden/seed_v6/`. Its `development/` contains the original `manifest.json`, `dev.eval_cases.jsonl` and `dev.patch_cases.jsonl`. Mount or stage only authorized files. Do not invoke broad reconstruction to populate this runbook's inputs.

The private stage path `QSA_STAGE` and the Foundation path `QSA_FOUNDATION` must exist before preflight. Stage the verified Foundation files once with the following allowlisted download if they are absent. It downloads about 19.3 GB and is separate from the offline CPU check.

```bash
python - <<'PY'
import os
from huggingface_hub import snapshot_download
from sentinel.alpha_release.evidence import BASE, REVISION
from sentinel.hf_revision import pinned_digests

snapshot_download(
    BASE, revision=REVISION, local_dir=os.environ["QSA_FOUNDATION"],
    allow_patterns=sorted(pinned_digests(BASE, REVISION)),
)
PY
```

### Consolidated AWS CPU preflight

Run from the clean release checkout on the authorized CPU host. This command hashes the Foundation and selected E2 artifacts, verifies the approved training data via the current governance loader, checks the original validation calibration and non-thinking tokenizer contract, checks resources and creates the immutable input receipt in private storage.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" \
python -m sentinel.alpha_release preflight \
  --research-root "${QSA_RESEARCH_ROOT:?}" --foundation "${QSA_FOUNDATION:?}" \
  --freeze "${QSA_STAGE:?}/alpha-v0.1.0-freeze.json" --output "${QSA_STAGE:?}/alpha-v0.1.0-bf16"
```

A successful preflight should be accompanied by a custody review of the original backup and training artifacts. Historical checkpoint checksums and calibration bind the inputs together. They are integrity evidence and cannot authenticate a substituted bundle with fresh checksums on their own.

### Proposed GPU commands

Run later with explicit GPU authorization. Use one BF16 CUDA GPU and the same export and qualification packages. Stage the pinned coding sandbox first, using the image from the existing repository CI. Hash checks and runtime loads stay offline.

```bash
docker pull python:3.12-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
python -m sentinel.alpha_release export \
  --research-root "${QSA_RESEARCH_ROOT:?}" --foundation "${QSA_FOUNDATION:?}" \
  --freeze "${QSA_STAGE:?}/alpha-v0.1.0-freeze.json" --output "${QSA_STAGE:?}/alpha-v0.1.0-bf16" \
  --device cuda:0

```

### Resume qualification of the existing verified export (no new export)

The export freeze is immutable and binds the original export code commit and all
input identities. The EOS correction changes evaluation/inference code, not the
weights or any exported file. Use a clean, committed release checkout of the
**reviewed evaluator revision** descended from the manifest's export commit.
Retain the unchanged original `alpha-v0.1.0-freeze.json`. Do not regenerate, edit,
or substitute it. The evaluation preflight re-verifies the original inputs and
every exported file on CPU, checks the original receipt against the manifest,
and writes a separate immutable receipt binding the new evaluator commit, exact
manifest, unchanged inputs, authorized privacy fingerprint file and historical
decoding policy. If the original freeze is missing or any digest differs, stop.

Use the original export runtime versions; do not upgrade dependencies between
export and qualification. Before any independent results are seen, have the
reviewers approve the corrected prospective comparison policy. The original Stage
A and B criteria, privacy and approval gates are unchanged.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" \
python -m sentinel.alpha_release evaluation-preflight \
  --research-root "${QSA_RESEARCH_ROOT:?}" --foundation "${QSA_FOUNDATION:?}" \
  --export-freeze "${QSA_STAGE:?}/alpha-v0.1.0-freeze.json" \
  --freeze "${QSA_STAGE:?}/alpha-v0.1.0-evaluation-freeze-eot-v1.json" \
  --model "${QSA_STAGE:?}/alpha-v0.1.0-bf16" \
  --privacy-fingerprints "${QSA_STAGE:?}/authorized-fingerprints.json"

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
python -m sentinel.alpha_release evaluate \
  --research-root "${QSA_RESEARCH_ROOT:?}" --foundation "${QSA_FOUNDATION:?}" \
  --export-freeze "${QSA_STAGE:?}/alpha-v0.1.0-freeze.json" \
  --freeze "${QSA_STAGE:?}/alpha-v0.1.0-evaluation-freeze-eot-v1.json" \
  --model "${QSA_STAGE:?}/alpha-v0.1.0-bf16" \
  --privacy-fingerprints "${QSA_STAGE:?}/authorized-fingerprints.json" \
  --report "${QSA_STAGE:?}/alpha-v0.1.0-regression-eot-v1.json" --device cuda:0
```

The evaluator validates the native Foundation/adapter EOS `[248046]` and merged
native EOS `[248046, 248044]` before configuring **all** reference runs to the
historical E2 EOS `[248046]`; `248044` stays PAD. No serialized files are
rewritten. The report records both native and effective stop IDs, the decoding
policy and both export/evaluation commit and freeze digests. The CLI runs a
full new qualification; incomplete prior results do not count as a pass.

The fingerprint JSON fields are `version: 1`, `authorized_scope: "owned-or-explicitly-authorized"`, `window_words: 12` and `sha256`, an array of lowercase hex digests. Hash UTF-8 words joined by single spaces. Each run writes a new output. Use a distinct private directory after a failed or superseded freeze. Keep the original artifacts and evaluation reports out of the Hub package.

| Resource | Planning estimate |
| --- | --- |
| CPU preflight | 5–20 minutes with inputs on attached SSD, plus initial download time. At 100 Mbit/s, 19.3 GB takes roughly 26 minutes before overhead. |
| GPU | One L40S 48 GB. Allow 15–45 minutes for export and reload, then 2–5 hours for technical evaluation. The report measures observed peak VRAM and throughput. Independent testing is additional. |
| Host and disk | Prefer 64 GiB host RAM for GPU qualification. Reserve at least 100 GiB SSD for the 19.3 GB Foundation, approximately 17.9 GB text export, separate publication copy, dependencies and scratch. A complete historical backup needs separate capacity. |
| Cost example | `g6e.2xlarge` Linux On-Demand in `us-east-1` at about $2.24/hour implies roughly $5–13 for GPU export and technical checks. CPU, storage retention, taxes, and transfer are additional. Confirm the location, quota and current rate before starting. [AWS G6e](https://aws.amazon.com/ec2/instance-types/g6e/) · [US East rate reference](https://calculator.holori.com/aws/ec2/g6e.2xlarge?region=us-east-1) |

## Package and publication checklist

1. Confirm E2 provenance and the source of every freeze digest. Verify the unchanged development selection rule and the original calibration.
2. Review Linux CI, AWS CPU preflight, real BF16 export, offline load and the technical comparison under the frozen settings. Record all case denominators and exact artifact digests.
3. Resolve rights for merged weights and tokenizer. Obtain the actual license and notices, finalize the reviewed English card and document the independent preview and privacy decisions. Keep existing protected sets sealed.
4. Stage the exact package using the five reviewed documents. `README.md` is based on the [draft card](huggingface/README.md), `LICENSE` states the resolved distribution terms, `LICENSE-ORNITH` and `LICENSE-QWEN` provide verified upstream texts, and `NOTICE` contains the reviewed notices and attributions. The package also contains `config.json`, `generation_config.json`, pinned tokenizer files plus the reviewed template default change, BF16 shards and index, `release-manifest.json` and `SHA256SUMS`. Allowlist verification excludes private cases, adapters, training state, source caches, reports and credentials.
5. The owner authorizes staging the **exact** package privately after reviewing the aggregate results. Keep approval evidence outside the package. Obtain a separate explicit owner decision on public visibility after verifying the private immutable Hub revision and tag.

```bash
python -m sentinel.alpha_release package \
  --model "${QSA_STAGE:?}/alpha-v0.1.0-bf16" --reviewed-docs "${QSA_STAGE:?}/reviewed-docs" \
  --output "${QSA_STAGE:?}/alpha-v0.1.0-hf"

python -m sentinel.alpha_release upload-private \
  --package "${QSA_STAGE:?}/alpha-v0.1.0-hf" --hf-repo "${QSA_HF_REPO:?}" \
  --approval "${QSA_STAGE:?}/private-stage-approval.json"
```

The upload command requires an existing private HF model repository with no release content other than an exact partial upload of this package. The private approval receipt fields are `version`, `hf_repo`, `visibility` (private), `package_checksums_sha256`, `model_manifest_sha256` and `decisions`. Provide decisions named `rights`, `technical_qualification`, `independent_preview`, `disclosure_review` and `owner_artifact_approval`. Each records `decision` (approved), `reviewer`, `date` and `evidence_sha256` of the retained human-reviewed evidence. The operator supplies this receipt alongside the retained human approvals.

Hugging Face resumes Xet transfers and skips committed files when the same command is repeated. The workflow compares the private remote file identities, applies a commit lease, and creates the `v0.1.0` tag only after verifying the complete remote allowlist. It verifies the tag without changing visibility. Use the operator's usual out-of-band Hub authentication. [Hugging Face upload workflow](https://huggingface.co/docs/huggingface_hub/en/guides/upload)

## Coordination with the existing public Hub repository

The product name is **Quantum Sentinel Alpha**. Keep the technical version `v0.1.0` in the tag and manifest. The existing public target is `rappidai-research/quantum-sentinel-alpha`. Stage on authorized private storage. A private Hub mirror is optional, and the publication command reuses the canonical public name. The package adds the canonical evidence snapshot, citation, calibrated configuration and figures to the verified core and rights-reviewed files.

1. Reconcile `evidence.v1.json` across GitHub, website and package as exact bytes. Update a later research measurement through a new evidence version. Keep score and generated evidence distinct. Run `python docs/release/alpha-v0.1.0/render_publication.py --check`.
2. Run the independent technical and scientific checks. Verify any sanitized release additions against the artifact and retain the evidence privately. Finalize the README only after the actual runtime and rights facts are available.
3. On the publication host use an existing credential with authorization to write the intended Hub model. Reconfirm repo visibility, owner-approved package hash and expected current public Git head. Supply a separate approval receipt with `visibility: "public"`, `expected_public_head` and the added decisions `public_visibility` and `independent_exact_package_load`. Bind the latter to the successful independent load of the exact staged package.
4. Only after those approvals, run the prepared command below. It checks the destination, exact package, visible file hashes and immutable tag. If an upload partially commits, review the remote state before approving its new head. The command refuses to overwrite different bytes except for the exact documentation-only migration described below.

```bash
python -m sentinel.alpha_release publish-existing \
  --package "$QSA_STAGE/alpha-v0.1.0-hf" \
  --approval "$QSA_STAGE/public-release-approval.json"
```

5. From a separate environment, fetch the immutable now-public revision, check `SHA256SUMS`, and repeat the fresh-load and calibrated/greedy smoke tests. Record the exact Hub SHA, checksums and inferences privately. Enable the website download entry and announcements only after this verification and the owner’s approval.

### One-time canonical documentation migration

The canonical public repository already contains an intentionally documentation-only
Research Preview at [revision `35b2408eed64fb42918fe8f7f3f66d3227b22381`](https://huggingface.co/rappidai-research/quantum-sentinel-alpha/tree/35b2408eed64fb42918fe8f7f3f66d3227b22381).
The existing root consists of `.gitattributes`, `README.md`, `CITATION.cff` and
`NOTICE.md`. This is not a partial model upload.

- Leave this public documentation unchanged until all release approvals are retained.
  Review the differences between the old and final attribution, card and citation.
  The owner's public receipt must bind the exact final package and this exact
  `expected_public_head` if it is still the target head.
- The publication tool checks the complete baseline file set, exact non-LFS Git
  blob identities, sizes and public visibility. It does not relax the package
  allowlist or permit migration on a different head or private destination.
- After every existing gate passes, one parent-leased Hub commit installs the
  allowlisted package, replaces the old README and citation, and deletes only
  the legacy `NOTICE.md` in favor of the reviewed `NOTICE`. The existing
  `.gitattributes` remains. Nothing is deleted or overwritten in advance.
- For any unexpected head, file, conflicting tag or byte mismatch, stop and review
  the changed state rather than editing the receipt to bypass the migration.
  The normal exact-file verification remains in place for partial uploads and
  idempotent verification of a complete package. Tag creation follows complete
  remote verification.
