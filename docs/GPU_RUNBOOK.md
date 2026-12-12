# GPU Runbook: first Quantum Sentinel Alpha training run

Target: AWS EC2 `g6e.xlarge` in `us-east-1` (1 × NVIDIA L40S 48 GB, 4 vCPUs, 32 GiB RAM), On-Demand.
Foundation: `ornith-ai/Ornith-1.5-9B@489cb97981b8654bcfcf30ce1f94ed1b62e07b53` (docs/FOUNDATION.md).
Data: Sentinel Garden v3, 1,871 training and 187 validation examples (detection + patch).

**Verification status of this runbook.** Every repository command below ran offline in CI or on a CPU machine as far as possible: config, governance and data checks, tokenization with the real Ornith tokenizer, and the training loop on a tiny model of the same architecture. Nothing here has run on a GPU yet. Steps that need the GPU are marked **GPU**. The AWS commands were not executed from this repository.

## 0. Instance

- AMI: *Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)*. It ships the NVIDIA driver, CUDA and Docker, and Ubuntu 24.04 provides Python 3.12 (the repository needs ≥ 3.11). Find the current image ID:

  ```bash
  aws ec2 describe-images --region us-east-1 --owners amazon \
    --filters "Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)*" \
    --query 'sort_by(Images,&CreationDate)[-1].[ImageId,Name]' --output text
  ```

- Root volume: 150 GB gp3. The full checkpoint download is 19.3 GB, the CUDA Python environment about 10 GB, the Garden git cache a few GB, plus runs and checkpoints.
- Only port 22 is needed. The model is public; no Hugging Face token is required.

## 1. GPU driver and CUDA

```bash
nvidia-smi                                  # expect: NVIDIA L40S with about 46 GB, a driver and CUDA version
python3 --version                           # >= 3.11
docker info --format '{{.ServerVersion}}'   # optional: only needed for the coding-regression sandbox
```

## 2. Repository at a pinned revision

```bash
git clone https://github.com/rappidAI-Research/quantum-sentinel-alpha.git
cd quantum-sentinel-alpha
git checkout main && git rev-parse HEAD     # record this commit; run.json records it too
```

Train only from a clean tree: the trainer refuses uncommitted changes unless `--allow-dirty` is passed.

## 3. Python environment

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -e '.[train,quant,dev]'         # torch (CUDA wheel from PyPI), transformers>=5.12,<6, peft, accelerate, bitsandbytes, safetensors
python -c "import torch, transformers, peft, bitsandbytes; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), transformers.__version__, peft.__version__, bitsandbytes.__version__)"
```

`torch.cuda.is_available()` must print `True`.

The optional Gated DeltaNet kernels (`flash-linear-attention`, `causal-conv1d`) are not installed by this runbook. Without them transformers uses its slower PyTorch path. If you add them, use the same environment for the baseline and the adapter run: throughput differs, and the run artifacts record whether the kernels are present.

## 4. Offline checks (no GPU work)

```bash
python -m sentinel.foundation               # schema, registry, approvals, foundation pin, baseline candidate
pytest -q                                   # full suite; container-sandbox tests skip without Docker
```

## 5. Garden v3 materialization

```bash
python -m sentinel.garden materialize --config configs/garden/seed_v3.yaml
```

This rebuilds only the 1,464 training-approved records (684 advisories in 533 repositories) from the pinned upstream commits and writes `train.jsonl`, `validation.jsonl`, `train.chat.jsonl`, `train.patch.chat.jsonl` and `SHA256SUMS` to `artifacts/garden/seed_v3/`. It refuses on any content or supervision hash that differs from the committed manifest. From a warm cache it took about 1.5 minutes; on a fresh instance it first fetches the commits over the network, which has not been timed. The exports contain upstream code: keep them on the instance and do not publish them.

## 6. Training dry run

```bash
python -m sentinel.train --dry-run --check-tokens
```

Expected (verified on CPU with the real tokenizer):

```text
foundation ornith-ai/Ornith-1.5-9B@489cb97981b8654bcfcf30ce1f94ed1b62e07b53; train 1871 / validation 187 approved examples from 533 repositories (tasks detection, patch: ...); data sha256 c47e36167f2d
tokens train: 1871 kept, 0 dropped at 4096; median 764, max 2918, total 1,732,959, supervised 157,384
tokens validation: 187 kept, 0 dropped at 4096; median 793, max 2481, total 174,148, supervised 17,674
dry run: configuration, governance and data checks passed; no model loaded
```

## 7. Ornith foundation baseline (**GPU**, bf16, about 18 GiB of weights)

With the coding-regression sandbox (Docker and the pinned image, docs/CODING_SANDBOX.md):

```bash
docker pull python:3.12-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30
python -m sentinel.eval.run_model --bakeoff configs/model/baseline_ornith15.yaml --candidate ornith15-9b \
    --output runs/eval/ornith15-9b-baseline.json
```

Without Docker, run security only, and then skip it in the adapter run too:

```bash
python -m sentinel.eval.run_model --bakeoff configs/model/baseline_ornith15.yaml --candidate ornith15-9b \
    --skip-coding-regression --output runs/eval/ornith15-9b-baseline.json
```

The first run downloads the full checkpoint (19.3 GB) into the Hugging Face cache. Settings: QuickEval v1 (86 cases), prompt `quickeval-review-v2`, greedy, `max_new_tokens 384`, non-thinking prompt, stop at `<|im_end|>`. After loading, the run hashes every loaded checkpoint file against the pinned digests (one extra read of the 19.3 GB; `runtime.revision_verification` in the artifact). Without that proof `resolved_revision` stays empty and the run is not reportable. Look at `invalid` predictions in the artifact. They show how well the untuned model follows the JSON contract, which has not been measured yet.

## 8. QLoRA training run (**GPU**, 4-bit NF4 base, bf16 compute)

Optional calibration first (20 optimizer steps; separate config outside the repository, so the tree stays clean, and a separate output directory):

```bash
sed -e 's/^run_name: .*/run_name: qsa-qlora-ornith15-9b-calibration/' \
    -e 's#^output_dir: .*#output_dir: runs/train/qsa-qlora-ornith15-9b-calibration#' \
    -e 's/^  max_steps: null/  max_steps: 20/' \
    configs/train/qlora_ornith15_9b.yaml > ~/calibration.yaml
python -m sentinel.train --config ~/calibration.yaml
python -c "import json; r=json.load(open('runs/train/qsa-qlora-ornith15-9b-calibration/run.json')); print(r['status'], r.get('peak_vram_gib'), r['state']['history'][-1])"   # status, peak VRAM, last step (loss, tokens/s)
```

The real run:

```bash
mkdir -p runs && python -m sentinel.train 2>&1 | tee runs/train-ornith15-9b-v0.log
```

Defaults: 2 epochs, micro-batch 1 × 16 accumulation (about 117 optimizer steps per epoch for 1,871 examples), lr 1e-4 cosine with 3 % warmup, LoRA rank 16 / alpha 32 / dropout 0.05 on 200 modules (40,108,032 trainable parameters), max 4,096 tokens, gradient checkpointing. Validation and checkpoints every 50 steps, the last 3 kept.

Memory, estimated and **not measured**: about 3.5 GB for the 4-bit layers, about 8 GB for the embedding and `lm_head` (kept unquantized and cast to fp32 for k-bit training), under 1 GB for the LoRA weights and AdamW states, and about 9 GB peak for logits and loss on the longest example (2,918 tokens × 248,320 vocabulary). That adds up to roughly 20–25 GB, plausible for 48 GB. Throughput, and therefore run time, is unknown until the calibration run.

Exit codes: 0 completed, 1 failed, 2 governance/data refusal, 3 CUDA out of memory, 4 interrupted. `run.json` is written in every outcome.

## 9. Checkpoint recovery

- Run training inside `tmux` so a lost SSH session does not stop it. After exit code 3 or 4: `python -m sentinel.train --resume`. It continues from the latest complete checkpoint and refuses if the data, config, base model or revision differ (`provenance.json`, `checksums.json`).
- On OOM: lower `micro_batch_size` (it is already 1) or `max_seq_len`; changing the config starts a new run, because resume requires identical inputs.
- Moving to a new instance: same commit, steps 3 and 5, restore `runs/train/qsa-qlora-ornith15-9b-v0/`, then `--resume`.

## 10. Adapter evaluation (**GPU**)

Same config, same candidate, same coding-regression choice as the baseline:

```bash
python -m sentinel.eval.run_model --bakeoff configs/model/baseline_ornith15.yaml --candidate ornith15-9b \
    --adapter runs/train/qsa-qlora-ornith15-9b-v0/adapter --output runs/eval/ornith15-9b-qlora-v0.json
python -m sentinel.eval.compare runs/eval/ornith15-9b-baseline.json runs/eval/ornith15-9b-qlora-v0.json
```

`--adapter` refuses, before anything is downloaded, an adapter trained for another model, revision or prompt. Add `--skip-coding-regression` to both runs or to neither; `compare` refuses mismatched contracts.

Optional patch check on the reserved holdout (offline scoring, nothing is executed), before and after. `materialize` writes only the training exports. The holdout patch cases come from a full reconstruction, which rebuilds all 7,751 candidates from the pinned upstream commits and takes much longer. It rewrites the training exports with identical bytes and checks every hash; run it after training, not during a run:

```bash
python -m sentinel.garden reconstruct --config configs/garden/seed_v3.yaml   # writes artifacts/garden/seed_v3/holdout_reserved.patch_cases.jsonl
python -m sentinel.eval.patch --model ornith-ai/Ornith-1.5-9B --revision 489cb97981b8654bcfcf30ce1f94ed1b62e07b53 \
    --cases artifacts/garden/seed_v3/holdout_reserved.patch_cases.jsonl --output runs/eval/ornith15-9b-patch-baseline.json
python -m sentinel.eval.patch --model ornith-ai/Ornith-1.5-9B --revision 489cb97981b8654bcfcf30ce1f94ed1b62e07b53 \
    --adapter runs/train/qsa-qlora-ornith15-9b-v0/adapter \
    --cases artifacts/garden/seed_v3/holdout_reserved.patch_cases.jsonl --output runs/eval/ornith15-9b-patch-qlora-v0.json
```

## 11. Save results before terminating the instance

The instance disk is lost on termination. Keep the adapter, run records and evaluation artifacts (not the Garden exports, which contain upstream code):

```bash
tar czf qsa-ornith15-9b-v0-results.tgz runs/train/qsa-qlora-ornith15-9b-v0/adapter runs/train/qsa-qlora-ornith15-9b-v0/run.json runs/eval runs/train-ornith15-9b-v0.log
sha256sum qsa-ornith15-9b-v0-results.tgz
# either a private S3 bucket (instance role with s3:PutObject) ...
aws s3 cp qsa-ornith15-9b-v0-results.tgz s3://<private-bucket>/quantum-sentinel-alpha/
# ... or copy to your own machine
scp ubuntu@<instance-ip>:~/quantum-sentinel-alpha/qsa-ornith15-9b-v0-results.tgz .
```

If the run is not finished, also copy `runs/train/qsa-qlora-ornith15-9b-v0/checkpoints/` so it can be resumed elsewhere. Verify the copy (checksum) before terminating, then terminate the instance so it stops billing.

## 12. Post-training evaluation: development set, checkpoint selection, final test (**GPU**)

Roles and the selection rule: `docs/EVALUATION.md`. Every run below loads the bf16 foundation (`run_model` direct mode, same generation settings as the baseline config). The git tree must stay clean for runs to be reportable.

Update the code and check that the training outputs are present (restore them from the backup if not):

```bash
cd ~/quantum-sentinel-alpha && git pull --ff-only && git log --oneline -1 && . .venv/bin/activate && pip install -e '.[train,quant,dev]'
python -m sentinel.foundation
ls runs/train/qsa-qlora-ornith15-9b-v0/adapter runs/train/qsa-qlora-ornith15-9b-v0/checkpoints/
```

Build the development set from the verified training exports (`materialize` first if `artifacts/garden/seed_v3/validation.jsonl` is missing). Expected: 133 detection cases (abstain 16, finding 63, no_finding 54), 54 patch cases, detection `cases_sha256` `397f5cb2fb6e…`:

```bash
python -m sentinel.eval.devset --config configs/garden/seed_v3.yaml --output-dir runs/devset
```

Foundation and every retained checkpoint on the development detection cases (`step-000234` holds the final weights):

```bash
REV=489cb97981b8654bcfcf30ce1f94ed1b62e07b53; RUN=runs/train/qsa-qlora-ornith15-9b-v0
python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases runs/devset/dev.eval_cases.jsonl --output runs/eval/dev/foundation.json
for ckpt in $RUN/checkpoints/step-*; do python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases runs/devset/dev.eval_cases.jsonl --adapter $ckpt/adapter --output runs/eval/dev/$(basename $ckpt).json; done
```

Patch generation on the development patch cases (information only, not part of the rule):

```bash
python -m sentinel.eval.patch --model ornith-ai/Ornith-1.5-9B --revision $REV --cases runs/devset/dev.patch_cases.jsonl --output runs/eval/dev-patch/foundation.json
for ckpt in $RUN/checkpoints/step-*; do python -m sentinel.eval.patch --model ornith-ai/Ornith-1.5-9B --revision $REV --cases runs/devset/dev.patch_cases.jsonl --adapter $ckpt/adapter --output runs/eval/dev-patch/$(basename $ckpt).json; done
```

Apply the pre-registered rule (exit code 0: a checkpoint was selected):

```bash
python -m sentinel.eval.select_checkpoint --devset runs/devset/manifest.json runs/eval/dev/*.json --patch runs/eval/dev-patch/*.json --output runs/eval/dev/selection.json
SEL=$(python -c "import json; print(json.load(open('runs/eval/dev/selection.json'))['selected_adapter'])"); echo $SEL
```

Regression check of the selected adapter on QuickEval v1 and `coding-v1`, the same contract as the baseline. Write to a new file: the earlier adapter artifact stays as recorded.

```bash
python -m sentinel.eval.run_model --bakeoff configs/model/baseline_ornith15.yaml --candidate ornith15-9b --adapter $SEL --output runs/eval/quickeval/selected.json
python -m sentinel.eval.compare runs/eval/ornith15-9b-baseline.json runs/eval/quickeval/selected.json
```

Only after the selection is fixed: the final independent test on `holdout_reserved`, once, for the foundation and the selected adapter. `reconstruct` rebuilds all candidates from upstream git to write the holdout cases; its run time has not been measured.

```bash
python -m sentinel.garden reconstruct --config configs/garden/seed_v3.yaml
python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases artifacts/garden/seed_v3/holdout_reserved.eval_cases.jsonl --output runs/eval/holdout/foundation.json
python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases artifacts/garden/seed_v3/holdout_reserved.eval_cases.jsonl --adapter $SEL --output runs/eval/holdout/selected.json
python -m sentinel.eval.compare runs/eval/holdout/foundation.json runs/eval/holdout/selected.json
```

Save `runs/eval/` and `runs/devset/manifest.json` together with the training outputs (§ 11). Do not save the case files: they contain upstream code.

## 13. Garden v4: diagnosis, training (A and B), selection, final test (**GPU**)

> **Superseded by § 14** (owner decision of 2026-11-25: fresh training on Garden v5 only; the continuation config was removed). Step 1 (the diagnosis of `step-000200`) remains useful and can be run on the v5 development set instead.

Data and roles: `docs/GARDEN_V4.md`. Approaches and settings: `docs/TRAINING_V4.md`. Selection: `docs/EVALUATION.md`. Keep the first run's outputs (`runs/train/qsa-qlora-ornith15-9b-v0/`, including `checkpoints/step-000200`) in place: approach A starts from them and refuses a modified checkpoint.

Update, install, offline checks:

```bash
cd ~/quantum-sentinel-alpha && git pull --ff-only && git log --oneline -1 && . .venv/bin/activate && pip install -e '.[train,quant,dev]'
python -m sentinel.foundation
```

Evaluation sets (development, final test, previous holdout) and training exports, rebuilt only for the records they need and verified against the manifest. The development set should have 176 detection cases (abstain 23, finding 87, no_finding 66):

```bash
python -m sentinel.garden materialize-eval --config configs/garden/seed_v4.yaml
cd artifacts/garden/seed_v4 && sha256sum -c SHA256SUMS.evaluation && cd ~/quantum-sentinel-alpha
python -m sentinel.garden materialize --config configs/garden/seed_v4.yaml
cd artifacts/garden/seed_v4 && sha256sum -c SHA256SUMS && cd ~/quantum-sentinel-alpha
cat artifacts/garden/seed_v4/development/manifest.json
```

**Step 1 – diagnosis before any training (about 30 min of GPU time).** Evaluate the foundation and the first run's `step-000200` on the v4 development set. Its contexts no longer carry the abstention-only sentence, so the abstention results of `step-000200` show whether it relied on that sentence. These two runs are also the references for A and B:

```bash
REV=489cb97981b8654bcfcf30ce1f94ed1b62e07b53; DEV=artifacts/garden/seed_v4/development
python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases $DEV/dev.eval_cases.jsonl --output runs/eval/dev-v4/runs/foundation.json
python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases $DEV/dev.eval_cases.jsonl --adapter runs/train/qsa-qlora-ornith15-9b-v0/checkpoints/step-000200/adapter --output runs/eval/dev-v4/runs/v0-step-000200.json
python -m sentinel.garden analyze --config configs/garden/seed_v4.yaml --output runs/eval/dev-v4/diagnosis.json --runs runs/eval/dev-v4/runs/foundation.json runs/eval/dev-v4/runs/v0-step-000200.json --cases $DEV/dev.eval_cases.jsonl
```

`diagnosis.json` → `development_runs` holds the confusion matrix (expected → predicted) and recall by CWE family and language. Bring it back together with the first run's `run.json` and `runs/eval/dev/*.json` from the v3 session.

**Step 2 – dry runs.** A must find and accept the step-200 checkpoint:

```bash
python -m sentinel.train --config configs/train/qlora_ornith15_9b_v4_fresh.yaml --dry-run --check-tokens
python -m sentinel.train --config configs/train/qlora_ornith15_9b_v4_continue.yaml --dry-run
```

**Step 3 – training.** B: about 244 optimizer steps. A: about 122. The first run's 234 steps are the reference for the run time. Run them one after the other on one GPU:

```bash
python -m sentinel.train --config configs/train/qlora_ornith15_9b_v4_fresh.yaml
python -m sentinel.train --config configs/train/qlora_ornith15_9b_v4_continue.yaml
```

**Step 4 – development evaluation of every checkpoint of both runs, then the rule:**

```bash
for RUN in runs/train/qsa-qlora-ornith15-9b-v4-fresh runs/train/qsa-qlora-ornith15-9b-v4-continue; do for ckpt in $RUN/checkpoints/step-*; do python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases $DEV/dev.eval_cases.jsonl --adapter $ckpt/adapter --output runs/eval/dev-v4/runs/$(basename $RUN)-$(basename $ckpt).json; done; done
python -m sentinel.eval.select_checkpoint --devset $DEV/manifest.json runs/eval/dev-v4/runs/*.json --output runs/eval/dev-v4/selection.json
SEL=$(python -c "import json; print(json.load(open('runs/eval/dev-v4/selection.json'))['selected_adapter'])"); echo $SEL
python -m sentinel.garden analyze --config configs/garden/seed_v4.yaml --output runs/eval/dev-v4/analysis.json --runs runs/eval/dev-v4/runs/*.json --cases $DEV/dev.eval_cases.jsonl
```

The `v0-step-000200` run takes part as a candidate of its own run. If the rule selects it, neither v4 run beat the first run on the development set. That is also a result. Optional and for information: patch cases with `sentinel.eval.patch --cases $DEV/dev.patch_cases.jsonl`, as in § 12.

**Step 5 – regression check** of `$SEL` on QuickEval v1 and `coding-v1`. Use the same commands as § 12, with a new output file.

**Step 6 – final test, once, after the selection is fixed.** `final_test` has 45 cases from 23 repositories that no evaluation of ours has used. `previous_holdout` has 431 cases. That is Garden v3's holdout reservation, rebuilt with v4 contexts: untouched only if § 12's holdout runs were never made. Report the two separately:

```bash
for SET in final_test holdout_reserved; do
  python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases artifacts/garden/seed_v4/$SET.eval_cases.jsonl --output runs/eval/$SET-v4/foundation.json
  python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases artifacts/garden/seed_v4/$SET.eval_cases.jsonl --adapter $SEL --output runs/eval/$SET-v4/selected.json
  python -m sentinel.eval.compare runs/eval/$SET-v4/foundation.json runs/eval/$SET-v4/selected.json
done
```

Save `runs/eval/` and both training runs' `run.json` and `checkpoints/*/provenance.json` with the outputs (§ 11). Do not save case files or records: they contain upstream code.

## 14. Garden v5: fresh training, selection, final test (**GPU**)

Data: `docs/GARDEN_V5.md`. Settings: `docs/TRAINING_V5.md`. Train only after the approval decisions in `docs/GARDEN_V5.md` § Summary (otherwise the data is almost the first run's).

```bash
cd ~/quantum-sentinel-alpha && git pull --ff-only && git log --oneline -1 && . .venv/bin/activate && pip install -e '.[train,quant,dev]'
python -m sentinel.foundation
python -m sentinel.garden materialize --config configs/garden/seed_v5.yaml
cd artifacts/garden/seed_v5 && sha256sum -c SHA256SUMS && cd ~/quantum-sentinel-alpha
python -m sentinel.garden materialize-eval --config configs/garden/seed_v5.yaml
cd artifacts/garden/seed_v5 && sha256sum -c SHA256SUMS.evaluation && cd ~/quantum-sentinel-alpha
python -m sentinel.train --config configs/train/qlora_ornith15_9b_v5.yaml --dry-run --check-tokens
python -m sentinel.train --config configs/train/qlora_ornith15_9b_v5.yaml
```

Development evaluation of the foundation, the first run's `step-000200` (reference) and every v5 checkpoint, then rule v1:

```bash
REV=489cb97981b8654bcfcf30ce1f94ed1b62e07b53; DEV=artifacts/garden/seed_v5/development; RUN=runs/train/qsa-qlora-ornith15-9b-v5
python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases $DEV/dev.eval_cases.jsonl --output runs/eval/dev-v5/runs/foundation.json
python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases $DEV/dev.eval_cases.jsonl --adapter runs/train/qsa-qlora-ornith15-9b-v0/checkpoints/step-000200/adapter --output runs/eval/dev-v5/runs/v0-step-000200.json
for ckpt in $RUN/checkpoints/step-*; do python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases $DEV/dev.eval_cases.jsonl --adapter $ckpt/adapter --output runs/eval/dev-v5/runs/v5-$(basename $ckpt).json; done
python -m sentinel.eval.select_checkpoint --devset $DEV/manifest.json runs/eval/dev-v5/runs/*.json --output runs/eval/dev-v5/selection.json
SEL=$(python -c "import json; print(json.load(open('runs/eval/dev-v5/selection.json'))['selected_adapter'])"); echo $SEL
python -m sentinel.garden analyze --config configs/garden/seed_v5.yaml --output runs/eval/dev-v5/analysis.json --runs runs/eval/dev-v5/runs/*.json --cases $DEV/dev.eval_cases.jsonl
```

Regression check of `$SEL` as in § 12 (new output files). Then, once, the final test, with the two sets reported separately:

```bash
for SET in final_test holdout_reserved; do
  python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases artifacts/garden/seed_v5/$SET.eval_cases.jsonl --output runs/eval/$SET-v5/foundation.json
  python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases artifacts/garden/seed_v5/$SET.eval_cases.jsonl --adapter $SEL --output runs/eval/$SET-v5/selected.json
  python -m sentinel.eval.compare runs/eval/$SET-v5/foundation.json runs/eval/$SET-v5/selected.json
done
```

Save `runs/eval/`, the run's `run.json` and the checkpoints' `provenance.json` (§ 11); never the case files.

## 15. Garden v6: fresh training, selection (rule v2), final test, backup (**GPU**)

Data: `docs/GARDEN_V6.md`. Settings: `docs/TRAINING_V6.md`. Instance: AWS EC2 `g6e.xlarge` (1 × NVIDIA L40S 48 GB, 4 vCPU, 32 GB RAM); at least 200 GB of gp3 storage for the foundation, the Git cache and 20 checkpoints (about 0.5 GB each). Train only after the owner decisions in `data/garden/seed_v6/cohort/OWNER_DECISION.md`; without them the authorized data is the Garden v5 set.

**1. Code, environment, foundation pin.**

```bash
cd ~/quantum-sentinel-alpha && git pull --ff-only && git log --oneline -1 && . .venv/bin/activate && pip install -e '.[train,quant,dev]'
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m sentinel.foundation
```

**2. Materialize the authorized records only and check their integrity.** `materialize` rebuilds every training-approved record from its pinned upstream commit (and, if approved, the CodeQL tests from the pinned revision) and refuses any content or supervision hash that differs from the committed manifest.

```bash
python -m sentinel.garden check --config configs/garden/seed_v6.yaml
python -m sentinel.garden materialize --config configs/garden/seed_v6.yaml
cd artifacts/garden/seed_v6 && sha256sum -c SHA256SUMS && cd ~/quantum-sentinel-alpha
python -m sentinel.garden materialize-eval --config configs/garden/seed_v6.yaml
cd artifacts/garden/seed_v6 && sha256sum -c SHA256SUMS.evaluation && cd ~/quantum-sentinel-alpha
python -m sentinel.train --config configs/train/qlora_ornith15_9b_v6.yaml --dry-run --check-tokens
```

The dry run must report the example and token counts of `docs/TRAINING_V6.md` (or the counts after the owner's decisions). Stop if it refuses a record.

**3. Baseline evaluation of the foundation** (before training, on the development set and the regression suite):

```bash
REV=489cb97981b8654bcfcf30ce1f94ed1b62e07b53; DEV=artifacts/garden/seed_v6/development; RUN=runs/train/qsa-qlora-ornith15-9b-v6
python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases $DEV/dev.eval_cases.jsonl --output runs/eval/dev-v6/runs/foundation.json
python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases $DEV/dev.eval_cases.jsonl --adapter runs/train/qsa-qlora-ornith15-9b-v0/checkpoints/step-000200/adapter --output runs/eval/dev-v6/runs/v0-step-000200.json
```

**4. Fresh training** (new LoRA on the pinned foundation; never `init_adapter`):

```bash
nohup python -m sentinel.train --config configs/train/qlora_ornith15_9b_v6.yaml > runs/train-v6.log 2>&1 &
tail -f runs/train-v6.log
```

**5. Checkpoint selection, rule v2** (fixed on 2026-11-25, before any v6 result; `docs/EVALUATION.md`): eligible only with invalid rate ≤ 0.02, recall ≥ 0.30 and false-positive rate ≤ 0.20; then the highest decision accuracy. If no checkpoint is eligible, nothing is selected: report that, do not relax the rule.

```bash
for ckpt in $RUN/checkpoints/step-*; do python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases $DEV/dev.eval_cases.jsonl --adapter $ckpt/adapter --output runs/eval/dev-v6/runs/v6-$(basename $ckpt).json; done
python -m sentinel.eval.select_checkpoint --rule 2 --devset $DEV/manifest.json runs/eval/dev-v6/runs/*.json --output runs/eval/dev-v6/selection.json
SEL=$(python -c "import json; print(json.load(open('runs/eval/dev-v6/selection.json'))['selected_adapter'])"); echo $SEL
python -m sentinel.garden analyze --config configs/garden/seed_v6.yaml --output runs/eval/dev-v6/analysis.json --runs runs/eval/dev-v6/runs/*.json --cases $DEV/dev.eval_cases.jsonl
```

Regression check of `$SEL` as in § 12. Then, once, the final test; `final_test` and the previous holdout are reported separately (the previous holdout is untouched only if § 12's holdout runs were never made):

```bash
for SET in final_test holdout_reserved; do
  python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases artifacts/garden/seed_v6/$SET.eval_cases.jsonl --output runs/eval/$SET-v6/foundation.json
  python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision $REV --cases artifacts/garden/seed_v6/$SET.eval_cases.jsonl --adapter $SEL --output runs/eval/$SET-v6/selected.json
  python -m sentinel.eval.compare runs/eval/$SET-v6/foundation.json runs/eval/$SET-v6/selected.json
done
```

Function-level results only: never combine them with a repository-level benchmark score (`docs/GARDEN_V6.md` § Evaluation).

**6. Backup before terminating the instance** (§ 11): adapters and metadata only, never case files, model weights of the foundation or Garden exports with code.

```bash
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
tar czf ~/qsa-v6-results-$STAMP.tgz runs/eval/dev-v6 runs/eval/final_test-v6 runs/eval/holdout_reserved-v6 \
  $RUN/run.json $RUN/checkpoints/*/provenance.json $RUN/checkpoints/*/checksums.json runs/train-v6.log
tar czf ~/qsa-v6-adapters-$STAMP.tgz $RUN/checkpoints/*/adapter $RUN/adapter 2>/dev/null
sha256sum ~/qsa-v6-*-$STAMP.tgz > ~/qsa-v6-$STAMP.SHA256SUMS
aws s3 cp ~/qsa-v6-results-$STAMP.tgz s3://<private-bucket>/qsa/v6/ && aws s3 cp ~/qsa-v6-adapters-$STAMP.tgz s3://<private-bucket>/qsa/v6/ && aws s3 cp ~/qsa-v6-$STAMP.SHA256SUMS s3://<private-bucket>/qsa/v6/
```

The adapters stay private (no publication of weights). Verify both archives against the checksum file on the destination before terminating the instance (§ 11); `runs/` is Git-ignored and nothing from it is committed.

## 16. Training Optimization v1: decision diagnostics, calibration, controlled runs (**GPU**)

Analysis, hypotheses and the fixed calibration and screening protocol: `docs/TRAINING_OPTIMIZATION_V1.md`. Same instance and storage as § 15. **Approved by the owner on 2026-11-26** (`docs/TRAINING_AUTHORIZATION.md`): E0–E4 and calibrated candidates. Order: E0 (no training) and its report; then E1–E4, one after another; then selection over all runs; the final test last and once. Never score `final_test` or the reserved holdout with `decision_scores`, and never choose a bias, checkpoint or setting on them.

**One command.** `scripts/to1_gpu.sh all` runs steps 0–8 below in order, under `nohup` or `tmux`. Its stages are `check`, `e0`, `train`, `evaluate <experiment>`, `select` and `final`.
- A rerun skips finished outputs and resumes an interrupted training run from its last checkpoint.
- The final test runs once (`runs/eval/to1-final.done`).
- `DRY_RUN=1 scripts/to1_gpu.sh all` prints every command without running it.

The step-by-step commands follow.

```bash
cd ~/quantum-sentinel-alpha && . .venv/bin/activate && DRY_RUN=1 scripts/to1_gpu.sh all 2>&1 | less
nohup scripts/to1_gpu.sh all > runs/to1.log 2>&1 &
tail -f runs/to1.log
```

**0. Variables, code, the V6 run's identity.**

```bash
cd ~/quantum-sentinel-alpha && git pull --ff-only && git log --oneline -1 && . .venv/bin/activate && pip install -e '.[train,quant,dev]'
REV=489cb97981b8654bcfcf30ce1f94ed1b62e07b53; M=ornith-ai/Ornith-1.5-9B; DEV=artifacts/garden/seed_v6/development
CAL=artifacts/garden/seed_v6/validation.jsonl; RUN=runs/train/qsa-qlora-ornith15-9b-v6; V0=runs/train/qsa-qlora-ornith15-9b-v0; TO1=runs/eval/to1
python -c "import json; r=json.load(open('$RUN/run.json')); print(r['data']['sha256'], r['config']['sha256'])"
```

The two hashes must be `51ab4c9d…` (data) and `f9a0edf6…` (config). Otherwise the order reconstruction below describes other data: stop and report.

**1. E0, CPU part: order, schedule, tokens and every logged step of the V6 run.**

```bash
TOK=$(python -c "from huggingface_hub import snapshot_download as s; print(s('$M', revision='$REV', allow_patterns=['*.json', '*.txt', '*.jinja']))")
python -m sentinel.train.diagnostics --config configs/train/qlora_ornith15_9b_v6.yaml --tokenizer-dir $TOK --log runs/train-v6.log --window 126-175 --output $TO1/e0/diagnostics.json
```

The output reports clipped steps and the loss and gradient norm of steps 126–175. `run.json` alone keeps only the last 50 steps.

**2. E0, decision scores (GPU, one forward pass per case, several adapters per base load).** All V6 checkpoints and the first run's `step-000200` on the development set and the calibration set (the training validation split), then the foundation, then NF4 for four checkpoints:

```bash
ADAPTERS="$(for c in $RUN/checkpoints/step-*; do printf -- '--adapter %s/adapter ' $c; done) --adapter $V0/checkpoints/step-000200/adapter"
python -m sentinel.eval.decision_scores score --model $M --revision $REV $ADAPTERS --cases $DEV/dev.eval_cases.jsonl --output $TO1/e0/dev-bf16
python -m sentinel.eval.decision_scores score --model $M --revision $REV $ADAPTERS --records $CAL --output $TO1/e0/cal-bf16
python -m sentinel.eval.decision_scores score --model $M --revision $REV --cases $DEV/dev.eval_cases.jsonl --output $TO1/e0/dev-bf16/foundation.json
python -m sentinel.eval.decision_scores score --model $M --revision $REV --quantization bnb-4bit-dq \
  $(for s in 125 150 175 200; do printf -- '--adapter %s/checkpoints/step-%06d/adapter ' $RUN $s; done) --cases $DEV/dev.eval_cases.jsonl --output $TO1/e0/dev-nf4
```

Each line reports `generation-equivalent`: the share of cases whose teacher-forced decision is the one greedy generation makes. It should be close to 1.

**3. E0, analysis (CPU).** AUC, mean finding score, pair outcomes, flips between consecutive checkpoints, per language and vulnerability family:

```bash
python -m sentinel.eval.decision_scores analyze $TO1/e0/dev-bf16/*.json --cases $DEV/dev.eval_cases.jsonl --output $TO1/e0/analysis-bf16.json
python -m sentinel.eval.decision_scores analyze $TO1/e0/dev-nf4/*.json --cases $DEV/dev.eval_cases.jsonl --output $TO1/e0/analysis-nf4.json
python -m sentinel.eval.decision_scores analyze runs/eval/dev-v6/runs/*.json --cases $DEV/dev.eval_cases.jsonl --output $TO1/e0/analysis-generated.json
```

Read H1/H2 from `analysis-bf16.json`:
- the AUC of steps 150, 175 and 200;
- the 150 → 175 flips, their direction and how many pairs flip together.

Read H3 by comparing the same steps in `analysis-nf4.json`.

**4. E0, calibration on the validation split, screening, calibrated generation runs.**

```bash
mkdir -p $TO1/e0/calibration $TO1/e0/runs
for f in $TO1/e0/cal-bf16/*.json; do
  python -m sentinel.eval.decision_scores calibrate $f --max-fpr 0.15 --output $TO1/e0/calibration/$(basename $f) > /dev/null || echo "no bias within FPR 0.15: $f"
done
python -m sentinel.eval.decision_scores screen $TO1/e0/dev-bf16/*.json --calibrations $TO1/e0/calibration/*.json --output $TO1/e0/screen.json > $TO1/e0/shortlist.tsv
cat $TO1/e0/shortlist.tsv
while IFS=$'\t' read -r mode adapter cal label; do
  [ "$mode" = calibrated ] || continue  # the greedy V6 runs exist already (§ 15)
  python -m sentinel.eval.run_model --model $M --revision $REV --cases $DEV/dev.eval_cases.jsonl --adapter $adapter --calibration $cal \
    --output $TO1/e0/runs/${label//\//__}-calibrated.json < /dev/null
done < $TO1/e0/shortlist.tsv
python -m sentinel.eval.select_checkpoint --rule 2 --devset $DEV/manifest.json runs/eval/dev-v6/runs/*.json $TO1/e0/runs/*.json --output $TO1/e0/selection.json
```

`select_checkpoint` accepts a calibrated run only with its calibration provenance, and rule v2 is unchanged. **Write the E0 report** using the decision rules in § 7 of the analysis document, then continue with step 5. Even if a calibrated V6 checkpoint is eligible, do not run the final test yet.

**5. E1–E4 training** (approved; one run at a time; fresh LoRA, never `init_adapter`). Dry runs first, then all four configs in sequence:

```bash
for E in baseline_dense decision_w10 detection_only lr5e-5; do python -m sentinel.train --config configs/train/qlora_ornith15_9b_v6_to1_$E.yaml --dry-run --check-tokens || break; done
nohup sh -c 'for E in baseline_dense decision_w10 detection_only lr5e-5; do python -m sentinel.train --config configs/train/qlora_ornith15_9b_v6_to1_$E.yaml > runs/train-to1-$E.log 2>&1 || exit 1; done' > /dev/null 2>&1 &
tail -f runs/train-to1-baseline_dense.log
```

Every evaluation line now carries `validation.decision` (accuracy, recall, FPR, finding rate, mean margins) and `validation.loss_by_task`. The four runs take about 11–12 hours in total.

**6. Each training run: scores, calibration, screening, generation runs** (repeat with `E=baseline_dense`, `decision_w10`, `detection_only`, `lr5e-5`).

```bash
E=decision_w10; R=runs/train/qsa-qlora-ornith15-9b-v6-to1-$E; O=$TO1/$E; mkdir -p $O/calibration $O/runs
A=$(for c in $R/checkpoints/step-*; do printf -- '--adapter %s/adapter ' $c; done)
python -m sentinel.eval.decision_scores score --model $M --revision $REV $A --cases $DEV/dev.eval_cases.jsonl --output $O/dev-bf16
python -m sentinel.eval.decision_scores score --model $M --revision $REV $A --records $CAL --output $O/cal-bf16
for f in $O/cal-bf16/*.json; do python -m sentinel.eval.decision_scores calibrate $f --output $O/calibration/$(basename $f) > /dev/null || echo "no bias: $f"; done
python -m sentinel.eval.decision_scores analyze $O/dev-bf16/*.json --cases $DEV/dev.eval_cases.jsonl --output $O/analysis.json
python -m sentinel.eval.decision_scores screen $O/dev-bf16/*.json --calibrations $O/calibration/*.json --output $O/screen.json > $O/shortlist.tsv
while IFS=$'\t' read -r mode adapter cal label; do
  python -m sentinel.eval.run_model --model $M --revision $REV --cases $DEV/dev.eval_cases.jsonl --adapter $adapter \
    $([ "$mode" = calibrated ] && echo --calibration $cal) --output $O/runs/${label//\//__}-$mode.json < /dev/null
done < $O/shortlist.tsv
python -m sentinel.train.diagnostics --config configs/train/qlora_ornith15_9b_v6_to1_$E.yaml --log runs/train-to1-$E.log --window 150-200 --output $O/diagnostics.json
```

For `baseline_dense` (E1), the swing's position relative to the epoch boundary (after step 173) is in `analysis.json` (flips between consecutive checkpoints) and in the training log's `validation.decision`. E2–E4 are compared with E1, not with V6.

**7. Selection over all runs** (rule v2, unchanged):

```bash
python -m sentinel.eval.select_checkpoint --rule 2 --devset $DEV/manifest.json runs/eval/dev-v6/runs/*.json $TO1/*/runs/*.json --output $TO1/selection.json
```

**8. Final test, once, after selection over all runs (approved on 2026-11-26).** The selected checkpoint is run with its calibration file, if it has one:

```bash
SEL=$(python -c "import json; print(json.load(open('$TO1/selection.json'))['selected_adapter'])")
SELCAL=$(python -c "import json; print(json.load(open('$TO1/selection.json'))['selected_calibration'] or '')")
for SET in final_test holdout_reserved; do
  python -m sentinel.eval.run_model --model $M --revision $REV --cases artifacts/garden/seed_v6/$SET.eval_cases.jsonl --output runs/eval/$SET-to1/foundation.json
  python -m sentinel.eval.run_model --model $M --revision $REV --cases artifacts/garden/seed_v6/$SET.eval_cases.jsonl --adapter $SEL ${SELCAL:+--calibration $SELCAL} --output runs/eval/$SET-to1/selected.json
  python -m sentinel.eval.compare runs/eval/$SET-to1/foundation.json runs/eval/$SET-to1/selected.json
done
```

**9. Backup before terminating the instance** (§ 11): scores, analyses, calibrations, run artifacts and adapters. Never case files, foundation weights or Garden exports with code.

```bash
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
tar czf ~/qsa-to1-results-$STAMP.tgz $TO1 runs/eval/final_test-to1 runs/eval/holdout_reserved-to1 runs/train-to1-*.log \
  runs/train/qsa-qlora-ornith15-9b-v6-to1-*/run.json runs/train/qsa-qlora-ornith15-9b-v6-to1-*/checkpoints/*/provenance.json runs/train/qsa-qlora-ornith15-9b-v6-to1-*/checkpoints/*/checksums.json 2>/dev/null
tar czf ~/qsa-to1-adapters-$STAMP.tgz runs/train/qsa-qlora-ornith15-9b-v6-to1-*/checkpoints/*/adapter runs/train/qsa-qlora-ornith15-9b-v6-to1-*/adapter 2>/dev/null
sha256sum ~/qsa-to1-*-$STAMP.tgz > ~/qsa-to1-$STAMP.SHA256SUMS
aws s3 cp ~/qsa-to1-results-$STAMP.tgz s3://<private-bucket>/qsa/to1/ && aws s3 cp ~/qsa-to1-adapters-$STAMP.tgz s3://<private-bucket>/qsa/to1/ && aws s3 cp ~/qsa-to1-$STAMP.SHA256SUMS s3://<private-bucket>/qsa/to1/
```

Score files contain no code: they hold case ids, labels and log-probabilities. The adapters stay private, and nothing from `runs/` is committed.

## 17. Training Optimization v2: F0, pairwise ranking, lower learning rate (**GPU**, not approved yet)

Analysis, pre-registered metrics and decision points: `docs/TRAINING_OPTIMIZATION_V2.md`. Same instance as §§ 15–16. **Nothing in this section is approved yet.** The owner approves each stage, and each stage ends at a decision point (D0–D3) that is reported before the next one starts. The final test runs once over v1 and v2 together, and never from a stage other than `final`.

`scripts/to2_gpu.sh` runs one stage per call and reuses § 16's helpers. Finished outputs are skipped on a rerun, and an interrupted training run resumes. `DRY_RUN=1` prints the commands.

**0. Code and a dry run.** The v1 results must be in place: `runs/eval/to1/{e0,decision_w10,detection_only}`, E2's checkpoints under `runs/train/qsa-qlora-ornith15-9b-v6-to1-decision_w10/checkpoints`, and the training logs `runs/train-to1-*.log`.

```bash
cd ~/quantum-sentinel-alpha && git pull --ff-only && . .venv/bin/activate && pip install -e '.[train,quant,dev]'
DRY_RUN=1 scripts/to2_gpu.sh f0 2>&1 | less
```

**1. F0, no training** (≈ 1.5–2.5 GPU h). It runs the following, then the D0 report:
- the supervision audit;
- the v1 score files and run artifacts re-analysed: AUC, pairs, flips, per source, true-positive quality;
- gradient diagnostics over all steps of E2 and E3;
- whether E2 step 200 greedy and calibrated decide every case alike;
- E2 on the NF4 training precision;
- exact averages of E2 checkpoints, calibrated, screened, generated;
- selection.

```bash
nohup scripts/to2_gpu.sh f0 > runs/to2-f0.log 2>&1 &
cat runs/eval/to2/f0/e2-step200-greedy-vs-calibrated.txt
python -c "import json; print(json.load(open('runs/eval/to2/f0/decision_w10-dev-scores.json'))['plateau'])"
python -c "import json; print(json.load(open('runs/eval/to2/f0/avg/analysis.json'))['plateau'])"
```

If E2 step 200 has no greedy run artifact (it was not shortlisted in v1), generate it first:

```bash
python -m sentinel.eval.run_model --model ornith-ai/Ornith-1.5-9B --revision 489cb97981b8654bcfcf30ce1f94ed1b62e07b53 --cases artifacts/garden/seed_v6/development/dev.eval_cases.jsonl --adapter runs/train/qsa-qlora-ornith15-9b-v6-to1-decision_w10/checkpoints/step-000200/adapter --output runs/eval/to1/decision_w10/runs/qsa-qlora-ornith15-9b-v6-to1-decision_w10__step-000200-greedy.json
```

**D0 (report before anything else):**
- E2's plateau AUC (checkpoints from step 180 on);
- NF4 against bf16;
- the averages against the checkpoints;
- per-source results;
- true-positive quality;
- whether the E2 step-200 predictions are identical.

The rules are in `docs/TRAINING_OPTIMIZATION_V2.md` § 6.

**2. F1, pairwise ranking** (after approval; ≈ 3 h training + 2–3 h evaluation):

```bash
nohup sh -c 'scripts/to2_gpu.sh train pair_rank && scripts/to2_gpu.sh evaluate pair_rank' > runs/to2-f1.log 2>&1 &
tail -f runs/train-to2-pair_rank.log
```

Every evaluation line carries `validation.pair_ranking` (the share of the 58 validation pairs ranked correctly, and the mean gap) next to `validation.decision`. **D1:** compare plateau AUC, pair discrimination and the selected rule-v2 candidate with E2. The `plateau` blocks are in `runs/eval/to2/pair_rank/analysis.json` and `runs/eval/to2/f0/decision_w10-dev-scores.json`. `python -m sentinel.eval.compare <E2 run> <F1 run>` gives the paired McNemar p of two selected candidates.

**3. F2, learning rate 5e-5** (after approval; can run before or after F1):

```bash
nohup sh -c 'scripts/to2_gpu.sh train lr5e-5 && scripts/to2_gpu.sh evaluate lr5e-5' > runs/to2-f2.log 2>&1 &
```

**D2:** the swing (changed decisions between consecutive checkpoints) and plateau AUC against E2.

**4. F3, only if D1 and D2 both adopt:**

```bash
nohup sh -c 'scripts/to2_gpu.sh train pair_rank_lr5e-5 && scripts/to2_gpu.sh evaluate pair_rank_lr5e-5' > runs/to2-f3.log 2>&1 &
```

**5. Selection and the final test**, once, after the plan has ended:

```bash
scripts/to2_gpu.sh select
scripts/to2_gpu.sh final
```

The selection covers V6, v1, v2 and the checkpoint averages under rule v2. `final` refuses to run if `runs/eval/to1-final.done` or `runs/eval/to2-final.done` exists.

**6. Backup** before terminating the instance, as in § 16 step 9. It covers `runs/eval/to2`, `runs/train-to2-*.log`, the v2 runs' `run.json`, provenance and checksums, the adapters, and E2's `averaged/` directory. Adapters stay private and nothing from `runs/` is committed.

## 18. DSO1 Phase 0 and Phase 1: diagnostics, zero-shot reasoning, seed variance, learning curve (**GPU**)

The plan, pre-registered readings and reasons are in `docs/DSO1_AUDIT.md` § 8. The owner approved it on 2026-11-30 (`docs/TRAINING_AUTHORIZATION.md`). Same instance as §§ 15–17.

`scripts/dso1_gpu.sh` runs one stage per call and reuses § 16's helpers. Finished outputs are skipped on a rerun, and an interrupted training run resumes. `DRY_RUN=1` prints the commands. No stage reads `final_test` or `holdout_reserved`, and there is no final stage. Development is used for diagnostics only: nothing here is calibrated or selected on it.

**0. Code and a dry run.**

```bash
cd ~/quantum-sentinel-alpha && git pull --ff-only && . .venv/bin/activate && pip install -e '.[train,quant,dev]'
for s in x0 xf x2; do DRY_RUN=1 scripts/dso1_gpu.sh $s; done 2>&1 | less
```

**1. X0 and X0b, CPU** (minutes).
- Diagnostics of E0 275, E2 200, E3 200, F1 200 and F2 120 on development and validation:
  - cross-pair AUC vs within-pair ordering;
  - `threshold_shift_check` (is F1's pair gain a moved threshold?);
  - ordering where the fix is not longer;
  - abstained findings;
  - recall at fixed FPR (diagnostic).
- Then the data hash of every run.

```bash
scripts/dso1_gpu.sh x0
python -c "import json; d=json.load(open('runs/eval/dso1/x0/scores-development.json')); print(json.dumps(d['cross_run']['threshold_shift_check'], indent=1)); [print(k, v['auc_finding_vs_no_finding'], v['pairs']['auc_cross_pairs'], v['pairs']['ordering'], v['pairs']['ordering_fixed_half_not_longer'], v['abstain']) for k, v in d['runs'].items()]"
cat runs/eval/dso1/x0/data_sha256.txt
```

**2. X-F, the foundation's teacher-forced scores** (about 0.3 GPU h).

```bash
scripts/dso1_gpu.sh xf
```

**3. X2′, zero-shot reasoning test on the foundation only.** Superseded by § 19, which adds the inference cache, checkpoints, progress and preflight. The design below is unchanged; run it with § 19's commands.
- Case sets: 100 train pairs and all 58 validation pairs.
- Three runs per set:
  - A: non-thinking greedy (the protocol);
  - B: thinking with the vendor's sampling (T 0.6, top-p 0.95, top-k 20), at most 4,096 new tokens;
  - C: non-thinking with the same sampling, as a decoding control.
- B − C isolates reasoning.
- The report compares B − A, C − A and B − C (`comparisons`: `nothink-greedy->think-sampled`, `nothink-greedy->nothink-sampled`, `nothink-sampled->think-sampled`). Per set it gives:
  - recall and FPR with Wilson intervals;
  - balanced accuracy, with a paired bootstrap interval of the difference;
  - exact McNemar on cases and on discriminated pairs;
  - invalid replies (cut off inside `<think>`);
  - median generated tokens.

```bash
nohup scripts/dso1_gpu.sh x2 > runs/dso1-x2.log 2>&1 &
python -c "import json; d=json.load(open('runs/eval/dso1/x2/report-train.json')); print(json.dumps(d['comparisons'], indent=1)); [print(k, v['balanced_accuracy'], v['pairs'], v['invalid'], v['median_generated_tokens']) for k, v in d['runs'].items()]"
```

Pre-registered reading: reasoning counts as helping only if B beats C, and B beats A, with the paired bootstrap interval of the balanced-accuracy difference excluding 0 on the train set, and the validation set pointing the same way. If more than 5 % of B's replies are invalid, the test is inconclusive: report it, and do not enlarge the token budget silently.

**4. X-S (seed 2) and X-L (half of the train advisories), training and light evaluation.**
- Training takes about 2.8 h and 1.4 h.
- Each evaluation takes about 1 h: teacher-forced scores on development and validation, the plateau, gradient diagnostics. No calibration, generation or selection: these runs measure variance and the learning curve; they are not candidates.

```bash
scripts/dso1_gpu.sh train seed2 && scripts/dso1_gpu.sh evaluate seed2
scripts/dso1_gpu.sh train half_data && scripts/dso1_gpu.sh evaluate half_data
python -c "import json; [print(e, json.load(open(f'runs/eval/dso1/{e}/analysis.json'))['plateau']) for e in ('seed2', 'half_data')]"
```

The plateau of `half_data` starts at step 90 of 173: the same share of training as E2's step 180 of 346.

Readings:
- X-S: the difference between E2's and seed 2's plateau AUC is the noise floor for every later comparison.
- X-L: an AUC drop of ≥ 0.03 means quantity matters; less than 0.01 means more data of this kind is unlikely to help.

**5. Backup.** Pack `runs/eval/dso1` (code-free score files, reports, analyses). The probe case files and run artifacts contain upstream code: keep them on the instance and in the private backup only.

```bash
tar -czf ~/dso1-results.tar.gz --exclude='*.eval_cases.jsonl' --exclude='probe-*.jsonl' --exclude='x2/runs' runs/eval/dso1 runs/train/qsa-qlora-ornith15-9b-v6-dso1-*/run.json runs/train-dso1-*.log
tar -xOzf ~/dso1-results.tar.gz | grep -c '"code"'
```

The second command must print 0 before the archive is shared.

## 19. Evaluation infrastructure on the instance: deploy, validate on the GPU, restart X2′ (**GPU**)

What changed and why: `docs/EVAL_INFRASTRUCTURE.md`.
- Generation now uses the inference cache (measured 4.4× decoding throughput).
- Every case is checkpointed.
- A rerun resumes.
- Progress is shown live.
- Ctrl+C stops after the current case.

Nothing in this section trains anything or reads a final test or holdout.

**1. Deploy the checked commit.** From a clean checkout, detach at the verified remote main revision.
This works from an already detached HEAD and reuses the installed GPU libraries.

```bash
cd ~/quantum-sentinel-alpha
git status --short
git fetch origin main
git switch --detach FETCH_HEAD
. .venv/bin/activate
python -m pytest -q tests/test_inference_cache.py tests/test_eval_execution.py tests/test_preflight.py tests/test_dso1_phase1.py
```

**2. Run bounded GPU validation before X2′.**

```bash
scripts/dso1_gpu.sh x2-preflight
python - <<'PY'
import json
from pathlib import Path
for path in sorted(Path("runs/eval/dso1/x2/preflight/v2").glob("*.json")):
    report = json.loads(path.read_text())
    print(path.name, report["status"], report.get("comparison", {}).get("verdict", ""), report["problems"])
PY
```

The script runs the A/B throughput checks and three fixed-prefix profiles (optimized BF16, reference BF16,
and TF32-disabled reference FP32). Only the optimized profile checks complete cached and uncached greedy
responses. All five commands run on every invocation, sequentially, with fresh model processes. The previous
preflight reports stay in their original directory. A missing language pair, failed numerical guardrail, or
inconclusive output causes a nonzero exit. Continue only after a successful run. Read
`docs/EVAL_INFRASTRUCTURE.md` § 6 for case selection, metrics and interpretation. The runtime of this version
must be measured on the L40S.

**3. Move the X2′ artifacts made before this change into a history folder** (kept, never combined with the new runs):

```bash
scripts/dso1_gpu.sh x2-legacy
```

**4. Run X2′** (resumable; inside tmux or with nohup):

```bash
tmux new -s x2 'scripts/dso1_gpu.sh x2 2>&1 | tee -a runs/dso1-x2.log'
```

```bash
nohup scripts/dso1_gpu.sh x2 >> runs/dso1-x2.log 2>&1 &
```

Watching and stopping:
- From another shell: `tail -f runs/dso1-x2.log`, or `cat runs/eval/dso1/x2/runs/*.checkpoint/progress.json`.
- Ctrl+C in tmux stops after the current case. Ctrl+C twice, or `kill <pid>` (SIGTERM), stops at once and loses only the unfinished case.
- To resume, run the same command again. It continues exactly where it stopped, skips complete variants, and refuses anything made with other settings.
- Optional limits for one invocation: `MAX_WALL_HOURS=4 scripts/dso1_gpu.sh x2` or `MAX_GENERATED_TOKENS=300000 …`. The run then stops between cases and can be resumed later.

**Expected runtime.** This is an estimate from the owner's 4-case diagnostic (24.66 tok/s, 877 tokens per thinking case). The preflight replaces it with its own measurement:

| Variant | Cases | Estimate | Worst case (every case uses its whole budget) |
| --- | --- | --- | --- |
| B, thinking, sampled | 316 | about 3.1 h | 316 × 4,096 / 24.66 tok/s ≈ 14.6 h |
| A and C, non-thinking | 316 each | about 0.3–0.7 h each (replies are capped at 384 tokens and usually far shorter) | about 1.4 h each |
| **Total** | 948 | **about 4–4.5 h, about USD 7.5–8.5** at USD 1.861/h | about 17.4 h, about USD 32 |

**5. Results.** The two reports `runs/eval/dso1/x2/report-{train,validation}.json` appear only after all six runs are complete. They are read against the pre-registered rule in `docs/DSO1_AUDIT.md` § 8 (B − A, C − A, B − C). Backup as in § 18 step 5; checkpoints and run artifacts contain upstream code and stay private.

## 20. Controlled reasoning pilot and approval gate

Keep the original X2′ B run paused. Use a clean checkout of the merged controlled-reasoning commit, including from detached HEAD. The existing AWS dependencies are sufficient for this workflow. The existing X2′ probe files are input only.

```bash
cd ~/quantum-sentinel-alpha
git fetch origin main
git switch --detach FETCH_HEAD
. .venv/bin/activate
```

Run bounded validation with the following command. This includes the light live technical preflight and the checkpointed 24- or 32-case pilot. The defaults cap pilot worker time at 45 minutes and use `GPU_HOURLY_USD=1.861` unless configured otherwise.

```bash
scripts/dso1_gpu.sh x2-controlled --gpu-budget-usd 2
```

Read `runs/eval/dso1/dso1-x2-controlled-v1/pilot-report.json` and confirm `status` is `passed`. It is an exploratory artifact. The conservative full-run estimate covers B and both matched controls. After approving the new intervention and its gates, supply a total budget that covers already consumed worker time and the remaining estimate. The example uses USD 25 and 12 worker-hours; substitute limits you authorize.

```bash
scripts/dso1_gpu.sh x2-controlled --approve-full --gpu-budget-usd 25 --max-hours 12
```

Rerun the same approved command to resume after a recoverable interruption. A cutoff returns exit 75 with the checkpoint and stop reason. For a budget stop, the ledger counts prior worker time; raise the total allowance only after reviewing the estimate. A failed gate does not write a full comparison. Reported spend is an estimate and the EC2 instance continues billing until stopped in AWS.

To resume the original X2′ instead, switch back to the commit in its checkpoint manifest, match its recorded environment, and use `scripts/dso1_gpu.sh x2`. The new controlled workflow does not use or overwrite those checkpoints. See [protocol, failure audit and recovery](RESEARCH_RELIABILITY.md).

## 21. DSO1 G1 region-first

This section covers the separate full-cohort protocol. The owner's approved reduced experiment uses § 22.

Use a clean detached checkout of the reviewed G1 commit. The stages assume the existing pinned Ornith cache, AWS environment, Garden v6 exports and E2/X-S artifacts. See [the frozen G1 protocol](DSO1_G1_PROTOCOL.md) for what each stage verifies.

```bash
cd ~/quantum-sentinel-alpha
git fetch origin research/dso1-g1-preflight
git switch --detach FETCH_HEAD
. .venv/bin/activate
scripts/dso1_gpu.sh g1 audit
```

The audit is read-only and prints no source. Run the review command in a private interactive AWS terminal with the same virtual environment active.

```bash
bash scripts/dso1_gpu.sh g1 review
```

Provide your reviewer identity. Use `a` to select a suggestion when available or `r` to enter inclusive excerpt ranges such as `12-15,18` and choose a basis. Type `confirm` only after verifying that the visible lines support the review. Use `s` to leave a case unresolved and give a reason, or `q` to pause. Confirmations are saved immediately in the private `artifacts/g1/region-reviews.json` ledger. Run the same command to continue. Add `--case <record-id>` to revisit one unresolved record.

The audit command below checks the remaining counts and reasons after at least one confirmation is saved.

```bash
G1_REGION_REVIEWS=artifacts/g1/region-reviews.json bash scripts/dso1_gpu.sh g1 audit --review-queue
```

If step-200 references are missing, recover the original score and checkpoint files from your backup. The scores are available at `runs/eval/to1/decision_w10/{dev-bf16,cal-bf16}/` and `runs/eval/dso1/seed2/{dev-bf16,cal-bf16}/`. Preserve the original X-S run instead of repeating it. Any unresolved record continues to block the full cohort.

```bash
export G1_REGION_REVIEWS=artifacts/g1/region-reviews.json
scripts/dso1_gpu.sh g1 preflight 1234
scripts/dso1_gpu.sh g1 tokens 1234
scripts/dso1_gpu.sh g1 tokens 2
scripts/dso1_gpu.sh g1 references
```

Run the following GPU stages separately only after owner approval. Smoke tests the pinned NF4 base, optimized kernels, device placement and a finite forward/backward pass on the longest example of each task. It writes a local receipt with zero optimizer steps. Training rechecks the approved data and references. Add `--resume` to the same training command to recover from the last durable optimizer checkpoint, including when a hard stop left no `run.json`. An interrupted partial optimizer window is replayed. If there is no durable checkpoint and a failed `run.json` exists, archive that seed's output directory before a fresh attempt. Keep the same data, receipt, config and execution environment.

```bash
G1_GPU_APPROVED=1 scripts/dso1_gpu.sh g1 smoke 1234
G1_GPU_APPROVED=1 scripts/dso1_gpu.sh g1 train 1234
G1_GPU_APPROVED=1 scripts/dso1_gpu.sh g1 evaluate 1234 validation
G1_GPU_APPROVED=1 scripts/dso1_gpu.sh g1 evaluate 1234 development

G1_GPU_APPROVED=1 scripts/dso1_gpu.sh g1 train 2
G1_GPU_APPROVED=1 scripts/dso1_gpu.sh g1 evaluate 2 validation
G1_GPU_APPROVED=1 scripts/dso1_gpu.sh g1 evaluate 2 development

scripts/dso1_gpu.sh g1 report
```

Optional validation-only calibration and calibrated development generation use the same verified checkpoint.

```bash
scripts/dso1_gpu.sh g1 evaluate 1234 calibrate
G1_GPU_APPROVED=1 scripts/dso1_gpu.sh g1 evaluate 1234 calibrated
scripts/dso1_gpu.sh g1 evaluate 2 calibrate
G1_GPU_APPROVED=1 scripts/dso1_gpu.sh g1 evaluate 2 calibrated
```

The report and evaluation checkpoints are under `runs/eval/dso1/g1/`; adapters are under the separate seed directories in `runs/train/`. Each evaluation split has a one-hour soft wall budget by default, carries per-case checkpoints, and accepts `--max-wall-hours` and `--max-generated-tokens`. An interrupted split resumes with the same command. The wrapper sends Ctrl+C at `G1_SMOKE_TIMEOUT` (15 minutes), `G1_TRAIN_TIMEOUT` (4 hours), or `G1_EVAL_TIMEOUT` (75 minutes), then sends a hard stop after 60 seconds. A case or optimizer window already running can finish during that grace period. Set a longer ceiling explicitly if the measured run needs it. Estimated spend uses `GPU_HOURLY_USD`, historically 1.861 USD/hour. The command deadline does not stop AWS billing.

Planning estimates for the verified L40S are 10–15 minutes for smoke, 3–3.5 hours of training per seed, and roughly 0.5–1 hour of raw evaluation per seed assuming most replies use fewer than 200 generated tokens. Optional calibrated dev adds roughly 15–40 minutes per seed. The two-seed core plan is roughly 7–9.25 GPU-hours (USD 13–17.25 at the historical rate), before retries and optional calibration. Recalculate from measured G1 latency and token use; the two-stage decode and the cases reaching both caps can run longer.

## 22. DSO1 G1 matched reduced cohort

Use the reviewed PR branch commit from a clean detached checkout with the existing virtual environment active and the original authorized AWS exports in place. The single CPU command derives the exact exclusions and runs the compatibility audit for the training and evaluation path.

```bash
bash scripts/dso1_gpu.sh g1 reduced preflight
```

The command writes `exclusions.json` and `compatibility.json` in `runs/eval/dso1/g1-reduced-v1/`. The diagnostic lists region and answer maxima, counts above the old phase caps, and complete sequence maxima and overlength counts for both arms and both in-scope splits. It checks tokenizer and parser boundaries, evaluation prompt space, the pinned foundation cache and installed package metadata. Cache verification streams the existing weight files to check their hashes. It does not instantiate the model or use CUDA. An optional `--tokenizer-dir <pinned-snapshot>` uses an existing local pinned tokenizer and still checks the model cache.

The preflight freezes the measured two-phase budget in `readiness.json` only after every CPU gate passes. A failed gate leaves the diagnostic available and names the blocker. Preflight reruns preserve a different existing readiness receipt. Smoke tests require the same receipt and verify the live training encodings against it. They remain necessary for device placement, GPU kernels, memory and forward/backward execution.

Each later GPU invocation requires separate operator approval. Set `G1_GPU_APPROVED=1` for the individual invocation only after approval. Run the E2 and G1 zero-step smoke stages independently. Each smoke receipt applies to the matching arm on the same live environment across both seeds.

```bash
G1_GPU_APPROVED=1 bash scripts/dso1_gpu.sh g1 reduced smoke e2 1234
G1_GPU_APPROVED=1 bash scripts/dso1_gpu.sh g1 reduced smoke g1 1234
```

The four training invocations each run 340 optimizer steps. Add `--resume` after a recoverable interruption.

```bash
G1_GPU_APPROVED=1 bash scripts/dso1_gpu.sh g1 reduced train e2 1234
G1_GPU_APPROVED=1 bash scripts/dso1_gpu.sh g1 reduced train e2 2
G1_GPU_APPROVED=1 bash scripts/dso1_gpu.sh g1 reduced train g1 1234
G1_GPU_APPROVED=1 bash scripts/dso1_gpu.sh g1 reduced train g1 2
```

For each seed `1234` and `2`, and each split `validation` and `development`, run the corresponding invocations separately after the arm's completed training. Set `seed` and `split` to those values.

```bash
G1_GPU_APPROVED=1 bash scripts/dso1_gpu.sh g1 reduced score "$seed" "$split" --step 200
G1_GPU_APPROVED=1 bash scripts/dso1_gpu.sh g1 reduced evaluate "$seed" "$split" --step 200
```

The first invocation scores the new E2 checkpoint in BF16. The second runs the independently resumable G1 generation and boundary scoring. A completed E2 score file is committed atomically. Rerunning an interrupted E2 split scores that split again. Defaults are 20 minutes for each E2 score split, 75 minutes hard and 60 minutes soft for G1 evaluation, 15 minutes for smoke, and four hours per training invocation. After all eight split files are available, run the CPU comparison.

```bash
bash scripts/dso1_gpu.sh g1 reduced report
```

The adoption result is `runs/eval/dso1/g1-reduced-v1/adoption.json`. Optional G1 calibration uses the same `reduced evaluate` stage with `calibrate` followed by separately approved `calibrated` for a seed. Adoption always uses the uncalibrated scores.

Use the existing `readiness.json`, `exclusions.json` and trained checkpoints after deploying the EOS compatibility fix. The reduced evaluation compares the effective stop IDs with the receipt and prints the inherited EOS, the applied stops and the verified decision IDs. With the pinned Ornith tokenizer the effective stops are `[248046, 248044]`. The historical Transformers load path can report inherited stops `[248046]`. If a failed older G1 evaluation created a `seed<seed>-<split>.json.checkpoint` under `runs/eval/dso1/g1-reduced-v1/`, a git incompatibility can block the retry. Preserve that evaluation checkpoint directory under a separate name before retrying. Keep the training checkpoints under `runs/train/` and the readiness receipt in place.

For optional step-340 evaluation, run these independently approved commands for the same two splits. The example uses seed 1234.

```bash
G1_GPU_APPROVED=1 bash scripts/dso1_gpu.sh g1 reduced score 1234 validation --step 340
G1_GPU_APPROVED=1 bash scripts/dso1_gpu.sh g1 reduced evaluate 1234 validation --step 340
G1_GPU_APPROVED=1 bash scripts/dso1_gpu.sh g1 reduced score 1234 development --step 340
G1_GPU_APPROVED=1 bash scripts/dso1_gpu.sh g1 reduced evaluate 1234 development --step 340
bash scripts/dso1_gpu.sh g1 reduced exploratory-report 1234
```

Step 340 uses `checkpoints/step-000340/adapter` and writes scores, generation results, resume state and `seed1234-summary.json` under `runs/eval/dso1/g1-reduced-v1/exploratory-step-000340/`. The summary reports descriptive metrics. The primary adoption report requires both seeds at step 200. Budget for an extra two E2 score splits and two G1 evaluation splits for each exploratory seed.

The L40S planning estimate is based on the observed E2 schedule and prior G1 estimates. Actual G1 generation time depends on token use.

| Work | Estimated GPU hours |
|---|---:|
| Two E2 training runs | 5.4–6.0 |
| Two G1 training runs | 6.0–7.0 |
| Two smoke runs | 0.33–0.5 |
| Four E2 score splits at step 200 | 0.2–0.4 |
| Four G1 generation splits at step 200 | 1.0–2.0 |
| **Total** | **about 13–16** |

At the prior rate of USD 1.861/hour, the listed planning scenario costs about **USD 24–30**. The previously estimated generation time is provisional. The CPU audit reports the reserved output budget and worst-case G1 token count per split. Use the actual caps and measured L40S throughput to revise the generation allowance. The model can stop well before a cap, and longer completions can require resume. Retries, optional calibration and the EC2 instance's idle time are additional. Timeouts bound the command invocation. EC2 billing continues until the instance is stopped.


## 24. DSO2 independent CPU failure analysis

G1 seed 1234 failed its original primary adoption criteria; step 340 is exploratory. G0, G2 and seed 2 remain suspended. Keep the original calibrated E2 step 200 as the standalone reference.

After checking out the reviewed PR #27 commit on AWS, run exactly one command from the repository root with its existing environment:

```bash
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.eval.dso2
```

This verifies governance, the frozen original/reduced data, receipts, four checkpoints and eight matched artifacts; it computes failure distributions, paired comparisons, shortcut probes, region geometry and available historical evidence. It does not load a model, initialize CUDA, reconstruct exports, alter artifacts or start another stage. New private atomic reports go to `runs/eval/dso2/diagnostic-*`. Share only `shareable.json`; `private.json` contains case details and errors and stays on AWS. A nonzero exit preserves independent results and identifies missing/rejected evidence. Do not replace readiness receipts to obtain a pass.

[Technical checks, test limits and handoff](DSO2_REVIEW.md) · [Evidence register](DSO2_EVIDENCE.md) · [Primary literature and foundation assessment](DSO2_LITERATURE.md) · [Proposed pilots and budgets](DSO2_ROADMAP.md). No GPU action is authorized by this command or by a passing diagnostic. Assess the CPU report before choosing a direction.


## 25. DSO2-P1: CPU freeze, then separately approved mechanism inference

**Historical workflow: P1 is now complete.** Preserve its outputs and budget ledger. [The final research record](DSO2_P1_RESULTS.md) gives all measured contrasts and the decision not to tune the tested region policy further. The commands below remain for reproducibility/recovery; the current next action is **section 26**, not another P1 run.

The owner-run DSO2 CPU report verified all eight matched evaluations and four checkpoints. Historical `decision_scores` v1 files omit `git`; CLI calibration files add a `scores` source link. The corrected readers distinguish these formats, verify existing hashes, and label absent evaluation-code provenance explicitly. Rejected optional history stays visible and does not veto verified matched evidence.

From the reviewed, clean detached checkout with the **existing** AWS environment:

```bash
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.eval.dso2_p1 preflight
```

This single CPU command reruns historical diagnostics, verifies both G1 checkpoints and all eight matched evaluations, freezes outcome-blind validation selection and all six interventions, checks the pinned cached tokenizer/budgets, tests isolated static proposal availability, and estimates total time before any GPU load. Share only the printed DSO2 `shareable.json` and `runs/eval/dso2/p1-region-mechanism-v1/preflight-shareable.json`. No source, raw response or case-level file should leave AWS.

The nominal ceiling is three hours **total**, including both checkpoint loads, all draws/conditions and resumed attempts. Default planning cost is USD 5.583 at the historical USD 1.861/hour rate; use `--hourly-usd` with the actual instance rate at preflight. Existing Docker/pinned sandbox image is used if available; missing isolation becomes explicit static noncoverage, never host execution or an automatic install. Missing static evidence limits production conclusions.

Only after owner approval of the frozen plan and its feasible estimate:

```bash
DSO2_P1_GPU_APPROVED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.eval.dso2_p1 run
```

This command resumes completed outputs using the same immutable plan, environment and remaining budget. Do not delete the ledger or change a receipt to recover. It writes `runs/eval/dso2/p1-region-mechanism-v1/shareable.json`; the optional CPU `report` stage reconstructs an interrupted aggregate without GPU work. A technical/coverage/budget stop is operational and does not falsify G1. The software does not stop AWS billing.

[Exact frozen protocol, controls, denominators, limitations and stopping rules](DSO2_P1_PROTOCOL.md). Step 200 stays primary, step 340 exploratory. No training or full generated-answer evaluation is included. G0, G2, G1 seed 2 and PR merging remain suspended.

## 26. DSO2-P2: original E2 semantic-context feasibility

**Historical compatibility correction:** if the previous preflight failed with `score source differs from verified cases`, deploy the reviewed correction and run the consolidated read-only diagnosis first:

```bash
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.eval.dso2_p2 diagnose
```

This verifies all independent CPU gates and reports dependent checks as blocked. It never activates/replaces a plan or rewrites history. Share only the printed `diagnostics/<digest>/shareable.json`. Early TO1 v1 scores omitted both `source` and `by_source`; later v1 writers added them. The diagnostic distinguishes the exact old layout from null/mixed/contradictory claims. [Writer reconstruction, strict compatibility rules and gate-by-gate audit](DSO2_P2_COMPATIBILITY.md). Do not edit historical JSON or recalibrate to make the check pass.

P2 uses the **original full-cohort E2 seed-1234 step-200 adapter**, original calibration and BF16; it does not retrain or substitute the reduced control. Start from the reviewed PR commit in the existing AWS checkout and environment. Do not reinstall dependencies, rebuild datasets, delete receipts or acquire source/model files to force a pass.

After the diagnostic has been reviewed, the normal CPU-only freeze uses the same checks:

```bash
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.eval.dso2_p2 preflight
```

This verifies the original training/checkpoint/data identity, original validation calibration and actual cached tokenizer; selects the frozen validation cases; checks authorized same-repository/revision/file context and the exact license bytes; runs isolated read-only definition extraction; builds exact same-language token-matched irrelevant controls; audits full prompt/decision boundaries and estimates the total two-hour GPU budget. Historical authorized development artifacts are read only to validate a timing proxy; no development case is selected for P2 inference. Protected exports are not opened. No model weights or CUDA are initialized. Missing cache objects are not fetched. Source code is never executed.

Every attempt writes an immutable content-addressed diagnostic under `runs/eval/dso2/p2-semantic-context-v1/preflights/<digest>/`. Share only its **`shareable.json`**. `private-plan.json`, context bodies, source identities, license details and errors stay on AWS. A passed preflight freezes `runs/eval/dso2/p2-semantic-context-v1/plan.json`; a differing existing plan is refused. A blocked preflight preserves the evidence and returns nonzero. No empty context, current-excerpt rephrasing, privilege-derived hint or replacement case is inserted to obtain a pass.

Read the reported blockers before proceeding. The minimum joint relevant/control coverage is 52/64 overall and 20/24 in each binary class. Missing approved source/verified license bytes needs a separately reviewed cache-remediation decision; another source file/revision or network fetch is not an implicit fallback. Unsupported syntax or missing external definitions remains explicit limited scope. No exact-length irrelevant match is a control-design gap. Original prompt overflow is refused without truncation. Missing trustworthy timing evidence or an estimate above two hours blocks GPU approval; do not infer forward-pass runtime from generation tokens/second alone.

The default USD 1.861/hour is the **historical planning rate**, not a current AWS price quotation. Append `--hourly-usd <actual-rate>` to the CPU command if needed; that value becomes part of the frozen plan. The two-hour ceiling is USD 3.72 at the historical rate. Account for independent instance billing outside the worker; software budgets do not stop EC2 billing.

Only after the owner has reviewed the real CPU report and **separately approved** GPU inference:

```bash
DSO2_P2_GPU_APPROVED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.eval.dso2_p2 run
```

Do not run this second command as part of the current CPU handoff. Its approval flag records an explicit owner decision; merely setting it is not permission. The same command safely resumes using the same immutable plan, verified environment and remaining cumulative budget. One ledger covers loading, all three conditions and every resume. Never delete or reset it to extend the ceiling. Each completed score is checkpointed; interruption and watchdog recovery preserve committed work. A technical or budget stop is an incomplete pilot, not a scientific negative result.

The final aggregate is `runs/eval/dso2/p2-semantic-context-v1/shareable.json`; CPU `report` reconstruction loads no model. P2's 192 observations are **teacher-forced decision scores**, not complete generated security replies. Report recall, FPR, precision, abstention, AUC, pair ordering, coverage and paired uncertainty; generated strict recall stays unavailable. With 24 positives/24 negatives, the frozen +10-point recall / <=2-point FPR proposal requires at least three net extra TPs and no net extra FPs against **both** controls, plus paired recall intervals above zero and complete scores. A passed pilot only supports independent confirmation, never automatic training or model adoption.

[Frozen protocol, statistical limitations and conditional Garden v7 strategy](DSO2_P2_PROTOCOL.md). Until the real AWS preflight is reviewed, actual context coverage and GPU feasibility remain unverified. G0, G2, G1 seed 2, new training and merging PR #27 remain suspended.

## 27. Garden v7 semantic candidate preparation (CPU only)

Original P2 is suspended after the real 14/64 context/control coverage result. E2
full-cohort step 200 calibrated remains the reference. No new training or GPU inference
is authorized. Read [Garden v7](GARDEN_V7.md) and its
[prospective protocol](GARDEN_V7_PROTOCOL.md) before interpreting this readiness report.

From the existing AWS repository and its existing environment, run one command:

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.garden.v7 preflight
```

The command uses the exact original governed v6 export, the cached SHA-pinned tokenizer
and the existing pinned offline sandbox. It does not install dependencies, fetch source
or weights, execute scanned code, alter v6, load CUDA or touch historical adapters.
It aggregates independent errors instead of hiding later checks behind the first one.
Missing tokenizer or sandbox is a visible dependency blocker, never a fallback to an
unverified tokenizer or host execution. All original tasks are tokenized with exact
boundaries and masks; semantic views are tested only after qualified review exists.
It prints each independent gate, its dependency status and a fixed remediation
message. Response/EOT and total-sequence budgets are checked separately, including
per-task/class maxima and affected counts; no overflow silently removes an example.

Outputs are immutable private files under
`runs/garden/v7-semantic-v1/preflights/<digest>/`. The terminal prints the exact path to
`shareable.json`: this aggregate file alone is suitable to share. Private candidates,
numbered source review packages, original labels, error details and token records stay
on AWS. Exit code 2 is expected while review/authorization gates are pending, even
when all available engineering checks pass. No receipt is replaced on rerun.

After the real AWS preflight at `42f18eda5fe6bd4936964df2568ea2ef7ed47101`, the
single next command is the focused **training annotation pilot**:

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.garden.v7_drafts pilot prepare
```

It verifies the unique original preflight/package, retains only its already-selected
training members, and writes private individual worksheets and blank first-pass forms
under `runs/garden/v7-semantic-v1/annotations/initial-stage-a/`. It prints the actual
training denominator and validation cases not exported. The sampler for the reported
83 cases considers both splits; do not annotate any validation members for training or
replace them. No source is sent to any model or external service. Ambiguous preflight
selection requires an explicit original `--preflight` path; existing outputs require
a new `--output`, never overwrite. Its `shareable.json` alone is safe to share.

Follow the [local annotation procedure](GARDEN_V7_ANNOTATION.md) for sealed first-pass
assessment, label reconciliation, draft import, adversarial checks where authorized,
qualified independent human review and measured quality/pair-yield reporting. The
optional context extension remains outside Stage A; its four source-identity refusals
are preserved. This command does not rerun context extraction, acquire sources,
load weights, start GPU work or create human approvals.

**Owner-authorized ChatGPT annotation handoff (2026-12-05):** the owner has now
explicitly permitted this conversation to analyze the selected governed training
cases. To prepare the narrowly scoped first-pass packet in one step:

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.garden.v7_drafts pilot export-chatgpt --allow-chatgpt
```

It prepares/verifies the pilot, reloads governance and writes only the selected
training worksheets and blank first-pass form to
`runs/garden/v7-semantic-v1/annotations/garden-v7-chatgpt-review.json`. Download that
file and attach it only to the authorized ChatGPT conversation. Unlike `shareable.json`,
this file contains private source; it is not for GitHub or public distribution. No
automatic upload, validation/protected source, original labels/advisory/sibling
metadata, model weights or human approval is included. ChatGPT-returned drafts are
explicitly marked `chatgpt_ai` and require this exact bound packet on import; the
[handoff instructions](GARDEN_V7_ANNOTATION.md#authorized-chatgpt-handoff-2026-12-05)
give the subsequent command. No SSH credentials need to be shared.

**The real 77-case return is now prepared.** It contains 28 pending drafts and
explicit unresolved/disputed dispositions, not a human-approved training cohort.
See [actual annotation results](GARDEN_V7_ANNOTATION_RESULTS.md). After placing the
private returned JSON on AWS, use one CPU-only command (choose a new output path):

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python -B -m sentinel.garden.v7_drafts pilot import-chatgpt \
  --pilot runs/garden/v7-semantic-v1/annotations/initial-stage-a \
  --chatgpt-export runs/garden/v7-semantic-v1/annotations/garden-v7-chatgpt-review.json \
  --returned private/garden-v7-annotation-return.json \
  --output private/garden-v7-annotation-import-1
```

This verifies the original governed pilot, every returned alias/source/label and
actual candidate-bound AI check, then writes a new sealed session and pending report.
No historical artifacts are overwritten, no human approval is supplied or inferred,
and no tokenizer/model/GPU is loaded. On refusal, preserve the input and existing
outputs; the error is a constant code. The resulting `report/shareable.json` is the
code-free aggregate; all other returned/report files are private. Human reviewers
use the existing bound `report/review-forms/` and qualified ledger workflow below.
Final semantic token checks and separate training authorization remain required.

The older direct **local authoring and human review** interface remains available
for compatibility. Prefer the pilot above to preserve blind-first-pass evidence and
quality accounting. Direct replacements are now restricted to training records;
validation sidecar rows remain untouched. The original private directory
contains `candidate-drafts.json`. Copy it to an editable file; leave unchanged cases
at `keep`, explicitly set a case to `replace`, and fill its blank claim roles from
the numbered source and bound fact IDs. Do not copy advisory/fix conclusions into
visible-code claims. Empty placeholders cannot pass validation. With private paths
substituted, the separate authoring actions are:

```bash
.venv/bin/python -B -m sentinel.garden.v7_drafts --sidecar private/candidates.json --drafts private/edited-drafts.json --output private/candidates-v2.json
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m sentinel.garden.v7 preflight --sidecar private/candidates-v2.json
.venv/bin/python -B -m sentinel.garden.v7_review --sidecar private/candidates-v2.json --export-form RECORD_ID --output private/blank-review.json
```

Only a qualified independent human fills that blank form. Import a completed copy
with `--review-input private/completed-review.json --output private/reviews-v1.json`
instead of `--export-form`. Later imports also supply `--reviews` pointing to the
previous ledger and a new output filename. Rerun preflight with the exact `--sidecar`
and `--reviews` paths. Every import reloads current governance; outputs refuse
overwrite. Version-1 sidecars are preserved but cannot be treated as version-2
annotations. Any change to claims, assumptions or references requires new bound
review, not reused signatures. The initial CPU command above needs none of these
manual steps to produce its complete diagnostic package.

The initial cohort contains **zero approved semantic training examples**. Review the
stratified package locally with a qualified independent reviewer; do not approve its
mechanical fact inventory as a semantic explanation. Use the `v7_review` module's
one-form immutable ledger workflow, then the same preflight with the bound sidecar
and ledger paths. Final semantic counts, exclusions, tokens and optimizer steps are
reported before owner freeze. Newly prepared control/candidate YAMLs are gated
prospective configurations, not executable authorization. There is intentionally no
GPU execution command in this handoff. CPU/GPU process termination does not stop AWS
instance billing.

### Garden v7: corrected future training-only annotation tranche

Use the [targeted quality follow-up](GARDEN_V7_HARDENING.md) after checking out the
reviewed PR revision. The original 77-case pilot and returned JSON remain separate.
One command runs the existing CPU gates and writes a new local pilot:

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python -B -m sentinel.garden.v7 preflight \
  --fact-version garden-v7-visible-ast-v2 \
  --review-policy training-balanced-v2 \
  --annotation-output runs/garden/v7-semantic-v1/annotations/balanced-stage-a-v2
```

This explicitly selects corrected syntax facts and a prospective balanced training
draw, with separate producer-bound identity. It reuses `pilot reconcile` and `pilot
report`; no external upload, AI inference, human approval or training is performed.
The new output directory must not exist. Source stays local; only its `shareable.json`
is suitable for sharing. Review-pending exit code 2 is expected and does not erase
completed outputs. Existing sidecars keep their recorded extractor automatically;
do not force v2 when rechecking v1 claims or carry their reviews across versions.

## DSO3 — G0 evidence ablation

[Frozen single-seed protocol](DSO3_G0_PROTOCOL.md). Use the existing L40S environment,
private Garden v6 exports, original E2 checkpoints and TO1 results. Do not regenerate data
or substitute E2 Reduced. Keep the instance's pinned foundation and coding sandbox cache.

**1. Pin the reviewed PR revision** on the AWS checkout. The command resolves the
fetched revision once and detaches there. Confirm the printed SHA against the handoff,
and keep that exact checkout for preflight, training, resume and evaluation.

```bash
cd ~/quantum-sentinel-alpha &&
git fetch origin research/dso1-g1-preflight &&
git checkout --detach "$(git rev-parse --verify 'FETCH_HEAD^{commit}')" &&
git rev-parse HEAD
```

**2. CPU preflight and command preview.** The first command checks the full governed
cohort, masks, real tokenizer, original calibrated E2 reference, development patch pairing,
local model cache integrity, checkpoint space and existing coding sandbox isolation.
It hashes cached files without loading weights into a model or accessing CUDA. It writes
`runs/eval/dso3/dso3-g0-step200-v1/readiness.json` only after all checks pass. The preview
commands only print commands; they do not train or evaluate.

```bash
bash scripts/dso1_gpu.sh g0 preflight &&
.venv/bin/python -B -m sentinel.train --config configs/train/qlora_ornith15_9b_v6_dso3_g0.yaml --dry-run &&
DRY_RUN=1 bash scripts/dso1_gpu.sh g0 train &&
DRY_RUN=1 bash scripts/dso1_gpu.sh g0 evaluate
```

Recover missing original inputs from the approved private backup, including the two
`runs/eval/to1/decision_w10/{dev-bf16,cal-bf16}/` step-200 scores, the matching
`calibration/` file and `runs/qsa-qlora-ornith15-9b-v6-to1-decision_w10__step-000200-calibrated.json`
under the same TO1 directory. Use the existing Docker setup above if the isolation probe fails.
Do not edit a score, calibration, export or readiness receipt to force compatibility.

**3. Training**, only after preflight passes and the operator approves:

```bash
G0_GPU_APPROVED=1 bash scripts/dso1_gpu.sh g0 train
```

G0 writes a fresh adapter to `runs/train/qsa-qlora-ornith15-9b-v6-dso3-g0`.
If interrupted, rerun with `g0 train --resume` and the same approval flag, commit and receipt.
The latest complete optimizer checkpoint is retained; work since it may be replayed.
The full two-epoch schedule is required; the primary comparison always uses its retained step 200.
An attempt with no usable checkpoint requires preserving and archiving that attempt before a fresh start.

**4. Evaluation**, separately approved after the training run completes:

```bash
G0_GPU_APPROVED=1 bash scripts/dso1_gpu.sh g0 evaluate
```

This writes raw validation/development score artifacts, a validation-only calibration,
checkpointed calibrated development answers and both patch/coding controls. The aggregate
`runs/eval/dso3/dso3-g0-step200-v1/shareable.json` excludes source and individual responses.
Rerun the same evaluation command to reuse validated completed stages and resume development generation.
An unfinished score, patch or coding stage must restart that stage. Original E2 and V7 files are read-only.

**5. Budget and stops.** On the historical L40S, E2 took 2.78 h; plan **3–3.5 h training**
and **1–2.5 h evaluation** (385 scoring forwards, 239 generations with E2's cache mode,
184 patch and 32 coding generations including controls). These are estimates, not measured G0
throughput. At the historical **USD 1.861/h**, plan about **USD 7.45–11.17**, excluding idle time,
CPU preparation on the rented instance and retries. The default deadlines are 4 h training plus
2.5 h evaluation per invocation (~USD 12.10 combined) with a 60-second hard-stop grace each.
Use the actual rate for cost tracking (`GPU_HOURLY_USD`). Shorter operator limits can be set with
`G0_TRAIN_LIMIT_SECONDS` and `G0_EVAL_LIMIT_SECONDS`; account for earlier attempts before resuming.

Stop on failed readiness, unverified model/adapter/dtype/tokens, CPU offloading, non-finite loss,
OOM, corruption, missing isolation, calibration infeasibility or exhausted budget. A timeout,
failed stage or missing artifact is incomplete, not evidence against G0. Do not reduce the cohort
or change the precision, calibration or checkpoint to get a pass. Command deadlines do not stop AWS billing.

## E2+ — Targeted training data pilot

See [E2+ protocol](E2PLUS_PROTOCOL.md). From the exact reviewed detached PR
commit on AWS, use only the existing v6 exports and pinned tokenizer cache.
CPU intake and preflight load no weights, open no protected cases and do not
fetch any upstream repository. `E2PLUS_TOKENIZER_DIR` can explicitly name
the existing pinned tokenizer snapshot.

```bash
cd ~/quantum-sentinel-alpha
bash scripts/e2plus_aws.sh preflight
bash scripts/e2plus_aws.sh prepare --out runs/garden/e2plus/review-initial.json
```

Preparation produces a private source rights/cache queue and the available
records with a blank ledger. When qualified reviews and explicit rights are
available, supply the existing-schema supplemental approvals file and prepare
a new private package. Check source-license mismatches at both revisions;
do not change manifest hashes. Copy the package's `ledger` into a separate
private `reviews.json`, with the actual decisions described in the protocol.
Freeze refuses empty or partial pairs, an unbalanced cleanroom share,
duplicate content, and anything that cannot be encoded intact. Until that
stage passes there is no runnable approved training cohort.

```bash
E2PLUS_DIR=runs/garden/e2plus
bash scripts/e2plus_aws.sh prepare --rights "$E2PLUS_DIR/rights.yaml" \
  --out "$E2PLUS_DIR/review-rights-cleared.json"
# After genuine human review, use the separate rights and ledger files:
bash scripts/e2plus_aws.sh freeze --rights "$E2PLUS_DIR/rights.yaml" \
  --reviews "$E2PLUS_DIR/reviews.json" --out "$E2PLUS_DIR/readiness.json"
E2PLUS_SHA=$(sha256sum "$E2PLUS_DIR/readiness.json" | cut -d' ' -f1)
bash scripts/e2plus_aws.sh dry-run --arm control \
  --readiness "$E2PLUS_DIR/readiness.json" --readiness-sha256 "$E2PLUS_SHA"
bash scripts/e2plus_aws.sh dry-run --arm data \
  --readiness "$E2PLUS_DIR/readiness.json" --readiness-sha256 "$E2PLUS_SHA"
```

After **separate GPU approval**, run each arm independently. Use the same
receipt, branch revision and L40S environment; a resume adds `--resume`.
Reuse the existing technical GPU checks before a full run. The objective
arm is deliberately omitted from this launch sequence and requires its own
`E2PLUS_OBJECTIVE_APPROVED=1` after the data-only comparison.

```bash
E2PLUS_GPU_APPROVED=1 bash scripts/e2plus_aws.sh train --arm control \
  --readiness "$E2PLUS_DIR/readiness.json" --readiness-sha256 "$E2PLUS_SHA"

E2PLUS_GPU_APPROVED=1 bash scripts/e2plus_aws.sh train --arm data \
  --readiness "$E2PLUS_DIR/readiness.json" --readiness-sha256 "$E2PLUS_SHA"
```

The consolidated CPU evaluation preflight verifies the two matched Step-200
adapters, all hashes in the training checkpoints, the existing development and
validation inputs, tokenizer/stop contract and the offline coding sandbox.
Use the same budget arguments for preflight, evaluation and every resume. Only
after separate evaluation approval, run the second command:

```bash
bash scripts/e2plus_aws.sh eval-preflight \
  --readiness "$E2PLUS_DIR/readiness.json" --readiness-sha256 "$E2PLUS_SHA" \
  --hourly-usd 1.861 --max-hours 5 --max-usd 9.305

E2PLUS_EVAL_APPROVED=1 bash scripts/e2plus_aws.sh evaluate \
  --readiness "$E2PLUS_DIR/readiness.json" --readiness-sha256 "$E2PLUS_SHA" \
  --hourly-usd 1.861 --max-hours 5 --max-usd 9.305
```

Per-case checkpointing covers decision scores, generated responses and patches.
The 16-task coding stage restarts if interrupted while incomplete. Run the
same evaluation command to resume. Both arms share one persistent budget
ledger (maximum 5 hours, also bounded by the chosen dollar cap). A timeout
ends the supervisor worker, not the AWS instance. Output is written privately
under `runs/eval/e2plus-v2/primary/$E2PLUS_SHA/`. Only `shareable.json`
contains the validated aggregate comparison; do not share case output.
A software pause does not extend the budget or establish a failed scientific
result.

Both arms score the unchanged 146 validation and 239 development cases in
native BF16, using the E2 non-thinking/greedy contract and identical stop
and generation caps (384 for detection/coding, 1024 for patch), with a single
matching execution environment and native cache on. Calibration is learned
on validation separately per adapter. The report includes raw-ranking
cross-pair AUC, pair ordering, and recall at an identical interpolated 15% FPR
using decision scores. The latter uses labels as a diagnostic only, never
for the deployed bias. Generated metrics (including strict recall, CWE/span,
abstention and validity), patch/coding results and paired uncertainty
remain separate. No protected files are opened.

Predeclare advancement (pilot only): at least +8 pp development recall
and a paired 95% recall-difference interval above zero; development FPR
no more than +2 pp and at most 20%; no strict-recall loss; cross-pair AUC
at most 0.01 lower and strict pair ordering at most 3 pp lower on each
split; at most 2% invalid; at most one lost coding task and at most
5 pp patch application loss. Patch application does not prove security.
On 113 positives +8 pp needs at least 10 net detections; 99 negatives
mean that +2 pp permits at most one net additional false positive.
These are E2+ pilot gates, not changes to any historical adoption
or release threshold. A passing seed does not authorize deployment.

Historical E2 ran in 2.78 hours on the L40S. As a planning envelope, reserve
3–3.5 hours of training and 1–2.5 hours of evaluation per arm, or 8–12 GPU
hours for the matched data pilot (~USD 14.89–22.33 at the historical USD
1.861/h, excluding idle time and reruns). These are not E2+ measurements or
current prices. The training wrapper defaults to a 4-hour wall limit per
invocation with 60 seconds to exit. Track total time across attempts.
Stop on readiness or provenance mismatch, GPU offloading or missing optimized
kernels, memory exhaustion, non-finite loss, or incomplete evaluation.
Keep receipts/checkpoints, do not relax gates, and remember that stopping the
process does not stop AWS billing.


### E2+ v2 candidate and rights review

Start here before trying a freeze. Read [the authored candidate protocol](E2PLUS_AUTHORED_V2.md).
The consolidated package only inspects the existing cache, original committed
metadata and pinned local tokenizer. It preserves current artifacts. Use a
new output name for each version, and send only sanitized aggregates outside AWS.

```bash
cd ~/quantum-sentinel-alpha
bash scripts/e2plus_aws.sh review --out runs/garden/e2plus/review-v2.json
```

Its repository groups include committed hashes, existing rights evidence,
actual cached license witnesses if available, source status and unresolved
per-file scope. After genuine rights review, supply the existing-schema
`--rights runs/garden/e2plus/rights.yaml` and another `--out`. The same
package contains a pending v1 ledger for verified source excerpts. Export its
ledger object locally and record the actual qualified decisions; only that
ledger and the reviewed supplemental rights file are inputs to the existing
v1 freeze. A training refusal is correct when either is missing. Do not
substitute other file revisions or invent a hash/approval.

The authored suite is independent, contains no third-party source and can
also be reproduced on a compatible Linux host with the existing pinned image
and Node/Go toolchains:

```bash
bash scripts/e2plus_aws.sh authored-verify --out runs/garden/e2plus/authored-v2-verification.json
```

The public root-license check for this priority tier obtained 272 distinct
revision/path witnesses across 84 repositories. All returned bytes matched
the corresponding frozen hashes. The local offline cache had zero of the
upstream repositories. The 226 unreviewed and eight conflicting priority
records still require per-file rights decisions and exact governed excerpts
before semantic approval. Keep the v1 objective arm behind the original
primary advancement and approval requirements.

### E2+ authored-v2 qualification and matched training

From the exact clean reviewed checkout on AWS, use the existing pinned
container image, Node/Go toolchains and cached Ornith tokenizer. The first
two commands prepare a private worksheet for the 32 candidate families.
See the [review and authorization fields](E2PLUS_AUTHORED_V2.md#family-review-and-authorization).

```bash
cd ~/quantum-sentinel-alpha
umask 077
E2PLUS_AUTHORED_DIR=runs/garden/e2plus/authored-v2
mkdir -p "$E2PLUS_AUTHORED_DIR"
bash scripts/e2plus_aws.sh authored-verify \
  --out "$E2PLUS_AUTHORED_DIR/properties.json"
bash scripts/e2plus_aws.sh authored-prepare \
  --verification "$E2PLUS_AUTHORED_DIR/properties.json" \
  --out "$E2PLUS_AUTHORED_DIR/candidates.json"

python3 - "$E2PLUS_AUTHORED_DIR" <<'PY'
import json
from pathlib import Path
import sys

directory = Path(sys.argv[1])
package = json.loads((directory / "candidates.json").read_text())
with (directory / "family-reviews.json").open("x") as stream:
    json.dump(package["ledger"], stream, indent=2)
    stream.write("\n")
PY
```

After the qualified family reviews, compute the ledger hash. The owner
uses the recorded bindings and this hash to complete the separate
`owner-authorization.json`. Both files stay private. The following
commands require a qualified cohort and the exact private E2 exports.
Use a new receipt path after any approved revision to the review inputs.

```bash
sha256sum "$E2PLUS_AUTHORED_DIR/family-reviews.json"
bash scripts/e2plus_aws.sh authored-freeze \
  --verification "$E2PLUS_AUTHORED_DIR/properties.json" \
  --reviews "$E2PLUS_AUTHORED_DIR/family-reviews.json" \
  --authorization "$E2PLUS_AUTHORED_DIR/owner-authorization.json" \
  --out "$E2PLUS_AUTHORED_DIR/readiness.json"
E2PLUS_READINESS="$E2PLUS_AUTHORED_DIR/readiness.json"
E2PLUS_SHA=$(sha256sum "$E2PLUS_READINESS" | cut -d' ' -f1)
for arm in control data; do
  bash scripts/e2plus_aws.sh dry-run --authored-v2 --arm "$arm" \
    --readiness "$E2PLUS_READINESS" --readiness-sha256 "$E2PLUS_SHA"
done
```

After separate GPU approval, apply the same endpoint to both arms.
`--stop-at-step 200` stops after the scheduled validation at Step 200 and
leaves the checksummed optimizer, scheduler and RNG states. The cosine
schedule is computed for 346 updates with 10 warmup updates. A paused
arm is eligible for the primary comparison. A full successful continuation
retains the same Step-200 checkpoint identity. For continuation use the
same command for that arm with `--resume` in place of
`--stop-at-step 200`. To recover an interrupted attempt that was targeting
Step 200, use both flags while the last verified checkpoint is at or below
Step 200. Evaluation accepts a deliberately paused or completed run.
This endpoint is also available for the existing v1 matched trial.

```bash
for arm in control data; do
  E2PLUS_GPU_APPROVED=1 bash scripts/e2plus_aws.sh train --authored-v2 \
    --arm "$arm" --stop-at-step 200 \
    --readiness "$E2PLUS_READINESS" --readiness-sha256 "$E2PLUS_SHA"
done

bash scripts/e2plus_aws.sh eval-preflight \
  --readiness "$E2PLUS_READINESS" --readiness-sha256 "$E2PLUS_SHA"
E2PLUS_EVAL_APPROVED=1 bash scripts/e2plus_aws.sh evaluate \
  --readiness "$E2PLUS_READINESS" --readiness-sha256 "$E2PLUS_SHA"
```

Use the evaluation invocation only after its separate GPU approval. The
evaluation budget is shared and resumable using the same receipt and
budget arguments. The authored evaluation-only families stay outside the
primary comparison and calibration.

### E2+ authored-v2 Step-346 exploratory evaluation

Step 200 is the only primary endpoint. Its completed evaluation and failed
gate remain authoritative. This separate protocol
(`e2plus-step346-exploratory-evaluation-v1`) evaluates the final Step-346
checkpoints of the same completed control and data runs. It does not
replace the primary gate or authorize the objective arm. Development
diagnostics are exploratory, and every threshold is selected only on each
checkpoint's own Validation scores.

The final checkpoint is selected explicitly as `checkpoints/step-000346`.
Its checksums, provenance, `state.json` step and adapter
`training_run.json` step, configuration, data, readiness, prompt and
objective must match. The run must be completed through its 346-step
schedule. The frozen readiness receipt is never rewritten. Its commit stays
the training provenance and must equal the commit in each `run.json`.
Every other receipt field must reproduce exactly from the current clean
checkout. The frozen commit must be a clean ancestor of that checkout,
so the evaluation needs the complete branch history. The plan records
`training_git` and the evaluation `git` separately.

The CPU preflight re-verifies all Step-200 artifacts read-only. The full
primary report must reproduce from them, including the gate result. It
also verifies the historical E2 Step-200 scores, calibration and generation
with the G0 reference verifier. Cohorts, patch and coding suites, prompt,
tokenizer, stops, runtime, decoding and the validation-only calibration cap
must equal the primary plan. Run from the same checkout directory as the
Step-200 evaluation, because the case-file paths are bound. The preflight
writes `plan.json` and the Step-200 diagnostics, including the Control
versus historical E2 recall decomposition, without GPU work.

```bash
cd ~/quantum-sentinel-alpha
git fetch origin research/dso1-g1-preflight
git checkout research/dso1-g1-preflight
git merge --ff-only FETCH_HEAD
test -z "$(git status --porcelain)"
E2PLUS_READINESS=runs/garden/e2plus/authored-v2/readiness.json
E2PLUS_SHA=$(sha256sum "$E2PLUS_READINESS" | cut -d' ' -f1)
bash scripts/e2plus_aws.sh step346-preflight \
  --readiness "$E2PLUS_READINESS" --readiness-sha256 "$E2PLUS_SHA"
```

After separate GPU approval, run the evaluation in a persistent terminal.
It has its own directory, plan and budget ledger under
`runs/eval/e2plus-v2/exploratory-step346/$E2PLUS_SHA/`. The default
ceiling is 5 h at 1.861 USD/h across both arms and all attempts. The
primary approval variable does not cover this run. A stopped run resumes
with the same command and budget arguments.

```bash
E2PLUS_STEP346_APPROVED=1 bash scripts/e2plus_aws.sh step346-evaluate \
  --readiness "$E2PLUS_READINESS" --readiness-sha256 "$E2PLUS_SHA"
```

Share only `shareable.json`, plus `step200-diagnostics.json` if useful.
Both contain aggregates and no source or case-level outputs. Score files,
generated replies, patches and checkpoints stay on AWS. If the code changes
after a CPU preflight but before the GPU run, the immutable plan is
refused. In that case, rename the unused directory and keep it. Never
delete or edit a Step-200 or historical artifact.

## E3 — Discriminative Reasoning Training

The [protocol](E3_PROTOCOL.md) defines E3. Only E3-A/B runs now. E3-C and E3-D wait for E3-A/B review and
their own approvals. All stages read the governed Garden v6 export and the historical E2 Step-200
artifacts in place. They write only under `runs/eval/e3/` and `runs/train/e3c/`.

```bash
cd ~/quantum-sentinel-alpha
git fetch origin research/dso1-g1-preflight
git checkout research/dso1-g1-preflight
git merge --ff-only FETCH_HEAD
test -z "$(git status --porcelain --untracked-files=no)"
bash scripts/e3_aws.sh ab-preflight
```

The CPU preflight verifies the governed data, both cohorts and the historical E2 scores, calibration and
generation. It also renders and tokenizes every prompt with the pinned tokenizer, locates the code span,
builds the group-disjoint folds and writes `runs/eval/e3/ab-v1/plan.json`. It then prints the folds and a
runtime and cost estimate from the real token counts. Run the GPU stage in a persistent terminal and only
after approval:

```bash
E3_GPU_APPROVED=1 bash scripts/e3_aws.sh ab-run
```

The default budget is 3 h at 1.861 USD/h, with a ceiling of 4 h. Pass the same `--max-hours`, `--max-usd`
and `--hourly-usd` to preflight and run.

- **Interrupt:** Ctrl-C or `kill -INT <pid>`.
- **Resume:** repeat the same command. Completed feature shards and cross-validation results are reused.
- **After extraction:** if the CPU analysis alone was interrupted, `bash scripts/e3_aws.sh ab-report`
  finishes it without the GPU.

The selection is frozen in `selection.json` before Development is scored. Share only
`runs/eval/e3/ab-v1/shareable.json`. Features, heads and score files stay on AWS.

E3-C and E3-D are prepared but not approved:

```bash
bash scripts/e3_aws.sh c-preflight --arm classification --e3ab-shareable-sha256 "$(sha256sum runs/eval/e3/ab-v1/shareable.json | cut -d' ' -f1)"
bash scripts/e3_aws.sh d-preflight
```

### E3-D2 extended thinking

E3-D2 runs after a completed E3-D in `runs/eval/e3/d-v1/`. It reads E3-D only and writes under
`runs/eval/e3/d2-v1/`. The CPU preflight checks four things:

- the E3-D prompt, its 256/256 budgets and its bindings
- the native thinking transition
- that every prompt fits the context with 1024 + 256 tokens
- a worst-case runtime estimate per split, from E3-D's measured throughput

```bash
bash scripts/e3_aws.sh d2-preflight
```

Validation first, after approval, in a persistent terminal:

```bash
E3D2_GPU_APPROVED=1 bash scripts/e3_aws.sh d2-run --split validation
```

That run writes `validation-shareable.json` and `continuation.json`. Development is refused unless
`justified` is true:

```bash
E3D2_GPU_APPROVED=1 bash scripts/e3_aws.sh d2-run --split development
```

- **Stop:** Ctrl-C or `pkill -INT -f "sentinel.eval.e3d2 run"`.
- **Resume:** repeat the same command. Completed cases are reused, and `--max-hours` (at most 4) raises
  a split's cap without losing them.
- **Share:** only `validation-shareable.json`, `continuation.json` and `shareable.json`.

## Q0/Q1 — Foundation transfer

See [the protocol](Q_PROTOCOL.md). All stages write under `runs/q/` and `runs/train/qsa-qlora-qwen35-9b-v6-q1-decision_w10/`. Ornith caches, checkpoints and artifacts are only read.

1. Download the pinned Qwen files and verify them. This is the only stage that uses the network; it fetches the 11 loaded files and the LICENSE (about 19.3 GB) and no README or preprocessor files.
2. Run the CPU preflight. It hashes every Qwen file against the pin and compares the config, tensor layout, chat template and tokens with Ornith. It then freezes the Q1 readiness (every example encoded with both tokenizers) and the Q0 plan, and prints storage, GPU-memory, runtime and cost estimates.

```bash
bash scripts/q_aws.sh download
```

```bash
bash scripts/q_aws.sh preflight
```

Each GPU stage needs its own approval. Each runs under a persistent wall-time and cost ledger (`budget.json`) that spans every resumed attempt; `--max-hours` raises the cap up to the stage ceiling.

| Stage | Default | Ceiling |
| --- | --- | --- |
| Q0 | 3 h | 4 h |
| Training to Step 200 | 6 h | 8 h |
| Training to Step 346 | 4 h | 6 h |
| Evaluation at Step 200 | 3 h | 4 h |
| Evaluation at Step 346 | 2 h | 3 h |

```bash
Q0_GPU_APPROVED=1 bash scripts/q_aws.sh q0
```

```bash
Q1_TRAIN_APPROVED=1 bash scripts/q_aws.sh train --until 200
```

```bash
Q1_EVAL_APPROVED=1 bash scripts/q_aws.sh eval --stage q1-step200
```

```bash
Q1_TRAIN_APPROVED=1 bash scripts/q_aws.sh train --until 346
```

```bash
Q1_EVAL_APPROVED=1 bash scripts/q_aws.sh eval --stage q1-step346
```

```bash
bash scripts/q_aws.sh export
```

- **Stop:** Ctrl-C, or `pkill -INT -f "sentinel.eval.q"`.
- **Resume:** repeat the same command. Evaluations resume per case. Training resumes from the last 10-step checkpoint and stops itself shortly before the budget limit.
- **Code changes during a stage:** a commit between the preflight and a GPU stage changes that stage's frozen plan. Rename the unused stage directory; never delete results.
- **Share:** `runs/q/shareable.json`, which holds aggregates only.

## ESS-0/ESS-1 — Executable semantic supervision (pilot and context utility)

See [the protocol](ESS_PROTOCOL.md). The pilot corpus is committed as metadata under `data/ess/pilot_v1/`; code is rebuilt on the host from digest-pinned PatchEval images. Nothing in a PatchEval image is ever started: `materialize` only creates and exports containers. The pure-Python patch applier rebuilds the corrected trees, and every file is checked against the frozen hashes. Docker is needed for the pull and export only.

1. Rebuild the model-visible inputs and prove that they match the frozen manifest. This is CPU only, uses the network for the dataset and images, and peaks at about 3 GB of disk because each image is removed after export.

```bash
bash scripts/ess_aws.sh materialize
```

2. Run the threshold-free length and lexical baselines (CPU).

```bash
bash scripts/ess_aws.sh baselines
```

3. Run each arm. Each needs its own approval and runs under a persistent wall-time and cost ledger: default cap 3 h, ceiling 5 h per arm, resumable per item. The Q1 arms need the Q1 checkpoints.

```bash
ESS1_GPU_APPROVED=1 bash scripts/ess_aws.sh run --arm ornith_e2_step200
```

```bash
ESS1_GPU_APPROVED=1 bash scripts/ess_aws.sh run --arm qwen_q1_step200
```

```bash
ESS1_GPU_APPROVED=1 bash scripts/ess_aws.sh run --arm qwen_q1_step346
```

4. Write the aggregate report, which contains no code and no inputs.

```bash
bash scripts/ess_aws.sh report
```

- **Teacher arm:** prepared only. `bash scripts/ess_aws.sh teacher-requests` writes the prompts locally and prints a cost estimate. Sending them needs `ESS1_TEACHER_APPROVED=1` and a separately approved provider and model; Garden code never enters these requests.
- **Share:** `runs/ess/ess1/shareable.json`.

## Sentinel Garden v8 — verified dataset and detection-first training

See [the dataset](GARDEN_V8.md), [the training architecture](GARDEN_V8_TRAINING.md) and [the final QA pass](GARDEN_V8_QA.md).

1. Rebuild the code-bearing export from the committed metadata. This uses git by commit SHA, PatchEval images by digest (export only, never started) and the pure-Python patch applier, and must reproduce `data/garden/v8/export_manifest.json` byte for byte. It also materializes the frozen v8 validation families as evaluation items and checks them against `data/garden/v8/eval_inputs_manifest.json`. CPU-only; needs Docker for the image export and `ESS_TOKENIZER_JSON` (the pinned foundation `tokenizer.json`).

```bash
bash scripts/garden_v8_aws.sh materialize
```

2. Plan both arms and the matched-control report (CPU). Both arms must show the same optimizer steps and no overlength drops.

```bash
bash scripts/garden_v8_aws.sh plan --arm primary
```

```bash
bash scripts/garden_v8_aws.sh plan --arm control
```

```bash
bash scripts/garden_v8_aws.sh compare
```

3. Train after separate owner approval. Each arm runs under its own wall-time and cost ledger (default 8 h, ceiling 12 h) and resumes from the last checkpoint. Checkpoints are saved every 50 steps and at the final step.

```bash
GARDEN_V8_TRAIN_APPROVED=1 bash scripts/garden_v8_aws.sh train --arm primary
```

```bash
GARDEN_V8_TRAIN_APPROVED=1 bash scripts/garden_v8_aws.sh train --arm control
```

4. Evaluate after separate approval, with the pre-registered checkpoints only (final step = primary endpoint, Step 200 = secondary). The governed Garden v6 cohorts (validation, development, patch and coding regression) for E2 Step 200, Q1 Step 200/346 and both v8 arms in one runtime:

```bash
GARDEN_V8_EVAL_APPROVED=1 bash scripts/garden_v8_aws.sh eval --stage v8
```

```bash
GARDEN_V8_EVAL_APPROVED=1 bash scripts/garden_v8_aws.sh eval --stage v8-step200
```

Before any case-set run, resolve every arm and see what is already complete (CPU, read only; exits non-zero
if an arm does not resolve or an existing artifact belongs to another adapter):

```bash
bash scripts/garden_v8_aws.sh eval-check
```

5. The frozen v8 validation families, every arm (repeat with each of `ornith_e2_step200`, `qwen_q1_step200`, `qwen_q1_step346`, `qwen_v8_primary`, `qwen_v8_control`, `qwen_v8_primary_step200`, `qwen_v8_control_step200`):

```bash
GARDEN_V8_EVAL_APPROVED=1 bash scripts/garden_v8_aws.sh eval-cases --arm qwen_v8_primary --cases v8_validation
```

6. The ESS corpus, reported separately (also needs the ESS approval):

```bash
GARDEN_V8_EVAL_APPROVED=1 ESS1_GPU_APPROVED=1 bash scripts/garden_v8_aws.sh eval-cases --arm qwen_v8_primary --cases ess
```

7. Reports (CPU): paired family-cluster intervals per comparison and condition, and the Q export.

```bash
bash scripts/garden_v8_aws.sh report
```

## Garden v8.1 — diagnostics and continuation (docs/GARDEN_V81_RCA.md, docs/GARDEN_V81_PREREGISTRATION.md)

Nothing here trains a model.

**Gate G0 (CPU, no GPU approval).**

1. Code-free case matrix and error taxonomy of every completed evaluation artifact. Copy `runs/garden_v8/eval/case_matrix.jsonl`, its manifest and `case_analysis.json` back for the case-level analysis.

```bash
bash scripts/garden_v8_aws.sh v81-cases
```

2. Garden v8.1 Beta export on the host. The v8.1-α export is superseded, and `build --alpha` refuses to overwrite the Beta. Requirements:
   - `ESS_TOKENIZER_JSON`: the pinned foundation `tokenizer.json`;
   - the materialized v8 export and trees;
   - network access to GitHub for the pinned fix commits.

   The stage replays the recorded second-wave candidate list (`data/garden/v81/intake/second_wave/discovered.json`, covering both waves; no OSV snapshot is needed). It writes the current export (Beta-2) only if it matches the frozen manifest `d6ac478a…` byte for byte.

   A mismatch exits non-zero, writes no export, and leaves the differing intake rows as a `git diff` for diagnosis. Restore them afterwards with `git checkout -- data/garden/v81/intake`.

```bash
ESS_TOKENIZER_JSON=/path/to/tokenizer.json bash scripts/garden_v8_aws.sh v81-build
```

   Read-only check at any time:

```bash
ESS_TOKENIZER_JSON=/path/to/tokenizer.json bash scripts/garden_v8_aws.sh v81-verify
```

**Gate G1 (owner GPU approval; at most about 2 h, at most about 4 USD).**

3. ESS C/D diagnostic per arm. A/B rows are reused, and complete identical ESS-1 C/D artifacts are copied without GPU work. Run it for each of the seven arms:
   - `ornith_e2_step200`
   - `qwen_q1_step200`
   - `qwen_q1_step346`
   - `qwen_v8_primary`
   - `qwen_v8_control`
   - `qwen_v8_primary_step200`
   - `qwen_v8_control_step200`

```bash
GARDEN_V8_EVAL_APPROVED=1 ESS1_GPU_APPROVED=1 bash scripts/garden_v8_aws.sh eval-cases --arm qwen_v8_primary --cases ess_cd
```

4. Report with the per-arm context utility (B−A, C−B, D−B; CPU).

```bash
bash scripts/garden_v8_aws.sh v81-report-cd
```

**Gates G2–G4: v8.1 training.** The trainer supports the five v8.1 arms (docs/GARDEN_V81_ENGINEERING.md § 1). G2 starts only after its pre-registered preconditions:
- G0 done;
- at least 300 confirmation families built (C1/C2 builder: not implemented yet);
- the Beta-2 export frozen (manifest `d6ac478a…`; Beta-1 `f8ff6880…` is archived);
- the trainer integration reviewed;
- the study plan frozen.

Every command below refuses to train without `GARDEN_V81_TRAIN_APPROVED=1`.

5. Preflight on the qualified host. Every check is reported separately; a critical failure gives exit code 1. The first time, also pass `--freeze-reference`, so later runs report package drift.

```bash
bash scripts/garden_v8_aws.sh v81-preflight --arm d1_qwen_v81_control_s1234 --gpu
```

6. CPU plan per arm: steps, examples, tokens, estimated hours and cost. Committed reference values: `data/garden/v81/plans/`.

```bash
bash scripts/garden_v8_aws.sh v81-plan --arm d1_qwen_v81_control_s1234
```

7. Freeze the D1 study plan once, before the first D1 training. The command refuses any later change.

```bash
python -m sentinel.garden.v81.cohorts freeze-plan
```

8. Train each D1 arm. The supervisor keeps a budget ledger (8 h default, 12 h ceiling) and resumes from the last checkpoint when the same command is run again.

```bash
GARDEN_V81_TRAIN_APPROVED=1 bash scripts/garden_v8_aws.sh v81-train --arm d1_qwen_v8_control_s2
```

```bash
GARDEN_V81_TRAIN_APPROVED=1 bash scripts/garden_v8_aws.sh v81-train --arm d1_qwen_v81_control_s1234
```

```bash
GARDEN_V81_TRAIN_APPROVED=1 bash scripts/garden_v8_aws.sh v81-train --arm d1_qwen_v81_control_s2
```

9. Evaluate on development and calibration. The arms are `v81_<arm>` and `v81_<arm>_step200`, plus the completed reference `qwen_v8_control`.

```bash
GARDEN_V8_EVAL_APPROVED=1 bash scripts/garden_v8_aws.sh eval-cases --arm v81_d1_qwen_v81_control_s1234 --cases c_calibration
```

10. Unseal once, after all D1 trainings. This is the owner decision `GARDEN_V81_UNSEAL_APPROVED=1`. The confirmation items are rebuilt and written only if the whole build equals the committed one.

```bash
GARDEN_V81_UNSEAL_APPROVED=1 ESS_TOKENIZER_JSON=/path/to/tokenizer.json bash scripts/garden_v8_aws.sh v81-unseal
```

11. Evaluate confirmation (only the frozen plan's arms and the reference), then run the D1 report: A2 repository-cluster interval, success rule of § 5.

```bash
GARDEN_V8_EVAL_APPROVED=1 bash scripts/garden_v8_aws.sh eval-cases --arm v81_d1_qwen_v81_control_s1234 --cases c_confirmation
```

```bash
bash scripts/garden_v8_aws.sh v81-report-d1
```

**GPU smoke test** (separate approval `GARDEN_V81_SMOKE_APPROVED=1`, about 0.5 h each; docs/GARDEN_V81_ENGINEERING.md § 7). It runs 2 steps per foundation, a SIGKILL and resume, the adapter comparison, the dtype record, and the evaluation reproduction.

```bash
GARDEN_V81_SMOKE_APPROVED=1 bash scripts/garden_v8_aws.sh v81-smoke --foundation qwen
```

```bash
GARDEN_V81_SMOKE_APPROVED=1 bash scripts/garden_v8_aws.sh v81-smoke --foundation ornith
```

```bash
GARDEN_V81_SMOKE_APPROVED=1 .venv/bin/python -m sentinel.train.v81_smoke eval-repro
```

**Exploratory screening** (CPU, after an approved screening training; reads no confirmation cohort). It applies the pre-specified go/no-go rule.

```bash
bash scripts/garden_v8_aws.sh v81-screening --candidate v81_d1_qwen_v81_control_s1234 --reference qwen_v8_control
```

**Keyed cohort v2** (evaluation host only, with the owner's key; after the owner's rights and reservation decisions; docs/GARDEN_V81_DATASET.md § 5b). Seal, then build, then check the gates:

```bash
GARDEN_V81_COHORT_KEY_FILE=/secure/garden_v81_cohort.key bash scripts/garden_v8_aws.sh v81-cohorts-v2 seal
```

```bash
GARDEN_V81_COHORT_KEY_FILE=/secure/garden_v81_cohort.key ESS_TOKENIZER_JSON=/path/to/tokenizer.json bash scripts/garden_v8_aws.sh v81-cohorts-v2 build
```

```bash
.venv/bin/python -m sentinel.garden.v81.cohorts gates
```

**C1/C2 cohorts** (CPU; only repositories with a recorded approval are fetched). The build replays the committed pool.

```bash
ESS_TOKENIZER_JSON=/path/to/tokenizer.json bash scripts/garden_v8_aws.sh v81-cohorts
```
