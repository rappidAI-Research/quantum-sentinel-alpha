---
base_model: ornith-ai/Ornith-1.5-9B
base_model_relation: finetune
pipeline_tag: text-generation
library_name: transformers
language:
- en
tags:
- code-security
- research-preview
---

# Quantum Sentinel Alpha v0.1.0

**RELEASE CARD DRAFT** · Research Preview · rappidAI Research

Quantum Sentinel Alpha reviews individual code excerpts and returns a structured `finding`, `no_finding`, or `abstain` decision. A finding includes a suggested CWE, a one-based line range, and evidence text. Use it to prioritize manual defensive code review and to study model behavior on a controlled benchmark. Review each finding and suggested change independently.

The proposed release is a text-only `Qwen3_5ForCausalLM` checkpoint in sharded BF16 Safetensors, derived from [Ornith-1.5-9B at commit `489cb97`](https://huggingface.co/ornith-ai/Ornith-1.5-9B/tree/489cb97981b8654bcfcf30ce1f94ed1b62e07b53), part of the Qwen3.5 lineage. The vision tower and multi-token prediction head are outside the text checkpoint. The original, full-cohort E2 LoRA at step 200 is merged once into the unquantized BF16 Foundation. The 8.95B-parameter text checkpoint loads locally without PEFT.

## Training and evaluation data

The original E2 run used Sentinel Garden v6, NF4 QLoRA with double quantization and BF16 compute, seed 1234, rank 16 and alpha 32 over 200 text projections. Assistant JSON or supervised patch replies were the training targets. E2 used a loss weight of 10 for the decision token, a 4,096-token training sequence limit and a two-epoch schedule. No new training is part of the release.

| Garden v6 corpus composition | Detection | Patch | Total |
| --- | ---: | ---: | ---: |
| Training | 2,024 | 734 | 2,758 |
| Training validation | 146 | 58 | 204 |

The approved training and training-validation cohort has 2,170 detection records across 666 repositories. It uses GHSA metadata accessed via OSV, CVE metadata and upstream fix references from MoreFixes/NVD, pinned upstream source code, and approved finding examples from GitHub CodeQL query tests. See [training provenance and source attribution](https://github.com/rappidAI-Research/quantum-sentinel-alpha/blob/4832de8b2ef114852b3258b86c77a4fee2aec451/docs/GARDEN_V6.md). Languages represented are Python, JavaScript, TypeScript, and Go. The release card will state the verified source notices.

### Historical E2 selection results

These are reported results for **E2 step 200 with calibrated decoding**, on the 239-case Garden v6 development set used for checkpoint selection. It comprises 113 finding, 99 negative, and 27 abstention cases across 63 repositories. This evidence predates the merged export. [Evaluation protocol and selection rule](https://github.com/rappidAI-Research/quantum-sentinel-alpha/blob/4832de8b2ef114852b3258b86c77a4fee2aec451/docs/EVALUATION.md) · [Historical results](https://github.com/rappidAI-Research/quantum-sentinel-alpha/blob/4832de8b2ef114852b3258b86c77a4fee2aec451/docs/TRAINING_OPTIMIZATION_V2.md)

| Metric | Result | Count or denominator |
| --- | ---: | --- |
| Decision accuracy | 60.3% | 144/239 |
| Precision | 75.8% | 47/62 predicted findings among the finding and negative cases |
| Recall | 41.6% | 47/113 |
| False-positive rate | 15.2% | 15/99 |
| F1 | 53.7% | 2 × 47 / (2 × 47 + 15 + 66) |
| Strict recall | 14.2% | 16/113, with a matching CWE and location |
| Abstention recall | 70.4% | 19/27 |
| Invalid responses | 0% | 0/239 under the historical parser |

Keep the export parity report, inspected QuickEval regression, development reproduction and independent preview evaluation as separately labeled evidence. Merged-model and independent preview results are pending.

## Usage

Use Linux with Python 3.11 or newer, PyTorch with BF16 support, Transformers `>=5.12,<6` and Accelerate. The release workflow tests the repository's Transformers 5.24.1 CPU environment. Plan approximately 18 GB for the serialized text weights, a 32 GiB host for offline CPU inference, or a supported CUDA GPU with at least 24 GiB VRAM for batch-one inference, subject to the qualification measurements. The supported interface limits rendered inputs to 4,096 tokens. Latency and memory vary with hardware, context length, and the attention kernel.

From a checkout of the exact source commit recorded in the verified `release-manifest.json`:

```bash
python -m pip install -e '.[model]' 'transformers==5.24.1'
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m sentinel.alpha_release infer \
  --model /models/quantum-sentinel-alpha-v0.1.0 --device cpu \
  --language python --file ./owned_function.py
```

With a pre-downloaded model folder, the command runs without network access and uses the original calibration recorded in the verified manifest. The same command with `--greedy` uses plain greedy decoding. Calibrated decoding applies the E2 finding bias only at the decision boundary after the model produces the expected JSON prefix and a decision token is the greedy continuation. The rest of the response uses normal greedy generation. Generic `AutoModelForCausalLM.from_pretrained` loading uses plain decoding. Use the reference command when reproducing calibrated metrics.

The CLI returns one validated JSON object. A rejected or truncated response returns an `invalid` decision and exit status 2. A `no_finding` response is insufficient evidence of code safety.

## Limitations and security reporting

- The checkpoint is experimental. It misses many findings in the historical development set. Treat line spans, CWEs, evidence, and abstentions as suggestions that require review.
- The evaluation uses code excerpts. Repository-wide search, production use as a security gate, compliance decisions, autonomous operation, exploit development, and autonomous patch application are unsupported.
- A patch that applies or matches an upstream fix can still be incorrect. The patch scorer measures syntax, applicability and agreement with the reference without running the patch.
- The training set uses advisory- and fix-derived labels. Earlier exposure of the Foundation to public code and fixes and inadvertent memorization remain possible. Keep private code and credentials out of shared inference services and reports.
- Send issues with the model, release workflow, or inadvertent disclosure by email to [cikemgil@rappidai-research.com](mailto:cikemgil@rappidai-research.com). Include the version and impact. Keep proprietary code, credentials, and sensitive outputs out of public issues.

## License and notices

Pending named rights review and owner approval. The reviewed package must include the resolved distribution license, verified Ornith and Qwen texts, and the applicable notices and data attributions.
