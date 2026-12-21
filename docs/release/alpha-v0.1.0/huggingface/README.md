---
base_model: ornith-ai/Ornith-1.5-9B
base_model_relation: finetune
pipeline_tag: text-generation
library_name: transformers
language:
- en
tags:
- code-security
- vulnerability-detection
- code-review
- research-preview
---

# Quantum Sentinel Alpha

**RELEASE CARD DRAFT** · Research Preview · rappidAI Research

Quantum Sentinel Alpha is a security-specialized language model for defensive review of code excerpts in Python, JavaScript, TypeScript, and Go. It assesses the supplied excerpt and context, then emits a structured decision and, for a finding, a candidate CWE, a line interval, and concise evidence. It is designed to assist authorized human review.

The selected research checkpoint is the original full-cohort E2 adapter at step 200. The technical version for the proposed distribution is `v0.1.0`. The merged BF16 export has been prepared; weights remain unavailable pending identity and technical qualification, redistribution clearance, and authorization. No independent qualification or release approval is asserted.

## Historical development performance

Ornith greedy and E2 calibrated were evaluated on the same 239 Garden v6 development cases. The case mix is 113 findings, 99 negatives and 27 abstentions. Accuracy covers all decisions. Precision counts predictions marked as findings. The false-positive rate counts cases labeled negative. Strict recall requires an accepted CWE and a line span overlapping the annotated location.

| Metric | Ornith Foundation | Quantum Sentinel Alpha | Denominator, Ornith / Alpha |
| --- | --- | --- | --- |
| Decision accuracy | 42.3% | 60.3% | 239 / 239 |
| Precision | 73.3% | 75.8% | 15 / 62 |
| Recall | 9.7% | 41.6% | 113 / 113 |
| F1 | 17.2% | 53.7% | Harmonic mean |
| Strict recall | 3.5% | 14.2% | 113 / 113 |
| False-positive rate | 4.0% | 15.2% | 99 / 99 |
| Abstention recall | 0.0% | 70.4% | 27 / 27 |
| Invalid responses | 0.0% | 0.0% | 239 / 239 |

![Grouped bars comparing foundation and E2 generated decisions, including false-positive rate](performance.svg)

E2 found more vulnerabilities and abstained correctly more often. It also raised the false-positive rate. Its strict recall remains low relative to the number of cases with known findings. The development split informed selection. Historical development results do not qualify the exported BF16 artifact. Technical parity, disclosure review and independent evaluation remain pending.

## BF16 decision-score discrimination

Teacher forcing supplies the response prefix. The score for ranking subtracts the no-finding decision log probability from the finding decision log probability. Global AUC compares all positive–negative combinations. Matched-pair AUC scores only a vulnerable excerpt and its corrected counterpart. Ties receive half credit. Abstention labels are outside those binary comparisons.

| AUC measure | Ornith Foundation | Quantum Sentinel Alpha |
| --- | --- | --- |
| Development · global | 0.4827 | 0.7314 |
| Development · matched pairs | 0.5217 | 0.8424 |
| Validation · global | 0.5367 | 0.7201 |
| Validation · matched pairs | 0.5776 | 0.8362 |

![Grouped bars for global and matched-pair decision-score AUC on development and training validation](decision-scores.svg)

The ranking statistics and generated-response metrics measure different procedures. Development uses 92 matched pairs and training validation uses 58. The training-validation set informed calibration. Neither split establishes independent generalization or operating performance at a specified deployment prevalence.

## Architecture and E2 training

The pinned Foundation is [Ornith-1.5-9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B/tree/489cb97981b8654bcfcf30ce1f94ed1b62e07b53), revision `489cb97981b8654bcfcf30ce1f94ed1b62e07b53`. The text model is Qwen3.5-derived and loads as `Qwen3_5ForCausalLM`. The text-only configuration uses 32 layers and 8,953,803,264 parameters. The proposed export omits the vision tower and multi-token prediction head.

![E2 training flow from Ornith and QLoRA through Garden v6 supervision, checkpoint selection and structured output](architecture.svg)

| Setting | Value |
| --- | --- |
| LoRA | Rank 16, alpha 32, dropout 0.05 |
| Target modules | 200 |
| Trainable parameters | 40,108,032 |
| Training representation | NF4 with double quantization, BF16 compute |
| Decision-token weight | 10× |
| Seed and sequence limit | 1234, 4,096 tokens |
| Training hardware | NVIDIA L40S (48 GB) |
| Completed optimizer steps | 346 |

The adapter targets attention `q_proj/k_proj/v_proj/o_proj`, Gated DeltaNet `in_proj_qkv/in_proj_z/out_proj`, and MLP `gate_proj/up_proj/down_proj` in the relevant text layers. Training supervises only the reply. The loss scales the decision token because it occupies a small fraction of a detection target. The patch-task coefficient remains one. Checkpoint cadence and the available controls limit causal attribution of E2 performance to the loss weight alone.

## Sentinel Garden v6

| Approved split | Detection | Patch | Total |
| --- | --- | --- | --- |
| Train | 2,024 | 734 | 2,758 |
| Validation | 146 | 58 | 204 |

The approved detection cohort contains 2,170 records across 666 repositories.

| Detection records | Training by language | Validation by language |
| --- | --- | --- |
| Python | 576 | 38 |
| JavaScript | 679 | 45 |
| TypeScript | 268 | 15 |
| Go | 501 | 48 |

Source material includes GHSA via OSV, MoreFixes/NVD discovery metadata, pinned upstream fix revisions, and approved CodeQL-derived finding examples. Detection labels distinguish a visible vulnerability, a negative primarily drawn from corrected code, and a case that lacks decisive context. Patch tasks use verified upstream corrections. Authorization is source- and repository-scoped and bound to license evidence. The records, raw case predictions, private review materials and protected splits stay outside this release.

## Experimental history and selection

Early Garden v3 fine-tuning and differently composed development splits are historical stages. Synthetic QuickEval is an inspected regression suite. Training Optimization v1 examined decision weighting, calibration and detection-only supervision. The project selected E2 through the existing rule v2, which screens for reportability, minimum recall and maximum false-positive and invalid rates. Among eligible checkpoints it ranks by accuracy, then lower FPR, higher strict recall and earlier step.

TO2 compared averages, pairwise objectives and a lower learning rate. The alternative runs did not meet the recorded selection or adoption criteria. DSO1 separated threshold effects from score ranking. DSO2 used a reduced matched cohort for region-first G1 and E2. The G1 result did not meet its adoption criteria. P1 tested region interventions on a small training-validation subset and had a documented margin-definition discrepancy. The P2 CPU preflight found limited context coverage, and the original P2 evaluation was suspended before GPU execution. These diagnostics do not change the full-cohort checkpoint selected for Alpha. Garden v7 investigates semantic supervision independently.

## Inference and calibration

See [local inference and the output contract](INFERENCE.md) for the Transformers runtime, offline reference command, and verification procedure. The reference uses the historical E2 end-of-turn stop ID 248046, with PAD 248044; the immutable export stores both IDs as EOS, so the reference CLI validates that native configuration and applies the single-stop policy to its runtime copy. Standard Transformers loading without explicit reference settings does not reproduce this policy or the calibrated procedure. The finding score adjustment acts at the decision boundary after the expected JSON prefix and is not embedded in the weights. Greedy and calibrated results are reported separately during export qualification.

The configured training sequence limit is 4,096 tokens. The reference interface accepts one excerpt at a time. Final release memory, latency and portability claims require a fresh-load report for the exact artifact. The training hardware is documented above.

## Intended use and limitations

- Authorized defensive source-code triage, a second review pass, or controlled research.
- Human reviewers should check every reported location, CWE, evidence claim and suggested patch. Model output cannot certify software security.
- Decision accuracy and false alarms depend on case mix, context and decoding. Corrected-code negatives dominate the historical development negatives. Some advisory-derived labels are ambiguous from an excerpt.
- The standalone model does not index repositories, run tools, verify suggested fixes or carry out autonomous security operations. The separately planned Sentinel Engine is outside the release.
- Functional and security testing of generated patches is separate from application, syntax and reference-agreement checks.
- Use only authorized source material. For privacy or vulnerability reports contact [cikemgil@rappidai-research.com](mailto:cikemgil@rappidai-research.com).

## Provenance and reproducibility

Use the [versioned aggregate evidence](evidence.v1.json) alongside the release manifest and SHA-256 checksums. The manifest binds the Foundation revision and adapter to the final weights and calibration. The public aggregates reconcile the supplied historical results report with pinned source and available diagnostic summaries. They do not reconstruct the protected case archive. Figure and table values derive from the same JSON as the website.

- [Pinned E2 configuration](https://github.com/rappidAI-Research/quantum-sentinel-alpha/blob/4832de8b2ef114852b3258b86c77a4fee2aec451/configs/train/qlora_ornith15_9b_v6_to1_decision_w10.yaml)
- [Sentinel Garden v6](https://github.com/rappidAI-Research/quantum-sentinel-alpha/blob/4832de8b2ef114852b3258b86c77a4fee2aec451/docs/GARDEN_V6.md)
- [Evaluation methodology](https://github.com/rappidAI-Research/quantum-sentinel-alpha/blob/4832de8b2ef114852b3258b86c77a4fee2aec451/docs/EVALUATION.md)
- [DSO1 audit](https://github.com/rappidAI-Research/quantum-sentinel-alpha/blob/4832de8b2ef114852b3258b86c77a4fee2aec451/docs/DSO1_AUDIT.md)
- [DSO2 research record](https://github.com/rappidAI-Research/quantum-sentinel-alpha/blob/42f18eda5fe6bd4936964df2568ea2ef7ed47101/docs/DSO2_EVIDENCE.md)

## License, attribution and citation

The distribution license and consolidated source notices are under review. Foundation ancestry and training source approvals do not establish redistribution permission. The reviewed package will identify the actual distribution terms and included upstream notices.

Cite the project as *rappidAI Research. Quantum Sentinel Alpha: Decision-aware Training for Code Security (2026)*. Include the evidence schema version and immutable model revision when using a verified release artifact. See [CITATION.cff](CITATION.cff).
