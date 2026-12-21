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

Ornith greedy and E2 calibrated were evaluated on the same {{DEVELOPMENT}} Garden v6 development cases. The case mix is {{DEVELOPMENT_CLASSES}}. Accuracy covers all decisions. Precision counts predictions marked as findings. The false-positive rate counts cases labeled negative. Strict recall requires an accepted CWE and a line span overlapping the annotated location.

{{GENERATION_TABLE}}

![Grouped bars comparing foundation and E2 generated decisions, including false-positive rate](performance.svg)

E2 found more vulnerabilities and abstained correctly more often. It also raised the false-positive rate. Its strict recall remains low relative to the number of cases with known findings. The development split informed selection. Historical development results do not qualify the exported BF16 artifact. Technical parity, disclosure review and independent evaluation remain pending.

## BF16 decision-score discrimination

Teacher forcing supplies the response prefix. The score for ranking subtracts the no-finding decision log probability from the finding decision log probability. Global AUC compares all positive–negative combinations. Matched-pair AUC scores only a vulnerable excerpt and its corrected counterpart. Ties receive half credit. Abstention labels are outside those binary comparisons.

{{AUC_TABLE}}

![Grouped bars for global and matched-pair decision-score AUC on development and training validation](decision-scores.svg)

The ranking statistics and generated-response metrics measure different procedures. Development uses {{DEV_PAIRS}} matched pairs and training validation uses {{VAL_PAIRS}}. The training-validation set informed calibration. Neither split establishes independent generalization or operating performance at a specified deployment prevalence.

## Architecture and E2 training

The pinned Foundation is [Ornith-1.5-9B]({{FOUNDATION_URL}}), revision `{{FOUNDATION_REV}}`. The text model is Qwen3.5-derived and loads as `Qwen3_5ForCausalLM`. The text-only configuration uses {{LAYERS}} layers and {{PARAMETERS}} parameters. The proposed export omits the vision tower and multi-token prediction head.

![E2 training flow from Ornith and QLoRA through Garden v6 supervision, checkpoint selection and structured output](architecture.svg)

{{ARCHITECTURE_TABLE}}

The adapter targets attention `q_proj/k_proj/v_proj/o_proj`, Gated DeltaNet `in_proj_qkv/in_proj_z/out_proj`, and MLP `gate_proj/up_proj/down_proj` in the relevant text layers. Training supervises only the reply. The loss scales the decision token because it occupies a small fraction of a detection target. The patch-task coefficient remains one. Checkpoint cadence and the available controls limit causal attribution of E2 performance to the loss weight alone.

## Sentinel Garden v6

{{DATA_TABLE}}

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

- [Pinned E2 configuration]({{TRAIN_CONFIG}})
- [Sentinel Garden v6]({{GARDEN}})
- [Evaluation methodology]({{EVALUATION}})
- [DSO1 audit]({{DSO1}})
- [DSO2 research record]({{DSO2}})

## License, attribution and citation

The distribution license and consolidated source notices are under review. Foundation ancestry and training source approvals do not establish redistribution permission. The reviewed package will identify the actual distribution terms and included upstream notices.

Cite the project as *rappidAI Research. Quantum Sentinel Alpha: Decision-aware Training for Code Security (2026)*. Include the evidence schema version and immutable model revision when using a verified release artifact. See [CITATION.cff](CITATION.cff).
