# E3 — Discriminative Reasoning Training

E3 tests whether Quantum Sentinel Alpha can discriminate vulnerable from fixed code better than the
historical E2 Step-200 reference. Recalibration alone does not count. The four parts are separate and
separately approved. Only E3-A/B is ready to run now. E3-C and E3-D are implemented and CPU-tested, but
are not executed until E3-A/B has been inspected.

## Reference

The reference is E2 Step 200 (seed 1234, decision weight 10) and its archived, verified scores. The
historical E2 values are:

| Measure | Value |
| --- | --- |
| Validation cross-pair AUC | 0.7184 |
| Development cross-pair AUC | 0.7305 |
| Development recall at 15% FPR | 0.4031 |

Calibrated generation reached 60.25% accuracy, 75.81% precision, 41.59% recall, 15.15% FPR and 14.16%
strict recall. The pinned foundation, the E2 adapter, all receipts and all earlier evaluation artifacts
are only read.

## Data

- **Training:** the 2,024 governed Garden v6 detection examples (1,047 finding, 755 no_finding,
  222 abstain), including 734 verified vulnerable/fixed pairs.
- **Evaluation:** the existing Validation (146 cases, 58 pairs) and Development (239 cases, 92 pairs)
  cohorts, with the historical denominators.
- **Excluded:** patch examples. The qualified E2+ authored examples are not used. They remain a
  separate optional intervention.
- **Grouping for cross-validation:** five folds. Each fold keeps every connected component of family
  group, pair, advisory and repository together. The largest component is the 199 CodeQL query-test
  findings of one repository.

## E3-A — frozen representation classifiers

The models are frozen. A single prompt-only pass per model covers historical E2 Step 200 and then the
unchanged foundation. The prompt is the rendered E2 review prompt: system and user turns plus the
generation prompt. It contains no reply, label, sibling or metadata. The same pass appends the constant
decision prefix to read the decision-token log-probabilities, which form the existing decision-logit
baseline. Causal attention keeps the prompt states independent of that prefix, and a CPU test proves this
on the Qwen3.5 code path.

Representations are three layers (L/2, 3L/4, and L after the final norm) times two poolings (last
prompt token, and mean over the numbered-code tokens). That gives 6 per model, and only the pooled vectors
are stored.

| Head | Configurations |
| --- | --- |
| Regularized multinomial logistic regression | L2 ∈ {1e-4, 1e-3, 1e-2, 1e-1}, every representation |
| Small MLP | 64 hidden units, decay ∈ {1e-3, 1e-2}, the two best linear representations per model |
| Decision-logit baseline | E2 and foundation, untrained |
| Shortcut baselines | Hashed lexical unigrams and bigrams of the visible user turn, and code length |

Every head predicts finding, no_finding and abstain from a single example.

## E3-B — paired discriminative heads

A projected head (linear 64-dim projection, layer norm, classifier) runs on the model's best linear
representation in two variants:

- classification only
- classification plus matched-pair ranking: `softplus(-(s(vulnerable) - s(fixed)))`, where
  `s = logit(finding) - logit(no_finding)`

Only verified twins are paired. Unrelated examples that share a label are never pulled together.
Inference needs no sibling or patch.

## Selection, thresholds and gate

1. Grouped training cross-validation chooses every hyperparameter. The criterion is the mean held-out
   cross-pair AUC, then recall at 15% FPR, then ROC-AUC.
2. E2 was trained on the training examples, so CV on E2 features is in-sample and optimistic. Four
   primaries are therefore registered: the best E3-A head and the best E3-B head for each model.
3. Each candidate's finding threshold is chosen on Validation only (maximum recall at FPR ≤ 15%).
4. `selection.json` freezes candidates, thresholds, Validation metrics and the advancement decision
   before Development is scored. Development is exploratory.
5. **Advancement (Validation, against E2):** at least +0.03 cross-pair AUC **and** +8 percentage
   points recall at 15% FPR, with paired 95% cluster-bootstrap intervals over pairs and single cases.
   Long-term targets are reported but are not gates.
6. **Attribution.** The weights never change, so any E3-A/B gain is head-only. The report separates
   the head-only effect (E2-representation head minus E2 decision logits) from the adapter
   representation effect (E2-representation head minus foundation-representation head).
7. Strict recall is not reported for heads, which output no CWE or location.

## E3-C — discriminative continuation (prepared)

The historical E2 Step-200 LoRA is loaded trainable and verified tensor-exact; there is no new random
adapter.

- **Head:** a linear head on E3-A/B's best E2 linear representation, initialized from that head.
- **Loss:** classification, plus the original E2 generative loss (decision weight 10), so generation
  stays available.
- **Arms:** classification, and classification plus matched-pair ranking.
- **Schedule:** 60 steps of 16 examples, LoRA LR 2e-5, head LR 1e-3, 6 warmup steps.
- **Checkpoints:** every 10 steps, checksummed and resumable. The checkpoint is selected on Validation
  cross-pair AUC only.
- **Precision:** BF16, not NF4, so the trained representation is the evaluated one.

Tests cover:

- optimizer registration (only LoRA and the head)
- gradient flow into LoRA and the head
- training/inference representation identity
- bit-exact resume after an interruption
- checksum tamper refusal

The `evaluate` stage reports BF16 head metrics and the generation, patch and coding regressions of the
selected checkpoint.

It needs `E3C_GPU_APPROVED=1` and the exact SHA-256 of the inspected E3-A/B `shareable.json`. If the
frozen E2 representations show no advantage, the E3-A/B report itself is the evidence. Continuation is
then not automatically justified.

## E3-D — controlled structured reasoning (prepared)

- **Reasoning:** greedy and structured in the native thinking block, with five labeled lines
  (inputs/trust boundaries, security conditions, visible evidence, missing context, decision).
- **Budgets:** 256 reasoning tokens and a reserved 256-token final answer.
- **Decision:** the decision is the decision-token score after the reasoning, at the same prefix as
  the direct E2 score.
- **Modes:**
  - direct (the archived E2 scores, no GPU)
  - reasoning-assisted
  - reasoning only for the 30% of cases nearest the direct Validation threshold
- **Report:** incremental recall and false alarms, validity, structure completeness, latency and token
  cost. Reasoning text is never ground truth.

It needs `E3D_GPU_APPROVED=1`.

## E3-D2 — extended thinking (1024 reasoning tokens)

E3-D exhausted its 256-token reasoning budget on 92.47% of Validation and 95.40% of Development cases.
Structured completion was 0% and 0.42%. E3-D2 changes only the reasoning budget, from 256 to 1024 tokens,
with no 512-token step. These stay identical to E3-D:

- the E2 Step-200 adapter (verified BF16)
- the E3-D prompt, checked by its SHA-256
- greedy decoding with the verified KV cache
- the separate 256-token final answer
- the decision-prefix score

The completed E3-D evaluation is verified read only and compared case by case.

**Order**

1. Validation runs first.
2. Development runs only if the pre-registered rule holds on Validation. That decision is frozen in
   `continuation.json` before any Development generation. The rule requires both:
   - natural thinking termination for at least 50% of cases
   - at least one of these effects against the direct E2 score:
     - cross-pair AUC +0.01
     - recall at 15% FPR +0.03
     - reasoning-on-uncertain net recall +0.03 with a net FPR increase of at most +0.02

**Report**

The direct E2, E3-D and E3-D2 rows sit side by side, with every existing metric. Paired 95% cluster
intervals cover E3-D2 minus E2 and E3-D2 minus E3-D, both threshold-free and at the Validation thresholds.
The report also covers:

- termination: natural, forced or failure
- structure under the strict E3-D parser and a tolerant parser (list markers, headings, emphasis and
  letter case)
- per-field presence and agreement of the stated decision
- token and latency distributions
- discrimination by termination type
- QuickEval metrics, including strict recall, of the unbiased greedy final answers, next to historical
  E2's calibrated generation

**Privacy, resumability and budgets**

- Reasoning and answer texts are kept privately in `runs/eval/e3/d2-v1/<split>/cases.jsonl` for re-parsing.
  The shareable files hold aggregates only.
- Each split has its own resumable case store and budget ledger. The defaults are 3 h for Validation and
  4 h for Development, with a ceiling of 4 h per split. The budget is not part of the plan identity, so a
  larger cap keeps the generated cases.
- It needs `E3D2_GPU_APPROVED=1`.

## Running

See [GPU_RUNBOOK.md](GPU_RUNBOOK.md#e3--discriminative-reasoning-training).
