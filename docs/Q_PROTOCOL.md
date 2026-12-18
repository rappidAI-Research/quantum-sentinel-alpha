# Q0/Q1 — Quantum Sentinel foundation transfer

The experiment asks whether the official post-trained `Qwen/Qwen3.5-9B` gives a materially better base for
vulnerability detection than `ornith-ai/Ornith-1.5-9B`. Q0 measures both untrained foundations. Q1 repeats
the frozen E2 training on Qwen with a fresh LoRA adapter. E2 Step 200 stays the Ornith reference, and every
historical Ornith configuration, checkpoint and artifact is only read.

## Foundation and compatibility (verified 2026-12-08, no weights downloaded)

| Item | Finding |
| --- | --- |
| Pin | `Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a` (main, last modified 2026-03-02) in `configs/model/foundation_qwen35_9b.yaml`, with SHA-256 of all 11 loaded files |
| License | Apache-2.0; LICENSE file pinned |
| Architecture | `Qwen3_5ForConditionalGeneration`, loaded text-only as `Qwen3_5ForCausalLM`. The text configuration equals Ornith's in every architectural field |
| Tensors | The 427 text tensors have Ornith's names and shapes (shape digest equal). Qwen stores 48 Gated DeltaNet tensors (`A_log`, `linear_attn.norm`) in F32; transformers 5.24.1 loads them as BF16, the same path as Ornith's BF16 files |
| LoRA targets | The 249 linear modules (names and dimensions) equal the committed Ornith list, so the same 200 targets apply. NF4, BF16 and gradient checkpointing are unchanged |
| Tokenizer | `tokenizer.json`, `tokenizer_config.json`, `vocab.json` and `merges.txt` are byte-identical to Ornith's. Token IDs are identical |
| Chat template | It differs from Ornith's only in how earlier assistant turns of multi-turn chats are rendered. Single-turn E2 prompts, the non-thinking generation prompt (`<think>\n\n</think>\n\n`) and the training targets render and tokenize identically. CPU readiness re-proves this for every example |
| Decisions | The three decisions are single tokens: `finding` 64919, `no_finding` 2083, `abstain` 365 |
| Stops | End of turn is `<|im_end|>` (248046); stops are [248046, 248044] |
| Missing `generation_config.json` | Qwen has none; the derived EOS (248044) passes the stop check |
| `use_cache` | Qwen ships `use_cache=true`; Q1 training sets it false, as E2 trained |
| Dependencies | The pinned versions are unchanged |

## Q1 configuration

`configs/train/qlora_qwen35_9b_v6_q1_decision_w10.yaml` is the E2 configuration. Only `foundation`, `run_name`
and `output_dir` differ, and this is enforced key by key:

- 2,024 detection + 734 patch examples; the original Validation set
- NF4 double quantization, BF16, LoRA r16/α32/dropout 0.05
- lr 1e-4, cosine schedule with 3% warmup, clip 1.0, batch 1 × 16
- 4096 tokens, 2 epochs = 346 steps, decision weight 10, seed 1234

The CPU readiness (`runs/q/q1/readiness.json`):

- encodes every example with both tokenizers and proves masks, stops, round trips and decision boundaries
- reports token counts, overlength examples (refused, never dropped), the schedule and the exposure at
  Steps 200 and 346
- reports whether Qwen's encodings equal Ornith's

The receipt is not bound to a Git commit, so Step 346 can resume after a later commit. Every other input must
reproduce exactly.

Training pauses at Step 200 on the full 346-step schedule. Step 346 resumes the same run. Checkpoints are
checksummed every 10 steps and carry the Q1 readiness in their provenance.

## Pre-registered comparison (in every evaluation plan)

- **Primary endpoint:** Q1 Step 200, fixed in advance. Step 346 is secondary and never replaces it.
- **Primary comparison:** `qwen_q1_step200` minus `ornith_e2_step200`. Both are evaluated by the same
  pipeline; E2 Step 200 is re-evaluated, and the archived E2 results are compared for continuity.
- **Primary metrics:** Validation cross-pair AUC and recall at 15% FPR, from teacher-forced decision scores.
  They do not depend on a threshold.
- **Material improvement:** at least +0.03 cross-pair AUC **and** +8 percentage points recall at 15% FPR on
  Validation, with paired 95% cluster intervals.
- **Thresholds and generation:** Validation-only calibration per arm. Generated decisions are secondary, and a
  calibrated-threshold difference alone never establishes superiority.
- **Development** is exploratory. Q1 hyperparameters are never changed after Development.

## Reported

For each arm, with generated decisions kept separate from score-based classification:

- **Generated Development responses:**
  - accuracy, precision, recall, F1, FPR and strict recall
  - CWE and localization accuracy, abstention recall, invalid rate
  - per-language and CWE-family results, and the rate of thinking output
- **Scores on both splits:**
  - accuracy, precision, recall, F1, FPR and abstention recall at the Validation threshold
  - ROC-AUC, PR-AUC, cross-pair AUC, matched-pair AUC and strict pair ordering
  - recall at 5/10/15% FPR
  - per-language and CWE-family results
- **Regressions:** patch application and syntax (no security claim), and the coding regression

**Comparisons:**

| Question | Comparison |
| --- | --- |
| Before training | Qwen versus Ornith (Q0) |
| After training | Q1 versus E2 (primary) |
| Specialization | the gain within each foundation |
| Difference in gains | (Q1 − Qwen) − (E2 − Ornith), with a bootstrap interval |

The Q1 research targets are reported as targets, not outcomes:

| Metric | Target |
| --- | --- |
| Accuracy | ≥ 70% |
| Precision | ≥ 85% |
| Recall | ≥ 55% |
| FPR | ≤ 12% |
| Strict recall | ≥ 25% |
| Cross-pair AUC | ≥ 0.78 |

Run with [GPU_RUNBOOK.md](GPU_RUNBOOK.md#q0q1--foundation-transfer).
