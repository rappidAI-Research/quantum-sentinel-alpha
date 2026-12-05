# DSO3 G0: evidence ablation, seed 1234

The owner prioritizes this single-seed pilot under [DSO1 Audit § 8](DSO1_AUDIT.md#8-revised-dso1-plan).
Original full-cohort E2 step 200 calibrated remains the reference. This tests the **net effect**
of removing the Detection evidence field and requesting the corresponding shorter reply.
The existing Garden v6 exports, manifest, labels and patch task are unchanged.

| Fixed training setting | Value |
|---|---|
| Foundation | Ornith-1.5-9B, `489cb97981b8654bcfcf30ce1f94ed1b62e07b53` |
| Cohort | 2,024 detection + 734 patch training tasks; 146 + 58 validation tasks |
| Garden v6 E2 data SHA256 | `51ab4c9d54ea8139311877533a9aadf8b831ce4e70337279effa16cef7a12e9a` |
| Training | Fresh NF4/BF16 QLoRA, rank 16 / alpha 32 / dropout .05, E2 modules |
| Optimizer schedule | Seed 1234, LR 1e-4, micro-batch 1, accumulation 16, 173 steps/epoch × 2 = 346; checkpoint every 10 |
| Objective | E2 legacy weighted token mean, decision weight 10, patch task weight 1 |
| Max sequence | 4,096; no truncation or dropped examples accepted |
| Primary checkpoint | Absolute step 200; no checkpoint search |

The loader verifies original governance, rendering, checksums and manifest before deriving G0 targets in memory.
`quickeval-review-g0-v1` retains E2's visible input and decision instructions. A finding contains
`decision`, `cwe`, `start_line` and `end_line`; no-finding and abstention contain only `decision`.
There is no placeholder or evidence instruction in detection. Patch prompts and targets remain
byte-identical to E2, including the patch task's original input advisory. No V7 supervision is used.
The G0 parser preserves E2's CWE, line bounds and JSON-envelope normalization; its field set is exact
and it rejects duplicate keys. Historic V2 prompts, parsing and artifacts retain their own contracts.

The CPU receipt measures the actual prompt and target sequence maxima, verifies assistant and decision
token boundaries, turn stops, masks and parsing, and binds the live encodings. With `N` supervised
tokens including turn end, E2/G0 give the decision token the coefficient `10 / (N − 1 + 10)`.
Prompt tokens are masked. Removing evidence increases the coefficient when the target gets shorter,
especially for decision-only replies. The receipt reports the per-class mean before/after and median
target tokens removed. This is a coefficient, not a measured gradient share. The experiment bundles
text removal, the matching instruction change, shorter targets and the resulting redistribution of
loss. A gain would not by itself prove that advisory semantics were the cause.

### Frozen measurement

- **Ranking:** uncalibrated BF16 teacher-forced scores at the same decision prefix, on all 239 development
  and 146 validation cases. The finding score is `logp(finding) − logp(no_finding)`. Cross-pair AUC excludes
  the two halves of the same pair from cross comparisons. Strict pair ordering counts a tie as no win.
  Use the unchanged thresholds **cross-pair AUC delta ≥ −0.01 and strict ordering delta ≥ −3 points**
  separately on each split, with the combined 150-pair ordering and paired bootstrap intervals reported.
  Full coverage is required; intervals are descriptive. Validation comparisons are not independent confirmation.
- **Generated detection:** independent G0 bias from the same **146 validation** cases by the existing
  TO1 algorithm (FPR ceiling 15%, same selection/tie policy). Reuse the archived E2 bias and predictions;
  no recalibration on development, no fallback to greedy if G0 calibration is infeasible. Compare all
  239 development replies; **strict recall must not fall**. Report recall, precision, FPR, accuracy,
  abstention, CWE accuracy, localization, invalid responses and budget exhaustion. Strict recall requires
  detection plus accepted CWE and line overlap over all positives. Score-only decisions are not generated
  predictions; a 15% validation score FPR ceiling does not guarantee that generated development FPR.
  Generation is BF16, greedy, non-thinking, cap 384, with the verified E2 stop policy and
  cache mode; pre-cache TO1 was uncached. Software/kernel differences across the historical and new
  runs remain a limitation. The original E2 checkpoint/validation scores/calibration/generated artifact
  are checked on CPU before training; absence or mismatch blocks the pilot.
- **Auxiliary regressions:** both existing step-200 adapters, BF16 and native cache, uncalibrated, on
  the same 92 original development patch cases (1,024-token cap) and `coding-v1` 16 tasks (384-token cap).
  Patches are checked for diff validity, applicability, syntax and reference matches offline. They are
  never executed and these checks do not establish security or functional correctness. General coding
  tests run only in the existing pinned, isolated container. Report deltas without additional adoption
  thresholds. The auxiliary E2 executions are regression controls; the archived primary E2 runs are reused.

Report source and checkpoint hashes, complete coverage and both per-split results. Lack of prerequisites
or budget exhaustion is an incomplete run, not a negative scientific outcome. A pass at seed 1234
does **not** establish adoption; the original requirement for both seeds is unchanged. Earlier G1,
G2, and V7 outcomes and criteria stay intact. See the [AWS runbook](GPU_RUNBOOK.md#dso3--g0-evidence-ablation)
for the separate CPU, training and evaluation commands.
