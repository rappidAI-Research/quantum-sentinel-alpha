# Garden v8.1 — experimental strategy from the completed evidence (2026-12-12)

This document reassesses D1–D4 with the owner-supplied final results (`data/garden/v8/results/q_v8.json`: stage `v8`, git `4c7bc163`, result checksum verified, 14/14 claims matched) and the Step-200 results. Everything below is CPU analysis of committed aggregates (`python -m sentinel.eval.v81_final_analysis` → `data/garden/v81/audit/final_results_analysis.json`). The development data is reused and therefore exploratory.

## 1. What the seven evaluated arms show

| Arm (governed Garden v6 cohorts) | Dev cross-pair AUC | Val cross-pair AUC | Gen. recall | Gen. FPR | Strict recall | Patch applies | Coding |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E2 Ornith, Step 200 | 0.728 | 0.719 | 0.416 | 0.152 | 0.142 | 0.587 | 10/16 |
| Q1 Qwen, Step 200 | 0.727 | 0.719 | 0.230 | 0.091 | 0.088 | 0.674 | 11/16 |
| Q1 Qwen, Step 346 | 0.732 | 0.713 | 0.345 | 0.141 | 0.115 | **0.707** | 11/16 |
| v8 control (final) | **0.756** | **0.722** | 0.248 | 0.091 | 0.088 | 0.370 | 10/16 |
| v8 primary (final) | 0.738 | 0.718 | 0.372 | 0.101 | 0.142 | 0.348 | 10/16 |
| v8 control, Step 200 | 0.668 | 0.638 | 0.221 | 0.071 | 0.097 | 0.467 | 10/16 |
| v8 primary, Step 200 | 0.733 | 0.714 | 0.319 | 0.121 | 0.115 | 0.359 | 9/16 |

**Findings.**
1. **Discrimination has plateaued.**
   - The final-step arms span 0.713–0.722 cross-pair AUC on validation. Every recorded paired contrast includes 0: v8 control − Q1@346 is +0.010 [−0.047; 0.069], and v8 primary − E2 is −0.002 [−0.050; 0.046].
   - Changing the data (v6 → v8), the objective (control → primary) and the foundation (Ornith → Qwen) has not moved threshold-free discrimination.
2. **The foundation question is already answered.** E2 (Ornith) and Q1@200 (Qwen) share the data, objective and step count: development 0.728 vs 0.727, validation 0.719 vs 0.719, ESS 0.766 vs 0.759. A new Ornith-vs-Qwen screening would repeat a comparison whose answer is "no measurable difference". **D2 is dropped.**
3. **A large, measured repair regression.**
   - The v8 arms apply 0.35–0.37 of patches, against 0.59 (E2) and 0.67–0.71 (Q1). They were trained without the patch task; E2 and Q1 were trained with it.
   - The effect (−0.24 to −0.36 on 92 cases) is far outside the noise. Detection did not improve in exchange.
   - **On the evidence, Q1@346 dominates the v8 arms:** detection is equal within noise, and repair is much better.
4. **The weakest CWE families are not under-represented.** Mean development recall across arms:
   - ReDoS/resource limits 0.17, although it is the *largest* v8 training share (15 %);
   - authn/authz 0.18 (10.5 % share);
   - SSRF/redirect 0.20.

   The rank correlation between a family's training share and its recall is −0.16 (10 families with at least 4 cases). More data of the same kind is not what these families lack. The development counts per family are small (2–34), so this is indicative, not conclusive.

## 2. Consequences for D1–D4

| Experiment | Evidence for | Evidence against | Decision |
| --- | --- | --- | --- |
| D1 data expansion (Beta-2 vs v8) | Beta-2 is 23 % larger and more diverse | The data change v6 → v8 did not move discrimination; weak families are not data-starved; confirmatory D1 needs about 550–600 independent families | **Not now**. At most an exploratory screen after G1 |
| D2 foundation (Ornith vs Qwen) | – | Already measured: E2 vs Q1@200 identical | **Dropped** |
| D3 objective (grounded targets) | – | v8 primary (grounded and weighted) vs control: −0.005 [−0.051; 0.043] on validation | **Dropped** unless G1 shows a context effect it could exploit |
| D4 repair retention | A measured regression of −0.24 to −0.36, detectable on the existing patch cohort | It restores Q1-level repair; it does not improve beyond Q1 | **First training candidate**, as an exploratory screen |
| Property-scoped negatives | 10 static and 16 execution-verified negatives | They are 0.6 % of the detection records. Every corrected twin in training already carries a property-verified negative under a global label, as the evaluation does | **No arm** (§ 4) |

## 3. The smallest informative sequence

1. **GPU smoke test**: about 1.5 GPU-h within the combined cap of 2 h, about 3 USD. Engineering prerequisite, separately approved.
2. **G1, ESS C/D diagnostic**: ≤ 2 GPU-h, already approved.
   - It is the only cheap measurement of the leading remaining hypothesis: that the visible context, not the training data, limits discrimination.
   - D (oracle context) clearly above B → invest in context selection and retrieval.
   - No difference → the limit is the model's semantic reasoning on these families, and data or objective variants at 9B are unlikely to help.
3. **One exploratory screening training**, chosen by G1: about 3.5 GPU-h, about 6.5 USD.
   - The default is **repair retention**: the v8.1 control recipe plus the patch task, as E2 and Q1 had.
   - It is compared with Q1@346 and the v8 control by `garden_v8_eval screening` (no confirmation cohort). It must also show detection non-inferiority.
   - Its pre-specified rule (`SCREENING_RULE`): advance to a confirmatory study only if pooled cross-pair AUC ≥ +0.03 with a 90 % lower bound > −0.01, and no set below −0.03. For repair, patch applicability is reported against Q1@346.
4. **Confirmatory study** only after a screen advances, on the keyed version-2 cohort (§ 5 of docs/GARDEN_V81_DATASET.md), once the owner decided its rights and reservation.

**Not recommended:**
- a full two-seed D1 now (about 23 USD for a near-certain "inconclusive");
- another objective variant without a context effect from G1;
- any Ornith re-screen.

## 4. Property-scoped negatives (investigated)

- **The idea:** train "no finding *for property P*" on verified negatives, instead of a global `no_finding`.
- **The facts:**
  - All 1,604 corrected twins in Beta-2 are already negatives for their own property under a global label. The 106 + 16 Tier-A ones are execution-verified. Evaluation scores the same twins as negatives (cross-pair AUC).
  - A property-scoped target needs a property-conditioned prompt, a different contract from the detection prompt the evaluations use. It would add a second task whose transfer to detection is unmeasured.
  - The 26 additional verified negatives are 0.6 % of the 4,104 detection records.
- **Verdict:** no arm. Revisit only when Tier A covers hundreds of families, so that property-scoped evaluation sets can also be built.
