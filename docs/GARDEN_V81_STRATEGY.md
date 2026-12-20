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
   - The paired intervals do not establish an improvement in threshold-free discrimination.
2. **The foundation comparison remains unresolved.** E2 and Q1 at 200 steps have similar point estimates. These data establish neither superiority nor equivalence. Defer D2 and preserve the option of a later matched study.
3. **A large, measured repair regression.**
   - The v8 arms apply 0.35–0.37 of patches, against 0.59 (E2) and 0.67–0.71 (Q1). They were trained without the patch task; E2 and Q1 were trained with it.
   - Applicability is lower by about 24–36 points on 92 cases. A paired analysis requires case-level outcomes. Functional correctness and property repair are separate endpoints.
4. **The weakest CWE families are not under-represented.** Mean development recall across arms:
   - ReDoS/resource limits 0.17, although it is the *largest* v8 training share (15 %);
   - authn/authz 0.18 (10.5 % share);
   - SSRF/redirect 0.20.

   The rank correlation between a family's training share and its recall is −0.16 (10 families with at least 4 cases). More data of the same kind is not what these families lack. The development counts per family are small (2–34), so this is indicative, not conclusive.

## 2. Consequences for D1–D4

| Experiment | Evidence for | Evidence against | Decision |
| --- | --- | --- | --- |
| D1 data expansion (Beta-2 vs v8) | Beta-2 is 23 % larger and more diverse | The data change v6 → v8 did not move discrimination; weak families are not data-starved; confirmatory D1 needs about 550–600 independent families | **Not now**. At most an exploratory screen after G1 |
| D2 foundation (Ornith vs Qwen) | – | No clear winner at step 200 | Deferred |
| D3 objective (grounded targets) | – | v8 primary (grounded and weighted) vs control: −0.005 [−0.051; 0.043] on validation | **Dropped** unless G1 shows a context effect it could exploit |
| D4 repair retention | A measured regression of −0.24 to −0.36, detectable on the existing patch cohort | Potential recovery remains unmeasured | **First training candidate**, as an exploratory screen |
| Property-scoped negatives | 10 static candidates and 16 supplemental tests | The tests concern existing twins. No independent execution-verified negative pool is established | **No arm** (§ 4) |

## 3. The smallest informative sequence

1. Reproduce the CPU inputs, then separately authorize the bounded scratch smoke.
2. Run G1, then review the real cases. A null oracle-context contrast does not establish a model ceiling.
3. Consider one repair-retention screen under the D4 protocol. The joint training path has not been qualified.
4. Only after a meaningful screen, design an independent confirmation appropriate to its endpoint. The existing D1 plan is specific to the data contrast.

## 4. Property-scoped negatives (investigated)

- **The idea:** train "no finding *for property P*" on verified negatives, instead of a global `no_finding`.
- **The facts:**
  - All 1,604 corrected twins in Beta-2 are already negatives for their own property under a global label. The frozen export records 106 Tier-A families. The supplemental file reports another 16, pending evidence review. Evaluation scores the same twins as negatives (cross-pair AUC).
  - A property-scoped target needs a property-conditioned prompt, a different contract from the detection prompt the evaluations use. It would add a second task whose transfer to detection is unmeasured.
  - The 16 supplemental tests concern existing twins. Only ten separate static candidates remain, outside the detection records.
- **Verdict:** no arm. Revisit only when Tier A covers hundreds of families, so that property-scoped evaluation sets can also be built.
