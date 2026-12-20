# Garden v7: literature, counterevidence and foundation assessment

Research cutoff: **2026-12-03**. This is a design assessment, not an experiment result, data approval or model-selection decision. It supplements [DSO2_LITERATURE.md](DSO2_LITERATURE.md), [DSO2_EVIDENCE.md](DSO2_EVIDENCE.md) and [DSO2_ROADMAP.md](DSO2_ROADMAP.md). No third-party implementation, dataset, model weights or source repository was acquired or executed for this review. Public papers and artifact documentation were inspected. `sources/` remains read-only.

**Recommendation:** build a small, reviewed, code-grounded semantic sidecar over the existing approved v6 records; keep the security decision first and its loss coefficient independent of explanation length. The first proposed model experiment retains pinned Ornith-1.5-9B and original full-cohort E2 step 200 as the reference. Neither the literature nor the local evidence establishes that a larger foundation, longer reasoning, preference optimization or additional context is the missing ingredient.

The project premise is the owner's completed P1 and P2 assessment: the tested static proposal failed; P2 is suspended after joint context/control coverage of **14/64**, and no P2 GPU inference was run. Earlier roadmap language requesting a P2 CPU preflight is historical. These facts motivate a bounded supervision investigation, not reopening the failed proposal or treating the unavailable context as safe code.

## Reading and evidence rules

The register distinguishes paper version, publication status, method, measured result, and transfer limitation. Methods, relevant result tables and ablations were inspected in full-text sources, rather than relying on abstracts alone, except where explicitly limited below. Searches included the required papers and primary 2026 follow-ups. This is a targeted mechanism review, not an exhaustive systematic review.

Numbers belong to the cited experiments. Pairwise **both-labels-correct accuracy** in these papers is not Garden's **strict score ordering**. F1, recall, false-positive rate, false-discovery rate, explanation preference and evidence correctness are different endpoints. A paper's assertion that reasoning caused a gain is not accepted as a causal result when data, loss, filtering, decoding or context also changed.

Two corrections to the earlier literature register matter:

1. PrimeVul's 68.26 → 3.09 F1 example is **StarCoder2**, not CodeLlama-7B. It compares BigVul-trained evaluation on BigVul versus PrimeVul; PrimeVul-trained StarCoder2 reaches 18.05 in that table. It is not a clean intervention on label quality alone.
2. VulnLLM-R's successful recipe uses **distillation SFT and summary-based SFT**. DPO and online RL are reported failed alternatives. It must not be cited as evidence that preference optimization was part of its successful recipe.

## Required primary research

### R1 — PrimeVul: benchmark integrity before model sophistication

Yangruibo Ding, Yanjun Fu, Omniyyah Ibrahim, Chawin Sitawarin, Xinyun Chen, Basel Alomair, David Wagner, Baishakhi Ray and Yizheng Chen. First release 27 March 2024; inspected v2, 10 July 2024; author repository records ICSE 2025 acceptance. [Paper](https://arxiv.org/html/2403.18624v2), [artifact](https://github.com/DLVulDet/PrimeVul).

Sections II–V separate commit-label errors, duplication, chronological leakage and practical metrics. One-function-change/NVD-linked labeling, whitespace-normalized deduplication and commit-grouped chronological 80/10/10 splits produce C/C++ data. VD-S measures FNR at FPR ≤0.5%; pair evaluation requires both predictions correct. Table IV supports the corrected StarCoder2 comparison above. Class weighting and contrastive-learning experiments do not close the gap.

**Implication:** preserve advisory/commit/pair grouping, ordinary negatives and operating-point evaluation. **Counterargument:** manual accuracy estimates use small samples, benign labels remain assumptions, and several benchmark properties change together. Neither its label-error percentages nor C/C++ results estimate Garden label quality. Repository MIT is visible; underlying sampled-code rights are separate.

### R2 — VulnLLM-R: filtered concise supervision, with important failed alternatives

Yuzhou Nie, Hongwei Li, Chengquan Guo, Ruizhe Jiang, Zhun Wang, Bo Li, Dawn Song and Wenbo Guo. Preprint v1, 8 December 2025; no later accepted venue established. [Paper](https://arxiv.org/html/2512.07533v1), [repository](https://github.com/ucsb-mlsec/VulnLLM-R).

Sections 3–5 use Qwen2.5-7B-Instruct, DeepSeek-R1/QwQ teachers, answer filtering, CWE-specific correction and summary SFT. Selected Python/C/C++ training and Java evaluation combine filtered synthetic/real benchmarks. Baselines include foundation/teachers, commercial models, CodeQL/Infer, LLMxCPG and Vul-RAG. Ablations separate teacher mixing, filtering and summaries; inference also changes. Appendix E reports Python/C/Java F1 **.723/.737/.870**, versus **.601/.631/.607** for DPO. Online RL increases false negatives; additional sampling does not consistently help. Project-level results additionally use retrieval and agentic training.

**Implication:** concise, reviewed semantic targets are plausible; long free-form reasoning and RL are not prerequisites. **Counterargument:** correct final answers do not certify every intermediate claim; benchmark filtering, oracle patch/stack information and bundled interventions limit transfer. No JS/TS/Go evidence. MIT software is visible; upstream data and weight permissions need separate verification. The repository warns cloning can fetch LFS data automatically; no clone was performed.

### R3 — R2Vul: a positive preference-learning result, not an automatic review procedure

Martin Weyssow, Chengran Yang, Junkai Chen, Ratnadira Widyasari, Ting Zhang, Huihui Huang, Huu Hung Nguyen, Yan Naing Tun, Tan Bui, Yikun Li, Ang Han Wei, Frank Liauw, Eng Lieh Ouh, Lwin Khin Shar and David Lo. Preprint first 7 April 2025; inspected **v2, 7 August 2025**. [Paper](https://arxiv.org/html/2504.04699v2), [repository](https://github.com/martin-wey/R2Vul).

Sections 3–5: GPT-4o filters commit-derived labels; Qwen2.5-Coder-32B creates label-conditioned explanations and rejected explanations by label swapping; students use ORPO. Main split is random language-stratified 80/10/10, not repository-held-out. Table 1: 1.5B SFT macro-F1 **76.00**, ORPO **81.03**, three runs; do not merge this with Figure 2's distinct scaling results. Baselines include CLS/SFT/CoT, four static tools and commercial models. External Java positives exclude overlapping CVEs, but benign cases come from the original test split. Calibration scores rationale-heading likelihoods and still reports substantial FPR.

**Implication:** explicit security mechanisms can be useful targets. **Counterargument:** label-swapped prose is not independently verified reasoning; preferred explanations can still invent code, as Appendix A.6 demonstrates. Python/JS overlap helps relevance; TS/Go remain untested. MIT repository; data/model license scope unresolved. Its H100-80GB setup does not establish L40S feasibility.

### R4 — Vul-RAG: distinguish root cause from lexical similarity

Xueying Du, Geng Zheng, Kaixin Wang, Yi Zou, Yujia Wang, Wentai Deng, Jiayi Feng, Mingwei Liu, Bihuan Chen, Xin Peng, Tao Ma and Yiling Lou. [TOSEM 35(10), article 312, published 16 September 2026](https://doi.org/10.1145/3797277). Full methods inspected in [author manuscript v3, 17 June 2025](https://arxiv.org/html/2406.11147v3); publisher metadata/body was search-index accessible, direct publisher opening failed.

Sections 4–5 extract functionality, causes and fixes from historical pairs, retrieve using BM25 plus reciprocal-rank fusion, then check causes/protection iteratively. PairVul has 586 Linux pairs; knowledge base uses separate pairs. Manuscript Table 4: GPT-4o pair accuracy **.32** versus **.05** code-RAG; Qwen **.26** versus **.09**. LLMAO and prompt baselines are also tested. These are version-specific absolute scores, not Garden improvement forecasts.

**Implication:** targets should describe the unsafe condition and relevant protection. **Counterargument:** a different valid guard may be mistaken for a missing fix; irrelevant retrieval can increase alerts. Pair non-overlap alone is weaker than advisory/repository/time separation. No inference-time retrieval is required for minimal v7. [Repository](https://github.com/KnowledgeRAG4LLMVulD/KnowledgeRAG4LLMVulD) declares MIT; Linux-derived sample rights are not established by that declaration.

### R5 — JITVul: context helps selectively; failures must remain failures

Alperen Yildiz, Sin G. Teo, Yiling Lou, Yebo Feng, Chong Wang and Dinil Mon Divakaran. ACL 2025, pp. 30848–30865. [Publication](https://aclanthology.org/2025.acl-long.1490/), [full paper](https://aclanthology.org/2025.acl-long.1490.pdf), [repository](https://github.com/alperen21/JitVul).

Sections 3–4 construct 879 introducing/fixing pairs across 91 CWEs, predominantly C. Introducing commits are approximated from function history. Plain prompts, top-five caller/callee dependency augmentation and ReAct are crossed with CoT/few-shot variants. Main GPT-4o results show inconsistent dependency gains; Appendix B/Table 4 gives DeepSeek-Coder-V2-16B vanilla pair accuracy **15.94% → 29.05%**, but F1 **60.04 → 46.41**. Small-model ReAct often fails parsing and defaults to benign.

**Implication:** track context sufficiency, complete-response validity, pair discrimination and recall/FPR separately. **Counterargument:** context availability and agent reliability are substantial prerequisites; P2's 14/64 coverage cannot be repaired by citing this result. No TS/Go evidence. Repository access was verified, but a repository/data license was not established; unknown is not a permissive license.

### R6 — LLM4Vuln: separate information from reasoning and evaluation

Yuqiang Sun, Daoyuan Wu, Yue Xue, Han Liu, Wei Ma, Lyuye Zhang, Yang Liu and Yingjiu Li. Technical report first January 2024; inspected v4, 7 June 2025. [Paper](https://arxiv.org/html/2401.16185v4).

Sections III–VI separate knowledge retrieval, code context, prompts and instruction following. UniVul has 147 vulnerable/147 non-vulnerable cases across Solidity, Java and C/C++; six models are evaluated in 3,528 controlled scenarios. GPT-4.1 summarizes knowledge and annotates results, including vulnerability-type agreement. Context includes callees and report-mentioned vulnerable functions; this is partly privileged benchmark information. Model/prompt/knowledge interactions prevent a universal context or CoT conclusion.

**Implication:** hold input information and evaluation contract fixed while changing target supervision; keep advisory knowledge distinct from visible-code evidence. **Counterargument:** model-based outcome annotation is another source of uncertainty, and information effects are not intrinsic reasoning effects. No direct four-language Garden validation. [Linked artifact](https://anonymous.4open.science/r/LLM4Vuln/) is available in the paper; current artifact/data licensing and full replication were not established. The arXiv distribution license is not an acquisition license for source examples.

### R7 — SecLLMHolmes: explanations and superficial robustness need separate checks

Saad Ullah, Mingji Han, Saurabh Pujar, Hammond Pearce, Ayse Coskun and Gianluca Stringhini. First 19 December 2023; inspected v3, 24 July 2024; arXiv records IEEE S&P 2024 acceptance. [Paper](https://arxiv.org/html/2312.12575v3), [status](https://arxiv.org/abs/2312.12575).

Section III and IV evaluate eight models, 228 C/Python scenarios, varied prompts/sampling and code transformations. Expert explanations are calibrated on 48 scenarios; one author writes the remaining 180. Automated reasoning evaluation combines lexical similarity, embedding similarity and GPT-4 agreement. Reported augmentation errors include **26% for PaLM2 and 17% for GPT-4** under the studied changes.

**Implication:** require explicit evidence spans and counterexamples involving ineffective guards; count abstention/format failures explicitly. **Counterargument:** textual agreement with a reference explanation is not proof of semantic correctness, and old-model results do not set Ornith's ceiling. Transformations must preserve actual program behavior before testing invariance. Artifact/data license was not independently established in this review; no material imported.

### R8 — Risse and Böhme: held-out transformations and patched twins

Niklas Risse and Marcel Böhme. *Uncovering the Limits of Machine Learning for Automatic Vulnerability Detection*, USENIX Security 2024, pp. 4247–4264. [Proceedings](https://www.usenix.org/conference/usenixsecurity24/presentation/risse), [full paper](https://www.usenix.org/system/files/usenixsecurity24-risse.pdf).

Section 3's two algorithms test six models on two datasets: train/test with the same versus different semantics-preserving transformations, and cross-evaluation between ordinary and vulnerable/patched data. Eleven transformations distinguish augmentation-specific robustness from generalization. Models can recover on the trained transformation yet fail on other transformations and patched twins.

**Implication:** preserve pair tests and reserve transformation families for evaluation rather than train and test on equivalent rewrites. **Counterargument:** the study's older models, C-oriented data and vulnerability-pair labeling limitations do not prove present-day semantic supervision will fail. PrimeVul separately questions some source benchmark labels; preserve that tension rather than treating every patch as an oracle. Publication is open access; artifact and individual sample licenses were not established here.

### R9 — SeCodePLT: executable evidence is stronger, but narrower, than an assertion

Yuzhou Nie, Zhun Wang, Yu Yang, Ruizhe Jiang, Yuheng Tang, Xander Davies, Yarin Gal, Bo Li, Wenbo Guo and Dawn Song. Earlier spelling **SecCodePLT**; inspected v2, 18 September 2025, titled *SeCodePLT: A Unified Benchmark for Evaluating the Security Risks and Capabilities of Code Agents*. [Paper](https://arxiv.org/html/2410.11096v2), [author repository](https://github.com/ucsb-mlsec/SeCodePLT).

Section 3 creates manually validated seeds with vulnerable/patched code and security/functionality tests; mutations are checked against both versions. More than 5.9k samples cover 44 CWEs in Python/C/C++/Java. Python seeds are manually constructed; C/C++ use ARVO context and Java uses sanitized Juliet cases. Certain properties use rule-based checks, so not every label is established by an exploit execution. Benchmark-quality comparisons include CyberSecEval; this is not a demonstration that Garden explanations improve detection.

**Implication:** record evidence strength and existing test receipts without equating a patch, prose review and execution. **Counterargument:** passing finite tests is not universal safety; mutation families can create shortcuts. No new mutation, execution, data acquisition or attack task follows from this citation. Repository/data licensing was not established from the inspected pages.

### R10 — The Data Problem: provenance and missing evidence are first-class fields

Yu Nong, Yao Du, Tianxiang Xu and Haipeng Cai. Preprint v1, 1 September 2026; manuscript says submitted to ACM, not accepted. [Canonical record](https://arxiv.org/abs/2609.01503), [readable copy of author PDF](https://borowiecki.dev/pdf/2609.01503). Canonical HTML/PDF retrieval failed; author names, date and abstract were independently returned from the indexed arXiv record. PDF identity was checked by its title/authors/arXiv header, not a byte-for-byte publisher comparison.

Sections 3, 5 and 7 describe 1,522 records with 111 purposively selected deep-coded papers, evidence-linked artifact/quality/consumption classifications and human review of LLM-assisted coding. Reported quality findings describe the anchor set, not unbiased population estimates: leakage is unaddressed in 49/90 applicable datasets. Different review depth, non-replayable historical LLM screening and missing independent coder reliability limit inference.

**Implication:** make provenance, review status, context sufficiency and validation type explicit. **Counterargument:** this synthesis does not experimentally show that a specific target schema improves a detector. Record availability is not rights approval. Corpus/software licensing was not independently verified; no corpus was obtained.

## Additional 2026 evidence and contrary results

| Source and verified access | Evidence relevant to v7 | Consequence and limit |
|---|---|---|
| **Revisiting Vul-RAG**, Sabrina Kaniewski, Fabian Schmidt, Tobias Heer; [author artifact](https://github.com/hs-esslingen-it-security/revisiting-Vul-RAG), AI&CCPS/ARES 2026 according to authors; [arXiv 2606.04739](https://arxiv.org/abs/2606.04739). Repository and full-text literature-index method excerpts inspected; canonical full paper did not open. | Local replication holds the knowledge base fixed and varies detection/retrieval models. Authors reproduce Qwen2.5-Coder but not DeepSeek-Coder-V2 results; highest reported pair accuracy .29. Larger/newer models do not substantially improve this system. MIT repository. | Strong counterweight to automatic model replacement or RAG expansion. It tests a particular pipeline, not the general value of more capable foundations. Exact reproduction was not performed. |
| **ManBo**, Jinyao Guo et al. (15 authors listed in [ACL record](https://aclanthology.org/2026.findings-emnlp.82/)); Findings EMNLP, 24–29 October 2026; [full paper](https://aclanthology.org/2026.findings-emnlp.82.pdf), formalization/construction/task methodology inspected. | 205 vulnerable/164 fixed cases from 74 C/C++ projects; formalized typestate slices, two independent annotations and adjudication. Explainable detection supplies the final operation and relevant functions; context retrieval is a separate task. Only null dereference, leak and use-after-free are covered. | Borrow operation/flow evidence and independent review, but do not transplant memory-state ontology to all Python/JS/TS/Go weaknesses. Its privileged explainable-detection setting is not autonomous Garden inference. [Repository](https://github.com/jinyaoguo/ManBo) license not established. |
| **To Think or Not to Think: Evaluating LLM Reasoning and Agents in Vulnerability Detection**, Hua Beng Tan, Ratnadira Widyasari, Merve Astekin, Arda Goknil, Hasan Sözer, Yan Naing Tun, Erik Johannes Husom, Lwin Khin Shar, Lingxiao Jiang; [ASE 2026, DOI 10.1145/3832783.3837521](https://doi.org/10.1145/3832783.3837521), 7 October 2026. Publisher metadata/abstract indexed; full methods unavailable here. | Factor-separated PrimeVul-pair comparison reports thinking improves F1 mainly through recall; a dual-agent condition flags 88.2% of functions. Explanation gains do not distinguish correct from incorrect predictions; energy rises 2.7–4.4×. | Preliminary corroboration only, with full-method verification explicitly outstanding. Do not select architecture or budget from the abstract. It reinforces the need to measure alert burden, evidence correctness and equal-call controls separately. Artifact/data licenses unknown. |

Recentness alone is not evidence quality. The 2026 additions strengthen controls and uncertainty handling; they do not justify source acquisition, larger-model downloads or removing existing release gates.

## Minimal design requirements and source-to-design traceability

The following are **project design inferences**, not claims that a publication tested this exact schema.

| ID | Minimal requirement | Research basis | Concrete falsifier or blocker |
|---|---|---|---|
| V7-D1 | Preserve v6 source, labels, splits and rights receipts; attach immutable case/input hashes and a versioned sidecar. Retain original and proposed decisions separately. | R1, R10 | A proposal silently changes a source label, pair split, approval or input bytes. |
| V7-D2 | Separate observable behavior, required attacker control/preconditions, unsafe operation or state transition, path, guard and outcome. Every positive factual assertion points to exact visible evidence. Use explicit unknown/not-applicable statuses. | R2–R4, R7, ManBo | A rationale depends on an unavailable helper, caller, configuration or advisory fact but is approved as visible-code-grounded. |
| V7-D3 | Interpret corrected negatives as evidence about the named mechanism, not universal program safety. Keep ordinary benign cases, corrected twins and abstentions separate in counts and evaluation. | R1–R3, R8 | Model flags both twins; improvements exist only on post-fix artifacts; unavailable context is relabeled benign. |
| V7-D4 | Place the decision before semantic fields. Never prepend ground-truth regions, a sibling patch, advisory title or label-derived rationale at ordinary inference. | R1, R4–R7; local P1 | A gain requires privileged target material at inference or disappears after label-bearing material is excluded. |
| V7-D5 | Review proposals against code, independently of model predictions. Record reviewer type, evidence, disagreements and adjudication. AI agreement is proposal review, not independent human certification. | R3, R7, R9, R10, ManBo | Independent review rejects material causal claims or no qualified reviewer is available. |
| V7-D6 | Bound semantic target length and normalize decision and auxiliary losses separately. Log per-component token counts, coefficients and losses. | Local token-loss audit; R2 supports brevity but does not establish this objective | Adding an auxiliary field changes the nominal decision coefficient or gains are matched by the objective-only control. |
| V7-D7 | Freeze group-aware splits and controls before outcomes; retain all scheduled cases and explicit noncoverage. Preserve evaluation-only cases and avoid mining historical dev errors into training. | R1, R5, R8 | Gain disappears on held-out groups/transformations or excluded cases explain the result. |
| V7-D8 | Score decisions, evidence validity, unsupported claims and output completeness separately; report generated outputs and likelihood scores separately. | R3, R5–R7, ManBo | Better prose/format without better decision discrimination, or plausible prose supports incorrect conclusions. |

**Semantics are not established by schema validity.** A parser can check hashes, coordinates, required fields and token budgets. It cannot certify attacker control, reachability, guard effectiveness, exploitability or absence of other vulnerabilities. The sidecar must not convert those unknowns into approved supervision by default.

A good initial semantic target is short enough to inspect: what value or state matters, where it is used, which condition makes that use unsafe, which visible guard does or does not prevent it, and which critical fact remains unavailable. CWE is optional metadata, not a substitute for these facts. Framework semantics and implicit guarantees require an evidence status distinct from a literal code span.

## Objective and smallest informative future experiment

The historical weighted token mean changes the decision coefficient when auxiliary token count changes. A coefficient receipt does not measure a gradient norm, but the confound is deterministic and should be removed before attributing results to semantics.

Proposed per-example form:

`L_i = lambda_dec * mean(CE over decision tokens) + lambda_aux * mean(per-field mean CE over eligible auxiliary fields)`.

Proposed shared coefficients are `lambda_dec = 0.2`, `lambda_aux = 0.8`, configurable only through a frozen experimental specification. Define disjoint masks, tokenizer boundaries, required format-token treatment, absent-field behavior and field weights before training. Average examples explicitly; do not silently reweight long targets through batch token aggregation. No missing field may renormalize the decision coefficient. Log unweighted component/field means and fixed coefficients. Keep prompt/source tokens masked. These coefficients are a project proposal, not a published optimum. This design does not assert independent gradients or guarantee that auxiliary learning helps.

Only after reviewed targets and a separate training/GPU decision, the smallest useful comparison is:

1. **Unchanged E2 reference:** original full-cohort step 200, original calibration and inference contract. This is the deployment anchor, not a matched retraining control.
2. **Matched normalized original-evidence control:** same approved reviewed training cohort, initialization, input, optimizer schedule and compute envelope as the semantic arm; original evidence targets under the shared field-normalized objective and existing required contract.
3. **Matched normalized semantic-evidence arm:** identical setup and objective coefficients, replacing original evidence with reviewed code-grounded semantic evidence in the same decision-first contract.

This is not a decision-only versus additional-task comparison. If the two arms also differ in decision placement, required format or auxiliary task inventory, the comparison is not interpretable: make those identical. A later 2×2 legacy/normalized-objective by original/semantic-evidence ablation may isolate normalization if needed; it is not part of the minimal first stage. Never claim the whole v7 gain is semantic from E2-versus-v7 alone.

Predeclare one primary decision endpoint, original calibration versus separately fitted validation-only calibration, pair ordering versus both-correct pair accuracy, ordinary/post-fix FPR, abstention coverage, invalid responses and paired/group-aware intervals. Existing historical development use remains disclosed. Review semantic accuracy blinded to arm and correctness where practical; an LLM preference score is supplementary.

**Stop/negative interpretations:** no semantic gain over the matched normalized control rejects the tested supervision intervention; better evidence with unchanged decisions supports an explanation improvement only; higher recall with matching FPR growth is a tradeoff; a gain confined to reviewed easy cases is a selection effect until coverage is assessed. No automatic sweep, new data or foundation change follows. The existing G1/release criteria remain untouched; new numerical v7 advancement gates belong in a frozen protocol, not retrofitted from these publications.

## Foundation and single-L40S feasibility

Vendor cards checked on the research date. These are declared model licenses and architecture specifications, not legal clearance for every upstream training sample. Weight-memory estimates are arithmetic at two bytes/parameter in decimal GB, **not measured peak VRAM**. Activations, cache, optimizer state, adapters, kernels and non-text components add memory.

| Candidate | Verified identity and license | Role and feasibility judgment |
|---|---|---|
| [Ornith-1.5-9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B/raw/main/README.md) | Vendor declares MIT, dense 9B; existing project pin `489cb97981b8654bcfcf30ce1f94ed1b62e07b53`. Project evidence already establishes the operating backend and E2 adapter. | **Keep first.** Roughly 18GB BF16 weights; existing measured configuration is stronger evidence than a generic estimate. Do not change backend, kernels, precision or revision while testing supervision. Current model card claims are not a security benchmark. |
| [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/raw/main/README.md) | Apache-2.0; 7.61B, dense GQA transformer; configured 32,768 context, 131,072 with documented extension. | Preferred **separately authorized fallback**, about 15.22GB BF16 weights. Coding-specific architectural counterpoint; no demonstrated Garden advantage. Requires its own pinned tokenizer/template/label-boundary and LoRA checks. |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/raw/main/README.md) | Apache-2.0; 9B language model, hybrid DeltaNet/attention, native 262,144 context; card includes a vision encoder. The 9B layout is not established as MoE by the generic family introduction. | Same-family control for Ornith post-training if later needed; approximately 18GB language weights plus other components. Actual loaded submodel and runtime must be verified. Large advertised context does not create missing authorized context. |
| [Qwen2.5-Coder-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct/raw/main/README.md) | Apache-2.0; 14.7B, dense GQA, same configured/extended context distinction. | About 29.4GB BF16 weights. Batch-one bounded inference may fit 48GB, but peak memory and training are unmeasured. Defer until a cheaper fallback comparison is informative. |

A dense 32B model needs approximately 64GB for BF16 weights alone; it is not a matched single-48GB-GPU BF16 candidate. Quantizing only the alternative confounds model and precision effects. No acquisition or GPU run is authorized by this table.

CPU-side preparation can validate the sidecar, reviews, target masks and deterministic objective coefficients without loading a model. Future training feasibility must be estimated from the **actual accepted target-token distribution** and an approved short memory/throughput smoke, including backward pass and optimizer allocation. LoRA parameter count alone does not establish peak-memory fit. R2Vul's H100 and VulnLLM-R's long-context recipe are not cost estimates for this project.

If a fallback is later authorized, compare one alternative with Ornith foundation and adapted E2 using identical visible information, precision, output budget and outcome-independent selection. E2 is adapted; foundation-versus-E2 is not a pure foundation comparison. Verify complete label-string tokenization and score normalization per model; do not reuse Ornith decision token IDs or compare uncalibrated probability magnitudes across models. A coding leaderboard win is insufficient to replace the reference.

## Rights and unresolved verification

No paper, repository or model-card observation changes Garden's approvals. MIT/Apache declarations above are scoped to the inspected artifact; upstream examples, model weights, generated teacher outputs and source repositories may have separate terms. Unknown licensing is an acquisition blocker, not proof of incompatibility. Public readability is not permission to copy data into Garden.

Outstanding verification is explicit: publisher-version full-method comparison for Vul-RAG; canonical-byte verification for the mirrored Data Problem PDF; full methods for the ASE 2026 thinking/agent study; independent replication and current artifact/data-license review where marked unknown. None blocks the minimal local engineering conclusions, which rest on multiple fully accessible primary methods plus the existing local loss/context evidence. None is silently promoted to a measured v7 benefit.
