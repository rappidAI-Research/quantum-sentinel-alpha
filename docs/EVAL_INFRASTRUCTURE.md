# Evaluation infrastructure: inference cache, checkpoints, progress, budgets, preflight

Date: 2026-12-01. This is an infrastructure update, not a research milestone:
- no model was trained, no foundation weight or adapter was changed;
- no label, threshold, dataset or X2′ hypothesis was changed;
- no final test or holdout was read.

**Validation status, stated up front:**
- Done:
  - every change is covered by tests that run on CPU (§ 7);
  - the inference cache is verified on the real transformers Qwen3.5 code path with a tiny random model.
- Not done:
  - **No GPU test has been run for this change.**
  - Cache equivalence in bfloat16 with the flash-linear-attention / causal-conv1d kernels on the pinned 9B foundation is still open.
  - So is throughput with the permanent implementation.
  - Both are bounded commands in `docs/GPU_RUNBOOK.md` § 19 and must pass before X2′ restarts.

## 1. Root cause of the slow X2′ run, and the permanent fix

**Root cause.**
- The pinned foundation `ornith-ai/Ornith-1.5-9B@489cb97…` ships `text_config.use_cache = false`, a training setting. Its generation config inherits it.
- `HFBackend` copied that generation config, so `model.generate` decoded **without a cache**: every new token re-encoded the whole prompt and reply.
- For Qwen3.5 this also means every step ran the chunked (prefill) Gated-DeltaNet and convolution kernels over the full sequence, instead of the recurrent single-token kernels.
- The cost grows with the reply length. That is why the long thinking replies of X2′ ran for more than 20 hours.

**Measured by the owner on the AWS instance** (4 cases, existing protocol, process-local patch):

| | Without cache | With cache |
| --- | --- | --- |
| Generated tokens | 3,106 | 3,508 |
| Decoding throughput | 5.60 tok/s | 24.66 tok/s (**4.4×**) |
| Evaluation time | 554.68 s | 142.27 s |
| Mean case latency | 138.67 s | 35.57 s |
| Peak allocated VRAM | 17.04 GiB | 17.04 GiB |

The token counts differ, so the two runs did not produce the same replies. The per-token throughput is the comparable number. Identical aggregate accuracy on 4 cases does not establish equivalence; § 6 does that.

**Permanent implementation** (`sentinel/eval/backends.py`):
- `configure_inference_cache` sets `use_cache` on the **generation config only**:
  - the model config is left as loaded, so training (gradient checkpointing) and teacher-forced scoring are unaffected;
  - the teacher-forced paths additionally pass `use_cache=False` explicitly.
- Nested configs are handled: `config.get_text_config(decoder=True)`, and PEFT models through `get_base_model()`.
- No cache class is forced. With `cache_implementation` unset, transformers builds the model's own cache: for Qwen3.5 a `DynamicCache` with `DynamicLayer` key/value layers for full attention and `LinearAttentionLayer` recurrent state for Gated DeltaNet (verified in `tests/test_inference_cache.py`).
- `--kv-cache {auto,on,off}` (run_model, preflight; `RuntimeSettings.kv_cache`):
  - `auto` (default): the model's cache when the model supports one;
  - `on`: the same, but an unsupported model is an actionable error;
  - `off`: no cache. This is the slow exact reference, and what artifacts made before this change used.
- **Effective behaviour is verified, not assumed.**
  - The first generation of a run carries a forward pre-hook that records what the decoding steps received.
  - With a working cache every step after the prefill gets exactly one token and the cache object.
  - If the configured and the observed behaviour differ, the run stops with `UnsupportedCacheConfiguration`.
- **Provenance:** `runtime.inference_cache` in the run artifact records:
  - `requested` and `enabled`;
  - the model's own `use_cache`;
  - `cache_implementation`;
  - `observed`: forward calls, prefill tokens, step input lengths, cache class and layer classes.
- `runtime.kernel_implementations` records which implementation transformers resolved for each Gated-DeltaNet / causal-conv1d hook: `fla…` / `causal_conv1d…`, or the `transformers…` PyTorch reference.
- `runtime.package_versions` records torch, transformers, peft, accelerate, bitsandbytes, triton, flash-linear-attention and causal-conv1d.
- **Isolation:** every `generate` call builds a new cache (nothing is passed in), so no state crosses cases (tested: case A, then B, then A again gives the same A).
- Revision verification, adapter-weight verification and the LoRA path are unchanged.

**Kernels.**
- transformers 5.24 resolves flash-linear-attention (`fla`) and `causal_conv1d` when it imports. Otherwise it uses its PyTorch reference implementation, and warns.
- The instance has flash-linear-attention 0.6.0 and causal-conv1d 1.7.0 installed and import-tested by the owner.
- Nothing here installs or upgrades them. The preflight records whether they were actually resolved.

## 2. Checkpoints and resume

`run_model` checkpoints by default into `<output>.checkpoint/` (`sentinel/eval/checkpoint.py`):

| File | Content | Write |
| --- | --- | --- |
| `manifest.json` | Fingerprint, git commit, execution environment | Atomic (temporary file, fsync, rename) |
| `cases.jsonl` | One line per **completed** case: position, case id, the record the scorer needs, SHA-256 of the record | Appended, flushed and fsynced before the next case starts |
| `sessions.jsonl` | One line per process: start, model load time, cases, tokens, generation time, peak VRAM, why it stopped | Appended |
| `progress.json` | The live progress snapshot (§ 4) | Atomic |

**Resume.** Rerunning the same command loads the completed cases and generates only the rest, in the original order. The final artifact is built from all cases exactly as before; the same scorer and schema validation apply. Added to the artifact:
- an `execution` block: the fingerprint, environment, sessions, `resumed_cases` and `resumed_across_code_commits`;
- the efficiency block now sums all sessions: generation time, tokens and load time, with the maximum peak VRAM.

**Compatibility fingerprint.** A checkpoint is used only if all of these are identical:
- model id and revision;
- adapter weights and config hashes;
- case-set SHA-256 and count;
- prompt version and hash, parser and scorer versions;
- the generation settings (including the seed protocol);
- the runtime settings (device, dtype, quantization, **kv_cache**);
- calibration, coding suite;
- package versions;
- checkpoint, artifact and execution-protocol versions.

After the model loads, the environment must also match:
- the verified revision (proven from the files), the loaded dtype and the adapter verification;
- the GPU name and CUDA version;
- the resolved kernel implementations and the effective cache.

So the cases of a session whose model verification failed are never reused by a session whose verification passed. Any difference is refused with the list of differences (exit 4).

**Git commit.**
- Every session appends its git commit and dirty flag to the manifest's `code_states` BEFORE it generates anything. A session that is killed still counts.
- A checkpoint started at another commit is refused, unless `--allow-code-change-on-resume` is given. In that case the artifact records it and is **not reportable**.
- Cases generated by a session with uncommitted (or unknown) code also keep the final artifact **not reportable**, even if the tree is clean when the run is resumed.

**Damage.** Exactly one kind of damage is repaired: a last line cut off by a crash or power loss. It is dropped and that case is generated again. Everything else refuses the checkpoint; it is moved aside by the operator, never repaired silently:
- a damaged line before the last;
- a duplicate case id;
- a case outside the case set or at the wrong position;
- a hash mismatch;
- a directory without a manifest.

**Completion.**
- The artifact is written atomically, then the checkpoint is removed (`--keep-checkpoint` keeps it).
- **An incomplete run never produces an artifact**, so it can never be selected, compared or reported.
- `run_model` exits with **75** ("run the same command again to resume").

**Existing outputs.**
- An `--output` is skipped (exit 0, nothing generated) only if all of these hold:
  - its fingerprint is exactly this one;
  - every one of its sessions ran the current, committed code;
  - the working tree is clean now;
  - it was made on this GPU.
- So rerunning an experiment after a code update never mixes finished variants of the old code with new ones. `dso1_audit runs` also refuses runs whose code, GPU, kernels or packages differ.
- An artifact with another fingerprint, or one written before this change, is refused (exit 4) and left untouched. Move it to a history folder, or pass `--replace-existing`.

## 3. Reproducibility of sampled runs

- Sampled decoding now reseeds torch (CPU and every GPU) **before each case** with a seed derived from `(generation.seed, case_id)`: seed protocol `per-case-v1`, recorded as `generation.seed_protocol`.
- A resumed run therefore draws for each case exactly the random numbers an uninterrupted run would, independent of order, interruptions and earlier cases.
- Greedy runs record no seed protocol, so their generation record is unchanged.
- A coding-regression suite of a sampled run is reseeded with its own seed before it starts. Its answers do not depend on whether the security cases were generated or restored.

**Limitations:**
- Bit-identical sampled tokens also need bit-identical logits.
- On the GPU, kernels may be nondeterministic. Cached and uncached decoding also use different Gated-DeltaNet kernels (recurrent vs chunked) in bfloat16.
- A tiny logit difference can therefore change a sampled token, and the rest of that reply. Per-case seeding confines such a change to that one case.
- Runs with and without the cache are different environments: they are never mixed (§ 2, § 8).

## 4. Live progress

`--progress auto|tty|lines|off` (default `auto`):
- **`tty`**: a block redrawn in place in an interactive terminal.
- **`lines`**: tmux logs, `nohup`, pipes. One compact line per finished case, plus a heartbeat line every `--heartbeat-seconds` (default 60) while a long reply is still generating.

Example `tty` block:

```
Quantum Sentinel | DSO1 X2' (train)
Foundation | B: thinking / sampled

Progress: 47/200 (23.5%), 12 resumed
Elapsed: 00:28:14
Throughput: 25.8 tok/s (last case 24.9 tok/s)
Mean latency: 34.2 s
Generated tokens: 41,220
Invalid responses: 1
Estimated remaining: 01:32:10 (95 % range 01:20:02-01:44:18)
Cost: USD 0.88 so far, about USD 2.86 to finish
Checkpoint: saved (47 cases)
Current case 48/200: 1,203 tokens, 00:00:52
```

How the numbers are made:
- **Estimated remaining** uses this session's mean case latency. From three cases on, it also shows a 95 % interval of that mean. Thinking replies vary widely in length, so it is an estimate, not a promise.
- **Cost** uses `--gpu-hourly-usd`.
- The heartbeat counts tokens. It never shows text: no model output, reasoning or code is printed.
- `progress.json` in the checkpoint holds the same numbers for monitoring from another shell.

## 5. Interruption and budgets

- **Ctrl+C once:** stop after the current case. Nothing is lost.
- **Ctrl+C twice, or SIGTERM** (`kill`, instance shutdown): the current generation ends at the next token through a stopping criterion. That one partial case is discarded and generated again on resume.
- **Budgets for one invocation**, checked between cases:
  - `--max-wall-hours H`: the run also stops early when the mean case would overrun the limit;
  - `--max-generated-tokens N`.
- A budget stop is an ordinary resumable stop (exit 75).
- **A run with a coding-regression suite** stays under the same signals and budgets until the suite ends:
  - the budgets are checked before every coding task;
  - coding tokens count toward `--max-generated-tokens`;
  - a stop there or SIGTERM discards the coding answers (they are not checkpointed and a partial one is never scored);
  - on resume every security case is restored and the coding regression runs again in full, with the same seed.
- The token budget of a reply (`--max-new-tokens`, 4,096 for X2′ thinking) is never reduced to save time.

## 6. Performance preflight and cache equivalence

`python -m sentinel.eval.preflight` (`sentinel/eval/preflight.py`) is bounded and runs only on the first `--case-limit` cases of an authorized case file. It refuses final-test and holdout files and writes no run artifact. Its report says `"scientific_evaluation": false`.

**`perf` records:**
- CUDA, the GPU, capability, total and free memory;
- package versions, and whether `fla` and `causal_conv1d` import;
- the resolved kernel implementations;
- CPU/disk offloading;
- the verified revision;
- model load and warm-up time, separately;
- per case: latency, prompt and generated tokens, tok/s, stop on end-of-turn, hitting the token budget, invalid replies;
- the effective cache;
- peak VRAM.

It estimates the full run in three ways:
- the mean;
- the range from the fastest and slowest preflight case;
- a worst case in which every case uses the whole token budget at the measured speed;

and the cost. It flags problems: reference kernels, offloading, cache not used, invalid or truncated replies.

**`cache-equivalence`** generates the same cases greedily with and without the cache and compares:
- the step logits (tolerance per dtype: 0.5 in bfloat16, 1e-3 in float32);
- the tokens;
- the parsed decision, CWE and lines, the validity and the stop behaviour.

A divergence is a *near-tie* only if all three hold:
- every step logit up to the split is within the tolerance;
- at the split, the two tokens the runs actually chose are within the tolerance of each other in both runs.

Anything else is *material*, including identical tokens whose logits differ beyond the tolerance. Material differences must be investigated before cached results are trusted.

## 7. What was validated, and where

| Check | Status | Where |
| --- | --- | --- |
| Cache configuration: generation only, model config unchanged, `auto`/`on`/`off`, unsupported model error | Passed, CPU | `tests/test_inference_cache.py` |
| Hybrid Qwen3.5 cache actually used (incremental steps; `DynamicLayer` + `LinearAttentionLayer`) | Passed, CPU, tiny Qwen3.5 | same |
| Cached vs uncached greedy decoding: identical text, tokens and stop flag | Passed, CPU, float32, PyTorch reference kernels | same |
| Step logits of cached decoding vs one full forward pass: within 1e-4 | Passed, CPU, float32 | same |
| No state leaks between cases | Passed, CPU | same |
| Per-case seeding: the same samples in any order and in a new backend | Passed, CPU | same |
| Abort at the next token; heartbeat counts only; budget vs stop-token flag | Passed, CPU | same |
| Teacher-forced scoring and the bias prefix never build a cache | Passed, CPU | same |
| Checkpoint, resume, cut-off line, corruption, duplicates, incompatible settings, environment or code, budgets, signals, exit codes, existing artifacts | Passed, CPU, scripted backend | `tests/test_eval_execution.py` |
| Progress (lines, tty, ETA, cost, snapshot; no output text) | Passed, CPU | same |
| Preflight tooling, estimate, cache comparison | Passed, CPU, tiny model | `tests/test_preflight.py` |
| X2′ script: pre-registered settings, variant order, report only after all variants, legacy move, no test sets | Passed, dry runs | `tests/test_dso1_phase1.py` |
| Generated-run comparison refuses mixed or unrecorded environments | Passed | same |
| **bfloat16 + fla / causal-conv1d kernels on the 9B foundation: cache equivalence** | **Not run: GPU required** | runbook § 19 step 2 |
| **Throughput and runtime estimate with the permanent implementation** | **Not run: GPU required** | runbook § 19 step 2 |

The tiny-model tests exercise the implementation (transformers' Qwen3.5 code with PyTorch reference kernels). They say nothing about bfloat16, the GPU kernels or the foundation's behaviour.

## 8. Batching and other optimizations: assessment

**Batched generation** (several cases in one `generate`, left-padded).
- On the tiny Qwen3.5 model, left-padded batched greedy decoding gave exactly the sequential tokens. Padding is masked correctly for the hybrid layers in transformers 5.24 (CPU, float32).
- It is **not enabled**, for three reasons:
  1. X2′ B and C are sampled: one batch shares one random stream, so per-case seeding (§ 3) and resume reproducibility would be lost.
  2. Thinking replies differ in length by thousands of tokens, so a static batch waits for its longest member. Only continuous batching avoids that.
  3. Batch shapes change the GPU kernels' floating-point results, which needs its own equivalence validation.
- The sequential path stays the only path. Batched greedy decoding could later speed up non-thinking greedy runs; it should then be validated with `cache-equivalence`-style checks against the sequential path.

**Alternative inference servers** (e.g. vLLM with continuous batching). They would likely give the largest further speed-up, but they are a large new dependency with their own Qwen3.5 hybrid-cache and sampling implementations. That means different numerics and different random streams, so not the same evaluation. They are not added without a dedicated validation milestone.

**Smaller items.**
- One `torch.cuda.synchronize` per case, and tokenization of one prompt per case: negligible against seconds of decoding.
- Reusing one loaded model across variants would save one load (about 1–2 min) per variant, against hours of decoding. Not worth coupling the variants' processes and checkpoints.

## 9. X2′ under the new infrastructure

The pre-registered design is unchanged: foundation only; 100 train pairs (200 cases) and all 58 validation pairs (116 cases); case-selection seed 1234; revision `489cb97…`; sampling T 0.6 / top-p 0.95 / top-k 20; thinking budget 4,096; the non-thinking protocol. The variants:
- A: non-thinking greedy;
- B: thinking sampled;
- C: non-thinking sampled.

The comparisons are B − A, C − A and **B − C**.

**The earlier greedy result A is not combined with new runs.**
- It was generated without the inference cache, before kernel and cache provenance was recorded.
- Cached and uncached decoding use different Gated-DeltaNet kernels in bfloat16, so the same greedy protocol can give different replies, and the old artifact cannot show which environment it came from.
- `scripts/dso1_gpu.sh x2-legacy` moves such artifacts into `runs/eval/dso1/x2/legacy-<time>/` with a note; they are kept, not deleted.
- A is generated again in the new environment, about 0.5 h, so that A, B and C come from one environment.
- `dso1_audit runs` refuses to compare runs whose recorded environment differs, or that have none.
  - The code part of that environment is the set of distinct commit/dirty states of a run's sessions.
  - A variant resumed at the same clean commit therefore compares with one that ran uninterrupted.
  - Another commit or a dirty session is still refused.

Further changes:
- **Variant order:** A and C run first (short), B last (long), each for both case sets. A stop or budget then leaves complete A and C runs rather than half of everything.
- **Reports** are written only after all six runs are complete.

## 10. Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Complete, or already complete with exactly these settings |
| 4 | Refused: incompatible or damaged checkpoint, or an existing artifact with other settings |
| 75 | Stopped before completion (Ctrl+C, SIGTERM, budget); run the same command again to resume |
| 1 / 2 / 3 | As before: problems found by the preflight, invalid arguments, sandbox unavailable |
