# Local inference with Quantum Sentinel Alpha

The reference implementation uses Transformers and the native Qwen3.5 text architecture. It requires a verified BF16 artifact and a checkout of the exact reviewed evaluator code commit named by the approved evaluation receipt/report. The manifest's `export_code_commit` identifies the original immutable export, not the corrected inference implementation. The following commands are staged for that artifact. The real 9B BF16 fresh-load report must be completed before the instructions are represented as tested on released weights.

On Linux with Python 3.11 or newer install a PyTorch build for your hardware, then install the project inference dependencies from the pinned checkout.

```bash
python -m pip install -e '.[model]' 'transformers==5.24.1'
```

For a Hub release, use the exact 40-character revision published in the verified release record. Choose a new destination. The Hub's local-download metadata is moved outside the model directory so the artifact verifier sees precisely the package contents.

```bash
mkdir "${MODEL_DIR:?}"
hf download rappidai-research/quantum-sentinel-alpha \
  --revision "${QSA_HF_REVISION:?}" --exclude .gitattributes --local-dir "$MODEL_DIR"
if [ -d "$MODEL_DIR/.cache" ]; then
  qsa_download_metadata="$(mktemp -d)"
  mv "$MODEL_DIR/.cache" "$qsa_download_metadata/"
fi
```

```bash
(cd "$MODEL_DIR" && sha256sum --check SHA256SUMS)
cat > owned_example.py <<'PY'
def total(values):
    return sum(values)
PY
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m sentinel.alpha_release infer \
  --model "$MODEL_DIR" --device cpu --language python --file owned_example.py
```

Use a BF16-capable CUDA device with `--device cuda:0` for the GPU path. The historical training limit was 4,096 tokens and the reference inference CLI bounds the rendered excerpt and context to that size. The published qualification report must establish supported hardware and measured memory use. For hardware planning, the serialized weights alone occupy approximately 18 GB.

The CLI defaults to the exact calibrated policy bound to the release. The `--greedy` flag bypasses that decision-position adjustment. With generic Transformers loading, set `enable_thinking=False` when rendering the chat template, use greedy decoding, and explicitly set EOS to `[248046]` and PAD to `248044` to match the historical reference stop policy. The immutable export stores `[248046, 248044]`; the reference CLI validates that native value and then normalizes its runtime copy, without modifying files. Generic decoding with the unmodified EOS list is not the reference comparison. This generic procedure omits the calibrated bias. A generic model load alone does not reproduce the reference evaluation.

The CLI emits a single JSON object. A valid decision is `finding`, `no_finding`, or `abstain`. Findings add a CWE, one-based `start_line` and `end_line`, and brief `evidence`. The other decisions include an evidence string. The strict interface returns `invalid` and exit status 2 when generation fails the contract. Inspect outputs and changes manually. The example code is supplied for exercising the interface, and no model output is asserted for it here.
