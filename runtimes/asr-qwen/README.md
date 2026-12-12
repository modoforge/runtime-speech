# modoforge-asr-qwen-runtime

Standalone Qwen GPU ASR + forced alignment runtime for the ModoForge
project. Hosts ``Qwen3-ASR`` and ``Qwen3-ForcedAligner`` behind a CLI
contract. Intentionally isolated from the main repo's `.venv` because
torch/CUDA wheels and the latest Transformers stack should not share dependency space with
the rest of the project.

## Highlights

- Pure CLI; no RPC, no HTTP, no hidden protocol.
- CUDA-only. No CPU fallback. No vLLM, no flash-attn by default.
- PyTorch 2.8 is installed against a matching official CUDA wheel index;
  ``pyproject.toml`` pins the release while the installer selects its CUDA
  build.
- Model assets live under
  `${MODOFORGE_MODELS_DIR:-${MODOFORGE_HOME:-~/.modoforge}/models}/asr`,
  shared with the other ASR-family runtimes, and survive runtime reinstalls.
- Pins native Qwen3-ASR support in [`transformers`](https://pypi.org/project/transformers/)
  `5.14.1` and uses `AutoModelForMultimodalLM` for transcription plus
  `AutoModelForTokenClassification` for forced alignment.

## Qwen3-ASR capabilities

### Baseline ASR (always available)

- **52 languages and dialects** for Qwen3-ASR-0.6B / 1.7B, including
  Chinese, English, Cantonese, 22 Chinese dialects, plus Arabic,
  German, French, Spanish, Portuguese, Indonesian, Italian, Korean,
  Russian, Thai, Vietnamese, Japanese, Turkish, Hindi, Malay, Dutch,
  Swedish, Danish, Finnish, Polish, Czech, Filipino, Persian, Greek,
  Hungarian, Macedonian and Romanian.
- **Automatic language identification** when `--language auto` (no
  language hint passed to the model).
- **Long-form transcription** in a single offline pass (set
  `--max-new-tokens` larger for very long audio, e.g. `1024` / `4096`).
- **Mixed acoustics**: robust under noise, background music, and
  challenging text patterns (numbers, code-switching, technical terms);
  also transcribes singing voice and song lyrics.
- **Two model sizes**: `Qwen/Qwen3-ASR-0.6B-hf` (accuracy/efficiency
  trade-off, ~2000× throughput at concurrency 128) and
  `Qwen/Qwen3-ASR-1.7B-hf` (state-of-the-art open-source ASR quality).

### Forced alignment (Qwen3-ForcedAligner-0.6B)

- **Word- or character-level timestamps** for arbitrary user-supplied
  text (text is preserved verbatim — never re-decoded).
- **11 languages**: Chinese, Cantonese, English, French, German,
  Italian, Japanese, Korean, Portuguese, Russian, Spanish.
- **Up to 5 minutes per request**, non-autoregressive (NAR) — reportedly
  more accurate than E2E forced-alignment baselines.
- **Two integration modes**:
  1. Standalone `align` subcommand (refines existing transcript JSON).
  2. Chained via `transcribe --enable-timestamps`, which transcribes and then
     runs the native Transformers aligner before returning one response.

### Advanced / unique features exposed by this runtime

- Pick the ASR model attention kernel with `transcribe --attn-implementation`.
- Increase the generation safety ceiling with `--max-new-tokens` for long audio.
- Chain ASR and word-level alignment with `--enable-timestamps`.
- Select mixed precision with `--compute-type` for transcription and alignment.
- Enforce CUDA execution; the runtime refuses CPU and MPS devices.

### Non-goals

- vLLM / `Qwen3ASRModel.LLM(...)` backend (and any plan for it).
- Streaming ASR (vLLM-only upstream; this runtime is offline).
- CPU / Apple Silicon / MPS execution.
- DashScope / cloud API mode.
- Whisper / FunASR / FireRed compatibility.
- Timestamp refine backend: the application Qwen ASR Provider does not expose
  word-timestamp retranscription; the Qwen aligner remains a strict forced
  aligner that never modifies input text.

## Supported providers

- `qwen` (ASR): `Qwen/Qwen3-ASR-0.6B-hf` and `Qwen/Qwen3-ASR-1.7B-hf`.
- `qwen-aligner` (alignment): `Qwen/Qwen3-ForcedAligner-0.6B-hf`.

## Provider/model preset parameters

This runtime has no voice, speaker, style or emotion presets. Its preset
surface is the Qwen model family, language set and GPU inference knobs.

The `qwen` provider accepts `auto`, canonical language subtags, or capitalized
upstream language names. Its controls are `--compute-type`, `--max-new-tokens`,
`--attn-implementation`, `--enable-timestamps`, `--aligner-model`, and
`--aligner-compute-type`.

The `qwen-aligner` provider supports `de`, `en`, `es`, `fr`, `it`, `ja`, `ko`,
`pt`, `ru`, `yue`, and `zh`. It preserves input text and accepts
`--batch-size` and `--compute-type`.

## Local install (Linux)

```bash
runtimes/asr-qwen/scripts/install/install.sh cuda                # default cu128
runtimes/asr-qwen/scripts/install/install.sh cuda --cuda cu126   # explicit CUDA tag
runtimes/asr-qwen/scripts/install/install.sh cuda /opt/runtimes/asr-qwen/cuda --cuda cu129
```

## Local install (Windows)

```powershell
.\runtimes\asr-qwen\scripts\install.ps1
.\runtimes\asr-qwen\scripts\install.ps1 -Cuda cu128
.\runtimes\asr-qwen\scripts\install.ps1 -Cuda cu129 -InstallDir D:\modoforge-runtimes\asr-qwen\cuda
```

Supported CUDA tags are `cu126`, `cu128`, and `cu129`, exactly matching the
official PyTorch 2.8 wheel matrix. The runtime supports Python 3.10–3.13; Qwen
upstream recommends Python 3.12 for a clean environment.

Upstream references:

- <https://pypi.org/project/transformers/5.14.1/>
- <https://huggingface.co/docs/transformers/model_doc/qwen3_asr>
- <https://github.com/QwenLM/Qwen3-ASR#quickstart>
- <https://pytorch.org/get-started/previous-versions/>

Both installers create:

- `<install_dir>/.venv` — isolated CUDA torch + Transformers install
- `<install_dir>/bin/` — wrappers (`transcribe`, `align`, `doctor`,
  `models-pull`, `models-prefetch`) bound to the model cache
- `<install_dir>/manifest.json` — records the install profile
- `${MODOFORGE_MODELS_DIR}/asr/` — shared ASR-family model asset root
- `${MODOFORGE_MODELS_DIR}/asr/_cache/` — ASR Hugging Face / Torch caches

To remove an installation:

```bash
python -m apps.cli.main runtime remove asr-qwen --profile cuda --force --prune-config
```

To enable FlashAttention 2 (recommended for long inputs and large
batch sizes), install it inside the runtime venv after `install.sh`:

```bash
<install_dir>/.venv/bin/pip install -U flash-attn --no-build-isolation
# Then add --attn-implementation flash_attention_2 to transcribe.
```

## CLI contract

The runtime requires explicit model and audio flags. `transcribe` writes
plain text to stdout by default. `--json` selects the complete JSON payload,
and optional `--output` redirects the selected format to a file.

`manifest provider` emits provider metadata without parameter specifications.
Add `--include-supported-models` when static model rows are required;
`models list` remains the authoritative view of local download state.

Expected runtime failures use ordinary stderr text by default. Passing
`--envelope-error` to a leaf command emits one JSON error envelope on stderr and
returns the documented non-zero exit code. Successful command payloads stay on
stdout; no error-envelope file protocol is supported.

### Common arguments

- `--provider`: provider name, defaulting to `qwen` or `qwen-aligner`.
- `--model`: Hugging Face model ID; `align` accepts `auto`.
- `--device`: `cuda` or `cuda:<idx>`.
- `--compute-type`: `bfloat16`, `float16`, or `float32`.
- `--language`: canonical primary subtag; `transcribe` also accepts `auto`.
- `--audio`: absolute input audio path.
- `--output`: optional output path; defaults to stdout.
- `--json`: emit the complete transcript JSON instead of plain text.

### Qwen-specific arguments

`transcribe` additionally accepts:

- `--max-new-tokens`: generated-token safety ceiling; defaults to `256`.
- `--attn-implementation`: `flash_attention_2`, `sdpa`, or `eager`.
- `--enable-timestamps`: run the forced aligner after transcription.
- `--aligner-model`: aligner model used with `--enable-timestamps`.
- `--aligner-compute-type`: aligner dtype; defaults to `--compute-type`.

`align` additionally accepts:

- `--compute-type`: aligner dtype; defaults to `bfloat16`.
- `--batch-size`: aligner batch hint; defaults to `8`.

`align --input-json -` reads the alignment request directly from stdin; an
absolute input JSON path remains supported.

### Example invocations

```bash
# Health check (CUDA + native Transformers Qwen3-ASR availability)
modoforge-asr-qwen-runtime doctor

# Plain transcription (timestamps via separate align step)
modoforge-asr-qwen-runtime transcribe \
  --model Qwen/Qwen3-ASR-0.6B-hf \
  --device cuda \
  --compute-type bfloat16 \
  --language auto \
  --audio /abs/input.wav

# Chained ASR + word-level timestamps
modoforge-asr-qwen-runtime transcribe \
  --model Qwen/Qwen3-ASR-1.7B-hf \
  --device cuda:0 \
  --compute-type bfloat16 \
  --language auto \
  --max-new-tokens 1024 \
  --attn-implementation flash_attention_2 \
  --enable-timestamps \
  --aligner-model Qwen/Qwen3-ForcedAligner-0.6B-hf \
  --audio /abs/input.wav \
  --output /abs/transcript.json \
  --json

# Forced alignment (text preserved verbatim)
modoforge-asr-qwen-runtime align \
  --model Qwen/Qwen3-ForcedAligner-0.6B-hf \
  --device cuda \
  --compute-type bfloat16 \
  --language ja \
  --audio /abs/input.wav \
  --input-json /abs/segments-in.json \
  --output /abs/segments-out.json

# Provider / model inspection
modoforge-asr-qwen-runtime providers list
modoforge-asr-qwen-runtime manifest provider --provider qwen
modoforge-asr-qwen-runtime models pull --provider qwen --model Qwen/Qwen3-ASR-0.6B-hf
modoforge-asr-qwen-runtime models pull --provider qwen-aligner --model Qwen/Qwen3-ForcedAligner-0.6B-hf
modoforge-asr-qwen-runtime models prefetch
```

### Transcript output

Without `--enable-timestamps`, Qwen ASR does not return per-segment
timestamps; the output `segments` are split on sentence punctuation
and their `start`/`end` are emitted as `0.0`. Real timestamps are
produced by a separate `align` step.

```json
{
  "language": "ja",
  "language_probability": null,
  "segments": [
    {"index": 0, "start": 0.0, "end": 0.0, "text": "..."}
  ]
}
```

With `--enable-timestamps`, segments are split on sentence punctuation
of the aligned word stream and carry real boundaries plus a per-segment
`words[]` array. A top-level `metadata.timestamps_source` of
`"qwen_forced_aligner"` is added so consumers can detect this mode.

```json
{
  "language": "en",
  "language_probability": null,
  "metadata": {"timestamps_source": "qwen_forced_aligner"},
  "segments": [
    {
      "index": 0,
      "start": 0.12, "end": 1.84,
      "text": "Hello world.",
      "words": [
        {"text": "Hello", "start": 0.12, "end": 0.55, "score": 1.0},
        {"text": " world.", "start": 0.62, "end": 1.84, "score": 1.0}
      ]
    }
  ]
}
```

### Alignment IO

Input is the standard `alignment-request.schema.json` shape (top-level
`language` quad + `segments`). Output preserves the same `segments`
ordering and text but fills `start`, `end`, `words`, and the
`metadata.alignment` block. Failed segments retain their original
`start`/`end` and emit `status="failed"` with a `reason`. The input may be an
absolute file path or stdin when `--input-json -` is used.
