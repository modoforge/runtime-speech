# modoforge-asr-runtime

Standalone ASR, VAD, and forced-alignment runtime for the
ModoForge project. The runtime is intentionally isolated from the main
codebase and is consumed only through an explicit CLI contract.

## Highlights

- Pure CLI; no RPC, no HTTP, no hidden protocol.
- Every operational parameter is passed via explicit flags.
- Heavy ML dependencies live in this package only and never leak into
  the caller's environment.
- Two delivery forms: a dedicated venv on the host, or a Docker image
  built from the same package.

## Supported providers

| Provider       | Kind             | Extras           | Notes                                                |
| -------------- | ---------------- | ---------------- | ---------------------------------------------------- |
| faster-whisper | ASR              | [faster-whisper] | `transcribe --word-timestamps` emits word timing     |
| funasr         | ASR + VAD        | [funasr]         | ASR and VAD models are declared separately           |
| funasr-aligner | forced alignment | [funasr]         | `fa-zh`; Chinese character timestamps                |
| ctc            | forced alignment | [ctc]            | MMS CTC aligner; text-preserving alignment           |

Supported model identifiers in this runtime manifest:

| Provider       | Supported models                                                                             |
| -------------- | -------------------------------------------------------------------------------------------- |
| faster-whisper | tiny, base, small, medium, large-v3                                                          |
| funasr ASR     | SenseVoiceSmall, Fun-ASR-Nano-2512, Fun-ASR-MLT-Nano-2512, paraformer-zh long-audio          |
| funasr VAD     | fsmn-vad                                                                                     |
| funasr-aligner | iic/speech_timestamp_prediction-v1-16k-offline (`fa-zh`)                                     |
| ctc            | MahmoudAshraf/mms-300m-1130-forced-aligner                                                   |

## Provider/model preset parameters

This ASR runtime has no voice, speaker, style or emotion presets. Its preset
surface is the provider/model matrix plus the language, word-timestamp and decoding
knobs below.

| Provider | Commands | Model presets | Supported preset / control parameters |
| -------- | -------- | ------------- | ------------------------------------- |
| faster-whisper | transcribe | tiny, base, small, medium, large-v3 | omit `--language` for detection, or specify a BCP 47 language tag; `--compute-type` (`int8`, `float16`, `float32`, etc.); `--beam-size` default `5`; `--word-timestamps` for transcript word timing. Application-level Timestamp Refine consumes this raw output. |
| funasr | transcribe, vad | ASR: SenseVoiceSmall, Fun-ASR Nano/MLT Nano, paraformer-zh long-audio; VAD: fsmn-vad | `--language` is kept in the output envelope. Current ASR output does not expose reliable words, so FunASR is not a Timestamp Refine backend. VAD writes `speech_windows` only. |
| funasr-aligner | align | iic/speech_timestamp_prediction-v1-16k-offline (`fa-zh`) | Chinese-only character alignment. Requires explicit `--language zh`; consumes the full audio and preserves the input segment text. |
| ctc | align | MahmoudAshraf/mms-300m-1130-forced-aligner | Requires explicit `--language` and an input JSON language tuple; supports MMS multilingual alignment. Tunables: `--batch-size` default `16`, `--window-size-sec 30`, `--context-size-sec 2`, `--max-audio-sec 3600`, `--max-dp-cells 8000000000`, `--ctc-chunk-by-anchors/--no-ctc-chunk-by-anchors`, `--ctc-min-anchor-gap-sec 0.4`. |

Notes:

- scripts/install.sh installs Python dependencies into an isolated venv
  and creates launchers bound to the shared model asset root.
- The generated launchers pin HF_HOME, HUGGINGFACE_HUB_CACHE,
  TORCH_HOME, MODELSCOPE_CACHE, and XDG_CACHE_HOME under
  `${MODOFORGE_MODELS_DIR:-${MODOFORGE_HOME:-~/.modoforge}/models}/asr/_cache`
  so model assets outlive runtime upgrades.

## Local install

```bash
runtimes/asr/scripts/install.sh cpu
```

This creates `${MODOFORGE_RUNTIMES_DIR:-${MODOFORGE_HOME:-$HOME/.modoforge}/runtimes}/asr/cpu/.venv`,
installs the package with the right extras, and writes launchers under bin/.

To place one runtime outside the default root, bind it explicitly:

```bash
runtimes/asr/scripts/install.sh cuda /data/modoforge-runtimes/asr/cuda
python -m apps.cli.main runtime use asr --mode local --profile cuda \
  --install-dir /data/modoforge-runtimes/asr/cuda
```

Supported profiles:

- cpu: pre-installs PyTorch/Torchaudio from the official CPU wheel index,
  then installs the default ASR provider set.
- apple-silicon: pre-installs PyTorch/Torchaudio from PyPI, then installs
  the default ASR provider set.
- cuda: pre-installs PyTorch/Torchaudio from the selected CUDA wheel index,
  then installs the default ASR provider set. Use ``--cuda <tag>`` or
  ``CUDA_TAG`` to select ``cu126``, ``cu128``, or ``cu129``; the default is
  ``cu128``.

The dependency baseline is Python 3.10–3.13 with PyTorch/TorchAudio 2.8,
faster-whisper 1.2.1, FunASR 1.4.1, and silero-vad 6.2.1. TorchCodec is not
installed because this runtime does not use its API; faster-whisper decodes
audio through PyAV. The CUDA tags are exactly the wheel variants published for
PyTorch 2.8. The pinned ``ctc-forced-aligner`` source builds a pybind11 C++
extension, so host installation requires a C++ compiler. On Debian or Ubuntu,
install ``build-essential`` first. Runtime image builds install this toolchain
temporarily and remove it after the application layer is complete.

Upstream references:

- <https://pytorch.org/get-started/previous-versions/>
- <https://github.com/SYSTRAN/faster-whisper/tree/v1.2.1>
- <https://github.com/modelscope/FunASR/releases/tag/v1.4.1>
- <https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512>
- <https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512>
- <https://github.com/snakers4/silero-vad/releases/tag/v6.2.1>

The default ASR provider set is faster-whisper, FunASR ASR/VAD/alignment and
CTC alignment. The installer installs runtime extras one at a time so resolver
constraints from one provider do not leak into another provider install.

CTC forced alignment depends on MahmoudAshraf97's
``ctc-forced-aligner`` implementation. The public PyPI name currently
does not expose the API used by this runtime, so the install script
installs the aligner separately. By default it uses GitHub:

```bash
runtimes/asr/scripts/install.sh cuda
```

For environments without GitHub access, point
``CTC_FORCED_ALIGNER_SPEC`` at an internal PyPI package, an HTTP wheel,
or a local wheel path:

```bash
CTC_FORCED_ALIGNER_SPEC=/opt/wheelhouse/ctc_forced_aligner-0.0.0-py3-none-any.whl \
  runtimes/asr/scripts/install.sh cuda
```

Installed runtime layout highlights:

- <install_dir>/.venv: isolated runtime dependencies
- <install_dir>/bin: launchers that bind to `${MODOFORGE_MODELS_DIR:-${MODOFORGE_HOME:-~/.modoforge}/models}`
- <install_dir>/manifest.json: records the shared model root binding
- ${MODOFORGE_MODELS_DIR:-${MODOFORGE_HOME:-~/.modoforge}/models}/asr: ASR model assets (flat — each provider/model writes directly under this directory; no per-provider subdirectory)
- ${MODOFORGE_MODELS_DIR:-${MODOFORGE_HOME:-~/.modoforge}/models}/asr/_cache: ASR third-party caches

To remove an installation:

```bash
python -m apps.cli.main runtime remove asr --profile cpu --force --prune-config
```

## CLI contract

Required model, language, and audio inputs are passed explicitly. Device and
compute type may resolve from runtime hardware. `transcribe` writes plain text
to stdout by default; `--json` selects the complete JSON payload and optional
`--output` redirects the selected format to a file. `align` and `vad` emit
their existing JSON payloads to stdout unless `--output` is set.
For `align`, `--input-json -` reads the JSON request directly
from stdin; an absolute file path remains supported.

```bash
# health-check
python -m modoforge_asr_runtime doctor

# list known providers
python -m modoforge_asr_runtime providers list

# pull a provider's model
python -m modoforge_asr_runtime models pull \
  --provider faster-whisper --model tiny

# prefetch the runtime's supported models
python -m modoforge_asr_runtime models prefetch

# transcription
python -m modoforge_asr_runtime transcribe \
  --provider faster-whisper \
  --model small \
  --device cpu \
  --compute-type int8 \
  --audio /abs/input.wav

# JSON transcription written to a file
python -m modoforge_asr_runtime transcribe \
  --provider faster-whisper \
  --model small \
  --audio /abs/input.wav \
  --output /abs/out/transcript.json \
  --json

# timestamped ASR output for application-level refinement
python -m modoforge_asr_runtime transcribe \
  --provider faster-whisper \
  --model small \
  --device cpu \
  --compute-type int8 \
  --audio /abs/input.wav \
  --word-timestamps \
  --json \
  --output /abs/out/timestamped-transcript.json

# vad
python -m modoforge_asr_runtime vad \
  --provider funasr \
  --model fsmn-vad \
  --device cpu \
  --audio /abs/input.wav \
  --output /abs/out/vad.json

# installed launcher form
${MODOFORGE_RUNTIMES_DIR:-${MODOFORGE_HOME:-~/.modoforge}/runtimes}/asr/cpu/bin/transcribe \
  --provider faster-whisper \
  --model small \
  --device cpu \
  --compute-type int8 \
  --audio /abs/input.wav \
  --output /abs/out/transcript.json \
  --json
```

Exit codes:

- 0 success
- 10 missing dependency for the requested provider
- 20 invalid argument or missing input file
- 30 provider execution failure
- 40 unsupported operation
- 1 unexpected error with traceback on stderr

## Docker

The Docker images are built from the same package and exist purely as a
packaging form.

Run these examples from this repository. Set `MODOFORGE_DOCKERFILE` to the full path of
`build/images/runtime.dockerfile` in your ModoForge application checkout.

```bash
# CPU
docker build -f "$MODOFORGE_DOCKERFILE" \
  --build-arg RUNTIME_NAME=asr \
  --build-arg BASE_IMAGE=ghcr.io/modoforge/runtime-base:torch2.8.0-py3.10-cpu-ffmpeg6.1.6 \
  --build-arg BASE_TAG=torch2.8.0-py3.10-cpu-ffmpeg6.1.6 \
  --build-arg RUNTIME_PROFILE=cpu \
  -t modoforge/asr-runtime:cpu runtimes/asr

docker run --rm \
  -v "$PWD:/work" \
  modoforge/asr-runtime:cpu \
  transcribe --provider faster-whisper --model small --device cpu \
    --compute-type int8 \
    --audio /work/input.wav \
    --output /work/out/transcript.json --json

# CUDA
docker build -f "$MODOFORGE_DOCKERFILE" \
  --build-arg RUNTIME_NAME=asr \
  --build-arg BASE_IMAGE=ghcr.io/modoforge/runtime-base:torch2.8.0-py3.10-cu128-ffmpeg6.1.6 \
  --build-arg BASE_TAG=torch2.8.0-py3.10-cu128-ffmpeg6.1.6 \
  --build-arg RUNTIME_PROFILE=cuda \
  -t modoforge/asr-runtime:cuda runtimes/asr

docker run --rm --gpus all \
  -v "$PWD:/work" \
  modoforge/asr-runtime:cuda \
  transcribe --provider faster-whisper --model small --device cuda \
    --compute-type float16 \
    --audio /work/input.wav \
    --output /work/out/transcript.json --json
```
