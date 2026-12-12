# modoforge-asr-firered-runtime

Standalone FireRed GPU ASR + VAD runtime for the ModoForge project.
Hosts the official **FireRedASR2** transcription stack and the
**FireRedVAD** speech-window detector behind a thin CLI. Intentionally
isolated from the main repo's `.venv` because torch/CUDA wheels and the
FireRed upstream code cannot share dependency space with the rest of
the project.

## Highlights

- Pure CLI; no RPC, no HTTP, no hidden protocol.
- Linux + NVIDIA CUDA only. No CPU fallback, no `mps`.
- Uses the FireRedASR2S-validated Python 3.10, PyTorch 2.1.0,
  TorchAudio 2.1.0, and `cu118` dependency line. The installer preloads
  the CUDA wheels before installing the runtime package.
- Tracks fixed, auditable FireRed upstream commits:
  - **[FireRedASR2S](https://github.com/FireRedTeam/FireRedASR2S)**
    (`fireredasr2s.fireredasr2.FireRedAsr2`,
    `fireredasr2s.fireredvad.FireRedVad`) — primary v2 backend at
    `4e7d9aaf4482a47cec1724807026b9b151926eb5`.
  - **[FireRedASR](https://github.com/FireRedTeam/FireRedASR)**
    (`fireredasr.models.fireredasr.FireRedAsr`) — automatic v1 fallback
    at `834635e4cf277ed8ca92049fc375b17c3dc20748`.
- Model assets live under
  `${MODOFORGE_MODELS_DIR:-${MODOFORGE_HOME:-~/.modoforge}/models}/asr`,
  shared with the other ASR-family runtimes.
  and survive runtime reinstalls.

## Supported providers

| Provider      | Kind | Supported models                  | Notes |
| ------------- | ---- | --------------------------------- | ----- |
| `firered-asr` | ASR  | `FireRedTeam/FireRedASR2-AED`, `FireRedTeam/FireRedASR2-LLM` | Offline ASR; selects upstream variant via `--asr-type`. |
| `firered-vad` | VAD  | `FireRedTeam/FireRedVAD`          | Speech-window detection with FireRedVAD smoothing/threshold knobs. |

## Provider/model preset parameters

| Provider/model | Preset surface | Parameters supported by this runtime |
| -------------- | -------------- | ------------------------------------ |
| `firered-asr` / `FireRedTeam/FireRedASR2-AED` | Default ASR model and `models prefetch` target. No speaker/voice/emotion presets; transcription language is `auto` or a canonical language code passed through to FireRed. Requires CUDA. | Generic: `--language`, `--device`, `--compute-type`. FireRed preset knobs: `--asr-type aed`, `--return-timestamps` / `--no-return-timestamps`, `--use-half` / `--no-use-half`, `--beam-size`, `--decode-max-len`, `--nbest`, `--softmax-smoothing`, `--aed-length-penalty`, `--eos-penalty`. |
| `firered-asr` / `FireRedTeam/FireRedASR2-LLM` | LLM ASR variant selected with `--asr-type llm` and an LLM checkpoint/model directory. Not a voice/emotion model; quality/style is controlled only by decode parameters. | Generic: `--language`, `--device`, `--compute-type`. LLM knobs: `--asr-type llm`, `--use-half` / `--no-use-half`, `--beam-size`, `--decode-max-len`, `--decode-min-len`, `--repetition-penalty`, `--llm-length-penalty`, `--temperature`. Word timestamps are AED-only. |
| `firered-vad` / `FireRedTeam/FireRedVAD` | Speech-window detector. No language, voice, emotion, or speaker presets. Requires CUDA. | `--use-half`, `--smooth-window-size`, `--speech-threshold`, `--min-speech-frame`, `--max-speech-frame`, `--min-silence-frame`, `--merge-silence-frame`, `--extend-speech-frame`, `--chunk-max-frame`. |

Only `FireRedTeam/FireRedASR2-AED` and `FireRedTeam/FireRedVAD` are listed in the static manifest used by `models prefetch`; `models pull` and `transcribe --model` still accept explicit HuggingFace model ids or local checkpoint directories for LLM experiments.

## FireRedASR2 capabilities

### Baseline ASR (always available)

- **Two production model variants** selectable per-call via
  `--asr-type`:
  - `aed` — `FireRedASR2-AED` Encoder-Decoder. Fast, supports
    word-level timestamps, default for `transcribe`.
  - `llm` — `FireRedASR2-LLM` Encoder-Adapter-LLM. Higher quality on
    challenging acoustics; uses sampling-style decode controls.
- **Mandarin + 12+ Chinese dialects + English + multi-lingual**
  inputs (Cantonese, Sichuanese, Shanghainese, …) as published by the
  FireRed team.
- **Long-form transcription** in a single offline pass.
- **Mixed acoustics**: robust under noise, background music,
  code-switching, numbers and technical terms.
- **Half-precision inference** via `--compute-type {float16,bfloat16}`
  (auto-maps to FireRed `use_half=True`) or the explicit `--use-half`
  flag.

### Word-level timestamps (AED only, on by default)

The AED variant emits a `timestamp` field of `(word, start_s, end_s)`
triples directly from the decoder. The runtime:

- Enables it automatically for `--asr-type aed`.
- Groups words into sentence segments split on Chinese / English
  punctuation (`。．！？!?.`) and writes them under
  `segments[*].words` alongside segment-level `start` / `end`.
- Can be turned off with `--no-return-timestamps` for maximum throughput.

### Reported quality metadata (v2 only)

Every call records FireRed-reported quality numbers under `firered.*`
in the output JSON:

| Field                       | Source (v2)                          |
| --------------------------- | ------------------------------------ |
| `firered.confidence`        | hypothesis confidence from beam search |
| `firered.duration_seconds`  | `dur_s` reported by `FireRedAsr2`    |
| `firered.rtf`               | real-time factor (`rtf`)             |
| `firered.api_version`       | `"v2"` (or `"v1"` if running on the legacy fallback) |
| `firered.asr_type`          | `aed` / `llm`                        |
| `firered.model`             | model id or local path the runtime resolved |

### Advanced / unique features exposed by this runtime

| Feature                                       | Flag(s)                                          | Variant |
| --------------------------------------------- | ------------------------------------------------ | ------- |
| Pick model variant                            | `--asr-type {aed,llm}`                           | both    |
| Force fp16 inference                          | `--use-half` / `--no-use-half`                   | both    |
| Beam width                                    | `--beam-size <N>`                                | both    |
| Decode length cap                             | `--decode-max-len <N>` (`0` = auto)              | both    |
| Decode length floor                           | `--decode-min-len <N>`                           | llm     |
| Top-N hypotheses                              | `--nbest <N>`                                    | aed     |
| Logit smoothing                               | `--softmax-smoothing <f>`                        | aed     |
| AED length penalty                            | `--aed-length-penalty <f>`                       | aed     |
| End-of-sentence penalty                       | `--eos-penalty <f>`                              | aed     |
| Repetition penalty                            | `--repetition-penalty <f>`                       | llm     |
| LLM length penalty                            | `--llm-length-penalty <f>`                       | llm     |
| Sampling temperature                          | `--temperature <f>`                              | llm     |
| Word-level timestamps toggle                  | `--return-timestamps` / `--no-return-timestamps` | aed     |
| Strict CUDA enforcement                       | runtime refuses `--device cpu` / `mps`           | both    |

Any flag the user does not set is left at the FireRedASR2 upstream
default — the runtime never injects opinions of its own.

## FireRedVAD capabilities

### Baseline VAD

- Frame-accurate speech-window detection writing a list of
  `[start_s, end_s]` ranges to `speech_windows` in the output JSON.
- Per-call configuration is forwarded verbatim to
  `FireRedVadConfig`; the runtime never overrides upstream defaults.
- Records `firered.duration_seconds` and `firered.api_version` so that
  downstream tooling can verify the v2 backend is in use.

### Advanced / unique features exposed by this runtime

| Feature                              | Flag                              |
| ------------------------------------ | --------------------------------- |
| fp16 encoder                         | `--use-half`                      |
| Smoothing window (frames)            | `--smooth-window-size <N>` (upstream default `5`) |
| Speech probability threshold         | `--speech-threshold <f>` (upstream default `0.4`) |
| Minimum speech-window length         | `--min-speech-frame <N>`          |
| Maximum speech-window length         | `--max-speech-frame <N>`          |
| Minimum silence gap                  | `--min-silence-frame <N>`         |
| Merge windows separated by short gap | `--merge-silence-frame <N>`       |
| Symmetric window padding             | `--extend-speech-frame <N>`       |
| Streaming chunk size                 | `--chunk-max-frame <N>`           |

## Install

```bash
runtimes/asr-firered/scripts/install/install.sh cuda
runtimes/asr-firered/scripts/install/install.sh cuda --cuda cu118
```

The supported install matrix is Linux, Python 3.10, and `cu118` only.
FireRedASR2S pins `torch==2.1.0+cu118`, `torchaudio==2.1.0+cu118`,
`transformers==4.51.3`, and `numpy==1.26.1`; this runtime preserves that
validated combination instead of resolving newer binary releases.

The script:

1. Creates a dedicated venv under
   `${MODOFORGE_HOME:-~/.modoforge}/runtimes/asr-firered/cuda/.venv`.
2. Installs PyTorch 2.1.0 and TorchAudio 2.1.0 from the official
  PyTorch `cu118` wheel index.
3. Pulls the fixed FireRedASR2S dependency set declared by
  [pyproject.toml](pyproject.toml), then runs `pip check`.
4. `git clone`s both **FireRedASR2S** and **FireRedASR** into
   `…/asr-firered/cuda/upstream/` and wires them onto `PYTHONPATH`
   for the launcher scripts. Override the URLs with
   `--firered-asr-repo` / `--firered-asr2s-repo` if you maintain a
   fork.
5. Drops launchers under
   `…/asr-firered/cuda/bin/{transcribe,vad,doctor,models-pull,models-prefetch}`.

Compatibility sources:

- [FireRedASR2S pinned requirements](https://github.com/FireRedTeam/FireRedASR2S/blob/4e7d9aaf4482a47cec1724807026b9b151926eb5/requirements.txt)
- [FireRedASR pinned requirements](https://github.com/FireRedTeam/FireRedASR/blob/834635e4cf277ed8ca92049fc375b17c3dc20748/requirements.txt)
- [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/)

## Usage

### Transcribe (AED, with word timestamps)

```bash
…/bin/transcribe \
  --model FireRedTeam/FireRedASR2-AED \
  --device cuda:0 \
  --compute-type float16 \
  --language zh \
  --audio /abs/path/in.wav \
  --output /abs/path/out.json \
  --json
```

### Transcribe (LLM, sampling controls)

```bash
…/bin/transcribe \
  --model FireRedTeam/FireRedASR2-LLM \
  --asr-type llm \
  --beam-size 4 \
  --decode-min-len 4 \
  --repetition-penalty 3.0 \
  --temperature 0.8 \
  --audio /abs/path/in.wav
```

Without `--output`, transcription is written to stdout. The default format is
plain text; add `--json` for the complete JSON payload. When `--output` is set,
the selected format is written to that path.

### Speech-window detection (FireRedVAD)

```bash
…/bin/vad \
  --model FireRedTeam/FireRedVAD \
  --audio /abs/path/in.wav \
  --output /abs/path/vad.json \
  --smooth-window-size 7 \
  --speech-threshold 0.55 \
  --merge-silence-frame 4
```

Without `--output`, VAD emits its JSON payload to stdout.

### Provider / model inspection and downloads

```bash
modoforge-asr-firered-runtime providers list
modoforge-asr-firered-runtime models pull --provider firered-asr --model FireRedTeam/FireRedASR2-AED
modoforge-asr-firered-runtime models pull --provider firered-vad --model FireRedTeam/FireRedVAD
modoforge-asr-firered-runtime models prefetch
modoforge-asr-firered-runtime doctor
```

### Output schema (transcript)

```jsonc
{
  "language": "zh",
  "language_probability": null,
  "segments": [
    {
      "index": 0,
      "start": 0.44,
      "end": 1.82,
      "text": "你好世界。",
      "words": [
        { "text": "你", "start": 0.44, "end": 0.62 },
        { "text": "好", "start": 0.62, "end": 0.84 },
        { "text": "世", "start": 0.84, "end": 1.20 },
        { "text": "界", "start": 1.20, "end": 1.62 },
        { "text": "。", "start": 1.62, "end": 1.82 }
      ]
    }
  ],
  "firered": {
    "asr_type": "aed",
    "api_version": "v2",
    "confidence": -0.18,
    "duration_seconds": 12.34,
    "rtf": 0.07,
    "model": "FireRedTeam/FireRedASR2-AED"
  }
}
```

### Output schema (VAD)

```jsonc
{
  "speech_windows": [[0.44, 1.82], [2.10, 3.41]],
  "firered": {
    "api_version": "v2",
    "duration_seconds": 4.50,
    "model": "FireRedTeam/FireRedVAD"
  }
}
```

## Non-goals

- CPU / Apple Silicon / MPS execution.
- Streaming ASR (this runtime is offline).
- DashScope / cloud API mode.
- Whisper / FunASR / Qwen-ASR compatibility.
- vLLM-backed FireRedASR2-LLM (the runtime always uses the upstream
  transformers path).
