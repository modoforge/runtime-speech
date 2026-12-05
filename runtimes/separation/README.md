# modoforge-separation-runtime

Standalone vocal separation and speaker diarization runtime for the
ModoForge project. The runtime is intentionally isolated from the main
codebase and is consumed only through an explicit CLI contract.

## Highlights

- Pure CLI; no RPC, no HTTP, no JSON protocol.
- Every operational parameter is passed via explicit flags.
- Heavy ML dependencies (`torch`, `demucs`, `pyannote.audio`, ...) live
  in this package only and never leak into the caller's environment.
- Two equivalent delivery forms: dedicated venv on the host, or Docker
  image built from the same package.

## Supported providers

| Provider   | Kind        | Extras          | Notes                               |
| ---------- | ----------- | --------------- | ----------------------------------- |
| `demucs`   | separation  | `[demucs]`      | Vocals + background (htdemucs etc.) |
| `roformer` | separation  | `[roformer]`    | Via `audio-separator`               |
| `pyannote` | diarization | `[diarization]` | Outputs RTTM                        |

ClearVoice speech enhancement lives in `runtimes/speech-enhancement` because its
dependency graph conflicts with RoFormer/audio-separator.

Supported model identifiers in this runtime:

| Provider     | Supported models                                                        |
| ------------ | ----------------------------------------------------------------------- |
| `demucs`     | `htdemucs`, `htdemucs_ft`, `mdx_extra`                                  |
| `roformer`   | `bs_roformer_vocals_gabox.ckpt`, `vocals_mel_band_roformer.ckpt`        |
| `pyannote`   | `pyannote/speaker-diarization-community-1`                              |

## Provider/model preset parameters

This runtime has no TTS-style voice or emotion presets. Its preset surface is
model selection plus separation/diarization controls.

| Provider | Commands | Model presets | Supported preset / control parameters |
| -------- | -------- | ------------- | ------------------------------------- |
| `demucs` | `separate` | `htdemucs`, `htdemucs_ft`, `mdx_extra` | Always runs two-stem vocals mode (`vocals` + optional `no_vocals`). Parameters: `--device`, `--audio`, `--output-vocals`, optional `--output-background`. Produces background only when `--output-background` is supplied. |
| `roformer` | `separate` | `bs_roformer_vocals_gabox.ckpt`, `vocals_mel_band_roformer.ckpt` | Uses `audio-separator` with WAV output. Parameters: `--device`, `--audio`, `--output-vocals`, optional `--output-background`. Runtime picks files whose names contain `Vocals` / `Instrumental` / `Background`. |
| `pyannote` | `diarize` | `pyannote/speaker-diarization-community-1` | Diarization speaker-count controls: `--num-speakers`, `--min-speakers`, `--max-speakers`; `HF_TOKEN` is required when the gated model terms are not already cached/accepted. Output is RTTM, not separated audio. |

Notes:

- `scripts/install.sh` installs Python dependencies into an isolated runtime
  venv and creates launchers bound to the shared model asset root.
- The generated launchers pin `HF_HOME`, `HUGGINGFACE_HUB_CACHE`,
  `TORCH_HOME`, `MODELSCOPE_CACHE`, and `XDG_CACHE_HOME` under
  `${MODOFORGE_MODELS_DIR:-${MODOFORGE_HOME:-~/.modoforge}/models}/separation/_cache`
  so model assets outlive runtime upgrades.
- `pyannote` still requires that you accepted the HuggingFace model terms.
- ClearVoice enhancement uses the separate `speech-enhancement` runtime.

## Shared model assets

Separation model assets live outside runtime installations under
`${MODOFORGE_MODELS_DIR:-${MODOFORGE_HOME:-~/.modoforge}/models}/separation`.

Recommended layout:

```text
${MODOFORGE_MODELS_DIR:-${MODOFORGE_HOME:-~/.modoforge}/models}/
  separation/
    demucs/
    roformer/
    pyannote/
  shared/
    huggingface/
    torch/
    modelscope/
    cache/
```

For offline or repeatable local installs, prepare that shared asset root
directly before packaging or running the runtime.

The repository-local `runtimes/separation/models/` directory is metadata only:

```text
runtimes/separation/models/
  manifest.json
  demucs/
  roformer/
```

## Model guidance

### Demucs

| Model           | Best for                                | Trade-offs |
| --------------- | --------------------------------------- | ---------- |
| `htdemucs`      | General music separation                | Best default balance of vocal quality and accompaniment preservation. |
| `htdemucs_ft`   | Harder vocal extraction                 | Usually isolates vocals more strongly, but is heavier and can color the backing track more. |
| `mdx_extra`     | Lightweight or legacy-compatible flows  | Simpler baseline, but usually less balanced than `htdemucs`. |

### RoFormer

| Model                                           | Best for                        | Trade-offs |
| ----------------------------------------------- | ------------------------------- | ---------- |
| `bs_roformer_vocals_gabox.ckpt`                | Dense modern mixes, stronger isolation | More aggressive extraction, with a higher risk of artifacts. |
| `vocals_mel_band_roformer.ckpt`                | General-purpose song separation | More conservative, often preserving accompaniment more naturally. |

### Pyannote

| Model                                         | Best for                 | Trade-offs |
| --------------------------------------------- | ------------------------ | ---------- |
| `pyannote/speaker-diarization-community-1`    | Speaker diarization      | Produces RTTM speaker turns, not separated audio stems. |

## Local install (independent venv)

```bash
runtimes/separation/scripts/install.sh cpu
```

This creates `${MODOFORGE_RUNTIMES_DIR:-${MODOFORGE_HOME:-$HOME/.modoforge}/runtimes}/separation/cpu/.venv`,
installs the package with the right extras, and writes thin launchers under
`bin/separate`, `bin/diarize`, `bin/doctor`, `bin/models-pull`,
`bin/models-prefetch`.

To place one runtime outside the default root, bind it explicitly:

```bash
runtimes/separation/scripts/install.sh cuda /data/modoforge-runtimes/separation/cuda
python -m apps.cli.main runtime use separation --mode local --profile cuda \
  --install-dir /data/modoforge-runtimes/separation/cuda
```

Supported profiles:

- `cpu`, `apple-silicon`, `cuda` — install the default compatible bundle
  (`demucs`, `roformer`, `diarization`) into that profile's venv
- `full` — same compatible bundle as the device profiles
- `demucs`, `roformer`, `diarization` — install only the named
  provider extra into that profile's venv

Install ClearVoice from the dedicated speech-enhancement runtime when you need
the speech cleanup tier:

```bash
runtimes/speech-enhancement/scripts/install.sh cpu
```

The installer applies `constraints.txt` on every dependency install. RoFormer's
`rotary-embedding-torch>=0.6.1,<0.7.0` bound is scoped to the `[roformer]` extra.
The shared `numpy>=2.0,<3.0` bound is required by `pyannote.audio` 4.x and its
`pyannote-core` 6.x dependency.
A final `pip check` fails the install if a later package upgrade breaks those
constraints.

If a previous failed install left an incompatible environment behind, remove and
reinstall that profile:

```bash
python -m apps.cli.main runtime remove separation --profile cuda --force --prune-config
runtimes/separation/scripts/install.sh cuda
```

Installed runtime layout highlights:

- `<install_dir>/.venv` — isolated runtime dependencies
- `<install_dir>/bin` — launchers that bind to `${MODOFORGE_MODELS_DIR:-${MODOFORGE_HOME:-~/.modoforge}/models}`
- `<install_dir>/manifest.json` — records the shared model root binding
- `${MODOFORGE_MODELS_DIR:-${MODOFORGE_HOME:-~/.modoforge}/models}/separation` — separation model assets
- `${MODOFORGE_MODELS_DIR:-${MODOFORGE_HOME:-~/.modoforge}/models}/separation/_cache` — separation third-party caches

To remove an installation:

```bash
python -m apps.cli.main runtime remove separation --profile cpu --force --prune-config
```

## CLI contract

All commands require explicit flags. The runtime never substitutes
defaults for `--provider`, `--model`, `--device`, `--audio`, or output
paths.

```bash
# health-check
python -m modoforge_separation_runtime doctor

# list known providers
python -m modoforge_separation_runtime providers list

# pull a provider's model
python -m modoforge_separation_runtime models pull \
  --provider demucs --model htdemucs

# prefetch the runtime's supported models
HF_TOKEN=hf_xxx python -m modoforge_separation_runtime models prefetch

# separation
python -m modoforge_separation_runtime separate \
  --provider demucs \
  --model htdemucs \
  --device cpu \
  --audio /abs/input.wav \
  --output-vocals /abs/out/vocals.wav \
  --output-background /abs/out/background.wav

# diarization (RTTM output)
python -m modoforge_separation_runtime diarize \
  --provider pyannote \
  --model pyannote/speaker-diarization-community-1 \
  --device cpu \
  --audio /abs/input.wav \
  --output /abs/out/diarization.rttm

# installed launcher form
HF_TOKEN=hf_xxx ${MODOFORGE_RUNTIMES_DIR:-${MODOFORGE_HOME:-~/.modoforge}/runtimes}/separation/cpu/bin/models-prefetch \
  --device cpu
```

Without `--output`, `diarize` writes RTTM directly to stdout.

Exit codes:

- `0`   success
- `10`  missing dependency for the requested provider
- `20`  invalid argument or missing input file
- `30`  provider execution failure
- `40`  unsupported operation
- `1`   unexpected error (with traceback on stderr)

## Docker

The Docker images are built from the very same package; they exist
purely as a packaging form, not as an alternative implementation.

Run these examples from this repository. Set `MODOFORGE_DOCKERFILE` to the full path of
`build/images/runtime.dockerfile` in your ModoForge application checkout.

```bash
# CPU
docker build -f "$MODOFORGE_DOCKERFILE" \
  --build-arg RUNTIME_NAME=separation \
  --build-arg BASE_IMAGE=ghcr.io/modoforge/runtime-base:torch2.8.0-py3.10-cpu-ffmpeg6.1.6 \
  --build-arg BASE_TAG=torch2.8.0-py3.10-cpu-ffmpeg6.1.6 \
  --build-arg RUNTIME_PROFILE=cpu \
  -t modoforge/separation-runtime:cpu runtimes/separation

docker run --rm \
  -v "$PWD:/work" \
  modoforge/separation-runtime:cpu \
  separate --provider demucs --model htdemucs --device cpu \
    --audio /work/input.wav \
    --output-vocals /work/out/vocals.wav \
    --output-background /work/out/background.wav

# CUDA (host needs nvidia-container-toolkit)
docker build -f "$MODOFORGE_DOCKERFILE" \
  --build-arg RUNTIME_NAME=separation \
  --build-arg BASE_IMAGE=ghcr.io/modoforge/runtime-base:torch2.8.0-py3.10-cu128-ffmpeg6.1.6 \
  --build-arg BASE_TAG=torch2.8.0-py3.10-cu128-ffmpeg6.1.6 \
  --build-arg RUNTIME_PROFILE=cuda \
  -t modoforge/separation-runtime:cuda runtimes/separation

docker run --rm --gpus all \
  -v "$PWD:/work" \
  modoforge/separation-runtime:cuda \
  separate --provider demucs --model htdemucs --device cuda \
    --audio /work/input.wav \
    --output-vocals /work/out/vocals.wav \
    --output-background /work/out/background.wav
```

## Consuming from the main project

The main ModoForge repo never imports this package directly. Instead it
calls the CLI via the adapters in
`packages/providers/separation/local_runtime.py` and
`packages/providers/separation/docker_runtime.py`, which assemble the
flags shown above and check exit codes plus output file presence.
