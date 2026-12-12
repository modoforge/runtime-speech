# ModoForge speech runtimes

Clone with `git clone --recurse-submodules https://github.com/modoforge/runtime-speech.git`.
Each runtime has its own installer, provider manifests and inference environment.

| Runtime | Commands | Installer profiles |
| --- | --- | --- |
| [asr](runtimes/asr/) | transcribe, vad, align | cpu, apple-silicon, cuda |
| [asr-firered](runtimes/asr-firered/) | transcribe, vad | cuda (Linux, Python 3.10) |
| [asr-qwen](runtimes/asr-qwen/) | transcribe, align | cuda |
| [separation](runtimes/separation/) | separate, diarize | cpu, apple-silicon, cuda |
| [speech-enhancement](runtimes/speech-enhancement/) | separate | cpu, apple-silicon, cuda |

## Shared source and installation

This repository pins one `runtime-common/` submodule. Run
`git submodule update --init` after cloning or changing branches. To upgrade
the shared code, update the submodule pointer and test the affected runtimes.

Local installers install both source projects into the selected profile's
environment. The image builder passes the pinned shared checkout as a
separate BuildKit context and installs both projects into the base Python.

Each runtime uses a local uv path dependency on `../../runtime-common` so it
can use its own Python and backend dependency versions. Install using the
runtime's profile script to apply its Torch and platform constraints.

## Runtime images

From this repository root, initialize the submodule and run the shared
builder with Python 3.11 or newer.

```bash
git submodule update --init runtime-common
python3 runtime-common/scripts/build_runtime_image.py --repo . --runtime asr --profile cpu --dry-run
```

Run the command without `--dry-run` to build and load the image locally.

Image variants come from each runtime's `pyproject.toml`.
Validate local declarations with the first command. To also check compatibility
against a local checkout of the four base matrices, use the second command.
CI uses the latest main commit of `modoforge/runtime-base-images`.

```bash
python3 runtime-common/scripts/runtime_config.py check .
python3 runtime-common/scripts/runtime_config.py check . --base-images-dir ../runtime-base-images
```

Run **Build runtime image** from Actions with a runtime and profile. The
default run builds and checks a local image. To publish to GHCR, select
`main`, enable `publish` and leave `platform` empty to verify all declared
platforms. See [image publication](runtime-common/runtime-config.md#publishing-runtime-images)
for tags and permissions. CUDA inference needs a separate GPU smoke test.

For Separation, select `separation` and either `cpu` or `cuda`. Grant this
repository Actions write access to the existing `separation-runtime` GHCR package.
