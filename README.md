# ModoForge speech runtimes

Clone with `git clone --recurse-submodules https://github.com/modoforge/runtime-speech.git`.
Each runtime has its own wheel, installer, provider manifests and inference environment.

| Runtime | Commands | Installer profiles |
| --- | --- | --- |
| [asr](runtimes/asr/) | transcribe, vad, align | cpu, apple-silicon, cuda |
| [asr-firered](runtimes/asr-firered/) | transcribe, vad | cuda (Linux, Python 3.10) |
| [asr-qwen](runtimes/asr-qwen/) | transcribe, align | cuda |
| [separation](runtimes/separation/) | separate, diarize | cpu, apple-silicon, cuda |
| [speech-enhancement](runtimes/speech-enhancement/) | separate | cpu, apple-silicon, cuda |

## Updating runtime-common

After switching branches run `git submodule update --init`. Develop shared changes
on a branch in `runtime-common/` and merge them upstream first. Check out the
final upstream SHA in the submodule, then run the following from this repository
using Python 3.11 or later:

```sh
python runtime-common/scripts/sync_packages.py .
python runtime-common/scripts/sync_packages.py . --check
```

Commit the gitlink, synchronized sources and consumer changes together. Other
runtime repositories can adopt the same commit independently. The verification
workflow builds and installs each wheel, compares its CLI output with its provider
manifests and runs its runtime-specific tests.
