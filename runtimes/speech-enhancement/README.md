# modoforge-speech-enhancement-runtime

Standalone ClearVoice speech enhancement runtime for ModoForge.

This runtime is intentionally separate from `runtimes/separation`: ClearVoice
currently requires `rotary_embedding_torch==0.8.3`, while the RoFormer /
audio-separator provider in the separation runtime requires
`rotary-embedding-torch>=0.6.1,<0.7.0`.

## Local install

```bash
runtimes/speech-enhancement/scripts/install/install.sh cpu
runtimes/speech-enhancement/scripts/install/install.sh cuda
```

The installer creates an isolated venv under:

```text
${MODOFORGE_RUNTIMES_DIR:-${MODOFORGE_HOME:-~/.modoforge}/runtimes}/speech-enhancement/<profile>
```

ClearVoice checkpoints are stored outside the runtime venv under:

```text
${MODOFORGE_MODELS_DIR:-${MODOFORGE_HOME:-~/.modoforge}/models}/speech_enhancement/clearvoice/checkpoints/<model>
```

`models pull` and `models prefetch` verify both ClearVoice's
`last_best_checkpoint` index file and the checkpoint files referenced by that
index. If a previous run left a partial checkpoint directory behind, running
prefetch again repairs it in the shared model root.

## CLI contract

```bash
python -m modoforge_speech_enhancement_runtime separate \
  --provider clearvoice \
  --model MossFormer2_SE_48K \
  --device cpu \
  --audio /abs/input.wav \
  --output-vocals /abs/enhanced.wav
```

ClearVoice is enhancement-only and does not produce a background stem.