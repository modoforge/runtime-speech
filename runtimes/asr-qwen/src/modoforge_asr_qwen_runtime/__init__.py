"""modoforge-asr-qwen-runtime — standalone Qwen GPU ASR runtime.

Hosts ``Qwen3-ASR`` and ``Qwen3-ForcedAligner`` behind a CLI contract.
Isolated from the main project venv: it owns its own torch (CUDA) and
Transformers install.
"""
