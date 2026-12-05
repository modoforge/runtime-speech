"""modoforge-asr-runtime — standalone ASR, VAD, and forced-alignment runtime.

This package is intentionally isolated from the main ModoForge project:
it owns its own heavy ML dependencies (torch, faster-whisper, funasr, ...)
and exposes them only through an explicit CLI contract.
"""

__version__ = "0.1.0"
