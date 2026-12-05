"""modoforge-separation-runtime — standalone vocal separation runtime.

This package is intentionally isolated from the main ModoForge project:
it owns its own heavy ML dependencies (torch, demucs, pyannote, ...)
and exposes them only through an explicit CLI contract.
"""

__version__ = "0.1.0"
