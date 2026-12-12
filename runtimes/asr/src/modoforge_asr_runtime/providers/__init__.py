"""Provider registry and factory."""

from __future__ import annotations

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_asr_runtime.providers.base import (
    ASRRuntimeProvider,
    ForcedAlignmentRuntimeProvider,
    VADRuntimeProvider,
)
from modoforge_asr_runtime.providers.ctc import CTCForcedAlignmentProvider
from modoforge_asr_runtime.providers.faster_whisper import FasterWhisperGPUASRProvider
from modoforge_asr_runtime.providers.funasr import (
    FunASRASRProvider,
    FunASRVADProvider,
)
from modoforge_asr_runtime.providers.funasr_aligner import (
    FunASRForcedAlignmentProvider,
)
from modoforge_asr_runtime.providers.silero import SileroVADProvider

_ASR_PROVIDERS: dict[str, type[ASRRuntimeProvider]] = {
    "faster-whisper": FasterWhisperGPUASRProvider,
    "funasr": FunASRASRProvider,
}

_VAD_PROVIDERS: dict[str, type[VADRuntimeProvider]] = {
    "funasr": FunASRVADProvider,
    "silero": SileroVADProvider,
}

_ALIGNMENT_PROVIDERS: dict[str, type[ForcedAlignmentRuntimeProvider]] = {
    "ctc": CTCForcedAlignmentProvider,
    "funasr-aligner": FunASRForcedAlignmentProvider,
}


__all__ = [
    "get_asr_provider",
    "get_vad_provider",
    "get_alignment_provider",
    "_ALIGNMENT_PROVIDERS",
]


def get_asr_provider(name: str) -> ASRRuntimeProvider:
    cls = _ASR_PROVIDERS.get(name)
    if cls is None:
        raise InvalidArgumentError(
            f"unknown ASR provider: {name!r}; "
            f"supported: {sorted(_ASR_PROVIDERS)}"
        )
    return cls()


def get_vad_provider(name: str) -> VADRuntimeProvider:
    cls = _VAD_PROVIDERS.get(name)
    if cls is None:
        raise InvalidArgumentError(
            f"unknown VAD provider: {name!r}; "
            f"supported: {sorted(_VAD_PROVIDERS)}"
        )
    return cls()


def get_alignment_provider(name: str) -> ForcedAlignmentRuntimeProvider:
    cls = _ALIGNMENT_PROVIDERS.get(name)
    if cls is None:
        raise InvalidArgumentError(
            f"unknown alignment provider: {name!r}; "
            f"supported: {sorted(_ALIGNMENT_PROVIDERS)}"
        )
    return cls()
