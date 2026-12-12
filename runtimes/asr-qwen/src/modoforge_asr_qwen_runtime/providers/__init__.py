"""Provider registry."""

from __future__ import annotations

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_asr_qwen_runtime.providers.qwen_aligner import (
    QwenGPUForcedAlignmentRuntimeProvider,
)
from modoforge_asr_qwen_runtime.providers.qwen_asr import (
    QwenGPUASRRuntimeProvider,
)

_ASR_PROVIDERS: dict[str, type[QwenGPUASRRuntimeProvider]] = {
    "qwen": QwenGPUASRRuntimeProvider,
}

_ALIGNMENT_PROVIDERS: dict[str, type[QwenGPUForcedAlignmentRuntimeProvider]] = {
    "qwen-aligner": QwenGPUForcedAlignmentRuntimeProvider,
}


__all__ = [
    "get_asr_provider",
    "get_alignment_provider",
    "_ASR_PROVIDERS",
    "_ALIGNMENT_PROVIDERS",
]


def get_asr_provider(name: str) -> QwenGPUASRRuntimeProvider:
    cls = _ASR_PROVIDERS.get(name)
    if cls is None:
        raise InvalidArgumentError(
            f"unknown ASR provider: {name!r}; "
            f"supported: {sorted(_ASR_PROVIDERS)}"
        )
    return cls()


def get_alignment_provider(name: str) -> QwenGPUForcedAlignmentRuntimeProvider:
    cls = _ALIGNMENT_PROVIDERS.get(name)
    if cls is None:
        raise InvalidArgumentError(
            f"unknown alignment provider: {name!r}; "
            f"supported: {sorted(_ALIGNMENT_PROVIDERS)}"
        )
    return cls()
