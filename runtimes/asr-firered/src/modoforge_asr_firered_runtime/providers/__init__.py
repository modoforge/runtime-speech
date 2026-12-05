"""Provider registry."""

from __future__ import annotations

from modoforge_asr_firered_runtime.errors import InvalidArgumentError
from modoforge_asr_firered_runtime.providers.base import (
    ASRRuntimeProvider,
    VADRuntimeProvider,
)
from modoforge_asr_firered_runtime.providers.firered_asr import (
    FireRedASRRuntimeProvider,
)
from modoforge_asr_firered_runtime.providers.firered_vad import (
    FireRedVADRuntimeProvider,
)


_ASR_PROVIDERS: dict[str, type[ASRRuntimeProvider]] = {
    "firered-asr": FireRedASRRuntimeProvider,
}

_VAD_PROVIDERS: dict[str, type[VADRuntimeProvider]] = {
    "firered-vad": FireRedVADRuntimeProvider,
}


__all__ = [
    "get_asr_provider",
    "get_vad_provider",
    "_ASR_PROVIDERS",
    "_VAD_PROVIDERS",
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
