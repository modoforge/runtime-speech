"""Provider registry."""

from __future__ import annotations

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_asr_firered_runtime.providers.firered_asr import (
    FireRedASRRuntimeProvider,
)
from modoforge_asr_firered_runtime.providers.firered_vad import (
    FireRedVADRuntimeProvider,
)


_ASR_PROVIDERS: dict[str, type[FireRedASRRuntimeProvider]] = {
    "firered-asr": FireRedASRRuntimeProvider,
}

_VAD_PROVIDERS: dict[str, type[FireRedVADRuntimeProvider]] = {
    "firered-vad": FireRedVADRuntimeProvider,
}


__all__ = [
    "get_asr_provider",
    "get_vad_provider",
    "_ASR_PROVIDERS",
    "_VAD_PROVIDERS",
]


def get_asr_provider(name: str) -> FireRedASRRuntimeProvider:
    cls = _ASR_PROVIDERS.get(name)
    if cls is None:
        raise InvalidArgumentError(
            f"unknown ASR provider: {name!r}; "
            f"supported: {sorted(_ASR_PROVIDERS)}"
        )
    return cls()


def get_vad_provider(name: str) -> FireRedVADRuntimeProvider:
    cls = _VAD_PROVIDERS.get(name)
    if cls is None:
        raise InvalidArgumentError(
            f"unknown VAD provider: {name!r}; "
            f"supported: {sorted(_VAD_PROVIDERS)}"
        )
    return cls()
