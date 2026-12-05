"""Provider registry and factory."""

from __future__ import annotations

from modoforge_separation_runtime.errors import InvalidArgumentError
from modoforge_separation_runtime.providers.base import (
    DiarizationRuntimeProvider,
    SeparationRuntimeProvider,
)
from modoforge_separation_runtime.providers.demucs import DemucsProvider
from modoforge_separation_runtime.providers.pyannote import PyannoteProvider
from modoforge_separation_runtime.providers.roformer import RoFormerProvider

_SEPARATION_PROVIDERS: dict[str, type[SeparationRuntimeProvider]] = {
    "demucs": DemucsProvider,
    "roformer": RoFormerProvider,
}

_DIARIZATION_PROVIDERS: dict[str, type[DiarizationRuntimeProvider]] = {
    "pyannote": PyannoteProvider,
}


def get_separation_provider(name: str) -> SeparationRuntimeProvider:
    cls = _SEPARATION_PROVIDERS.get(name)
    if cls is None:
        raise InvalidArgumentError(
            f"unknown separation provider: {name!r}; "
            f"supported: {sorted(_SEPARATION_PROVIDERS)}"
        )
    return cls()


def get_diarization_provider(name: str) -> DiarizationRuntimeProvider:
    cls = _DIARIZATION_PROVIDERS.get(name)
    if cls is None:
        raise InvalidArgumentError(
            f"unknown diarization provider: {name!r}; "
            f"supported: {sorted(_DIARIZATION_PROVIDERS)}"
        )
    return cls()


def all_providers() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in _SEPARATION_PROVIDERS:
        out[name] = "separation"
    for name in _DIARIZATION_PROVIDERS:
        out[name] = "diarization"
    return out
