from __future__ import annotations

from modoforge_speech_enhancement_runtime.errors import InvalidArgumentError
from modoforge_speech_enhancement_runtime.providers.base import SpeechEnhancementProvider
from modoforge_speech_enhancement_runtime.providers.clearvoice import ClearVoiceProvider

_PROVIDERS: dict[str, type[SpeechEnhancementProvider]] = {
    "clearvoice": ClearVoiceProvider,
}


def get_provider(name: str) -> SpeechEnhancementProvider:
    cls = _PROVIDERS.get(name)
    if cls is None:
        raise InvalidArgumentError(
            f"unknown speech enhancement provider: {name!r}; "
            f"supported: {sorted(_PROVIDERS)}"
        )
    return cls()


def all_providers() -> dict[str, str]:
    return {name: "speech-enhancement" for name in _PROVIDERS}