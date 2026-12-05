from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class SpeechEnhancementProvider(ABC):
    name: str

    @abstractmethod
    def enhance(
        self,
        *,
        audio: Path,
        output_audio: Path,
        model: str,
        device: str,
    ) -> None:
        ...

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        ...

    @abstractmethod
    def download_model(self, *, model: str, device: str) -> None:
        ...