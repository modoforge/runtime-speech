"""Provider abstractions for the separation runtime."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class SeparationRuntimeProvider(ABC):
    name: str

    @abstractmethod
    def separate(
        self,
        *,
        audio: Path,
        output_vocals: Path,
        output_background: Path | None,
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
