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


class DiarizationRuntimeProvider(ABC):
    name: str

    @abstractmethod
    def diarize(
        self,
        *,
        audio: Path,
        model: str,
        device: str,
        hf_token: str | None,
        num_speakers: int | None,
        min_speakers: int | None,
        max_speakers: int | None,
    ) -> str:
        ...

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        ...

    @abstractmethod
    def download_model(self, *, model: str, device: str, hf_token: str | None) -> None:
        ...
