"""Provider abstractions for the asr-firered runtime."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping


class ASRRuntimeProvider(ABC):
    name: str

    @abstractmethod
    def transcribe(
        self,
        *,
        audio: Path,
        model: str,
        device: str,
        compute_type: str,
        language: str | None,
        options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        ...

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        ...

    @abstractmethod
    def download_model(self, *, model: str) -> None:
        ...


class VADRuntimeProvider(ABC):
    name: str

    @abstractmethod
    def detect(
        self,
        *,
        audio: Path,
        model: str,
        device: str,
        options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        ...

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        ...

    @abstractmethod
    def download_model(self, *, model: str) -> None:
        ...
