"""Provider abstractions for the ASR runtime."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from modoforge_runtime_common.alignment import (
    build_alignment_response,
    parse_alignment_request,
)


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
        beam_size: int,
        word_timestamps: bool,
    ) -> dict[str, Any]:
        ...

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        ...

    @abstractmethod
    def download_model(self, *, model: str, device: str) -> None:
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
        min_speech_sec: float,
        min_silence_sec: float,
        sample_rate: int,
        threshold: float,
    ) -> dict[str, Any]:
        ...

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        ...

    @abstractmethod
    def download_model(self, *, model: str, device: str) -> None:
        ...


class ForcedAlignmentRuntimeProvider(ABC):
    """Aligner contract — refines segment timestamps without mutating text."""

    name: str
    version: str = "0.0.0"
    DEFAULT_MODEL: str = ""
    DEFAULT_BATCH_SIZE: int = 16

    @abstractmethod
    def align(
        self,
        *,
        audio: Path,
        input_payload: dict[str, Any],
        model: str,
        device: str,
        language: str,
        batch_size: int,
        **kwargs,
    ) -> dict[str, Any]:
        """Return only alignment facts for the application to merge."""

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        ...

    @abstractmethod
    def download_model(self, *, model: str, device: str) -> None:
        ...

    # ── capability hint (overridden by subclasses) ──────────────
    requires_segment_timestamps: bool = False
    supported_languages: list[str] | None = None
    emits_word_scores: bool = True
    preferred_granularity: str = "word"
    language_overrides: dict[str, str] = {}
    limits: dict = {}

    # ── Shared helpers ──────────────────────────────────────────

    @staticmethod
    def _parse_request(input_payload: dict[str, Any]) -> list[dict]:
        return parse_alignment_request(input_payload)

    @staticmethod
    def _build_response(
        *,
        granularity: str,
        segments: list[dict],
    ) -> dict[str, Any]:
        return build_alignment_response(granularity=granularity, segments=segments)
