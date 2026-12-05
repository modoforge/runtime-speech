"""pyannote.audio speaker diarization provider."""

from __future__ import annotations

import io
from pathlib import Path

from modoforge_separation_runtime.errors import (
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_separation_runtime.providers.base import DiarizationRuntimeProvider


class PyannoteProvider(DiarizationRuntimeProvider):
    name = "pyannote"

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
        Pipeline, torch = self._require_pyannote()

        try:
            pipeline = Pipeline.from_pretrained(model, token=hf_token)
        except Exception as exc:
            raise ProviderExecutionError(
                f"failed to load pyannote pipeline {model!r}: {exc}"
            ) from exc

        if device and device != "cpu":
            try:
                pipeline.to(torch.device(device))
            except Exception as exc:
                raise ProviderExecutionError(
                    f"failed to move pyannote pipeline to device {device!r}: {exc}"
                ) from exc

        kwargs: dict[str, int] = {}
        if num_speakers is not None:
            kwargs["num_speakers"] = num_speakers
        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers

        try:
            annotation = pipeline(str(audio), **kwargs)
        except Exception as exc:
            raise ProviderExecutionError(f"pyannote inference failed: {exc}") from exc

        output = io.StringIO()
        annotation.write_rttm(output)
        return output.getvalue()

    def health_check(self) -> tuple[bool, str]:
        try:
            import pyannote.audio  # noqa: F401
        except ImportError as exc:
            return False, f"pyannote.audio not importable: {exc}"
        return True, "pyannote.audio available"

    def download_model(self, *, model: str, device: str, hf_token: str | None) -> None:
        Pipeline, _torch = self._require_pyannote()
        Pipeline.from_pretrained(model, token=hf_token)

    def _require_pyannote(self):
        try:
            from pyannote.audio import Pipeline  # type: ignore
            import torch  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "pyannote.audio is not installed; "
                "install with extras [diarization] or [full]"
            ) from exc
        return Pipeline, torch
