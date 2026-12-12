"""Faster Whisper GPU provider for ASR."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langcodes import Language

from modoforge_runtime_common.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_asr_runtime.providers.base import ASRRuntimeProvider
from modoforge_asr_runtime.runtime import RUNTIME


def _check_faster_whisper() -> None:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        raise MissingDependencyError(
            "faster-whisper is not installed; "
            "install with: pip install modoforge-asr-runtime[faster-whisper]"
        )


def _faster_whisper_model_dir() -> Path:
    return RUNTIME.models_root / "faster-whisper"


def _resolve_language(language: str | None) -> str | None:
    if language is None:
        return None
    resolved = Language.get(language)
    if not resolved.is_valid() or not resolved.language:
        raise InvalidArgumentError(
            f"invalid BCP 47 language tag: {language!r}",
            reason="invalid_language",
        )
    return resolved.language


class FasterWhisperGPUASRProvider(ASRRuntimeProvider):
    name = "faster-whisper"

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
        _check_faster_whisper()
        try:
            from faster_whisper import WhisperModel

            whisper = WhisperModel(
                model,
                device=device,
                compute_type=compute_type,
                download_root=str(_faster_whisper_model_dir()),
            )
            lang = _resolve_language(language)
            segments_iter, info = whisper.transcribe(
                str(audio),
                language=lang,
                beam_size=beam_size,
                word_timestamps=word_timestamps,
            )

            segments = []
            for idx, seg in enumerate(segments_iter):
                entry: dict = {
                    "index": idx,
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text.strip(),
                }
                if word_timestamps and seg.words:
                    entry["words"] = [
                        {
                            "text": w.word.strip(),
                            "start": w.start,
                            "end": w.end,
                            "score": w.probability,
                        }
                        for w in seg.words
                    ]
                segments.append(entry)

            return {
                "language": info.language,
                "language_probability": info.language_probability,
                "segments": segments,
            }

        except MissingDependencyError:
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"faster-whisper transcription failed: {exc}"
            ) from exc

    def health_check(self) -> tuple[bool, str]:
        try:
            _check_faster_whisper()
            return True, "faster-whisper available"
        except MissingDependencyError:
            return False, "faster-whisper is not installed"

    def download_model(self, *, model: str, device: str) -> None:
        _check_faster_whisper()
        try:
            from faster_whisper import WhisperModel

            WhisperModel(
                model,
                device="cpu",
                compute_type="int8",
                download_root=str(_faster_whisper_model_dir()),
            )
        except MissingDependencyError:
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"failed to download faster-whisper model {model!r}: {exc}"
            ) from exc
