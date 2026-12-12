"""FunASR Chinese forced-alignment provider."""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Any

from langcodes import Language

from modoforge_runtime_common.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_asr_runtime.providers.base import ForcedAlignmentRuntimeProvider
from modoforge_asr_runtime.providers.funasr import _check_funasr


PROVIDER_VERSION = "1.4.1"


def _alignment_tokens(text: str) -> list[str]:
    return [
        char for char in text
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    ]


class FunASRForcedAlignmentProvider(ForcedAlignmentRuntimeProvider):
    name = "funasr-aligner"
    version = PROVIDER_VERSION

    DEFAULT_MODEL = "fa-zh"
    DEFAULT_BATCH_SIZE = 1

    requires_segment_timestamps = False
    supported_languages = ["zh"]
    emits_word_scores = False
    preferred_granularity = "char"

    def align(
        self,
        *,
        audio: Path,
        input_payload: dict[str, Any],
        model: str,
        device: str,
        language: str,
        batch_size: int,
        **_,
    ) -> dict[str, Any]:
        _check_funasr()
        segments = self._parse_request(input_payload)
        resolved = Language.get(language)
        if not resolved.is_valid() or not resolved.language:
            raise InvalidArgumentError(
                f"invalid BCP 47 language tag: {language!r}",
                reason="invalid_language",
            )
        canonical = resolved.language
        if canonical != "zh":
            raise ProviderExecutionError(
                f"language {canonical!r} is not supported by FunASR fa-zh; supported: ['zh']",
                reason="unsupported_language",
            )
        if not segments:
            return self._build_response(
                granularity=self.preferred_granularity, segments=[],
            )

        segment_tokens = [_alignment_tokens(str(segment.get("text") or "")) for segment in segments]
        master_tokens = [token for tokens in segment_tokens for token in tokens]
        if not master_tokens:
            output = [self._empty_segment(segment) for segment in segments]
            return self._build_response(
                granularity=self.preferred_granularity, segments=output,
            )

        try:
            from funasr import AutoModel

            aligner = AutoModel(model=model or self.DEFAULT_MODEL, device=device)
            result = aligner.generate(
                input=(str(audio), " ".join(master_tokens)),
                data_type=("sound", "text"),
            )
        except MissingDependencyError:
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"FunASR forced alignment failed: {exc}",
                reason="model_inference_failed",
            ) from exc

        timestamps = self._timestamps(result)
        if len(timestamps) != len(master_tokens):
            raise ProviderExecutionError(
                "FunASR forced alignment timestamp count does not match transcript "
                f"tokens: timestamps={len(timestamps)}, tokens={len(master_tokens)}",
                reason="tokenize_divergence",
            )

        output: list[dict] = []
        offset = 0
        for segment, tokens in zip(segments, segment_tokens):
            if not tokens:
                output.append(self._empty_segment(segment))
                continue
            segment_timestamps = timestamps[offset:offset + len(tokens)]
            offset += len(tokens)
            words = [
                {
                    "text": token,
                    "start": float(timestamp[0]) / 1000.0,
                    "end": float(timestamp[1]) / 1000.0,
                    "score": None,
                }
                for token, timestamp in zip(tokens, segment_timestamps)
            ]
            output.append({
                "index": segment["index"],
                "status": "aligned",
                "start": words[0]["start"],
                "end": words[-1]["end"],
                "words": words,
            })

        return self._build_response(
            granularity=self.preferred_granularity, segments=output,
        )

    @staticmethod
    def _empty_segment(segment: dict) -> dict:
        return {
            "index": segment["index"],
            "status": "empty",
            "start": segment["start"],
            "end": segment["end"],
            "words": [],
            "method": "original_segments",
            "reason": "no_text",
        }

    @staticmethod
    def _timestamps(result: Any) -> list[list[float]]:
        if not isinstance(result, list) or not result or not isinstance(result[0], dict):
            raise ProviderExecutionError(
                "FunASR forced alignment returned an invalid result",
                reason="empty_result",
            )
        timestamps = result[0].get("timestamp")
        if not isinstance(timestamps, list):
            raise ProviderExecutionError(
                "FunASR forced alignment result is missing timestamps",
                reason="empty_result",
            )
        if any(
            not isinstance(item, (list, tuple)) or len(item) != 2
            for item in timestamps
        ):
            raise ProviderExecutionError(
                "FunASR forced alignment returned invalid timestamps",
                reason="invalid_result",
            )
        return timestamps

    def health_check(self) -> tuple[bool, str]:
        try:
            _check_funasr()
            return True, "FunASR forced aligner available"
        except MissingDependencyError as exc:
            return False, str(exc)

    def download_model(self, *, model: str, device: str) -> None:
        _check_funasr()
        try:
            from funasr import AutoModel

            AutoModel(model=model or self.DEFAULT_MODEL, device="cpu")
        except MissingDependencyError:
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"failed to download FunASR alignment model {model!r}: {exc}",
                reason="model_load_failed",
            ) from exc


__all__ = ["FunASRForcedAlignmentProvider"]