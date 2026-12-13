"""Qwen GPU forced alignment provider using native Transformers support."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langcodes import Language

from modoforge_runtime_common.alignment import (
    build_alignment_response,
    parse_alignment_request,
)
from modoforge_runtime_common.device import check_torch_cuda
from modoforge_runtime_common.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_asr_qwen_runtime.providers.qwen_asr import (
    _check_transformers,
    _require_cuda,
    _resolve_dtype,
)


PROVIDER_VERSION = "5.14.1"

# 11 languages supported by Qwen3-ForcedAligner-0.6B.
_ALIGNER_LANGUAGES: dict[str, str] = {
    "zh": "Chinese", "yue": "Cantonese", "en": "English",
    "fr": "French", "de": "German", "it": "Italian",
    "ja": "Japanese", "ko": "Korean", "pt": "Portuguese",
    "ru": "Russian", "es": "Spanish",
}


def _aligner_language(language: str) -> str:
    resolved = Language.get(language)
    if not resolved.is_valid() or not resolved.language:
        raise InvalidArgumentError(
            f"invalid BCP 47 language tag: {language!r}",
            reason="invalid_language",
        )
    canonical = resolved.language
    name = _ALIGNER_LANGUAGES.get(canonical)
    if name is None:
        raise ProviderExecutionError(
            f"language {canonical!r} is not supported by Qwen3-ForcedAligner; "
            f"supported: {sorted(_ALIGNER_LANGUAGES)}",
            reason="unsupported_language",
        )
    return name


class QwenGPUForcedAlignmentRuntimeProvider:
    name = "qwen-aligner"
    version = PROVIDER_VERSION

    DEFAULT_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B-hf"
    DEFAULT_BATCH_SIZE = 8

    requires_segment_timestamps = False
    supported_languages = sorted(_ALIGNER_LANGUAGES)
    emits_word_scores = False
    preferred_granularity = "word"

    def align(
        self,
        *,
        audio: Path,
        input_payload: dict[str, Any],
        model: str,
        device: str,
        language: str,
        batch_size: int,
        compute_type: str = "bfloat16",
        **_,
    ) -> dict[str, Any]:
        _check_transformers()
        device = _require_cuda(device)

        segments = parse_alignment_request(input_payload)

        if not segments:
            return build_alignment_response(
                granularity=self.preferred_granularity, segments=[],
            )

        import torch  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForTokenClassification,
            AutoProcessor,
        )

        qwen_language = _aligner_language(language)
        model_id = model if model and model not in {"auto", ""} else self.DEFAULT_MODEL
        dtype = _resolve_dtype(compute_type or "bfloat16")

        ctor_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "device_map": device,
        }

        try:
            processor = AutoProcessor.from_pretrained(model_id)
            aligner = AutoModelForTokenClassification.from_pretrained(
                model_id, **ctor_kwargs,
            )
        except Exception as exc:
            raise ProviderExecutionError(
                f"failed to load qwen aligner {model_id!r}: {exc}",
                reason="model_load_failed",
            ) from exc

        out: list[dict] = []
        for seg in segments:
            text = str(seg.get("text") or "").strip()
            if not text:
                out.append(self._fact(
                    seg, status="empty", reason="no_text",
                ))
                continue

            try:
                aligner_inputs, word_lists = processor.prepare_forced_aligner_inputs(
                    audio=str(audio),
                    transcript=text,
                    language=qwen_language,
                )
                aligner_inputs = aligner_inputs.to(aligner.device, aligner.dtype)
                with torch.inference_mode():
                    outputs = aligner(**aligner_inputs)
                results = processor.decode_forced_alignment(
                    logits=outputs.logits,
                    input_ids=aligner_inputs["input_ids"],
                    word_lists=word_lists,
                    timestamp_token_id=aligner.config.timestamp_token_id,
                )[0]
            except Exception as exc:
                out.append(self._fact(
                    seg,
                    status="failed",
                    reason="provider_error",
                    provider_reason=str(exc),
                ))
                continue

            words = self._coerce_words(results)
            if words:
                out.append({
                    "index": seg["index"],
                    "status": "aligned",
                    "start": float(words[0]["start"]),
                    "end": float(words[-1]["end"]),
                    "words": words,
                })
            else:
                out.append(self._fact(
                    seg, status="failed", reason="no_alignable_text",
                ))

        return build_alignment_response(
            granularity=self.preferred_granularity, segments=out,
        )

    def health_check(self, *, environment_only: bool = False) -> tuple[bool, str]:
        try:
            _check_transformers()
        except MissingDependencyError as exc:
            return False, str(exc)
        try:
            import torch  # type: ignore
        except ImportError:
            return False, "torch is not installed"
        cuda_ok, cuda_detail = check_torch_cuda(torch, environment_only=environment_only)
        if not cuda_ok:
            return False, cuda_detail or "CUDA-enabled PyTorch is required"
        suffix = f" ({cuda_detail})" if cuda_detail else ""
        return True, f"qwen forced aligner available{suffix}"

    def download_model(self, *, model: str) -> None:
        _check_transformers()
        try:
            from huggingface_hub import snapshot_download  # type: ignore

            snapshot_download(repo_id=model)
        except Exception as exc:
            raise ProviderExecutionError(
                f"failed to download qwen aligner model {model!r}: {exc}",
                reason="model_download_failed",
            ) from exc

    # ── helpers ──────────────────────────────────────────────────

    @staticmethod
    def _coerce_words(results: Any) -> list[dict]:
        """Flatten qwen aligner output to ``[{text,start,end,score}]``.

        Native Transformers returns a flat list for one input and a nested
        list for batched inputs.
        """
        if not results:
            return []
        first = results
        if (
            isinstance(results, (list, tuple))
            and results
            and isinstance(results[0], (list, tuple))
        ):
            first = results[0]
        words: list[dict] = []
        for item in first or []:
            text = (
                getattr(item, "text", None)
                or (item.get("text") if isinstance(item, dict) else None)
                or ""
            )
            start = (
                getattr(item, "start_time", None)
                if not isinstance(item, dict)
                else item.get("start_time", item.get("start"))
            )
            end = (
                getattr(item, "end_time", None)
                if not isinstance(item, dict)
                else item.get("end_time", item.get("end"))
            )
            if start is None or end is None:
                continue
            words.append({
                "text": str(text).strip(),
                "start": float(start),
                "end": float(end),
                "score": None,
            })
        return words

    @staticmethod
    def _fact(
        segment: dict,
        *,
        status: str,
        reason: str,
        provider_reason: str | None = None,
    ) -> dict:
        return {
            "index": segment["index"],
            "status": status,
            "start": segment["start"],
            "end": segment["end"],
            "words": [],
            "method": "original_segments",
            "reason": reason,
            "provider_reason": provider_reason,
        }
