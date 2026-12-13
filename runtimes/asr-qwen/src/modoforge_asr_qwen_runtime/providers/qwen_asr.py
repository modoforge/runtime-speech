"""Qwen GPU ASR runtime provider using native Transformers support."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langcodes import Language

from modoforge_runtime_common.device import check_torch_cuda
from modoforge_runtime_common.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)


# Canonical primary subtag → Qwen language name (per Qwen3-ASR README).
QWEN_LANGUAGE_NAMES: dict[str, str] = {
    "zh": "Chinese", "yue": "Cantonese", "en": "English", "ja": "Japanese",
    "ko": "Korean", "fr": "French", "de": "German", "es": "Spanish",
    "it": "Italian", "pt": "Portuguese", "ru": "Russian", "ar": "Arabic",
    "id": "Indonesian", "th": "Thai", "vi": "Vietnamese", "tr": "Turkish",
    "hi": "Hindi", "ms": "Malay", "nl": "Dutch", "sv": "Swedish",
    "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
    "fil": "Filipino", "fa": "Persian", "el": "Greek", "hu": "Hungarian",
    "mk": "Macedonian", "ro": "Romanian",
}
QWEN_LANGUAGE_CODES = {name.casefold(): code for code, name in QWEN_LANGUAGE_NAMES.items()}


def _check_transformers() -> None:
    try:
        import torch  # noqa: F401
        from transformers import (  # noqa: F401
            AutoModelForMultimodalLM,
            AutoModelForTokenClassification,
            AutoProcessor,
        )
    except ImportError as exc:
        raise MissingDependencyError(
            "Transformers with native Qwen3-ASR support is not installed; "
            "reinstall the asr-qwen runtime via "
            "runtimes/asr-qwen/scripts/install/install.sh cuda",
            reason="transformers_qwen3_asr_not_installed",
            hint="pip install 'transformers>=5.13.0' accelerate torch torchaudio",
        ) from exc


def _require_cuda(device: str) -> str:
    import torch  # type: ignore

    if not torch.cuda.is_available():
        raise ProviderExecutionError(
            "Qwen GPU runtime requires CUDA-enabled PyTorch and an NVIDIA GPU.",
            reason="cuda_unavailable",
            hint="install torch with the matching CUDA wheel index",
        )
    if device.startswith("cpu") or device == "mps":
        raise ProviderExecutionError(
            f"asr-qwen runtime is CUDA-only; got --device={device!r}",
            reason="invalid_device",
        )
    return device or "cuda"


def _resolve_dtype(compute_type: str):
    import torch  # type: ignore

    table = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if compute_type not in table:
        raise ProviderExecutionError(
            f"unsupported --compute-type {compute_type!r}; "
            f"choose one of {sorted(table)}",
            reason="invalid_compute_type",
        )
    return table[compute_type]


def _resolve_language(language: str | None) -> str | None:
    if language is None:
        return None
    resolved = Language.get(language)
    if not resolved.is_valid() or not resolved.language:
        raise InvalidArgumentError(
            f"invalid BCP 47 language tag: {language!r}",
            reason="invalid_language",
        )
    key = resolved.language
    if key in QWEN_LANGUAGE_NAMES:
        return QWEN_LANGUAGE_NAMES[key]
    raise InvalidArgumentError(
        f"unsupported language code for Qwen ASR: {language!r}; "
        f"supported canonical primary subtags: {sorted(QWEN_LANGUAGE_NAMES)}",
        reason="unsupported_language",
    )


def _canonical_language_code(language: Any) -> str:
    value = str(language or "").strip()
    if not value:
        return "und"
    mapped = QWEN_LANGUAGE_CODES.get(value.casefold())
    if mapped is not None:
        return mapped
    resolved = Language.get(value)
    if resolved.is_valid() and resolved.language:
        return resolved.language
    return "und"


def _word_from_item(item: Any) -> dict | None:
    """Coerce a Qwen aligner / time_stamps entry into a plain dict."""
    if isinstance(item, dict):
        text = item.get("text", "")
        start = item.get("start_time", item.get("start"))
        end = item.get("end_time", item.get("end"))
    else:
        text = getattr(item, "text", "")
        start = getattr(item, "start_time", None)
        end = getattr(item, "end_time", None)
    if start is None or end is None:
        return None
    return {
        "text": str(text or "").strip(),
        "start": float(start),
        "end": float(end),
        "score": 1.0,
    }


def _segments_from_words(raw: Any, *, fallback_text: str) -> list[dict]:
    """Build sentence-level segments from native forced-alignment entries."""
    words: list[dict] = []
    for entry in raw or []:
        coerced = _word_from_item(entry)
        if coerced is not None:
            words.append(coerced)

    if not words:
        text = fallback_text.strip()
        return (
            [{"index": 0, "start": 0.0, "end": 0.0, "text": text, "words": []}]
            if text
            else []
        )

    _SENT_END = "。．！？!?."
    segments: list[dict] = []
    bucket: list[dict] = []
    for w in words:
        bucket.append(w)
        if w["text"] and w["text"][-1] in _SENT_END:
            segments.append(_pack_segment(len(segments), bucket))
            bucket = []
    if bucket:
        segments.append(_pack_segment(len(segments), bucket))
    return segments


def _pack_segment(index: int, words: list[dict]) -> dict:
    return {
        "index": index,
        "start": float(words[0]["start"]),
        "end": float(words[-1]["end"]),
        "text": "".join(w["text"] for w in words).strip(),
        "words": [dict(w) for w in words],
    }


class QwenGPUASRRuntimeProvider:
    name = "qwen"

    def transcribe(
        self,
        *,
        audio: Path,
        model: str,
        device: str,
        compute_type: str,
        language: str | None = None,
        max_new_tokens: int = 256,
        attn_implementation: str | None = None,
        enable_timestamps: bool = False,
        aligner_model: str = "Qwen/Qwen3-ForcedAligner-0.6B-hf",
        aligner_compute_type: str | None = None,
    ) -> dict[str, Any]:
        _check_transformers()
        device = _require_cuda(device)

        import torch  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForMultimodalLM,
            AutoModelForTokenClassification,
            AutoProcessor,
        )

        dtype = _resolve_dtype(compute_type)
        qwen_lang = _resolve_language(language)

        model_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "device_map": device,
        }
        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation

        try:
            processor = AutoProcessor.from_pretrained(model)
            asr = AutoModelForMultimodalLM.from_pretrained(model, **model_kwargs)
            inputs = processor.apply_transcription_request(
                audio=str(audio), language=qwen_lang,
            ).to(asr.device, asr.dtype)
            with torch.inference_mode():
                output_ids = asr.generate(
                    **inputs,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                )
            generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
            parsed = processor.decode(generated_ids, return_format="parsed")[0]
        except (MissingDependencyError, ProviderExecutionError):
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"Qwen3-ASR transcription failed: {exc}",
                reason="model_inference_failed",
            ) from exc

        if not isinstance(parsed, dict):
            raise ProviderExecutionError(
                "Qwen3-ASR returned an invalid parsed result",
                reason="empty_result",
            )
        detected_language = str(parsed.get("language") or qwen_lang or "und")
        language_code = _canonical_language_code(detected_language)
        text = str(parsed.get("transcription") or "")

        if enable_timestamps:
            aligner_dtype = _resolve_dtype(aligner_compute_type or compute_type)
            aligner_kwargs: dict[str, Any] = {
                "dtype": aligner_dtype,
                "device_map": device,
            }
            try:
                aligner_processor = AutoProcessor.from_pretrained(aligner_model)
                aligner = AutoModelForTokenClassification.from_pretrained(
                    aligner_model, **aligner_kwargs,
                )
                aligner_inputs, word_lists = (
                    aligner_processor.prepare_forced_aligner_inputs(
                        audio=str(audio),
                        transcript=text,
                        language=detected_language,
                    )
                )
                aligner_inputs = aligner_inputs.to(aligner.device, aligner.dtype)
                with torch.inference_mode():
                    aligner_outputs = aligner(**aligner_inputs)
                timestamps = aligner_processor.decode_forced_alignment(
                    logits=aligner_outputs.logits,
                    input_ids=aligner_inputs["input_ids"],
                    word_lists=word_lists,
                    timestamp_token_id=aligner.config.timestamp_token_id,
                )[0]
            except Exception as exc:
                raise ProviderExecutionError(
                    f"Qwen3 forced alignment failed: {exc}",
                    reason="alignment_failed",
                ) from exc
            segments = _segments_from_words(timestamps, fallback_text=text)
        else:
            text = text.strip()
            segments = (
                [{"index": 0, "start": 0.0, "end": 0.0, "text": text}]
                if text
                else []
            )

        payload: dict[str, Any] = {
            "language": language_code,
            "language_probability": None,
            "segments": segments,
        }
        if enable_timestamps:
            payload.setdefault("metadata", {})["timestamps_source"] = (
                "qwen_forced_aligner"
            )
        return payload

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
        return True, f"native Transformers Qwen3-ASR available{suffix}"

    def download_model(self, *, model: str) -> None:
        _check_transformers()
        try:
            from huggingface_hub import snapshot_download  # type: ignore

            snapshot_download(repo_id=model)
        except Exception as exc:
            raise ProviderExecutionError(
                f"failed to download qwen model {model!r}: {exc}",
                reason="model_download_failed",
            ) from exc
