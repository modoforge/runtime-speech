"""FireRed ASR runtime provider.

Wraps the FireRedASR2 (with FireRedASR v1 fallback) upstream API and
returns a transcript payload compatible with the ModoForge ASR runtime
envelope, plus FireRed-specific extras (word-level timestamps,
confidence, RTF, duration).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

from langcodes import Language

from modoforge_runtime_common.device import check_torch_cuda
from modoforge_runtime_common.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_asr_firered_runtime.wrappers import firered_asr_wrapper


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。．！？!?\.])\s+|(?<=[。．！？!?\.])")


def _canonical_language(language: str | None) -> str:
    if language is None:
        return "und"
    resolved = Language.get(language)
    if not resolved.is_valid():
        raise InvalidArgumentError(
            f"invalid BCP 47 language tag: {language!r}",
            reason="invalid_language",
        )
    return resolved.to_tag()


def _check_torch_cuda(device: str) -> bool:
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise MissingDependencyError(
            "torch is not installed; reinstall the asr-firered runtime via "
            "runtimes/asr-firered/scripts/install/install.sh cuda",
            reason="torch_not_installed",
        ) from exc

    if device.startswith("cpu"):
        return False
    if not torch.cuda.is_available():
        raise ProviderExecutionError(
            "FireRed runtime requires CUDA-enabled PyTorch and an NVIDIA GPU.",
            reason="cuda_unavailable",
            hint="install torch with the matching CUDA wheel index",
        )
    return True


def _resolve_model_dir(model: str) -> Path:
    candidate = Path(model).expanduser()
    if candidate.is_dir():
        return candidate.resolve()

    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except ImportError as exc:
        raise MissingDependencyError(
            "huggingface_hub is required to download FireRed models",
            reason="huggingface_hub_not_installed",
        ) from exc

    try:
        path = snapshot_download(repo_id=model)
    except Exception as exc:
        raise ProviderExecutionError(
            f"failed to download FireRed model {model!r}: {exc}",
            reason="model_download_failed",
        ) from exc
    return Path(path)


def _split_sentences(text: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p and p.strip()]
    return parts or [text]


def _segments_from_words(
    words: tuple[firered_asr_wrapper.FireRedASRWord, ...],
) -> list[dict[str, Any]]:
    """Group word-level timestamps into sentence segments split on punctuation."""
    if not words:
        return []
    segments: list[dict[str, Any]] = []
    bucket: list[firered_asr_wrapper.FireRedASRWord] = []

    def flush(idx: int) -> None:
        if not bucket:
            return
        text = "".join(w.text for w in bucket).strip()
        segments.append({
            "index": idx,
            "start": float(bucket[0].start),
            "end": float(bucket[-1].end),
            "text": text,
            "words": [
                {"text": w.text, "start": float(w.start), "end": float(w.end)}
                for w in bucket
            ],
        })

    for w in words:
        bucket.append(w)
        if w.text and w.text[-1] in "。．！？!?.,":
            flush(len(segments))
            bucket = []
    if bucket:
        flush(len(segments))
    return segments


class FireRedASRRuntimeProvider:
    name = "firered-asr"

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
        use_gpu = _check_torch_cuda(device or "cuda")
        model_dir = _resolve_model_dir(model)

        opts: dict[str, Any] = dict(options or {})
        # `compute_type=float16/bfloat16` → engage `use_half` unless the
        # caller already set it explicitly.
        if "use_half" not in opts:
            ct = (compute_type or "").lower()
            if ct in ("float16", "fp16", "half", "bfloat16", "bf16"):
                opts["use_half"] = True
        opts["use_gpu"] = use_gpu
        # Surface word timestamps by default for the AED variant.
        asr_type = str(opts.pop("asr_type", "aed")).lower()
        if asr_type == "aed":
            opts.setdefault("return_timestamp", True)

        result = firered_asr_wrapper.transcribe(
            model_dir=model_dir,
            audio=audio,
            asr_type=asr_type,
            options=opts,
        )

        if result.words:
            segments = _segments_from_words(result.words)
            if not segments:
                segments = [{
                    "index": 0, "start": 0.0, "end": 0.0,
                    "text": result.text, "words": [],
                }]
        else:
            segments = [
                {"index": idx, "start": 0.0, "end": 0.0, "text": piece}
                for idx, piece in enumerate(_split_sentences(result.text))
            ]

        payload: dict[str, Any] = {
            "language": _canonical_language(language),
            "language_probability": None,
            "segments": segments,
            "firered": {
                "asr_type": result.asr_type,
                "api_version": result.api_version,
                "confidence": result.confidence,
                "duration_seconds": result.duration_seconds,
                "rtf": result.rtf,
                "model": model,
            },
        }
        return payload

    def health_check(self, *, environment_only: bool = False) -> tuple[bool, str]:
        try:
            import torch  # type: ignore
        except ImportError:
            return False, "torch is not installed"
        cuda_ok, cuda_detail = check_torch_cuda(torch, environment_only=environment_only)
        if not cuda_ok:
            return False, cuda_detail or "CUDA-enabled PyTorch is required"
        suffix = f" ({cuda_detail})" if cuda_detail else ""
        try:
            import fireredasr2s.fireredasr2  # noqa: F401  # type: ignore
            return True, f"fireredasr2 (v2) available{suffix}"
        except ImportError:
            pass
        try:
            import fireredasr.models.fireredasr  # noqa: F401  # type: ignore
            return True, f"fireredasr (v1) available; fireredasr2 missing{suffix}"
        except ImportError:
            return False, "fireredasr / fireredasr2 upstream code is not importable"

    def download_model(self, *, model: str) -> None:
        try:
            from huggingface_hub import snapshot_download  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "huggingface_hub is required to download FireRed models",
                reason="huggingface_hub_not_installed",
            ) from exc
        try:
            snapshot_download(repo_id=model)
        except Exception as exc:
            raise ProviderExecutionError(
                f"failed to download FireRed model {model!r}: {exc}",
                reason="model_download_failed",
            ) from exc
