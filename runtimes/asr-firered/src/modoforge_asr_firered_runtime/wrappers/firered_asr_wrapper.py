"""Thin wrapper around the FireRedASR upstream API.

Primary target is the **v2** API shipped with FireRedASR2S::

    from fireredasr2s.fireredasr2 import FireRedAsr2, FireRedAsr2Config

    cfg = FireRedAsr2Config(
        use_gpu=True, use_half=False,
        beam_size=3, nbest=1,
        decode_max_len=0, decode_min_len=0,
        softmax_smoothing=1.25, aed_length_penalty=0.6, eos_penalty=1.0,
        return_timestamp=True,
        repetition_penalty=3.0, llm_length_penalty=1.0, temperature=1.0,
    )
    model = FireRedAsr2.from_pretrained("aed", model_dir, cfg)
    results = model.transcribe(uttids, wav_paths)

When the v2 module is not importable (older snapshot of the upstream
clone) we fall back to the v1 entrypoint::

    from fireredasr.models.fireredasr import FireRedAsr
    model = FireRedAsr.from_pretrained("aed", model_dir)
    results = model.transcribe(uttids, wav_paths, args)

Both paths return a list of dicts whose first item carries at least
``text`` and (for v2) ``confidence``, ``rtf``, ``dur_s``, ``timestamp``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from modoforge_runtime_common.errors import (
    MissingDependencyError,
    ProviderExecutionError,
)


@dataclass(frozen=True)
class FireRedASRWord:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class FireRedASRResult:
    text: str
    asr_type: str = "aed"
    api_version: str = "v2"
    confidence: float | None = None
    duration_seconds: float | None = None
    rtf: float | None = None
    words: tuple[FireRedASRWord, ...] = field(default_factory=tuple)
    raw: dict[str, Any] = field(default_factory=dict)


_AED_KEYS = (
    "use_gpu", "use_half",
    "beam_size", "nbest",
    "decode_max_len", "decode_min_len",
    "softmax_smoothing", "aed_length_penalty", "eos_penalty",
    "return_timestamp",
)
_LLM_KEYS = (
    "use_gpu", "use_half",
    "beam_size",
    "decode_max_len", "decode_min_len",
    "repetition_penalty", "llm_length_penalty", "temperature",
)


def _filter(opts: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: v for k, v in opts.items() if k in keys and v is not None}


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_words(timestamp_field: Any) -> tuple[FireRedASRWord, ...]:
    """Normalize the v2 ``timestamp`` field (list of ``(text, start_s, end_s)``)."""
    out: list[FireRedASRWord] = []
    if not timestamp_field:
        return ()
    for item in timestamp_field:
        try:
            text, start, end = item[0], float(item[1]), float(item[2])
        except (TypeError, ValueError, IndexError):
            continue
        out.append(FireRedASRWord(text=str(text), start=start, end=end))
    return tuple(out)


def _try_v2(
    *,
    model_dir: Path,
    audio: Path,
    asr_type: str,
    options: dict[str, Any],
) -> FireRedASRResult | None:
    try:
        from fireredasr2s.fireredasr2 import (  # type: ignore
            FireRedAsr2,
            FireRedAsr2Config,
        )
    except ImportError:
        return None

    keys = _AED_KEYS if asr_type == "aed" else _LLM_KEYS
    cfg_kwargs = _filter(options, keys)
    try:
        cfg = FireRedAsr2Config(**cfg_kwargs)
    except TypeError:
        # Upstream config signature drift — keep only the kwargs the
        # installed version still accepts.
        safe: dict[str, Any] = {}
        for k, v in cfg_kwargs.items():
            try:
                FireRedAsr2Config(**safe, **{k: v})
                safe[k] = v
            except TypeError:
                continue
        cfg = FireRedAsr2Config(**safe)

    try:
        model = FireRedAsr2.from_pretrained(asr_type, str(model_dir), cfg)
        results = model.transcribe(["utt0"], [str(audio)])
    except (MissingDependencyError, ProviderExecutionError):
        raise
    except Exception as exc:
        raise ProviderExecutionError(
            f"FireRedASR2 transcription failed: {exc}",
            reason="model_inference_failed",
        ) from exc

    if not results:
        raise ProviderExecutionError(
            "FireRedASR2 returned an empty result", reason="empty_result")

    head = results[0] if isinstance(results, list) else results
    text = (head.get("text") or "").strip()
    return FireRedASRResult(
        text=text,
        asr_type=asr_type,
        api_version="v2",
        confidence=_to_float(head.get("confidence")),
        duration_seconds=_to_float(head.get("dur_s")),
        rtf=_to_float(head.get("rtf")),
        words=_coerce_words(head.get("timestamp")),
        raw={k: head[k] for k in head if k not in ("timestamp",)},
    )


def _try_v1(
    *,
    model_dir: Path,
    audio: Path,
    options: dict[str, Any],
) -> FireRedASRResult:
    try:
        from fireredasr.models.fireredasr import FireRedAsr  # type: ignore
    except ImportError as exc:
        raise MissingDependencyError(
            "FireRedASR upstream code is not importable. Install the "
            "asr-firered runtime via runtimes/asr-firered/scripts/install/install.sh cuda.",
            reason="fireredasr_not_installed",
            hint="ensure fireredasr / fireredasr2s is on PYTHONPATH",
        ) from exc

    legacy_args = {
        "use_gpu": int(bool(options.get("use_gpu", True))),
        "beam_size": options.get("beam_size", 3),
        "nbest": options.get("nbest", 1),
        "decode_max_len": options.get("decode_max_len", 0),
        "softmax_smoothing": options.get("softmax_smoothing", 1.25),
        "aed_length_penalty": options.get("aed_length_penalty", 0.6),
        "eos_penalty": options.get("eos_penalty", 1.0),
    }

    try:
        model = FireRedAsr.from_pretrained("aed", str(model_dir))
        results = model.transcribe(["utt0"], [str(audio)], legacy_args)
    except (MissingDependencyError, ProviderExecutionError):
        raise
    except Exception as exc:
        raise ProviderExecutionError(
            f"FireRedASR transcription failed: {exc}",
            reason="model_inference_failed",
        ) from exc

    if not results:
        raise ProviderExecutionError(
            "FireRedASR returned an empty result", reason="empty_result")

    head = results[0]
    text = (head.get("text") or "").strip()
    return FireRedASRResult(
        text=text, asr_type="aed", api_version="v1",
        raw=dict(head),
    )


def transcribe(
    *,
    model_dir: Path,
    audio: Path,
    asr_type: str = "aed",
    options: dict[str, Any] | None = None,
) -> FireRedASRResult:
    if asr_type not in ("aed", "llm"):
        raise ProviderExecutionError(
            f"unknown FireRed asr_type: {asr_type!r} (expected 'aed' or 'llm')",
            reason="invalid_asr_type",
        )
    opts = dict(options or {})
    opts.setdefault("use_gpu", True)

    v2 = _try_v2(model_dir=model_dir, audio=audio, asr_type=asr_type, options=opts)
    if v2 is not None:
        return v2

    if asr_type == "llm":
        raise MissingDependencyError(
            "FireRedASR2-LLM requires the v2 upstream API "
            "(fireredasr2s.fireredasr2). Update your asr-firered install.",
            reason="fireredasr2_not_installed",
            hint="re-run runtimes/asr-firered/scripts/install/install.sh cuda",
        )
    return _try_v1(model_dir=model_dir, audio=audio, options=opts)
