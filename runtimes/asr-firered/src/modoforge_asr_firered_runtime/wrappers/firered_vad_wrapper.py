"""Thin wrapper around the FireRedVAD upstream API.

Primary target is the v2 API::

    from fireredasr2s.fireredvad import FireRedVad, FireRedVadConfig

    cfg = FireRedVadConfig(
        use_gpu=False,
        smooth_window_size=5, speech_threshold=0.4,
        min_speech_frame=20, max_speech_frame=2000,
        min_silence_frame=20, merge_silence_frame=0,
        extend_speech_frame=0, chunk_max_frame=30000,
    )
    vad = FireRedVad.from_pretrained(model_dir, cfg)
    result, probs = vad.detect(audio_path)
    # result -> {"dur": 2.32, "timestamps": [(0.44, 1.82)], "wav_path": ...}

We fall back to the legacy ``fireredasr2s.vad.FireRedVAD`` import if the
new module path is not present in the cloned upstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from modoforge_runtime_common.errors import (
    MissingDependencyError,
    ProviderExecutionError,
)


_VAD_CFG_KEYS = (
    "use_gpu", "use_half",
    "smooth_window_size", "speech_threshold",
    "min_speech_frame", "max_speech_frame",
    "min_silence_frame", "merge_silence_frame",
    "extend_speech_frame", "chunk_max_frame",
)


@dataclass(frozen=True)
class FireRedVADResult:
    windows: tuple[tuple[float, float], ...]
    duration_seconds: float | None = None
    api_version: str = "v2"
    raw: dict[str, Any] = field(default_factory=dict)


def _filter(opts: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in opts.items() if k in _VAD_CFG_KEYS and v is not None}


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_windows(windows: Any) -> tuple[tuple[float, float], ...]:
    if windows is None:
        return ()
    out: list[tuple[float, float]] = []
    for w in windows:
        try:
            start, end = float(w[0]), float(w[1])
        except (TypeError, ValueError, IndexError):
            continue
        out.append((start, end))
    return tuple(out)


def _try_v2(
    *,
    model_dir: Path,
    audio: Path,
    options: dict[str, Any],
) -> FireRedVADResult | None:
    try:
        from fireredasr2s.fireredvad import (  # type: ignore
            FireRedVad,
            FireRedVadConfig,
        )
    except ImportError:
        return None

    cfg_kwargs = _filter(options)
    try:
        cfg = FireRedVadConfig(**cfg_kwargs)
    except TypeError:
        safe: dict[str, Any] = {}
        for k, v in cfg_kwargs.items():
            try:
                FireRedVadConfig(**safe, **{k: v})
                safe[k] = v
            except TypeError:
                continue
        cfg = FireRedVadConfig(**safe)

    try:
        vad = FireRedVad.from_pretrained(str(model_dir), cfg)
        detect_out = vad.detect(str(audio))
    except (MissingDependencyError, ProviderExecutionError):
        raise
    except Exception as exc:
        raise ProviderExecutionError(
            f"FireRedVAD detection failed: {exc}",
            reason="model_inference_failed",
        ) from exc

    if isinstance(detect_out, tuple) and len(detect_out) >= 1:
        result = detect_out[0]
    else:
        result = detect_out

    if isinstance(result, dict):
        return FireRedVADResult(
            windows=_coerce_windows(result.get("timestamps")),
            duration_seconds=_to_float(result.get("dur")),
            api_version="v2",
            raw={k: v for k, v in result.items() if k != "timestamps"},
        )
    # Some intermediate snapshots return a plain list of windows.
    return FireRedVADResult(
        windows=_coerce_windows(result), api_version="v2")


def _try_legacy(
    *,
    model_dir: Path,
    audio: Path,
    options: dict[str, Any],
) -> FireRedVADResult:
    try:
        from fireredasr2s.vad import FireRedVAD  # type: ignore
    except ImportError as exc:
        raise MissingDependencyError(
            "FireRedVAD upstream code is not importable. Install the "
            "asr-firered runtime via runtimes/asr-firered/scripts/install/install.sh cuda.",
            reason="fireredvad_not_installed",
            hint="ensure fireredasr2s is on PYTHONPATH",
        ) from exc

    use_gpu = 1 if options.get("use_gpu", False) else 0
    try:
        vad = FireRedVAD.from_pretrained(str(model_dir))
        windows = vad.detect(str(audio), use_gpu=use_gpu)
    except (MissingDependencyError, ProviderExecutionError):
        raise
    except Exception as exc:
        raise ProviderExecutionError(
            f"FireRedVAD detection failed: {exc}",
            reason="model_inference_failed",
        ) from exc

    return FireRedVADResult(
        windows=_coerce_windows(windows), api_version="v1")


def detect(
    *,
    model_dir: Path,
    audio: Path,
    options: dict[str, Any] | None = None,
) -> FireRedVADResult:
    opts = dict(options or {})
    v2 = _try_v2(model_dir=model_dir, audio=audio, options=opts)
    if v2 is not None:
        return v2
    return _try_legacy(model_dir=model_dir, audio=audio, options=opts)
