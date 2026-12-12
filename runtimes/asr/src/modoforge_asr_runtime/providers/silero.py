"""Silero VAD runtime provider."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_common.errors import (
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_asr_runtime.providers.base import VADRuntimeProvider


def _check_silero() -> None:
    try:
        import silero_vad  # noqa: F401
        import torch  # noqa: F401
    except ImportError as exc:
        raise MissingDependencyError(
            "silero-vad and torch are required for Silero VAD"
        ) from exc


class SileroVADProvider(VADRuntimeProvider):
    name = "silero"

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
        _check_silero()
        try:
            import torch  # type: ignore
            from silero_vad import (  # type: ignore
                get_speech_timestamps,
                load_silero_vad,
                read_audio,
            )

            resolved_device = device
            if resolved_device == "auto":
                resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

            vad_model = load_silero_vad()
            try:
                vad_model = vad_model.to(resolved_device)
            except Exception:
                pass

            wav = read_audio(str(audio), sampling_rate=sample_rate)
            timestamps = get_speech_timestamps(
                wav,
                vad_model,
                sampling_rate=sample_rate,
                threshold=threshold,
                min_speech_duration_ms=int(min_speech_sec * 1000),
                min_silence_duration_ms=int(min_silence_sec * 1000),
                return_seconds=True,
            )
            windows = [
                [float(item["start"]), float(item["end"])]
                for item in timestamps
            ]

            return {"speech_windows": windows}
        except MissingDependencyError:
            raise
        except Exception as exc:
            raise ProviderExecutionError(f"silero VAD failed: {exc}") from exc

    def health_check(self) -> tuple[bool, str]:
        try:
            _check_silero()
            return True, "silero-vad available"
        except MissingDependencyError:
            return False, "silero-vad is not installed"

    def download_model(self, *, model: str, device: str) -> None:
        _check_silero()
        try:
            from silero_vad import load_silero_vad  # type: ignore

            load_silero_vad()
        except MissingDependencyError:
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"failed to prepare silero VAD model {model!r}: {exc}"
            ) from exc