"""FunASR provider for ASR and VAD."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_common.errors import (
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_asr_runtime.providers.base import (
    ASRRuntimeProvider,
    VADRuntimeProvider,
)


def _check_funasr() -> None:
    try:
        import funasr  # noqa: F401
    except ImportError:
        raise MissingDependencyError(
            "funasr is not installed; "
            "install with: pip install modoforge-asr-runtime[funasr]"
        )


class FunASRASRProvider(ASRRuntimeProvider):
    name = "funasr"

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
        _check_funasr()
        try:
            from funasr import AutoModel

            asr_model = AutoModel(model=model, device=device)
            result = asr_model.generate(input=str(audio))

            segments = []
            for idx, item in enumerate(result):
                text = item.get("text", "")
                entry: dict = {
                    "index": idx,
                    "start": item.get("timestamp", [[0.0]])[0][0] / 1000.0
                    if item.get("timestamp")
                    else 0.0,
                    "end": item.get("timestamp", [[0.0, 0.0]])[-1][-1] / 1000.0
                    if item.get("timestamp")
                    else 0.0,
                    "text": text.strip(),
                    "translated": None,
                    "speaker_id": "unknown",
                    "words": [],
                    "metadata": {},
                    "processing_issues": [],
                }
                segments.append(entry)

            return {"language": language or "und", "segments": segments}

        except MissingDependencyError:
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"funasr transcription failed: {exc}"
            ) from exc

    def health_check(self) -> tuple[bool, str]:
        try:
            _check_funasr()
            return True, "funasr available"
        except MissingDependencyError:
            return False, "funasr is not installed"

    def download_model(self, *, model: str, device: str) -> None:
        _check_funasr()
        try:
            from funasr import AutoModel

            AutoModel(model=model, device="cpu")
        except MissingDependencyError:
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"failed to download funasr model {model!r}: {exc}"
            ) from exc


class FunASRVADProvider(VADRuntimeProvider):
    name = "funasr"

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
        _check_funasr()
        try:
            from funasr import AutoModel

            vad_model = AutoModel(model=model, device=device)
            result = vad_model.generate(input=str(audio))

            windows: list[list[float]] = []
            for item in result:
                if isinstance(item, dict) and "value" in item:
                    for pair in item["value"]:
                        windows.append(
                            [pair[0] / 1000.0, pair[1] / 1000.0]
                        )
                elif isinstance(item, (list, tuple)):
                    windows.append(
                        [item[0] / 1000.0, item[1] / 1000.0]
                    )

            return {"speech_windows": windows}

        except MissingDependencyError:
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"funasr VAD failed: {exc}"
            ) from exc

    def health_check(self) -> tuple[bool, str]:
        try:
            _check_funasr()
            return True, "funasr available"
        except MissingDependencyError:
            return False, "funasr is not installed"

    def download_model(self, *, model: str, device: str) -> None:
        _check_funasr()
        try:
            from funasr import AutoModel

            AutoModel(model=model, device="cpu")
        except MissingDependencyError:
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"failed to download funasr VAD model {model!r}: {exc}"
            ) from exc
