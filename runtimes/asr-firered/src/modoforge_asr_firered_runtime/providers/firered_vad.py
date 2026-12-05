"""FireRed VAD runtime provider.

Wraps the FireRedVAD upstream API and returns a speech-windows JSON payload
compatible with the ModoForge VAD envelope, augmented with FireRed
metadata (config snapshot, duration, api version).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from modoforge_asr_firered_runtime.errors import (
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_asr_firered_runtime.providers.base import VADRuntimeProvider
from modoforge_asr_firered_runtime.providers.firered_asr import (
    _check_torch_cuda,
    _resolve_model_dir,
)
from modoforge_asr_firered_runtime.wrappers import firered_vad_wrapper


class FireRedVADRuntimeProvider(VADRuntimeProvider):
    name = "firered-vad"

    def detect(
        self,
        *,
        audio: Path,
        model: str,
        device: str,
        options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        use_gpu = _check_torch_cuda(device or "cuda")
        model_dir = _resolve_model_dir(model)

        opts: dict[str, Any] = dict(options or {})
        opts["use_gpu"] = use_gpu

        result = firered_vad_wrapper.detect(
            model_dir=model_dir,
            audio=audio,
            options=opts,
        )

        payload: dict[str, Any] = {
            "speech_windows": [
                [float(start), float(end)] for start, end in result.windows
            ],
            "firered": {
                "api_version": result.api_version,
                "duration_seconds": result.duration_seconds,
                "model": model,
            },
        }
        return payload

    def health_check(self) -> tuple[bool, str]:
        try:
            import torch  # type: ignore

            if not torch.cuda.is_available():
                return False, "CUDA-enabled PyTorch is required"
        except ImportError:
            return False, "torch is not installed"
        try:
            import fireredasr2s.fireredvad  # noqa: F401  # type: ignore
            return True, "fireredvad (v2) available"
        except ImportError:
            pass
        try:
            import fireredasr2s.vad  # noqa: F401  # type: ignore
            return True, "fireredvad (legacy module path) available"
        except ImportError:
            return False, "fireredasr2s upstream code is not importable"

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
