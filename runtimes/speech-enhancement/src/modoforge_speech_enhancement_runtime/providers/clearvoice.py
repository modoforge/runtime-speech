from __future__ import annotations

import os
import shutil
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from modoforge_speech_enhancement_runtime._clearvoice_checkpoints import (
    checkpoint_complete,
)
from modoforge_speech_enhancement_runtime.errors import (
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_speech_enhancement_runtime.providers.base import SpeechEnhancementProvider
from modoforge_speech_enhancement_runtime.runtime import (
    clearvoice_checkpoint_dir,
    clearvoice_root,
)


class ClearVoiceProvider(SpeechEnhancementProvider):
    name = "clearvoice"

    def enhance(
        self,
        *,
        audio: Path,
        output_audio: Path,
        model: str,
        device: str,
    ) -> None:
        self._ensure_checkpoint(model)
        ClearVoice = self._require_clearvoice()
        try:
            with _clearvoice_workdir():
                engine = ClearVoice(task="speech_enhancement", model_names=[model])
                wav = engine(input_path=str(audio), online_write=False)
        except Exception as exc:
            raise ProviderExecutionError(f"clearvoice failed: {exc}") from exc

        output_audio.parent.mkdir(parents=True, exist_ok=True)
        self._write_wav(wav, output_audio, model=model)

    def health_check(self) -> tuple[bool, str]:
        try:
            import clearvoice  # noqa: F401
        except ImportError as exc:
            return False, f"clearvoice not importable: {exc}"
        return True, "clearvoice available"

    def download_model(self, *, model: str, device: str) -> None:
        self._ensure_checkpoint(model)

    def _ensure_checkpoint(self, model: str) -> Path:
        checkpoint_dir = clearvoice_checkpoint_dir(model)
        if checkpoint_complete(checkpoint_dir):
            return checkpoint_dir

        try:
            from huggingface_hub import snapshot_download  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "huggingface_hub is not installed; install the speech-enhancement runtime"
            ) from exc

        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(
                repo_id=f"alibabasglab/{model}",
                local_dir=str(checkpoint_dir),
            )
        except Exception as exc:
            self._download_checkpoint_files_direct(model, checkpoint_dir, exc)

        if not checkpoint_complete(checkpoint_dir):
            raise ProviderExecutionError(
                f"ClearVoice model {model!r} is incomplete in {checkpoint_dir}"
            )
        return checkpoint_dir

    @staticmethod
    def _download_checkpoint_files_direct(
        model: str,
        checkpoint_dir: Path,
        hub_exc: Exception,
    ) -> None:
        endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        repo_id = f"alibabasglab/{model}"
        try:
            for filename in ("last_best_checkpoint", "last_best_checkpoint.pt"):
                quoted = urllib.parse.quote(filename, safe="/")
                request = urllib.request.Request(
                    f"{endpoint}/{repo_id}/resolve/main/{quoted}",
                    headers={"User-Agent": "modoforge-speech-enhancement-runtime"},
                )
                destination = checkpoint_dir / filename
                partial = destination.with_suffix(destination.suffix + ".part")
                with urllib.request.urlopen(request, timeout=120) as response:
                    with partial.open("wb") as output:
                        shutil.copyfileobj(response, output)
                partial.replace(destination)
        except Exception as direct_exc:
            raise ProviderExecutionError(
                f"failed to download ClearVoice model {model!r}; "
                f"huggingface_hub failed with {hub_exc}; "
                f"direct download failed with {direct_exc}"
            ) from hub_exc

    def _require_clearvoice(self):
        try:
            from clearvoice import ClearVoice  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "clearvoice is not installed; install the speech-enhancement runtime"
            ) from exc
        return ClearVoice

    @staticmethod
    def _write_wav(wav, output_path: Path, *, model: str) -> None:
        import numpy as np  # type: ignore
        import soundfile as sf  # type: ignore

        sample_rate = _model_sample_rate(model)
        if isinstance(wav, str):
            data, sr = sf.read(wav)
            sf.write(output_path, data, sr)
            return
        try:
            import torch  # type: ignore

            if isinstance(wav, torch.Tensor):
                wav = wav.detach().cpu().numpy()
        except ImportError:
            pass
        wav = np.asarray(wav)
        if wav.ndim > 1 and wav.shape[0] in (1, 2):
            wav = wav.T
        sf.write(output_path, wav, sample_rate)


def _model_sample_rate(model: str) -> int:
    if "48K" in model:
        return 48000
    if "16K" in model:
        return 16000
    return 16000


@contextmanager
def _clearvoice_workdir():
    root = clearvoice_root()
    root.mkdir(parents=True, exist_ok=True)
    previous = Path.cwd()
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(previous)