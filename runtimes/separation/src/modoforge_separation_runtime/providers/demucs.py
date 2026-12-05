"""Demucs separation provider (subprocess-based)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import os
from pathlib import Path

from modoforge_separation_runtime.errors import (
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_separation_runtime.providers.base import SeparationRuntimeProvider


class DemucsProvider(SeparationRuntimeProvider):
    name = "demucs"

    def separate(
        self,
        *,
        audio: Path,
        output_vocals: Path,
        output_background: Path | None,
        model: str,
        device: str,
    ) -> None:
        self._require_demucs()
        with tempfile.TemporaryDirectory(prefix="demucs-") as tmp:
            tmp_dir = Path(tmp)
            cmd = [
                sys.executable, "-m", "demucs",
                "--name", model,
                "--device", device,
                "--two-stems", "vocals",
                "-o", str(tmp_dir),
                str(audio),
            ]
            self._run(cmd)

            stems_dir = tmp_dir / model / audio.stem
            if not stems_dir.is_dir():
                raise ProviderExecutionError(
                    f"demucs did not write stems under {stems_dir}"
                )
            vocals_src = self._first_existing(stems_dir, "vocals")
            output_vocals.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(vocals_src, output_vocals)

            if output_background is not None:
                bg_src = self._first_existing(stems_dir, "no_vocals")
                output_background.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(bg_src, output_background)

    def health_check(self) -> tuple[bool, str]:
        try:
            import demucs  # noqa: F401
        except ImportError as exc:
            return False, f"demucs not importable: {exc}"
        return True, "demucs available"

    def download_model(self, *, model: str, device: str) -> None:
        self._require_demucs()
        # demucs.pretrained will fetch + cache the model files.
        from demucs.pretrained import get_model  # type: ignore

        get_model(model)

    def _require_demucs(self) -> None:
        try:
            import demucs  # noqa: F401
        except ImportError as exc:
            raise MissingDependencyError(
                "demucs is not installed; install with extras [demucs] or [full]"
            ) from exc

    @staticmethod
    def _first_existing(stems_dir: Path, stem: str) -> Path:
        for ext in ("wav", "mp3", "flac"):
            candidate = stems_dir / f"{stem}.{ext}"
            if candidate.exists():
                return candidate
        raise ProviderExecutionError(f"stem {stem!r} not found in {stems_dir}")

    @staticmethod
    def _run(cmd: list[str]) -> None:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=dict(os.environ),
        )
        if result.returncode != 0:
            raise ProviderExecutionError(
                f"demucs failed (rc={result.returncode}): {result.stderr[-2000:]}"
            )
