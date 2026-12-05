"""RoFormer separation provider via the ``audio-separator`` package."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from modoforge_separation_runtime.errors import (
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_separation_runtime.providers.base import SeparationRuntimeProvider
from modoforge_separation_runtime.runtime import roformer_models_dir


class RoFormerProvider(SeparationRuntimeProvider):
    name = "roformer"

    def separate(
        self,
        *,
        audio: Path,
        output_vocals: Path,
        output_background: Path | None,
        model: str,
        device: str,
    ) -> None:
        Separator = self._require_separator()
        with tempfile.TemporaryDirectory(prefix="roformer-") as tmp:
            tmp_dir = Path(tmp)
            separator = Separator(
                model_file_dir=str(roformer_models_dir()),
                output_dir=str(tmp_dir),
                output_format="WAV",
            )
            separator.load_model(model_filename=model)
            produced = separator.separate(str(audio))
            if not produced:
                raise ProviderExecutionError(
                    "audio-separator returned no output files"
                )

            vocals_src = self._pick(produced, ("Vocals", "vocals"))
            if vocals_src is None:
                raise ProviderExecutionError(
                    f"audio-separator did not produce a vocals stem; got {produced}"
                )
            output_vocals.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tmp_dir / vocals_src, output_vocals)

            if output_background is not None:
                bg_src = self._pick(produced, ("Instrumental", "instrumental", "Background"))
                if bg_src is None:
                    raise ProviderExecutionError(
                        f"audio-separator did not produce a background stem; got {produced}"
                    )
                output_background.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(tmp_dir / bg_src, output_background)

    def health_check(self) -> tuple[bool, str]:
        try:
            from audio_separator.separator import Separator  # noqa: F401
        except ImportError as exc:
            return False, f"audio-separator not importable: {exc}"
        return True, "audio-separator available"

    def download_model(self, *, model: str, device: str) -> None:
        Separator = self._require_separator()
        with tempfile.TemporaryDirectory(prefix="roformer-dl-") as tmp:
            separator = Separator(
                model_file_dir=str(roformer_models_dir()),
                output_dir=tmp,
                output_format="WAV",
            )
            separator.load_model(model_filename=model)

    def _require_separator(self):
        try:
            from audio_separator.separator import Separator  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "audio-separator is not installed; "
                "install with extras [roformer] or [full]"
            ) from exc
        return Separator

    @staticmethod
    def _pick(filenames: list[str], hints: tuple[str, ...]) -> str | None:
        for name in filenames:
            for hint in hints:
                if hint in name:
                    return name
        return None
