from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_common.model_scan import ModelScanRule
from modoforge_speech_enhancement_runtime._clearvoice_checkpoints import (
    checkpoint_complete,
)


DEFAULT_MODEL = "MossFormer2_SE_48K"


PROVIDERS: tuple[dict[str, Any], ...] = (
    {
        "provider": "clearvoice",
        "kind": "speech-enhancement",
        "default_model": DEFAULT_MODEL,
        "supported_models": (
            {
                "id": "MossFormer2_SE_48K",
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/alibabasglab/MossFormer2_SE_48K",
                "upstream": "https://github.com/modelscope/ClearerVoice-Studio",
                "capabilities": ("speech_enhancement", "denoise", "48khz"),
                "sample_rate": 48000,
            },
        ),
        "supports_background": False,
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    return {
        ("speech-enhancement", "clearvoice"): ModelScanRule(
            domain_root=root,
            cache_root=root / "_cache",
            local_path_for=lambda model_id: _clearvoice_checkpoint_path(root, model_id),
            cache_kinds=("huggingface",),
        ),
    }


def _clearvoice_checkpoint_path(root: Path, model_id: str) -> Path | None:
    path = root / "clearvoice" / "checkpoints" / model_id
    return path if checkpoint_complete(path) else None


__all__ = ["DEFAULT_MODEL", "PROVIDERS", "model_scan_rules"]