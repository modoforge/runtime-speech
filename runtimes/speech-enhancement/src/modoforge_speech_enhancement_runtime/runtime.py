"""Registered speech-enhancement runtime assembled from declarations."""

from __future__ import annotations

import os
from pathlib import Path

from modoforge_runtime_common.runtime import create_runtime
from modoforge_speech_enhancement_runtime.manifest import PROVIDERS
from modoforge_speech_enhancement_runtime.param import COMMANDS, PARAMS


RUNTIME = create_runtime(
    name="speech-enhancement",
    package=__package__,
    description=(
        "Standalone speech enhancement runtime. "
        "All operational parameters must be passed via explicit flags."
    ),
    providers=PROVIDERS,
    params=PARAMS,
    commands=COMMANDS,
)


def clearvoice_root() -> Path:
    return RUNTIME.models_root / "clearvoice"


def clearvoice_checkpoint_dir(model: str) -> Path:
    return clearvoice_root() / "checkpoints" / model


def configure_runtime_environment() -> None:
    model_root = RUNTIME.models_root
    cache_root = model_root / "_cache"
    hf_root = cache_root / "huggingface"
    hf_hub_root = hf_root / "hub"

    cache_env = {
        "XDG_CACHE_HOME": str(cache_root),
        "HF_HOME": str(hf_root),
        "HF_HUB_CACHE": str(hf_hub_root),
        "HUGGINGFACE_HUB_CACHE": str(hf_hub_root),
    }
    for key, value in cache_env.items():
        Path(value).mkdir(parents=True, exist_ok=True)
        os.environ[key] = value

    clearvoice_checkpoint_dir("").mkdir(parents=True, exist_ok=True)


__all__ = [
    "RUNTIME",
    "clearvoice_checkpoint_dir",
    "clearvoice_root",
    "configure_runtime_environment",
]
