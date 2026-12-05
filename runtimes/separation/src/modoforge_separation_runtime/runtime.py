"""Registered separation runtime assembled from module-level declarations."""

from __future__ import annotations

import os
from pathlib import Path

from modoforge_runtime_common.runtime import create_runtime
from modoforge_separation_runtime.manifest import PROVIDERS
from modoforge_separation_runtime.param import COMMANDS, PARAMS


RUNTIME = create_runtime(
    name="separation",
    package=__package__,
    description=(
        "Standalone vocal separation and diarization runtime. "
        "Operational parameters use explicit flags and credentials use environment variables."
    ),
    providers=PROVIDERS,
    params=PARAMS,
    commands=COMMANDS,
)


def demucs_models_dir() -> Path:
    return RUNTIME.models_root / "demucs"


def roformer_models_dir() -> Path:
    return RUNTIME.models_root / "roformer"


def configure_runtime_environment() -> None:
    model_root = RUNTIME.models_root
    cache_root = model_root / "_cache"
    hf_root = cache_root / "huggingface"
    hf_hub_root = hf_root / "hub"
    torch_root = cache_root / "torch"
    roformer_root = roformer_models_dir()

    cache_env = {
        "XDG_CACHE_HOME": str(cache_root),
        "HF_HOME": str(hf_root),
        "HF_HUB_CACHE": str(hf_hub_root),
        "HUGGINGFACE_HUB_CACHE": str(hf_hub_root),
        "TORCH_HOME": str(torch_root),
    }
    for key, value in cache_env.items():
        Path(value).mkdir(parents=True, exist_ok=True)
        os.environ[key] = value

    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    for path in (demucs_models_dir(), roformer_root):
        path.mkdir(parents=True, exist_ok=True)
    os.environ["AUDIO_SEPARATOR_MODEL_DIR"] = str(roformer_root)


__all__ = [
    "RUNTIME",
    "configure_runtime_environment",
    "demucs_models_dir",
    "roformer_models_dir",
]
