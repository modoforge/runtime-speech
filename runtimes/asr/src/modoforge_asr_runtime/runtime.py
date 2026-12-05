"""Registered ASR runtime assembled from module-level declarations."""

from __future__ import annotations

import os
from pathlib import Path

from modoforge_runtime_common.runtime import create_runtime
from modoforge_asr_runtime.manifest import PROVIDERS
from modoforge_asr_runtime.param import COMMANDS, PARAMS


MODEL_DOMAIN = "asr"

RUNTIME = create_runtime(
    name="asr",
    package=__package__,
    description=(
        "Standalone ASR, VAD, and forced-alignment runtime. "
        "All operational parameters must be passed via explicit flags."
    ),
    providers=PROVIDERS,
    params=PARAMS,
    commands=COMMANDS,
    model_domain=MODEL_DOMAIN,
)


def configure_runtime_environment() -> None:
    root = RUNTIME.models_root
    cache_root = root / "_cache"
    modelscope_root = cache_root / "modelscope"
    hf_root = cache_root / "huggingface"
    hf_hub_root = hf_root / "hub"
    cache_env = {
        "XDG_CACHE_HOME": str(cache_root),
        "MODELSCOPE_CACHE": str(modelscope_root),
        "HF_HOME": str(hf_root),
        "HF_HUB_CACHE": str(hf_hub_root),
        "HUGGINGFACE_HUB_CACHE": str(hf_hub_root),
    }
    for key, value in cache_env.items():
        Path(value).mkdir(parents=True, exist_ok=True)
        os.environ[key] = value
    (root / "faster-whisper").mkdir(parents=True, exist_ok=True)


__all__ = ["MODEL_DOMAIN", "RUNTIME", "configure_runtime_environment"]
