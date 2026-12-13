"""Pytest environment and hardware isolation for modoforge-asr-runtime."""

from __future__ import annotations

import os
import sys
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

_ISOLATED_KEYS = frozenset({
    "HUGGINGFACE_HUB_CACHE",
    "MODELSCOPE_CACHE",
    "XDG_CACHE_HOME",
})


def _is_isolated_env(key: str) -> bool:
    if key in _ISOLATED_KEYS or key.startswith(("HF_", "TORCH_")):
        return True
    return key in {"MODOFORGE_HOME", "MODOFORGE_MODELS_DIR", "MODOFORGE_RUNTIMES_DIR"} or (
        key.startswith("MODOFORGE_") and key.endswith("_HOME")
    )


@pytest.fixture(autouse=True)
def _isolate_runtime_env(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[None]:
    if request.node.get_closest_marker("integration") is not None:
        yield
        return
    for key in list(os.environ):
        if _is_isolated_env(key):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MODOFORGE_HOME", str(tmp_path / ".modoforge"))
    try:
        yield
    finally:
        for key in list(os.environ):
            if _is_isolated_env(key):
                os.environ.pop(key, None)


@pytest.fixture(autouse=True)
def _default_cpu_torch(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if request.node.get_closest_marker("integration") is not None:
        return
    fake_torch = types.ModuleType("torch")
    setattr(fake_torch, "__version__", "test-cpu")
    setattr(fake_torch, "cuda", types.SimpleNamespace(is_available=lambda: False))
    setattr(
        fake_torch,
        "backends",
        types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
