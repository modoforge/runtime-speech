from __future__ import annotations

import argparse

from modoforge_speech_enhancement_runtime.providers import get_provider
from modoforge_speech_enhancement_runtime.runtime import RUNTIME


def check_torch(_args: argparse.Namespace) -> None:
    print("torch:")
    try:
        import torch  # type: ignore

        print(f"  version: {torch.__version__}")
        print(f"  cuda available: {bool(torch.cuda.is_available())}")
        mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        print(f"  mps available: {mps_ok}")
    except (ImportError, OSError) as exc:
        print(f"  unavailable ({exc.__class__.__name__})")

def check_providers(_args: argparse.Namespace) -> None:
    print("speech enhancement providers:")
    for name in RUNTIME.provider_names(kind="speech-enhancement"):
        ok, message = get_provider(name).health_check()
        print(f"  {name}: {'OK' if ok else 'MISSING'} ({message})")
CHECKS = (check_torch, check_providers)


__all__ = ["CHECKS"]