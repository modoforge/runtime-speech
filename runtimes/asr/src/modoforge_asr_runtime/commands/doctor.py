"""``doctor`` subcommand — environment health-check."""

from __future__ import annotations

import argparse
from modoforge_asr_runtime.providers import (
    get_alignment_provider,
    get_asr_provider,
    get_vad_provider,
)
from modoforge_asr_runtime.runtime import RUNTIME


def check_torch(_args: argparse.Namespace) -> None:
    print("torch:")
    try:
        import torch  # type: ignore

        print(f"  version: {torch.__version__}")
        print(f"  cuda available: {bool(torch.cuda.is_available())}")
        mps_ok = bool(
            getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        )
        print(f"  mps available: {mps_ok}")
    except (ImportError, OSError) as exc:
        print(f"  unavailable ({exc.__class__.__name__})")



def check_asr_providers(_args: argparse.Namespace) -> None:
    print("asr providers:")
    for name in RUNTIME.provider_names(kind="asr"):
        ok, message = get_asr_provider(name).health_check()
        print(f"  {name}: {'OK' if ok else 'MISSING'} ({message})")


def check_vad_providers(_args: argparse.Namespace) -> None:
    print("vad providers:")
    for name in RUNTIME.provider_names(kind="vad"):
        ok, message = get_vad_provider(name).health_check()
        print(f"  {name}: {'OK' if ok else 'MISSING'} ({message})")


def check_alignment_providers(_args: argparse.Namespace) -> None:
    print("alignment providers:")
    for name in RUNTIME.provider_names(kind="alignment"):
        ok, message = get_alignment_provider(name).health_check()
        print(f"  {name}: {'OK' if ok else 'MISSING'} ({message})")


CHECKS = (
    check_torch,
    check_asr_providers,
    check_vad_providers,
    check_alignment_providers,
)


__all__ = ["CHECKS"]
