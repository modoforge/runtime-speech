"""``doctor`` subcommand — environment health-check."""

from __future__ import annotations

import argparse
import shutil

from modoforge_separation_runtime.providers import (
    get_diarization_provider,
    get_separation_provider,
)
from modoforge_separation_runtime.runtime import RUNTIME


def check_system(_args: argparse.Namespace) -> None:
    ffmpeg_path = shutil.which("ffmpeg")
    print(f"ffmpeg: {ffmpeg_path or 'NOT FOUND on PATH'}")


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


def check_separation_providers(_args: argparse.Namespace) -> None:
    print("separation providers:")
    for name in RUNTIME.provider_names(kind="separation"):
        ok, message = get_separation_provider(name).health_check()
        print(f"  {name}: {'OK' if ok else 'MISSING'} ({message})")


def check_diarization_providers(_args: argparse.Namespace) -> None:
    print("diarization providers:")
    for name in RUNTIME.provider_names(kind="diarization"):
        ok, message = get_diarization_provider(name).health_check()
        print(f"  {name}: {'OK' if ok else 'MISSING'} ({message})")


CHECKS = (
    check_system, check_torch, check_separation_providers,
    check_diarization_providers,
)


__all__ = ["CHECKS"]
