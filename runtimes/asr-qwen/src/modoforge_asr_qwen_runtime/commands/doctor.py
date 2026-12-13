"""``doctor`` subcommand — environment health-check."""

from __future__ import annotations

import argparse

from modoforge_asr_qwen_runtime.providers import (
    get_alignment_provider,
    get_asr_provider,
)
from modoforge_asr_qwen_runtime.runtime import RUNTIME


def check_torch(_args: argparse.Namespace) -> None:
    print("torch:")
    try:
        import torch  # type: ignore

        print(f"  version: {torch.__version__}")
        cuda_ok = bool(torch.cuda.is_available())
        print(f"  cuda available: {cuda_ok}")
        if cuda_ok:
            print(f"  cuda devices: {torch.cuda.device_count()}")
            print(f"  cuda name[0]: {torch.cuda.get_device_name(0)}")
        else:
            print("  Qwen GPU runtime requires CUDA-enabled PyTorch and an NVIDIA GPU.")
    except (ImportError, OSError) as exc:
        print(f"  unavailable ({exc.__class__.__name__})")
        print("  Qwen GPU runtime requires CUDA-enabled PyTorch and an NVIDIA GPU.")


def check_asr_providers(args: argparse.Namespace) -> None:
    print("asr providers:")
    for name in RUNTIME.provider_names(kind="asr"):
        ok, message = get_asr_provider(name).health_check(environment_only=args.environment_only)
        print(f"  {name}: {'OK' if ok else 'MISSING'} ({message})")


def check_alignment_providers(args: argparse.Namespace) -> None:
    print("alignment providers:")
    for name in RUNTIME.provider_names(kind="alignment"):
        ok, message = get_alignment_provider(name).health_check(environment_only=args.environment_only)
        print(f"  {name}: {'OK' if ok else 'MISSING'} ({message})")


CHECKS = (check_torch, check_asr_providers, check_alignment_providers)


__all__ = ["CHECKS"]
