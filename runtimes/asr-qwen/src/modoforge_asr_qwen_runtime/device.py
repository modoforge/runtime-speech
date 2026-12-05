"""Runtime-local execution device selection for the CUDA-only Qwen runtime."""

from __future__ import annotations

from modoforge_runtime_common.device import device_family, torch_devices
from modoforge_asr_qwen_runtime.errors import InvalidArgumentError


SUPPORTED_DEVICES = frozenset({"cuda"})


def resolve_device(requested: str | None) -> str:
    """Preserve an explicit override; otherwise select this runtime's CUDA backend."""
    device = requested.strip().lower() if requested and requested != "auto" else "cuda"
    if device_family(device) not in SUPPORTED_DEVICES:
        raise InvalidArgumentError(
            f"unsupported device {requested!r}; this runtime requires cuda or cuda:N",
            reason="unsupported_device",
        )
    cuda_available, _ = torch_devices()
    if not cuda_available:
        raise InvalidArgumentError(
            "CUDA is required by this runtime but is not available",
            reason="device_unavailable",
        )
    return device


def resolve_compute_type(requested: str | None, device: str) -> str:
    """Qwen is CUDA-only; select its preferred dtype after device resolution."""
    if requested and requested != "auto":
        return requested
    return "bfloat16"
