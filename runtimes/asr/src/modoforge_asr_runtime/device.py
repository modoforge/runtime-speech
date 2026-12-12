"""Runtime-local execution device selection."""

from __future__ import annotations

from modoforge_runtime_common.device import device_family, torch_devices
from modoforge_runtime_common.errors import InvalidArgumentError


SUPPORTED_DEVICES = frozenset({"cpu", "cuda", "mps"})


def resolve_device(requested: str | None) -> str:
    """Return an explicit override or the best device visible to this runtime."""
    if requested and requested != "auto":
        device = requested.strip().lower()
        family = device_family(device)
        if family not in SUPPORTED_DEVICES:
            raise InvalidArgumentError(
                f"unsupported device {requested!r}; supported: cpu, cuda, cuda:N, mps",
                reason="unsupported_device",
            )
        cuda_available, mps_available = torch_devices()
        if family != "cpu" and not {
            "cuda": cuda_available, "mps": mps_available,
        }[family]:
            raise InvalidArgumentError(
                f"requested device {device!r} is not available",
                reason="device_unavailable",
            )
        return device
    cuda_available, mps_available = torch_devices()
    if cuda_available:
        return "cuda"
    if mps_available:
        return "mps"
    return "cpu"


def resolve_compute_type(requested: str | None, device: str) -> str:
    """Resolve the default precision only after the execution device is known."""
    if requested and requested != "auto":
        return requested
    return {"cuda": "float16", "mps": "float32", "cpu": "int8"}[device_family(device)]
