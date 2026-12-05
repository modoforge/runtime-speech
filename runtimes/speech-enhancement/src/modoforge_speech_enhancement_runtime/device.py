"""Runtime-local execution device selection."""

from __future__ import annotations

from modoforge_runtime_common.device import device_family, torch_devices
from modoforge_speech_enhancement_runtime.errors import InvalidArgumentError


SUPPORTED_DEVICES = frozenset({"cpu", "cuda", "mps"})


def resolve_device(requested: str | None) -> str:
    """Return an explicit override or the best device visible to this runtime."""
    if requested and requested != "auto":
        device = requested.strip().lower()
        family = device_family(device)
        if family not in SUPPORTED_DEVICES:
            raise InvalidArgumentError(
                f"unsupported device {requested!r}; supported: cpu, cuda, cuda:N, mps"
            )
        cuda_available, mps_available = torch_devices()
        if family == "cuda" and not cuda_available or family == "mps" and not mps_available:
            raise InvalidArgumentError(f"requested device {device!r} is not available")
        return device
    cuda_available, mps_available = torch_devices()
    if cuda_available:
        return "cuda"
    if mps_available:
        return "mps"
    return "cpu"
