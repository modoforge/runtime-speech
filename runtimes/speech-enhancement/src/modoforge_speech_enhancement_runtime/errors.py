"""Public speech-enhancement errors layered on the shared runtime SDK."""

from modoforge_runtime_common.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
    RuntimeError_,
    RuntimeErrorEnvelope,
    TimeoutRuntimeError,
    envelope_from_exc,
)


class UnsupportedOperationError(RuntimeError_):
    exit_code = 40
    envelope_type = "invalid_argument"
    reason = "unsupported_operation"


__all__ = [
    "RuntimeError_", "MissingDependencyError", "InvalidArgumentError",
    "ProviderExecutionError", "TimeoutRuntimeError", "UnsupportedOperationError",
    "RuntimeErrorEnvelope", "envelope_from_exc",
]