"""CLI parameter and command declarations for speech enhancement."""

from __future__ import annotations

from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec
from modoforge_speech_enhancement_runtime.manifest import DEFAULT_MODEL


PARAMS = {
    "provider": ParamSpec(
        key="provider", description="speech-enhancement provider name",
        example="clearvoice", request_sources=("top.provider",),
    ),
    "model": ParamSpec(
        key="model", description="model name passed to the provider",
        example=DEFAULT_MODEL, request_sources=("top.model",), provider_arg="model",
    ),
    "device": ParamSpec(
        key="device", description="execution device, e.g. cpu, cuda, or mps",
        example="cuda:0", request_sources=("top.device",), provider_arg="device",
    ),
    "audio": ParamSpec(
        key="audio", description="absolute path to the input audio file",
        example="/abs/input.wav", path_like_file=True,
        request_sources=("top.audio",), provider_arg="audio",
    ),
    "output-vocals": ParamSpec(
        key="output-vocals", description="absolute enhanced-speech output path",
        example="/abs/enhanced.wav", request_sources=("top.output_vocals",),
        provider_arg="output_audio",
    ),
    "output-background": ParamSpec(
        key="output-background", description="optional background-stem output path",
        example="/abs/background.wav", request_sources=("top.output_background",),
    ),
}

COMMANDS = {
    "separate": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device"), CommandParameter("audio", True),
            CommandParameter("output-vocals", True), CommandParameter("output-background"),
        ),
        providers=(("speech-enhancement", "clearvoice"),),
    ),
}


__all__ = ["COMMANDS", "PARAMS"]
