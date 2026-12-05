"""CLI parameter and command declarations for the separation runtime."""

from __future__ import annotations

from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec


PARAMS = {
    "provider": ParamSpec(
        key="provider",
        description="runtime provider name",
        example="demucs",
        request_sources=("top.provider",),
    ),
    "model": ParamSpec(
        key="model",
        description="model identifier passed to the provider",
        example="htdemucs",
        request_sources=("top.model",),
        provider_arg="model",
    ),
    "device": ParamSpec(
        key="device",
        description="execution device, e.g. cpu, cuda, cuda:N, or mps",
        example="cuda:0",
        request_sources=("top.device",),
        provider_arg="device",
    ),
    "audio": ParamSpec(
        key="audio",
        description="absolute path to the input audio file",
        example="/abs/input.wav",
        path_like_file=True,
        request_sources=("top.audio",),
        provider_arg="audio",
    ),
    "output-vocals": ParamSpec(
        key="output-vocals",
        description="absolute path where the vocals stem will be written",
        example="/abs/vocals.wav",
        request_sources=("top.output_vocals",),
        provider_arg="output_vocals",
    ),
    "output-background": ParamSpec(
        key="output-background",
        description="optional absolute path for the background stem",
        example="/abs/background.wav",
        request_sources=("top.output_background",),
        provider_arg="output_background",
    ),
    "output": ParamSpec(
        key="output",
        description="optional RTTM output path; defaults to stdout",
        example="/abs/diarization.rttm",
        request_sources=("top.output",),
    ),
    "num-speakers": ParamSpec(
        key="num-speakers",
        description="exact number of speakers",
        example=2,
        type=int,
        request_sources=("top.num_speakers",),
        provider_arg="num_speakers",
    ),
    "min-speakers": ParamSpec(
        key="min-speakers",
        description="minimum number of speakers",
        example=1,
        type=int,
        request_sources=("top.min_speakers",),
        provider_arg="min_speakers",
    ),
    "max-speakers": ParamSpec(
        key="max-speakers",
        description="maximum number of speakers",
        example=4,
        type=int,
        request_sources=("top.max_speakers",),
        provider_arg="max_speakers",
    ),
}

COMMANDS = {
    "separate": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device"), CommandParameter("audio", True),
            CommandParameter("output-vocals", True),
            CommandParameter("output-background"),
        ),
        providers=(("separation", "demucs"), ("separation", "roformer")),
    ),
    "diarize": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device"), CommandParameter("audio", True),
            CommandParameter("output"), CommandParameter("num-speakers"),
            CommandParameter("min-speakers"), CommandParameter("max-speakers"),
        ),
        providers=(("diarization", "pyannote"),),
    ),
}


__all__ = ["COMMANDS", "PARAMS"]
