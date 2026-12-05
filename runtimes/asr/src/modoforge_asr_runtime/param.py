"""CLI parameter and command declarations for the ASR runtime."""

from __future__ import annotations

from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec


COMPUTE_TYPE_CHOICES = (
    "auto", "int8", "int8_float16", "int8_bfloat16",
    "float16", "bfloat16", "float32",
)

PARAMS = {
    "provider": ParamSpec(
        key="provider",
        description="runtime provider name",
        example="faster-whisper",
        request_sources=("top.provider",),
    ),
    "model": ParamSpec(
        key="model",
        description="provider model id or local model name",
        example="Systran/faster-whisper-large-v3",
        request_sources=("top.model",),
        provider_arg="model",
    ),
    "device": ParamSpec(
        key="device",
        description="execution device, e.g. cpu, cuda, cuda:0, or mps",
        example="cuda:0",
        request_sources=("top.device",),
        provider_arg="device",
    ),
    "compute-type": ParamSpec(
        key="compute-type",
        description="model compute precision",
        example="float16",
        choices=COMPUTE_TYPE_CHOICES,
        request_sources=("top.compute_type",),
        provider_arg="compute_type",
    ),
    "language": ParamSpec(
        key="language",
        description="optional BCP 47 language hint; omit to enable provider detection",
        example="zh-CN",
        request_sources=("top.language",),
        provider_arg="language",
    ),
    "audio": ParamSpec(
        key="audio",
        description="absolute path to the input audio file",
        example="/abs/input.wav",
        path_like_file=True,
        request_sources=("top.audio",),
        provider_arg="audio",
    ),
    "output": ParamSpec(
        key="output",
        description="optional output path; defaults to stdout",
        example="/abs/output.json",
        request_sources=("top.output",),
    ),
    "json": ParamSpec(
        key="json",
        description="emit complete transcript JSON instead of text",
        example=True,
        default=False,
        action="store_true",
        request_sources=("top.json",),
    ),
    "beam-size": ParamSpec(
        key="beam-size",
        description="beam size for ASR decoding",
        example=5,
        default=5,
        type=int,
        request_sources=("top.beam_size",),
        provider_arg="beam_size",
    ),
    "word-timestamps": ParamSpec(
        key="word-timestamps",
        description="include word-level timestamps in ASR output",
        example=True,
        default=False,
        action="store_true",
        request_sources=("top.word_timestamps",),
        provider_arg="word_timestamps",
    ),
    "input-json": ParamSpec(
        key="input-json",
        description="absolute input segments JSON path, or '-' for stdin",
        example="/abs/segments.json",
        request_sources=("top.input_json",),
    ),
    "min-speech-sec": ParamSpec(
        key="min-speech-sec",
        description="minimum speech duration in seconds",
        example=0.25,
        default=0.25,
        type=float,
        request_sources=("top.min_speech_sec",),
        provider_arg="min_speech_sec",
    ),
    "min-silence-sec": ParamSpec(
        key="min-silence-sec",
        description="minimum silence duration in seconds",
        example=0.2,
        default=0.2,
        type=float,
        request_sources=("top.min_silence_sec",),
        provider_arg="min_silence_sec",
    ),
    "sample-rate": ParamSpec(
        key="sample-rate",
        description="audio sample rate used by providers that resample internally",
        example=16000,
        default=16000,
        type=int,
        request_sources=("top.sample_rate",),
        provider_arg="sample_rate",
    ),
    "threshold": ParamSpec(
        key="threshold",
        description="speech probability threshold",
        example=0.5,
        default=0.5,
        type=float,
        request_sources=("top.threshold",),
        provider_arg="threshold",
    ),
    "batch-size": ParamSpec(
        key="batch-size",
        description="alignment batch size hint",
        example=16,
        default=16,
        type=int,
        request_sources=("top.batch_size",),
        provider_arg="batch_size",
    ),
    "window-size-sec": ParamSpec(
        key="window-size-sec",
        description="CTC sliding window length in seconds",
        example=30,
        default=30,
        type=int,
        request_sources=("top.window_size_sec",),
        provider_arg="window_size_sec",
    ),
    "context-size-sec": ParamSpec(
        key="context-size-sec",
        description="CTC sliding window context overlap in seconds",
        example=2,
        default=2,
        type=int,
        request_sources=("top.context_size_sec",),
        provider_arg="context_size_sec",
    ),
    "max-audio-sec": ParamSpec(
        key="max-audio-sec",
        description="maximum accepted audio duration in seconds",
        example=3600,
        default=3600,
        type=int,
        request_sources=("top.max_audio_sec",),
        provider_arg="max_audio_sec",
    ),
    "max-dp-cells": ParamSpec(
        key="max-dp-cells",
        description="CTC joint frames-times-tokens DP cell safety ceiling",
        example=8_000_000_000,
        default=8_000_000_000,
        type=int,
        request_sources=("top.max_dp_cells",),
        provider_arg="max_dp_cells",
    ),
    "ctc-chunk-by-anchors": ParamSpec(
        key="ctc-chunk-by-anchors",
        description="partition long audio at silent ASR anchors",
        example=True,
        default=True,
        action="boolean_optional",
        request_sources=("top.ctc_chunk_by_anchors",),
        provider_arg="ctc_chunk_by_anchors",
    ),
    "ctc-min-anchor-gap-sec": ParamSpec(
        key="ctc-min-anchor-gap-sec",
        description="minimum silent anchor gap used for CTC partitions",
        example=0.4,
        default=0.4,
        type=float,
        request_sources=("top.ctc_min_anchor_gap_sec",),
        provider_arg="ctc_min_anchor_gap_sec",
    ),
}

COMMANDS = {
    "transcribe": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device"), CommandParameter("compute-type"),
            CommandParameter("language"), CommandParameter("audio", True),
            CommandParameter("output"), CommandParameter("json"),
            CommandParameter("beam-size"), CommandParameter("word-timestamps"),
        ),
        providers=(("asr", "faster-whisper"), ("asr", "funasr")),
    ),
    "vad": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device"), CommandParameter("audio", True),
            CommandParameter("output"), CommandParameter("min-speech-sec"),
            CommandParameter("min-silence-sec"), CommandParameter("sample-rate"),
            CommandParameter("threshold"),
        ),
        providers=(("vad", "silero"), ("vad", "funasr")),
    ),
    "align": CommandSpec(
        parameters=(
            CommandParameter("provider", True), CommandParameter("model", True),
            CommandParameter("device"), CommandParameter("language", True),
            CommandParameter("audio", True), CommandParameter("input-json", True),
            CommandParameter("output"), CommandParameter("batch-size"),
            CommandParameter("window-size-sec"), CommandParameter("context-size-sec"),
            CommandParameter("max-audio-sec"), CommandParameter("max-dp-cells"),
            CommandParameter("ctc-chunk-by-anchors"),
            CommandParameter("ctc-min-anchor-gap-sec"),
        ),
        providers=(("alignment", "ctc"), ("alignment", "funasr-aligner")),
    ),
}


__all__ = ["COMMANDS", "COMPUTE_TYPE_CHOICES", "PARAMS"]
