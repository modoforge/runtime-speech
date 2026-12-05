"""CLI parameter and command declarations for the Qwen ASR runtime."""

from __future__ import annotations

from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec
from modoforge_asr_qwen_runtime.manifest import DEFAULT_ALIGNER_MODEL, DEFAULT_ASR_MODEL


ATTENTION_CHOICES = ("flash_attention_2", "sdpa", "eager")
COMPUTE_TYPE_CHOICES = ("bfloat16", "float16", "float32")

PARAMS = {
    "provider": ParamSpec(
        key="provider",
        description="runtime provider name",
        example="qwen",
        request_sources=("top.provider",),
    ),
    "model": ParamSpec(
        key="model",
        description="Hugging Face model id or local path",
        example=DEFAULT_ASR_MODEL,
        request_sources=("top.model",),
        provider_arg="model",
    ),
    "device": ParamSpec(
        key="device",
        description="CUDA execution device, e.g. cuda or cuda:0",
        example="cuda:0",
        request_sources=("top.device",),
        provider_arg="device",
    ),
    "compute-type": ParamSpec(
        key="compute-type",
        description="model compute dtype",
        example="bfloat16",
        choices=COMPUTE_TYPE_CHOICES,
        request_sources=("top.compute_type",),
        provider_arg="compute_type",
    ),
    "language": ParamSpec(
        key="language",
        description="optional BCP 47 language hint; omit to enable model detection",
        example="ja-JP",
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
    "max-new-tokens": ParamSpec(
        key="max-new-tokens",
        description="safety ceiling for generated tokens per audio; raise only for long inputs",
        example=256,
        default=256,
        type=int,
        request_sources=("top.max_new_tokens",),
        provider_arg="max_new_tokens",
    ),
    "attn-implementation": ParamSpec(
        key="attn-implementation",
        description="Qwen attention backend",
        example="flash_attention_2",
        choices=ATTENTION_CHOICES,
        request_sources=("top.attn_implementation",),
        provider_arg="attn_implementation",
    ),
    "enable-timestamps": ParamSpec(
        key="enable-timestamps",
        description="run the built-in forced aligner and emit timestamps",
        example=True,
        default=False,
        action="store_true",
        request_sources=("top.enable_timestamps",),
        provider_arg="enable_timestamps",
    ),
    "aligner-model": ParamSpec(
        key="aligner-model",
        description="forced-aligner model used for timestamped ASR",
        example=DEFAULT_ALIGNER_MODEL,
        default=DEFAULT_ALIGNER_MODEL,
        request_sources=("top.aligner_model",),
        provider_arg="aligner_model",
    ),
    "aligner-compute-type": ParamSpec(
        key="aligner-compute-type",
        description="forced-aligner dtype; defaults to ASR dtype",
        example="bfloat16",
        choices=COMPUTE_TYPE_CHOICES,
        request_sources=("top.aligner_compute_type",),
        provider_arg="aligner_compute_type",
    ),
    "input-json": ParamSpec(
        key="input-json",
        description="absolute input segments JSON path, or '-' for stdin",
        example="/abs/segments.json",
        request_sources=("top.input_json",),
    ),
    "batch-size": ParamSpec(
        key="batch-size",
        description="alignment batch size hint",
        example=8,
        default=8,
        type=int,
        request_sources=("top.batch_size",),
        provider_arg="batch_size",
    ),
}

COMMANDS = {
    "transcribe": CommandSpec(
        parameters=(
            CommandParameter("provider"), CommandParameter("model", True),
            CommandParameter("device"), CommandParameter("compute-type"),
            CommandParameter("language"), CommandParameter("audio", True),
            CommandParameter("output"), CommandParameter("json"),
            CommandParameter("max-new-tokens"),
            CommandParameter("attn-implementation"),
            CommandParameter("enable-timestamps"),
            CommandParameter("aligner-model"),
            CommandParameter("aligner-compute-type"),
        ),
        defaults={"provider": "qwen", "model": DEFAULT_ASR_MODEL},
        providers=(("asr", "qwen"),),
    ),
    "align": CommandSpec(
        parameters=(
            CommandParameter("provider"), CommandParameter("model"),
            CommandParameter("device"), CommandParameter("compute-type"),
            CommandParameter("language", True), CommandParameter("audio", True),
            CommandParameter("input-json", True), CommandParameter("output"),
            CommandParameter("batch-size"),
        ),
        defaults={"provider": "qwen-aligner", "model": "auto"},
        providers=(("alignment", "qwen-aligner"),),
    ),
}


__all__ = ["ATTENTION_CHOICES", "COMMANDS", "COMPUTE_TYPE_CHOICES", "PARAMS"]
