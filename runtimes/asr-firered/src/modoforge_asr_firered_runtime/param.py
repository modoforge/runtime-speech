"""CLI parameter and command declarations for the FireRed runtime."""

from __future__ import annotations

from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec
from modoforge_asr_firered_runtime.manifest import DEFAULT_ASR_MODEL, DEFAULT_VAD_MODEL


PARAMS = {
    "provider": ParamSpec(
        key="provider", description="runtime provider name", example="firered-asr",
        request_sources=("top.provider",),
    ),
    "model": ParamSpec(
        key="model", description="Hugging Face model id or local model directory",
        example=DEFAULT_ASR_MODEL, request_sources=("top.model",), provider_arg="model",
    ),
    "device": ParamSpec(
        key="device", description="CUDA execution device, e.g. cuda or cuda:0",
        example="cuda:0", request_sources=("top.device",), provider_arg="device",
    ),
    "compute-type": ParamSpec(
        key="compute-type", description="model compute dtype; defaults from the resolved device",
        example="float16", request_sources=("top.compute_type",), provider_arg="compute_type",
    ),
    "language": ParamSpec(
        key="language", description="optional BCP 47 language hint; omit for detection",
        example="zh-CN", request_sources=("top.language",), provider_arg="language",
    ),
    "audio": ParamSpec(
        key="audio", description="absolute path to the input audio file",
        example="/abs/input.wav", path_like_file=True,
        request_sources=("top.audio",), provider_arg="audio",
    ),
    "output": ParamSpec(
        key="output", description="optional output path; defaults to stdout",
        example="/abs/output.json", request_sources=("top.output",),
    ),
    "json": ParamSpec(
        key="json", description="emit complete transcript JSON instead of text",
        example=True, default=False, action="store_true", request_sources=("top.json",),
    ),
    "asr-type": ParamSpec(
        key="asr-type", description="FireRedASR2 model variant",
        example="aed", default="aed", choices=("aed", "llm"),
        request_sources=("top.asr_type",), engine_options_key="asr_type",
    ),
    "use-half": ParamSpec(
        key="use-half", description="force fp16 inference",
        example=True, action="boolean_optional", request_sources=("top.use_half",),
        engine_options_key="use_half",
    ),
    "return-timestamps": ParamSpec(
        key="return-timestamps", description="emit word-level timestamps for AED models",
        example=True, action="boolean_optional", request_sources=("top.return_timestamps",),
        engine_options_key="return_timestamp",
    ),
    "beam-size": ParamSpec(
        key="beam-size", description="beam width for decoding", example=3, type=int,
        request_sources=("top.beam_size",), engine_options_key="beam_size",
    ),
    "decode-max-len": ParamSpec(
        key="decode-max-len", description="upper bound on decoded length; zero selects the upstream default",
        example=0, type=int, request_sources=("top.decode_max_len",),
        engine_options_key="decode_max_len",
    ),
    "decode-min-len": ParamSpec(
        key="decode-min-len", description="lower bound on decoded length for LLM models",
        example=0, type=int, request_sources=("top.decode_min_len",),
        engine_options_key="decode_min_len",
    ),
    "nbest": ParamSpec(
        key="nbest", description="number of AED hypotheses to keep", example=1, type=int,
        request_sources=("top.nbest",), engine_options_key="nbest",
    ),
    "softmax-smoothing": ParamSpec(
        key="softmax-smoothing", description="AED decode logit temperature",
        example=1.0, type=float, request_sources=("top.softmax_smoothing",),
        engine_options_key="softmax_smoothing",
    ),
    "aed-length-penalty": ParamSpec(
        key="aed-length-penalty", description="AED beam-search length penalty",
        example=0.0, type=float, request_sources=("top.aed_length_penalty",),
        engine_options_key="aed_length_penalty",
    ),
    "eos-penalty": ParamSpec(
        key="eos-penalty", description="AED end-of-sentence penalty",
        example=0.0, type=float, request_sources=("top.eos_penalty",),
        engine_options_key="eos_penalty",
    ),
    "repetition-penalty": ParamSpec(
        key="repetition-penalty", description="LLM repetition penalty",
        example=1.0, type=float, request_sources=("top.repetition_penalty",),
        engine_options_key="repetition_penalty",
    ),
    "llm-length-penalty": ParamSpec(
        key="llm-length-penalty", description="LLM length penalty",
        example=1.0, type=float, request_sources=("top.llm_length_penalty",),
        engine_options_key="llm_length_penalty",
    ),
    "temperature": ParamSpec(
        key="temperature", description="LLM sampling temperature",
        example=1.0, type=float, request_sources=("top.temperature",),
        engine_options_key="temperature",
    ),
    "smooth-window-size": ParamSpec(
        key="smooth-window-size", description="frames used to smooth speech probability",
        example=5, type=int, request_sources=("top.smooth_window_size",),
        engine_options_key="smooth_window_size",
    ),
    "speech-threshold": ParamSpec(
        key="speech-threshold", description="probability threshold for a speech frame",
        example=0.4, type=float, request_sources=("top.speech_threshold",),
        engine_options_key="speech_threshold",
    ),
    "min-speech-frame": ParamSpec(
        key="min-speech-frame", description="minimum speech-window length in frames",
        example=20, type=int, request_sources=("top.min_speech_frame",),
        engine_options_key="min_speech_frame",
    ),
    "max-speech-frame": ParamSpec(
        key="max-speech-frame", description="maximum speech-window length in frames",
        example=3000, type=int, request_sources=("top.max_speech_frame",),
        engine_options_key="max_speech_frame",
    ),
    "min-silence-frame": ParamSpec(
        key="min-silence-frame", description="minimum silence gap in frames",
        example=20, type=int, request_sources=("top.min_silence_frame",),
        engine_options_key="min_silence_frame",
    ),
    "merge-silence-frame": ParamSpec(
        key="merge-silence-frame", description="merge windows separated by fewer silent frames",
        example=4, type=int, request_sources=("top.merge_silence_frame",),
        engine_options_key="merge_silence_frame",
    ),
    "extend-speech-frame": ParamSpec(
        key="extend-speech-frame", description="extend detected windows on both sides",
        example=2, type=int, request_sources=("top.extend_speech_frame",),
        engine_options_key="extend_speech_frame",
    ),
    "chunk-max-frame": ParamSpec(
        key="chunk-max-frame", description="maximum number of frames processed per chunk",
        example=40000, type=int, request_sources=("top.chunk_max_frame",),
        engine_options_key="chunk_max_frame",
    ),
}

COMMANDS = {
    "transcribe": CommandSpec(
        parameters=(
            CommandParameter("provider"), CommandParameter("model", True),
            CommandParameter("device"), CommandParameter("compute-type"),
            CommandParameter("language"), CommandParameter("audio", True),
            CommandParameter("output"), CommandParameter("json"),
            CommandParameter("asr-type"), CommandParameter("use-half"),
            CommandParameter("return-timestamps"), CommandParameter("beam-size"),
            CommandParameter("decode-max-len"), CommandParameter("decode-min-len"),
            CommandParameter("nbest"), CommandParameter("softmax-smoothing"),
            CommandParameter("aed-length-penalty"), CommandParameter("eos-penalty"),
            CommandParameter("repetition-penalty"), CommandParameter("llm-length-penalty"),
            CommandParameter("temperature"),
        ),
        defaults={"provider": "firered-asr", "model": DEFAULT_ASR_MODEL},
        providers=(("asr", "firered-asr"),),
    ),
    "vad": CommandSpec(
        parameters=(
            CommandParameter("provider"), CommandParameter("model", True),
            CommandParameter("device"), CommandParameter("audio", True),
            CommandParameter("output"), CommandParameter("use-half"),
            CommandParameter("smooth-window-size"), CommandParameter("speech-threshold"),
            CommandParameter("min-speech-frame"), CommandParameter("max-speech-frame"),
            CommandParameter("min-silence-frame"), CommandParameter("merge-silence-frame"),
            CommandParameter("extend-speech-frame"), CommandParameter("chunk-max-frame"),
        ),
        defaults={"provider": "firered-vad", "model": DEFAULT_VAD_MODEL},
        providers=(("vad", "firered-vad"),),
    ),
}


__all__ = ["COMMANDS", "PARAMS"]
