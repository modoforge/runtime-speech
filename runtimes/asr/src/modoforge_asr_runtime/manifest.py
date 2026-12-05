"""Provider, model, and model-scan declarations."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

from modoforge_runtime_common.model_scan import ModelScanRule


_WHISPER_MULTILINGUAL_LANGUAGES: list[str] = [
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr",
    "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi",
    "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no",
    "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk",
    "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk",
    "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
    "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc",
    "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl",
    "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue",
]
_WHISPER_LANGUAGE_SOURCE = "https://github.com/openai/whisper/blob/main/whisper/tokenizer.py"
_SENSEVOICE_LANGUAGES: list[str] = ["zh", "yue", "en", "ja", "ko"]
_SENSEVOICE_LANGUAGE_SOURCE = "https://www.modelscope.cn/models/iic/SenseVoiceSmall"
_FUN_ASR_NANO_LANGUAGES: list[str] = ["zh", "en", "ja"]
_FUN_ASR_NANO_LANGUAGE_SOURCE = "https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512"
_FUN_ASR_MLT_NANO_LANGUAGES: list[str] = [
    "zh", "en", "yue", "ja", "ko", "vi", "id", "th", "ms", "tl",
    "ar", "hi", "bg", "hr", "cs", "da", "nl", "et", "fi", "el",
    "hu", "ga", "lv", "lt", "mt", "pl", "pt", "ro", "sk", "sl", "sv",
]
_FUN_ASR_MLT_NANO_LANGUAGE_SOURCE = "https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512"
_PARAFORMER_ZH_LANGUAGES: list[str] = ["zh"]
_PARAFORMER_ZH_LANGUAGE_SOURCE = "https://www.modelscope.cn/models/iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
_FSMN_VAD_LANGUAGES: list[str] = ["zh", "en"]
_FSMN_VAD_LANGUAGE_SOURCE = "https://huggingface.co/funasr/fsmn-vad"
_MMS_300M_1130_LANGUAGE_COUNT = 158
_MMS_300M_1130_LANGUAGE_SOURCE = "https://huggingface.co/MahmoudAshraf/mms-300m-1130-forced-aligner"
_FUNASR_ALIGNER_MODEL = "iic/speech_timestamp_prediction-v1-16k-offline"
_FUNASR_ALIGNER_SOURCE = "https://modelscope.cn/models/iic/speech_timestamp_prediction-v1-16k-offline"


_FUNASR_SENSEVOICE_MODEL = {
    "id": "iic/SenseVoiceSmall",
    "status": "validated",
    "license": "Apache-2.0",
    "source": "https://www.modelscope.cn/models/iic/SenseVoiceSmall",
    "capabilities": ["asr", "segment_timestamps", "language_identification", "speech_emotion_recognition", "audio_event_detection"],
    "supported_languages": list(_SENSEVOICE_LANGUAGES),
    "supported_language_count": len(_SENSEVOICE_LANGUAGES),
    "supported_language_source": _SENSEVOICE_LANGUAGE_SOURCE,
    "size_hint": "234M",
    "recommended_for": ["multilingual_asr", "speech_understanding", "cpu_inference"],
}
_FUNASR_NANO_MODEL = {
    "id": "FunAudioLLM/Fun-ASR-Nano-2512",
    "status": "validated",
    "license": "Apache-2.0",
    "source": "https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512",
    "capabilities": ["asr", "llm_asr", "chinese_dialects", "regional_accents", "lyrics", "rap_speech"],
    "supported_languages": list(_FUN_ASR_NANO_LANGUAGES),
    "supported_language_count": len(_FUN_ASR_NANO_LANGUAGES),
    "supported_language_source": _FUN_ASR_NANO_LANGUAGE_SOURCE,
    "size_hint": "800M",
    "recommended_for": ["gpu_asr", "contextual_transcription", "chinese_dialects"],
}
_FUNASR_MLT_NANO_MODEL = {
    "id": "FunAudioLLM/Fun-ASR-MLT-Nano-2512",
    "status": "validated",
    "license": "Apache-2.0",
    "source": "https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-MLT-Nano-2512",
    "capabilities": ["asr", "llm_asr", "multilingual_asr"],
    "supported_languages": list(_FUN_ASR_MLT_NANO_LANGUAGES),
    "supported_language_count": len(_FUN_ASR_MLT_NANO_LANGUAGES),
    "supported_language_source": _FUN_ASR_MLT_NANO_LANGUAGE_SOURCE,
    "size_hint": "800M",
    "recommended_for": ["gpu_asr", "multilingual_transcription", "east_southeast_asian_languages"],
}
_FUNASR_PARAFORMER_MODEL = {
    "id": "iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
    "status": "validated",
    "license": "Apache-2.0",
    "source": "https://www.modelscope.cn/models/iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
    "capabilities": ["asr", "segment_timestamps"],
    "supported_languages": list(_PARAFORMER_ZH_LANGUAGES),
    "supported_language_count": len(_PARAFORMER_ZH_LANGUAGES),
    "supported_language_source": _PARAFORMER_ZH_LANGUAGE_SOURCE,
    "size_hint": "220M",
    "recommended_for": ["chinese_offline_transcription", "long_audio_asr", "accurate_timestamps"],
}
_FUNASR_VAD_MODEL = {
    "id": "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
    "status": "validated",
    "license": "Apache-2.0",
    "source": "https://www.modelscope.cn/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
    "capabilities": ["vad", "speech_segmentation"],
    "supported_languages": list(_FSMN_VAD_LANGUAGES),
    "supported_language_count": len(_FSMN_VAD_LANGUAGES),
    "supported_language_source": _FSMN_VAD_LANGUAGE_SOURCE,
    "size_hint": "0.4M",
    "recommended_for": ["speech_activity_detection", "long_audio_segmentation"],
}


_ASR_PROVIDERS = (
    {
        "provider": "faster-whisper",
        "kind": "asr",
        "default_model": "Systran/faster-whisper-large-v3",
        "supported_models": [
            {
                "id": "Systran/faster-whisper-tiny",
                "status": "validated",
                "license": "MIT",
                "source": "https://huggingface.co/Systran/faster-whisper-tiny",
                "capabilities": ["asr", "word_timestamps", "segment_timestamps"],
                "supported_languages": list(_WHISPER_MULTILINGUAL_LANGUAGES),
                "supported_language_count": len(_WHISPER_MULTILINGUAL_LANGUAGES),
                "supported_language_source": _WHISPER_LANGUAGE_SOURCE,
                "size_hint": "smallest",
                "recommended_for": ["smoke_tests", "low_latency_cpu"],
            },
            {
                "id": "Systran/faster-whisper-base",
                "status": "validated",
                "license": "MIT",
                "source": "https://huggingface.co/Systran/faster-whisper-base",
                "capabilities": ["asr", "word_timestamps", "segment_timestamps"],
                "supported_languages": list(_WHISPER_MULTILINGUAL_LANGUAGES),
                "supported_language_count": len(_WHISPER_MULTILINGUAL_LANGUAGES),
                "supported_language_source": _WHISPER_LANGUAGE_SOURCE,
                "size_hint": "small",
                "recommended_for": ["fast_drafts", "low_resource_batching"],
            },
            {
                "id": "Systran/faster-whisper-small",
                "status": "validated",
                "license": "MIT",
                "source": "https://huggingface.co/Systran/faster-whisper-small",
                "capabilities": ["asr", "word_timestamps", "segment_timestamps"],
                "supported_languages": list(_WHISPER_MULTILINGUAL_LANGUAGES),
                "supported_language_count": len(_WHISPER_MULTILINGUAL_LANGUAGES),
                "supported_language_source": _WHISPER_LANGUAGE_SOURCE,
                "size_hint": "medium",
                "recommended_for": ["balanced_transcription"],
            },
            {
                "id": "Systran/faster-whisper-medium",
                "status": "validated",
                "license": "MIT",
                "source": "https://huggingface.co/Systran/faster-whisper-medium",
                "capabilities": ["asr", "word_timestamps", "segment_timestamps"],
                "supported_languages": list(_WHISPER_MULTILINGUAL_LANGUAGES),
                "supported_language_count": len(_WHISPER_MULTILINGUAL_LANGUAGES),
                "supported_language_source": _WHISPER_LANGUAGE_SOURCE,
                "size_hint": "large",
                "recommended_for": ["higher_accuracy"],
            },
            {
                "id": "Systran/faster-whisper-large-v3",
                "status": "validated",
                "license": "MIT",
                "source": "https://huggingface.co/Systran/faster-whisper-large-v3",
                "capabilities": ["asr", "word_timestamps", "segment_timestamps"],
                "supported_languages": list(_WHISPER_MULTILINGUAL_LANGUAGES),
                "supported_language_count": len(_WHISPER_MULTILINGUAL_LANGUAGES),
                "supported_language_source": _WHISPER_LANGUAGE_SOURCE,
                "size_hint": "largest",
                "recommended_for": ["best_quality", "multilingual_transcription"],
            },
        ],
        "features": {
            "language_input": "optional",
            "is_realtime": False,
            "requires_chunking": False,
            "requires_audio_url": False,
            "supports_segment_timestamps": True,
            "supports_word_timestamps": True,
            "supports_diarization": False,
        },
    },
    {
        "provider": "funasr",
        "kind": "asr",
        "default_model": "iic/SenseVoiceSmall",
        "supported_models": [
            _FUNASR_SENSEVOICE_MODEL,
            _FUNASR_NANO_MODEL,
            _FUNASR_MLT_NANO_MODEL,
            _FUNASR_PARAFORMER_MODEL,
        ],
        "features": {
            "language_input": "unsupported",
            "is_realtime": False,
            "requires_chunking": False,
            "requires_audio_url": False,
            "supports_segment_timestamps": True,
            "supports_word_timestamps": False,
            "supports_diarization": False,
        },
    },
)


_VAD_PROVIDERS = (
    {
        "provider": "silero",
        "kind": "vad",
        "default_model": "silero-vad",
        "supported_models": [
            {
                "id": "silero-vad",
                "status": "validated",
                "bundled": True,
                "license": "MIT",
                "source": "https://github.com/snakers4/silero-vad",
                "capabilities": ["vad"],
                "recommended_for": ["speech_activity_detection", "lightweight_vad"],
            },
        ],
    },
    {
        "provider": "funasr",
        "kind": "vad",
        "default_model": "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
        "supported_models": [_FUNASR_VAD_MODEL],
    },
)


_ALIGNMENT_PROVIDERS = (
    {
        "provider": "ctc",
        "kind": "alignment",
        "supported_models": [
            {
                "id": "MahmoudAshraf/mms-300m-1130-forced-aligner",
                "status": "validated",
                "license": "CC-BY-NC-4.0",
                "source": "https://huggingface.co/MahmoudAshraf/mms-300m-1130-forced-aligner",
                "capabilities": ["forced_alignment", "word_timestamps", "multilingual_alignment"],
                "supported_language_count": _MMS_300M_1130_LANGUAGE_COUNT,
                "supported_language_source": _MMS_300M_1130_LANGUAGE_SOURCE,
                "recommended_for": ["text_preserving_alignment", "multilingual_subtitle_timing"],
            },
        ],
        "default_model": "MahmoudAshraf/mms-300m-1130-forced-aligner",
        "features": {
            "requires_segment_timestamps": False,
            "emits_word_scores": True,
            "default_granularity": "word",
        },
    },
    {
        "provider": "funasr-aligner",
        "kind": "alignment",
        "supported_models": [
            {
                "id": _FUNASR_ALIGNER_MODEL,
                "status": "validated",
                "license": "Apache-2.0",
                "source": _FUNASR_ALIGNER_SOURCE,
                "capabilities": ["forced_alignment", "character_timestamps", "chinese_alignment"],
                "supported_languages": ["zh"],
                "supported_language_count": 1,
                "supported_language_source": _FUNASR_ALIGNER_SOURCE,
                "size_hint": "38M",
                "recommended_for": ["chinese_character_alignment", "text_preserving_alignment"],
            },
        ],
        "default_model": _FUNASR_ALIGNER_MODEL,
        "features": {
            "requires_segment_timestamps": False,
            "supported_languages": ["zh"],
            "emits_word_scores": False,
            "default_granularity": "char",
        },
    },
)


PROVIDERS = (
    *_ASR_PROVIDERS,
    *_VAD_PROVIDERS,
    *_ALIGNMENT_PROVIDERS,
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    """Create identity-keyed model scan rules under the runtime model root."""
    cache_root = root / "_cache"
    rules: dict[tuple[str, str], ModelScanRule] = {}
    for metadata in PROVIDERS:
        kind = str(metadata["kind"])
        provider = str(metadata["provider"])
        identity = (kind, provider)
        if provider in {"funasr", "funasr-aligner"}:
            cache_kinds = ("modelscope",)
        elif identity == ("vad", "silero"):
            cache_kinds = ("torch",)
        elif identity == ("alignment", "ctc"):
            cache_kinds = ("huggingface", "torch")
        else:
            cache_kinds = ("huggingface",)
        rules[identity] = ModelScanRule(
            domain_root=root,
            cache_root=cache_root,
            local_path_for=(
                lambda model_id, model_root=root, provider_name=provider:
                model_root / "faster-whisper" / model_id
                if provider_name == "faster-whisper" else
                _silero_model_path() if provider_name == "silero" else None
            ),
            cache_kinds=cache_kinds,
        )
    return rules


def _silero_model_path() -> Path | None:
    spec = find_spec("silero_vad")
    if spec is None or spec.origin is None:
        return None
    data = Path(spec.origin).resolve().parent / "data"
    model = data / "silero_vad.jit"
    return data if model.is_file() and model.stat().st_size > 0 else None


__all__ = ["PROVIDERS", "model_scan_rules"]
