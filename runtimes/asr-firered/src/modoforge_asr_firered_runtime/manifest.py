"""Provider, model, and model-scan declarations."""

from __future__ import annotations

from pathlib import Path

from modoforge_runtime_common.model_scan import ModelScanRule


DEFAULT_ASR_MODEL = "FireRedTeam/FireRedASR2-AED"
DEFAULT_VAD_MODEL = "FireRedTeam/FireRedVAD"

PROVIDERS: tuple[dict, ...] = (
    {
        "provider": "firered-asr",
        "kind": "asr",
        "default_model": DEFAULT_ASR_MODEL,
        "supported_models": (
            {
                "id": "FireRedTeam/FireRedASR2-AED",
                "status": "validated",
                "license": "unknown",
                "source": "https://huggingface.co/FireRedTeam/FireRedASR2-AED",
                "upstream": "https://github.com/FireRedTeam/FireRedASR2S",
                "capabilities": ("asr", "word_timestamps", "long_form_transcription", "cuda_required"),
                "supported_languages": ("zh", "en", "yue"),
                "recommended_for": ("mandarin_asr", "chinese_dialect_asr", "word_timestamp_transcription"),
            },
        ),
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
    {
        "provider": "firered-vad",
        "kind": "vad",
        "default_model": DEFAULT_VAD_MODEL,
        "supported_models": (
            {
                "id": "FireRedTeam/FireRedVAD",
                "status": "validated",
                "license": "unknown",
                "source": "https://huggingface.co/FireRedTeam/FireRedVAD",
                "upstream": "https://github.com/FireRedTeam/FireRedASR2S",
                "capabilities": ("vad", "speech_windows", "cuda_required"),
                "recommended_for": ("speech_activity_detection", "firered_transcription_preprocessing"),
            },
        ),
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    return {
        (str(metadata["kind"]), str(metadata["provider"])): ModelScanRule(
            domain_root=root,
            cache_root=root / "_cache",
            local_path_for=lambda _model_id: None,
            cache_kinds=("huggingface",),
        )
        for metadata in PROVIDERS
    }


__all__ = [
    "DEFAULT_ASR_MODEL", "DEFAULT_VAD_MODEL", "PROVIDERS", "model_scan_rules",
]
