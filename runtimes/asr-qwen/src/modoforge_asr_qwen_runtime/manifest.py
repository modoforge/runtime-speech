"""Provider, model, and model-scan declarations."""

from __future__ import annotations

from pathlib import Path

from modoforge_runtime_common.model_scan import ModelScanRule


DEFAULT_ASR_MODEL = "Qwen/Qwen3-ASR-0.6B-hf"
DEFAULT_ALIGNER_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B-hf"

PROVIDERS = (
    {
        "provider": "qwen",
        "kind": "asr",
        "default_model": DEFAULT_ASR_MODEL,
        "supported_models": (
            {
                "id": "Qwen/Qwen3-ASR-0.6B-hf",
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf",
                "capabilities": ("asr", "language_identification", "long_form_transcription", "native_transformers", "cuda_required"),
                "supported_language_count": 52,
                "size_hint": "0.6B",
                "recommended_for": ("balanced_accuracy_throughput", "batch_transcription"),
            },
            {
                "id": "Qwen/Qwen3-ASR-1.7B-hf",
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf",
                "capabilities": ("asr", "language_identification", "long_form_transcription", "native_transformers", "cuda_required"),
                "supported_language_count": 52,
                "size_hint": "1.7B",
                "recommended_for": ("highest_open_source_quality", "batch_transcription"),
            },
        ),
        "features": {
            "language_input": "optional",
            "is_realtime": False,
            "requires_chunking": True,
            "requires_audio_url": False,
            "supports_segment_timestamps": True,
            "supports_word_timestamps": True,
            "supports_diarization": False,
        },
    },
    {
        "provider": "qwen-aligner",
        "kind": "alignment",
        "default_model": DEFAULT_ALIGNER_MODEL,
        "supported_models": (
            {
                "id": "Qwen/Qwen3-ForcedAligner-0.6B-hf",
                "status": "validated",
                "license": "Apache-2.0",
                "source": "https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf",
                "capabilities": ("forced_alignment", "word_timestamps", "text_preserving_alignment", "native_transformers", "cuda_required"),
                "supported_language_count": 11,
                "size_hint": "0.6B",
                "recommended_for": ("word_level_subtitle_alignment", "qwen_asr_timestamp_refinement"),
            },
        ),
        "features": {
            "requires_segment_timestamps": False,
            "supported_languages": ("de", "en", "es", "fr", "it", "ja", "ko", "pt", "ru", "yue", "zh"),
            "emits_word_scores": False,
            "default_granularity": "word",
        },
    },
)

def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    """Create provider scan rules from the runtime-registered model root."""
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
    "DEFAULT_ALIGNER_MODEL", "DEFAULT_ASR_MODEL", "PROVIDERS", "model_scan_rules",
]
