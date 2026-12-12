"""Provider, model, and model-scan declarations."""

from __future__ import annotations

from pathlib import Path

from modoforge_runtime_common.model_scan import ModelScanRule


_DEMUCS_MODEL_SIGNATURES = {
    "htdemucs": ("955717e8",),
    "htdemucs_ft": ("f7e0c4bc", "d12395a8", "92cfc3b6", "04573f0d"),
    "mdx_extra": ("e51eebcc", "a1d90b5c", "5d2d6c55", "cfa93e08"),
}

PROVIDERS = (
    {
        "provider": "demucs",
        "kind": "separation",
        "default_model": "htdemucs",
        "supported_models": (
            {
                "id": "htdemucs",
                "status": "validated",
                "license": "MIT",
                "source": "https://github.com/facebookresearch/demucs",
                "capabilities": ["music_separation", "vocals", "background", "four_stems"],
                "recommended_for": ["general_music_separation", "balanced_vocal_extraction"],
            },
            {
                "id": "htdemucs_ft",
                "status": "validated",
                "license": "MIT",
                "source": "https://github.com/facebookresearch/demucs",
                "capabilities": ["music_separation", "vocals", "background", "four_stems", "fine_tuned"],
                "recommended_for": ["harder_vocal_extraction", "quality_over_speed"],
            },
            {
                "id": "mdx_extra",
                "status": "validated",
                "license": "MIT",
                "source": "https://github.com/facebookresearch/demucs",
                "capabilities": ["music_separation", "vocals", "background"],
                "recommended_for": ["lightweight_or_legacy_compatible_flows"],
            },
        ),
        "features": {"supports_background": True},
    },
    {
        "provider": "roformer",
        "kind": "separation",
        "default_model": "bs_roformer_vocals_gabox.ckpt",
        "supported_models": (
            {
                "id": "bs_roformer_vocals_gabox.ckpt",
                "status": "validated",
                "license": "MIT",
                "source": "https://github.com/nomadkaraoke/python-audio-separator",
                "capabilities": ["music_separation", "vocals", "background", "roformer_checkpoint"],
                "recommended_for": ["dense_modern_mixes", "strong_vocal_isolation"],
            },
            {
                "id": "vocals_mel_band_roformer.ckpt",
                "status": "validated",
                "license": "MIT",
                "source": "https://github.com/nomadkaraoke/python-audio-separator",
                "capabilities": ["music_separation", "vocals", "background", "roformer_checkpoint"],
                "recommended_for": ["general_song_separation", "conservative_vocal_extraction"],
            },
        ),
        "features": {"supports_background": True},
    },
    {
        "provider": "pyannote",
        "kind": "diarization",
        "requires_keys": ["hf_token"],
        "default_model": "pyannote/speaker-diarization-community-1",
        "supported_models": (
            {
                "id": "pyannote/speaker-diarization-community-1",
                "status": "validated",
                "license": "openraille",
                "license_source": "https://huggingface.co/pyannote/speaker-diarization-community-1",
                "source": "https://huggingface.co/pyannote/speaker-diarization-community-1",
                "capabilities": ["speaker_diarization", "speaker_turns", "rttm"],
                "requires_acceptance": True,
                "recommended_for": ["meetings", "interviews", "multi_speaker_segmentation"],
            },
        ),
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    cache_root = root / "_cache"
    demucs_root = root / "demucs"
    demucs_checkpoints = cache_root / "torch" / "hub" / "checkpoints"
    roformer_root = root / "roformer"
    return {
        ("separation", "demucs"): ModelScanRule(
            domain_root=root,
            cache_root=cache_root,
            local_path_for=lambda model_id: _demucs_model_path(
                demucs_root, demucs_checkpoints, model_id,
            ),
            cache_kinds=("torch",),
            custom_path_roots=(demucs_root,),
            custom_id_for_local_path=_local_model_id,
        ),
        ("separation", "roformer"): ModelScanRule(
            domain_root=root,
            cache_root=cache_root,
            local_path_for=lambda model_id: _named_child(roformer_root, model_id),
            custom_path_roots=(roformer_root,),
            custom_id_for_local_path=_local_model_id,
        ),
        ("diarization", "pyannote"): ModelScanRule(
            domain_root=root,
            cache_root=cache_root,
            local_path_for=lambda _model_id: None,
            cache_kinds=("huggingface",),
        ),
    }


def _demucs_model_path(root: Path, checkpoints: Path, model_id: str) -> Path:
    local_path = _named_child(root, model_id)
    if local_path.exists():
        return local_path
    signatures = _DEMUCS_MODEL_SIGNATURES.get(model_id, ())
    checkpoint_paths: list[Path] = []
    for signature in signatures:
        matches = [
            path for path in checkpoints.glob(f"{signature}-*.th")
            if path.is_file() and path.stat().st_size > 0
        ]
        if not matches:
            return local_path
        checkpoint_paths.append(matches[0])
    if len(checkpoint_paths) == 1:
        return checkpoint_paths[0]
    return checkpoints if checkpoint_paths else local_path


def _named_child(root: Path, model_id: str) -> Path:
    path = root / model_id
    if path.exists():
        return path
    normalized = _normalize_id(model_id)
    if root.is_dir():
        for child in root.iterdir():
            if normalized and normalized in _normalize_id(child.name):
                return child
    return path


def _local_model_id(path: Path) -> str:
    return path.stem if path.is_file() else path.name


def _normalize_id(value: str) -> str:
    return "".join(ch.lower() for ch in value if ch.isalnum())


__all__ = ["PROVIDERS", "model_scan_rules"]
