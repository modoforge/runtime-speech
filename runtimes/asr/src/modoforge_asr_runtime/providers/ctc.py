"""CTC forced-alignment runtime provider.

Wraps the ``ctc-forced-aligner`` package. The provider runs a single
master-token DP over the entire audio whenever the joint
``frames × tokens`` cell budget allows; otherwise it falls back to
chunked-master mode where the audio is partitioned at silent ASR
anchors and a complete master DP is run *per partition*. anchors are
**only** used to determine cut points — alignment within each partition
is still driven by the master-token sequence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langcodes import Language

from modoforge_runtime_common.errors import (
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_asr_runtime.providers.base import ForcedAlignmentRuntimeProvider


PROVIDER_VERSION = "0.1.5"
DEFAULT_MAX_DP_CELLS = 8_000_000_000
DEFAULT_MAX_AUDIO_SEC = 3600
DEFAULT_CTC_SAMPLE_RATE = 16000


def _check_ctc_aligner() -> None:
    try:
        import ctc_forced_aligner  # noqa: F401
        import torch  # noqa: F401
    except ImportError as exc:
        raise MissingDependencyError(
            "ctc-forced-aligner is not installed; install with: "
            "pip install modoforge-asr-runtime[ctc]",
            reason="ctc_aligner_not_installed",
            hint="pip install modoforge-asr-runtime[ctc]",
        ) from exc


class CTCForcedAlignmentProvider(ForcedAlignmentRuntimeProvider):
    name = "ctc"
    version = PROVIDER_VERSION

    DEFAULT_MODEL = "MahmoudAshraf/mms-300m-1130-forced-aligner"
    DEFAULT_BATCH_SIZE = 16

    requires_segment_timestamps = False
    supported_languages: list[str] | None = None  # MMS multilingual
    emits_word_scores = True
    preferred_granularity = "word"
    language_overrides = {
        "zh": "char", "cmn": "char", "yue": "char",
        "nan": "char", "hak": "char", "wuu": "char",
        "ja": "char",
    }
    limits = {"max_dp_cells": DEFAULT_MAX_DP_CELLS,
              "max_audio_sec": DEFAULT_MAX_AUDIO_SEC}

    # ── public entrypoint ──────────────────────────────────────

    def align(
        self,
        *,
        audio: Path,
        input_payload: dict[str, Any],
        model: str,
        device: str,
        language: str,
        batch_size: int,
        window_size_sec: int = 30,
        context_size_sec: int = 2,
        max_audio_sec: int = DEFAULT_MAX_AUDIO_SEC,
        max_dp_cells: int = DEFAULT_MAX_DP_CELLS,
        ctc_chunk_by_anchors: bool = True,
        ctc_min_anchor_gap_sec: float = 0.4,
        **_,
    ) -> dict[str, Any]:
        _check_ctc_aligner()
        segments = self._parse_request(input_payload)

        if not segments:
            return self._build_response(
                granularity=_ctc_granularity(language), segments=[],
            )

        try:
            aligned = self._align_segments(
                audio=audio,
                segments=segments,
                model=model or self.DEFAULT_MODEL,
                device=device,
                language=language,
                batch_size=batch_size or self.DEFAULT_BATCH_SIZE,
                window_size_sec=window_size_sec,
                context_size_sec=context_size_sec,
                max_audio_sec=max_audio_sec,
                max_dp_cells=max_dp_cells,
                ctc_chunk_by_anchors=ctc_chunk_by_anchors,
                ctc_min_anchor_gap_sec=ctc_min_anchor_gap_sec,
            )
        except (MissingDependencyError, ProviderExecutionError):
            raise
        return self._build_response(
            granularity=_ctc_granularity(language), segments=aligned,
        )

    def health_check(self) -> tuple[bool, str]:
        try:
            _check_ctc_aligner()
            return True, "ctc-forced-aligner available"
        except MissingDependencyError as exc:
            return False, str(exc)

    def download_model(self, *, model: str, device: str) -> None:
        _check_ctc_aligner()
        try:
            import torch  # type: ignore
            from ctc_forced_aligner import load_alignment_model  # type: ignore

            load_alignment_model(
                device="cpu",
                dtype=torch.float32,
                model_path=model or self.DEFAULT_MODEL,
            )
        except MissingDependencyError:
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"failed to download ctc alignment model {model!r}: {exc}",
                reason="model_load_failed",
            ) from exc

    # ── core algorithm ─────────────────────────────────────────

    def _align_segments(
        self,
        *,
        audio: Path,
        segments: list[dict],
        model: str,
        device: str,
        language: str,
        batch_size: int,
        window_size_sec: int,
        context_size_sec: int,
        max_audio_sec: int,
        max_dp_cells: int,
        ctc_chunk_by_anchors: bool,
        ctc_min_anchor_gap_sec: float,
    ) -> list[dict]:
        import torch  # type: ignore
        from ctc_forced_aligner import (  # type: ignore
            load_audio,
        )
        try:
            from ctc_forced_aligner.alignment_utils import (  # type: ignore
                SAMPLING_FREQ as sampling_freq,
            )
        except Exception:
            sampling_freq = DEFAULT_CTC_SAMPLE_RATE

        lang_preproc = _ctc_preprocess_language(language)

        # SDK boundary (§4.5): only this provider's own policy checks
        # raise reason-mapped ``ProviderExecutionError``. Unknown
        # exceptions from torch / ctc_forced_aligner propagate so the
        # runtime CLI's outer handler emits a traceback + exit 2 (no
        # envelope), and the application layer fails hard.
        dtype = torch.float16 if device == "cuda" else torch.float32
        waveform = load_audio(str(audio), dtype=dtype, device=device)

        audio_sec = waveform.shape[-1] / sampling_freq
        est_chars = sum(len(s.get("text") or "") for s in segments)
        est_tokens = max(1, int(est_chars * 1.2))
        est_frames = int(audio_sec * 50)
        est_cells = est_frames * est_tokens

        effective_max = max_dp_cells
        if str(device).startswith(("mps", "cpu")):
            effective_max //= 4

        if audio_sec > max_audio_sec or est_cells > effective_max:
            if ctc_chunk_by_anchors and _has_usable_anchors(
                    segments, ctc_min_anchor_gap_sec):
                return self._run_chunked_master(
                    audio=audio,
                    waveform=waveform,
                    segments=segments,
                    model=model,
                    lang_preproc=lang_preproc,
                    device=device,
                    dtype=dtype,
                    batch_size=batch_size,
                    window_size_sec=window_size_sec,
                    context_size_sec=context_size_sec,
                    sample_rate=sampling_freq,
                    min_gap_sec=ctc_min_anchor_gap_sec,
                )
            raise ProviderExecutionError(
                f"audio={audio_sec:.0f}s, est_dp_cells={est_cells:.2e} "
                f"exceeds limit (max_audio={max_audio_sec}s, "
                f"max_dp={effective_max:.2e})",
                reason="audio_too_long",
                hint=(
                    "Run timestamp-refine first to get usable anchors, "
                    "then re-run with --ctc-chunk-by-anchors; "
                    "or split the video into shorter parts."
                ),
            )

        return self._run_master_dp(
            audio=audio,
            waveform=waveform,
            segments=segments,
            model=model,
            lang_preproc=lang_preproc,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            window_size_sec=window_size_sec,
            context_size_sec=context_size_sec,
        )

    def _run_master_dp(
        self,
        *,
        audio: Path,
        waveform,
        segments: list[dict],
        model: str,
        lang_preproc: str,
        device: str,
        dtype,
        batch_size: int,
        window_size_sec: int,
        context_size_sec: int,
    ) -> list[dict]:
        from ctc_forced_aligner import (  # type: ignore
            generate_emissions,
            get_alignments,
            get_spans,
            load_alignment_model,
            postprocess_results,
            preprocess_text,
        )

        # ── 1. preprocess master & per-segment ──────────────
        # SDK boundary (§4.5): unknown failures inside
        # ``preprocess_text`` propagate; only our own divergence check
        # below maps to a documented reason.
        joined = " ".join((s.get("text") or "").strip() for s in segments).strip()
        master_tokens, master_text_starred = preprocess_text(
            joined, romanize=True, language=lang_preproc,
        )
        per_seg_starred: list[list] = []
        for s in segments:
            text = (s.get("text") or "").strip()
            if not text:
                per_seg_starred.append([])
                continue
            _, ts = preprocess_text(
                text, romanize=True, language=lang_preproc,
            )
            per_seg_starred.append(list(ts))

        master_seq = [t for t in master_text_starred if t != "<star>"]
        stitched = [t for chunk in per_seg_starred
                    for t in chunk if t != "<star>"]
        if master_seq != stitched:
            diff_idx = next(
                (i for i, (a, b) in enumerate(zip(master_seq, stitched))
                 if a != b),
                min(len(master_seq), len(stitched)),
            )
            raise ProviderExecutionError(
                f"ctc preprocess diverges at master_idx={diff_idx}",
                reason="tokenize_divergence",
            )
        per_seg_n = [
            sum(1 for t in chunk if t != "<star>") for chunk in per_seg_starred
        ]

        # ── 2. forward + alignment ──────────────────────────
        # Current ctc-forced-aligner loads Hugging Face model IDs via
        # AutoModelForCTC.from_pretrained(...). Language selection belongs
        # to preprocess_text(language=...), not model_path.
        model_path = model
        if not model or model == "auto" or model == self.DEFAULT_MODEL:
            model_path = self.DEFAULT_MODEL
        # SDK boundary (§4.5): unknown SDK failures propagate.
        align_model, alignment_tokenizer, alignment_dictionary = load_alignment_model(
            device=device, dtype=dtype, model_path=model_path,
        )
        emissions, stride = generate_emissions(
            align_model, waveform,
            window_length=window_size_sec,
            context_length=context_size_sec,
            batch_size=batch_size,
        )
        segments_aligned, blank_token = get_alignments(
            emissions.cpu(), master_tokens, alignment_dictionary,
        )
        spans = get_spans(
            master_tokens,
            segments_aligned,
            alignment_tokenizer.decode(blank_token),
        )
        word_ts = postprocess_results(
            master_text_starred, spans, stride,
        )

        if len(word_ts) != sum(per_seg_n):
            raise ProviderExecutionError(
                f"ctc word count mismatch: expected={sum(per_seg_n)} "
                f"got={len(word_ts)}",
                reason="word_count_mismatch",
            )

        # ── 3. distribute back per segment ──────────────────
        out: list[dict] = []
        cursor = 0
        for seg, n in zip(segments, per_seg_n):
            seg_words = word_ts[cursor:cursor + n]
            cursor += n
            out.append(self._finalize_segment(seg, seg_words))
        return out

    # ── chunked master mode ────────────────────────────────────

    def _run_chunked_master(
        self,
        *,
        audio: Path,
        waveform,
        segments: list[dict],
        model: str,
        lang_preproc: str,
        device: str,
        dtype,
        batch_size: int,
        window_size_sec: int,
        context_size_sec: int,
        sample_rate: int,
        min_gap_sec: float,
    ) -> list[dict]:
        partitions = _partition_at_anchors(
            segments, waveform, sample_rate=sample_rate,
            min_gap_sec=min_gap_sec,
        )
        if not partitions:
            raise ProviderExecutionError(
                "no usable silent anchors >= min_gap_sec; cannot chunk.",
                reason="audio_too_long",
            )

        out: list[dict] = []
        for part_segs, part_waveform, part_offset in partitions:
            aligned = self._run_master_dp(
                audio=audio,
                waveform=part_waveform,
                segments=part_segs,
                model=model,
                lang_preproc=lang_preproc,
                device=device,
                dtype=dtype,
                batch_size=batch_size,
                window_size_sec=window_size_sec,
                context_size_sec=context_size_sec,
            )
            for seg in aligned:
                seg["start"] = float(seg["start"]) + part_offset
                seg["end"] = float(seg["end"]) + part_offset
                for w in seg.get("words") or []:
                    w["start"] = float(w["start"]) + part_offset
                    w["end"] = float(w["end"]) + part_offset
            out.extend(aligned)
        return out

    # ── per-segment finalize ───────────────────────────────────

    def _finalize_segment(
        self,
        seg: dict,
        word_entries: list[dict],
    ) -> dict:
        if not word_entries:
            return {
                "index": seg["index"],
                "status": "empty",
                "start": seg["start"],
                "end": seg["end"],
                "words": [],
                "method": "original_segments",
                "reason": "no_alignable_text",
            }

        words = [
            {
                "text": str(entry.get("text", "")),
                "start": float(entry.get("start", 0.0)),
                "end": float(entry.get("end", 0.0)),
                "score": (
                    None if entry.get("score") is None
                    else float(entry["score"])
                ),
            }
            for entry in word_entries
        ]
        return {
            "index": seg["index"],
            "status": "aligned",
            "start": float(words[0]["start"]),
            "end": float(max(w["end"] for w in words)),
            "words": words,
        }


_SINITIC_ISO3 = frozenset({"zho", "cmn", "yue", "nan", "hak", "wuu"})


def _ctc_preprocess_language(language: str) -> str:
    try:
        iso3 = Language.get(language).to_alpha3()
    except Exception as exc:
        raise ProviderExecutionError(
            f"cannot resolve CTC alignment language {language!r}",
            reason="unsupported_language",
        ) from exc
    if iso3 in _SINITIC_ISO3:
        return "chi"
    if iso3 == "jpn":
        return "jpn"
    return iso3


def _ctc_granularity(language: str) -> str:
    return "char" if _ctc_preprocess_language(language) in {"chi", "jpn"} else "word"


# ── anchor / partition helpers ─────────────────────────────────


def _has_usable_anchors(segments: list[dict], min_gap_sec: float) -> bool:
    for prev, nxt in zip(segments, segments[1:]):
        try:
            gap = float(nxt.get("start", 0.0)) - float(prev.get("end", 0.0))
        except Exception:
            continue
        if gap >= min_gap_sec:
            return True
    return False


def _partition_at_anchors(
    segments: list[dict],
    waveform,
    *,
    sample_rate: int,
    min_gap_sec: float,
) -> list[tuple[list[dict], object, float]]:
    """Split (segments, waveform) at silent anchor gaps.

    Returns a list of ``(part_segs, part_waveform, part_offset_sec)``.
    Each partition's segments are rebased to local time (start/end -=
    part_offset_sec).
    """
    if not segments:
        return []

    cuts: list[int] = []
    for i in range(1, len(segments)):
        prev_end = float(segments[i - 1].get("end", 0.0))
        nxt_start = float(segments[i].get("start", 0.0))
        if nxt_start - prev_end >= min_gap_sec:
            cuts.append(i)

    if not cuts:
        return []

    boundaries = [0, *cuts, len(segments)]
    partitions: list[tuple[list[dict], object, float]] = []
    total_samples = waveform.shape[-1]
    for start_i, end_i in zip(boundaries, boundaries[1:]):
        sub = segments[start_i:end_i]
        if not sub:
            continue
        if start_i == 0:
            offset_sec = 0.0
        else:
            prev_end = float(segments[start_i - 1].get("end", 0.0))
            cur_start = float(sub[0].get("start", 0.0))
            offset_sec = (prev_end + cur_start) / 2.0

        if end_i == len(segments):
            cut_end_sec = total_samples / sample_rate
        else:
            this_end = float(segments[end_i - 1].get("end", 0.0))
            next_start = float(segments[end_i].get("start", 0.0))
            cut_end_sec = (this_end + next_start) / 2.0

        s_start = max(0, int(offset_sec * sample_rate))
        s_end = min(total_samples, int(cut_end_sec * sample_rate))
        if s_end <= s_start:
            continue

        if waveform.dim() == 1:
            part_wave = waveform[s_start:s_end]
        else:
            part_wave = waveform[..., s_start:s_end]

        rebased = [
            {
                **dict(seg),
                "start": max(0.0, float(seg.get("start", 0.0)) - offset_sec),
                "end":   max(0.0, float(seg.get("end", 0.0)) - offset_sec),
            }
            for seg in sub
        ]
        partitions.append((rebased, part_wave, offset_sec))
    return partitions
