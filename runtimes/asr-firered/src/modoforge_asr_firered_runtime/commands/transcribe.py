"""``transcribe`` subcommand.

Exposes both the generic ASR runtime contract and the FireRed-specific
knobs (asr_type, beam search, decode bounds, AED smoothing, LLM
sampling, word-level timestamps).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from modoforge_asr_firered_runtime.errors import InvalidArgumentError
from modoforge_asr_firered_runtime.providers import get_asr_provider
from modoforge_asr_firered_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "transcribe")


def _collect_options(args: argparse.Namespace) -> dict[str, Any]:
    """Collect FireRed-specific options that the user actually set."""
    keys = (
        "asr_type", "use_half", "return_timestamps",
        "beam_size", "decode_max_len", "decode_min_len",
        "nbest", "softmax_smoothing", "aed_length_penalty", "eos_penalty",
        "repetition_penalty", "llm_length_penalty", "temperature",
    )
    out: dict[str, Any] = {}
    for k in keys:
        v = getattr(args, k, None)
        if v is not None:
            out[k] = v
    # Map CLI alias → upstream FireRedAsr2Config field name.
    if "return_timestamps" in out:
        out["return_timestamp"] = out.pop("return_timestamps")
    return out


def run(args: argparse.Namespace) -> int:
    audio = Path(args.audio)
    if not audio.is_file():
        raise InvalidArgumentError(f"audio file does not exist: {audio}")

    provider = get_asr_provider(args.provider)
    payload = provider.transcribe(
        audio=audio,
        model=args.model,
        device=args.device,
        compute_type=args.compute_type,
        language=args.language,
        options=_collect_options(args),
    )
    _emit_transcript(payload, output=args.output, as_json=args.json)
    return 0


def _emit_transcript(
    payload: dict[str, Any],
    *,
    output: str | None,
    as_json: bool,
) -> None:
    if as_json:
        content = json.dumps(payload, ensure_ascii=False)
    else:
        content = "\n".join(
            item["text"].strip()
            for item in payload.get("segments", [])
            if isinstance(item, dict)
            and isinstance(item.get("text"), str)
            and item["text"].strip()
        )
    if output:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
    else:
        print(content)
