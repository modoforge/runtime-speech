"""``vad`` subcommand.

Exposes the FireRedVAD smoothing/threshold/merging knobs in addition
to the standard ModoForge VAD contract.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from modoforge_asr_firered_runtime.errors import InvalidArgumentError
from modoforge_asr_firered_runtime.providers import get_vad_provider
from modoforge_asr_firered_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "vad")


def _collect_options(args: argparse.Namespace) -> dict[str, Any]:
    keys = (
        "use_half",
        "smooth_window_size", "speech_threshold",
        "min_speech_frame", "max_speech_frame",
        "min_silence_frame", "merge_silence_frame",
        "extend_speech_frame", "chunk_max_frame",
    )
    return {k: getattr(args, k) for k in keys if getattr(args, k, None) is not None}


def run(args: argparse.Namespace) -> int:
    audio = Path(args.audio)
    if not audio.is_file():
        raise InvalidArgumentError(f"audio file does not exist: {audio}")

    provider = get_vad_provider(args.provider)
    result = provider.detect(
        audio=audio,
        model=args.model,
        device=args.device,
        options=_collect_options(args),
    )
    _emit_json(result, args.output)
    return 0


def _emit_json(payload: dict, output: str | None) -> None:
    content = json.dumps(payload, ensure_ascii=False)
    if output:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
    else:
        print(content)
