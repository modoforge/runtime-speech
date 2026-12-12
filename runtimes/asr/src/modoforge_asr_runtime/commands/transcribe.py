"""``transcribe`` subcommand."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_asr_runtime.providers import get_asr_provider
from modoforge_asr_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "transcribe")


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
        beam_size=args.beam_size,
        word_timestamps=args.word_timestamps,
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
