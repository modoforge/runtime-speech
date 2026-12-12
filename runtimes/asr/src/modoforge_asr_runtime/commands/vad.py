"""``vad`` subcommand."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_asr_runtime.providers import get_vad_provider
from modoforge_asr_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "vad")


def run(args: argparse.Namespace) -> int:
    audio = Path(args.audio)
    if not audio.is_file():
        raise InvalidArgumentError(f"audio file does not exist: {audio}")

    provider = get_vad_provider(args.provider)
    result = provider.detect(
        audio=audio,
        model=args.model,
        device=args.device,
        min_speech_sec=args.min_speech_sec,
        min_silence_sec=args.min_silence_sec,
        sample_rate=args.sample_rate,
        threshold=args.threshold,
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
