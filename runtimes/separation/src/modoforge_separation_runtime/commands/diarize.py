"""``diarize`` subcommand."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from modoforge_separation_runtime.errors import InvalidArgumentError
from modoforge_separation_runtime.providers import get_diarization_provider
from modoforge_separation_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "diarize")


def run(args: argparse.Namespace) -> int:
    audio = Path(args.audio)
    if not audio.is_file():
        raise InvalidArgumentError(f"audio file does not exist: {audio}")

    provider = get_diarization_provider(args.provider)
    rttm = provider.diarize(
        audio=audio,
        model=args.model,
        device=args.device,
        hf_token=os.environ.get("HF_TOKEN"),
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
    )
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rttm, encoding="utf-8")
    else:
        sys.stdout.write(rttm)
    return 0
