from __future__ import annotations

import argparse
from pathlib import Path

from modoforge_speech_enhancement_runtime.errors import (
    InvalidArgumentError,
    UnsupportedOperationError,
)
from modoforge_speech_enhancement_runtime.providers import get_provider
from modoforge_speech_enhancement_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "separate")


def run(args: argparse.Namespace) -> int:
    if args.output_background:
        raise UnsupportedOperationError(
            "speech enhancement does not produce a background stem; "
            "do not pass --output-background"
        )

    audio = Path(args.audio)
    if not audio.is_file():
        raise InvalidArgumentError(f"audio file does not exist: {audio}")

    output_audio = Path(args.output_vocals)
    provider = get_provider(args.provider)
    provider.enhance(
        audio=audio,
        output_audio=output_audio,
        model=args.model,
        device=args.device,
    )
    if not output_audio.is_file():
        raise InvalidArgumentError(
            f"provider {args.provider!r} did not write output to {output_audio}"
        )
    return 0