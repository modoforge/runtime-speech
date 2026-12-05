"""``separate`` subcommand."""

from __future__ import annotations

import argparse
from pathlib import Path

from modoforge_separation_runtime.errors import InvalidArgumentError
from modoforge_separation_runtime.providers import get_separation_provider
from modoforge_separation_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "separate")


def run(args: argparse.Namespace) -> int:
    audio = Path(args.audio)
    if not audio.is_file():
        raise InvalidArgumentError(f"audio file does not exist: {audio}")

    output_vocals = Path(args.output_vocals)
    output_background = Path(args.output_background) if args.output_background else None

    provider = get_separation_provider(args.provider)
    provider.separate(
        audio=audio,
        output_vocals=output_vocals,
        output_background=output_background,
        model=args.model,
        device=args.device,
    )
    if not output_vocals.is_file():
        raise InvalidArgumentError(
            f"provider {args.provider!r} did not write vocals to {output_vocals}"
        )
    if output_background is not None and not output_background.is_file():
        raise InvalidArgumentError(
            f"provider {args.provider!r} did not write background to {output_background}"
        )
    return 0
