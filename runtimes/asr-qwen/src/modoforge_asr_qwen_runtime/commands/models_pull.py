"""``models pull`` subcommand."""

from __future__ import annotations

import argparse

from modoforge_runtime_common.manifest_command import add_provider_identity_arguments
from modoforge_runtime_common.model_download_output import ModelDownloadReporter
from modoforge_asr_qwen_runtime.errors import InvalidArgumentError
from modoforge_asr_qwen_runtime.providers import (
    get_alignment_provider,
    get_asr_provider,
)
from modoforge_asr_qwen_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_provider_identity_arguments(parser, RUNTIME)
    parser.add_argument("--model", required=True,
                        help="HF model id to download")


def run(args: argparse.Namespace) -> int:
    kind, provider_name = RUNTIME.resolve_provider(
        kind=args.kind, provider=args.provider,
    )

    if kind == "asr":
        provider = get_asr_provider(provider_name)
    elif kind == "alignment":
        provider = get_alignment_provider(provider_name)
    else:
        raise InvalidArgumentError(
            f"provider {(kind, provider_name)!r} has no downloadable kind"
        )

    reporter = ModelDownloadReporter(
        runtime=RUNTIME.name,
        action="pull",
        providers=[provider_name],
        total=1,
    )
    reporter.header()
    span = reporter.start(index=1, provider=provider_name, model=args.model)
    provider.download_model(model=args.model)
    reporter.done(span)
    return 0
