"""``models pull`` subcommand."""

from __future__ import annotations

import argparse
import os

from modoforge_runtime_common.manifest_command import add_provider_identity_arguments
from modoforge_runtime_common.model_download_output import ModelDownloadReporter
from modoforge_separation_runtime.providers import (
    get_diarization_provider,
    get_separation_provider,
)
from modoforge_separation_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_provider_identity_arguments(parser, RUNTIME)
    parser.add_argument("--model", required=True,
                        help="model identifier to download")


def run(args: argparse.Namespace) -> int:
    kind, provider_name = RUNTIME.resolve_provider(
        kind=args.kind, provider=args.provider,
    )

    reporter = ModelDownloadReporter(
        runtime=RUNTIME.name,
        action="pull",
        providers=[provider_name],
        total=1,
        device="cpu",
    )
    reporter.header()
    span = reporter.start(
        index=1,
        provider=provider_name,
        model=args.model,
        device="cpu",
    )
    if kind == "separation":
        get_separation_provider(provider_name).download_model(
            model=args.model, device="cpu",
        )
    else:
        get_diarization_provider(provider_name).download_model(
            model=args.model, device="cpu", hf_token=os.environ.get("HF_TOKEN"),
        )
    reporter.done(span)
    return 0
