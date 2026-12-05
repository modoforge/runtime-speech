from __future__ import annotations

import argparse

from modoforge_runtime_common.manifest_command import add_provider_identity_arguments
from modoforge_runtime_common.model_download_output import ModelDownloadReporter
from modoforge_speech_enhancement_runtime.providers import get_provider
from modoforge_speech_enhancement_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
	add_provider_identity_arguments(parser, RUNTIME)
	parser.add_argument("--model", required=True, help="model identifier to download")
	parser.add_argument("--device", default=None, help="optional device hint passed to the provider")


def run(args: argparse.Namespace) -> int:
	_kind, provider_name = RUNTIME.resolve_provider(kind=args.kind, provider=args.provider)
	reporter = ModelDownloadReporter(
		runtime=RUNTIME.name,
		action="pull",
		providers=[provider_name],
		total=1,
		device=args.device,
	)
	reporter.header()
	span = reporter.start(
		index=1,
		provider=provider_name,
		model=args.model,
		device=args.device,
	)
	get_provider(provider_name).download_model(model=args.model, device=args.device)
	reporter.done(span)
	return 0