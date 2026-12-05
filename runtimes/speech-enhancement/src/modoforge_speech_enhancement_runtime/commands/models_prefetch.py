from __future__ import annotations

import argparse

from modoforge_runtime_common.model_download_output import ModelDownloadReporter
from modoforge_speech_enhancement_runtime.errors import InvalidArgumentError
from modoforge_speech_enhancement_runtime.providers import get_provider
from modoforge_speech_enhancement_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--providers", default=None, help="comma-separated providers; defaults to all")
    parser.add_argument("--device", default=None, help="optional device hint passed to providers")


def run(args: argparse.Namespace) -> int:
    provider_names = _parse_providers(args.providers)
    total_models = sum(
        len(RUNTIME.model_ids("speech-enhancement", name))
        for name in provider_names
    )
    reporter = ModelDownloadReporter(
        runtime=RUNTIME.name,
        action="prefetch",
        providers=provider_names,
        total=total_models,
        device=args.device,
    )
    reporter.header()
    completed = 0
    for provider_name in provider_names:
        provider = get_provider(provider_name)
        for model in RUNTIME.model_ids("speech-enhancement", provider_name):
            completed += 1
            span = reporter.start(
                index=completed,
                provider=provider_name,
                model=model,
                device=args.device,
            )
            provider.download_model(model=model, device=args.device)
            reporter.done(span)
    return 0


def _parse_providers(raw: str | None) -> list[str]:
    if raw is None:
        return list(RUNTIME.provider_names(kind="speech-enhancement"))
    names = [item.strip() for item in raw.split(",") if item.strip()]
    if not names:
        raise InvalidArgumentError("--providers must include at least one provider")
    supported = RUNTIME.provider_names(kind="speech-enhancement")
    unknown = [name for name in names if name not in supported]
    if unknown:
        raise InvalidArgumentError(
            f"unknown provider(s): {unknown!r}; supported: {sorted(supported)}"
        )
    return names