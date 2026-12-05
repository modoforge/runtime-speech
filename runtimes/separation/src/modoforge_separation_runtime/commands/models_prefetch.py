"""``models prefetch`` subcommand for batch model downloads."""

from __future__ import annotations

import argparse
import os

from modoforge_runtime_common.model_download_output import ModelDownloadReporter
from modoforge_runtime_common.runtime import ProviderIdentity
from modoforge_separation_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
)
from modoforge_separation_runtime.providers import (
    get_diarization_provider,
    get_separation_provider,
)
from modoforge_separation_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--providers",
        default=None,
        help=(
            "comma-separated provider names to prefetch; defaults to all known "
            "providers"
        ),
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="device hint accepted for CLI consistency; separation downloads use cpu",
    )


def run(args: argparse.Namespace) -> int:
    identities = _parse_providers(args.providers)
    provider_names = [provider for _kind, provider in identities]
    explicit = args.providers is not None
    total_models = sum(len(RUNTIME.model_ids(*identity)) for identity in identities)
    reporter = ModelDownloadReporter(
        runtime=RUNTIME.name,
        action="prefetch",
        providers=provider_names,
        total=total_models,
        device="cpu",
    )
    reporter.header()
    completed = 0

    for kind, provider_name in identities:
        if kind == "diarization":
            _prefetch_diarization_provider(
                provider_name=provider_name,
                hf_token=os.environ.get("HF_TOKEN"),
                explicit=explicit,
                reporter=reporter,
                completed=completed,
            )
            completed += len(RUNTIME.model_ids(kind, provider_name))
            continue

        try:
            provider = get_separation_provider(provider_name)
            for model in RUNTIME.model_ids(kind, provider_name):
                completed += 1
                span = reporter.start(
                    index=completed,
                    provider=provider_name,
                    model=model,
                    device="cpu",
                )
                provider.download_model(model=model, device="cpu")
                reporter.done(span)
        except MissingDependencyError:
            if explicit:
                raise
            reporter.skip(provider_name, "provider extra is not installed")

    return 0


def _parse_providers(raw: str | None) -> list[ProviderIdentity]:
    if raw is None:
        return list(RUNTIME.provider_identities())

    names = [item.strip() for item in raw.split(",") if item.strip()]
    if not names:
        raise InvalidArgumentError("--providers must include at least one provider")

    supported = RUNTIME.provider_identities()
    identities: list[ProviderIdentity] = []
    for item in names:
        if ":" in item:
            kind, provider = item.split(":", 1)
            identity = (kind, provider)
            matches = [identity] if identity in supported else []
        else:
            matches = [identity for identity in supported if identity[1] == item]
        if len(matches) != 1:
            raise InvalidArgumentError(
                f"provider selection {item!r} must identify one of "
                f"{[f'{kind}:{provider}' for kind, provider in supported]!r}"
            )
        identities.append(matches[0])
    return identities


def _prefetch_diarization_provider(
    *,
    provider_name: str,
    hf_token: str | None,
    explicit: bool,
    reporter: ModelDownloadReporter,
    completed: int,
) -> None:
    if not hf_token:
        if explicit:
            raise InvalidArgumentError(
                f"provider {provider_name!r} requires HF_TOKEN for model downloads"
            )
        reporter.skip(provider_name, "HF_TOKEN not provided for gated models")
        return

    try:
        provider = get_diarization_provider(provider_name)
        for offset, model in enumerate(
            RUNTIME.model_ids("diarization", provider_name), start=1,
        ):
            span = reporter.start(
                index=completed + offset,
                provider=provider_name,
                model=model,
                device="cpu",
            )
            provider.download_model(model=model, device="cpu", hf_token=hf_token)
            reporter.done(span)
    except MissingDependencyError:
        if explicit:
            raise
        reporter.skip(provider_name, "provider extra is not installed")
