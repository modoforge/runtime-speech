"""``models prefetch`` subcommand for batch model downloads."""

from __future__ import annotations

import argparse

from modoforge_runtime_common.model_download_output import ModelDownloadReporter
from modoforge_runtime_common.runtime import ProviderIdentity
from modoforge_runtime_common.errors import (
    InvalidArgumentError,
    MissingDependencyError,
)
from modoforge_asr_runtime.providers import (
    get_alignment_provider,
    get_asr_provider,
    get_vad_provider,
)
from modoforge_asr_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--providers",
        default=None,
        help=(
            "comma-separated kind:provider identities; an unambiguous provider "
            "name is also accepted; defaults to all known identities"
        ),
    )


def run(args: argparse.Namespace) -> int:
    identities = _parse_providers(args.providers)
    provider_labels = [f"{kind}:{provider}" for kind, provider in identities]
    explicit = args.providers is not None
    total_models = sum(len(RUNTIME.model_ids(*identity)) for identity in identities)
    reporter = ModelDownloadReporter(
        runtime=RUNTIME.name,
        action="prefetch",
        providers=provider_labels,
        total=total_models,
        device="cpu",
    )
    reporter.header()
    completed = 0

    for kind, provider_name in identities:
        try:
            provider = _get_provider(kind, provider_name)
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


def _get_provider(kind: str, name: str):
    if kind == "asr":
        return get_asr_provider(name)
    if kind == "vad":
        return get_vad_provider(name)
    if kind == "alignment":
        return get_alignment_provider(name)
    raise InvalidArgumentError(f"unsupported provider kind: {kind!r}")


def _parse_providers(raw: str | None) -> list[ProviderIdentity]:
    if raw is None:
        return list(RUNTIME.provider_identities())

    items = [item.strip() for item in raw.split(",") if item.strip()]
    if not items:
        raise InvalidArgumentError("--providers must include at least one provider")

    supported = RUNTIME.provider_identities()
    identities: list[ProviderIdentity] = []
    for item in items:
        if ":" in item:
            identity = tuple(item.split(":", 1))
            matches = [identity] if identity in supported else []
        else:
            matches = [identity for identity in supported if identity[1] == item]
        if len(matches) != 1:
            choices = [f"{kind}:{provider}" for kind, provider in supported]
            raise InvalidArgumentError(
                f"provider selection {item!r} must identify one of {choices!r}"
            )
        identities.append(matches[0])
    return identities
