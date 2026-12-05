"""``models prefetch`` subcommand for batch model downloads."""

from __future__ import annotations

import argparse

from modoforge_runtime_common.model_download_output import ModelDownloadReporter
from modoforge_runtime_common.runtime import ProviderIdentity
from modoforge_asr_qwen_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
)
from modoforge_asr_qwen_runtime.providers import (
    get_alignment_provider,
    get_asr_provider,
)
from modoforge_asr_qwen_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--providers",
        default=None,
        help="comma-separated provider names; defaults to all",
    )


def run(args: argparse.Namespace) -> int:
    identities = _parse_providers(args.providers)
    names = [provider for _kind, provider in identities]
    explicit = args.providers is not None
    total_models = sum(len(RUNTIME.model_ids(*identity)) for identity in identities)
    reporter = ModelDownloadReporter(
        runtime=RUNTIME.name,
        action="prefetch",
        providers=names,
        total=total_models,
    )
    reporter.header()
    completed = 0

    for kind, name in identities:
        try:
            if kind == "asr":
                provider = get_asr_provider(name)
            elif kind == "alignment":
                provider = get_alignment_provider(name)
            else:
                continue
            for model in RUNTIME.model_ids(kind, name):
                completed += 1
                span = reporter.start(index=completed, provider=name, model=model)
                provider.download_model(model=model)
                reporter.done(span)
        except MissingDependencyError:
            if explicit:
                raise
            reporter.skip(name, "provider extra is not installed")
    return 0


def _parse_providers(raw: str | None) -> list[ProviderIdentity]:
    if raw is None:
        return list(RUNTIME.provider_identities())
    items = [s.strip() for s in raw.split(",") if s.strip()]
    if not items:
        raise InvalidArgumentError("--providers must include at least one provider")
    supported = RUNTIME.provider_identities()
    identities: list[ProviderIdentity] = []
    for item in items:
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
