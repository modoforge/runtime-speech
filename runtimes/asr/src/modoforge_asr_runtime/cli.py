"""CLI entrypoint for modoforge-asr-runtime."""

from __future__ import annotations

import argparse
from modoforge_runtime_common.runtime_cli import RuntimeCLI
from modoforge_asr_runtime.commands import (
    align,
    doctor,
    models_prefetch,
    models_pull,
    transcribe,
    vad,
)
from modoforge_asr_runtime.manifest import model_scan_rules
from modoforge_asr_runtime.runtime import RUNTIME, configure_runtime_environment


def build_cli() -> RuntimeCLI:
    cli = RuntimeCLI(
        RUNTIME,
        prog="modoforge-asr-runtime",
        configure_environment=configure_runtime_environment,
        prepare_arguments=_prepare_arguments,
    )
    cli.register_command(
        "transcribe",
        add_arguments=transcribe.add_arguments,
        run=transcribe.run,
        help="transcribe audio to text",
    )
    cli.register_command(
        "vad",
        add_arguments=vad.add_arguments,
        run=vad.run,
        help="voice activity detection",
    )
    cli.register_command(
        "align",
        add_arguments=align.add_arguments,
        run=align.run,
        help="forced-align segments to audio",
    )
    cli.register_doctor(doctor.CHECKS)
    cli.register_manifest_provider()
    cli.register_manifest_install()
    cli.register_providers_list()
    cli.register_model_list(model_scan_rules(RUNTIME.models_root))
    cli.register_model_pull(models_pull)
    cli.register_model_prefetch(models_prefetch)
    return cli


def build_parser() -> argparse.ArgumentParser:
    """Return the assembled parser for callers that inspect the CLI surface."""
    return build_cli().parser


def _prepare_arguments(args: argparse.Namespace) -> None:
    if not hasattr(args, "device"):
        return
    from modoforge_asr_runtime.device import resolve_compute_type, resolve_device

    args.device = resolve_device(args.device)
    if hasattr(args, "compute_type"):
        args.compute_type = resolve_compute_type(args.compute_type, args.device)


def main(argv: list[str] | None = None) -> int:
    return build_cli().run(argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
