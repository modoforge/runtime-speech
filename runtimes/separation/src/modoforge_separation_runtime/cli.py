"""CLI entrypoint for modoforge-separation-runtime."""

from __future__ import annotations

import argparse

from modoforge_runtime_common.runtime_cli import RuntimeCLI
from modoforge_separation_runtime.commands import (
    diarize,
    doctor,
    models_prefetch,
    models_pull,
    separate,
)
from modoforge_separation_runtime.manifest import model_scan_rules
from modoforge_separation_runtime.runtime import RUNTIME, configure_runtime_environment


def build_cli() -> RuntimeCLI:
    cli = RuntimeCLI(
        RUNTIME,
        prog="modoforge-separation-runtime",
        configure_environment=configure_runtime_environment,
        prepare_arguments=_prepare_arguments,
    )
    cli.register_command(
        "separate",
        add_arguments=separate.add_arguments,
        run=separate.run,
        help="separate vocals and background",
    )
    cli.register_command(
        "diarize",
        add_arguments=diarize.add_arguments,
        run=diarize.run,
        help="speaker diarization (RTTM output)",
    )
    cli.register_doctor(doctor.CHECKS)
    cli.register_manifest_provider()
    cli.register_manifest_install()
    cli.register_providers_list()
    cli.register_model_list(model_scan_rules(RUNTIME.models_root))
    cli.register_model_pull(models_pull)
    cli.register_model_prefetch(models_prefetch)
    return cli


def _prepare_arguments(args: argparse.Namespace) -> None:
    if not hasattr(args, "device"):
        return
    from modoforge_separation_runtime.device import resolve_device

    args.device = resolve_device(args.device)


def main(argv: list[str] | None = None) -> int:
    return build_cli().run(argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
