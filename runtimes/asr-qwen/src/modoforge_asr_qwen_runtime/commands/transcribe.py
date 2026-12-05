"""``transcribe`` subcommand."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

from modoforge_runtime_common.audit import write_request_audit
from modoforge_runtime_common.request import assemble_provider_kwargs, build_request_bags
from modoforge_asr_qwen_runtime.errors import InvalidArgumentError
from modoforge_asr_qwen_runtime.providers import get_asr_provider
from modoforge_asr_qwen_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "transcribe")


def run(args: argparse.Namespace) -> int:
    audio = Path(args.audio)
    if not audio.is_file():
        raise InvalidArgumentError(f"audio file does not exist: {audio}")

    provider = get_asr_provider(args.provider)
    bags = build_request_bags(
        top=vars(args), modoforge={}, extra_inference_args={}, load_options=None,
    )
    provider_kwargs = assemble_provider_kwargs(
        RUNTIME.parameters.provider_param_specs("transcribe"),
        bags,
        fixed={"audio": audio},
        provider_signature=inspect.signature(provider.transcribe).parameters,
    )
    _audit(args, audio=audio, provider_kwargs=provider_kwargs)
    payload = provider.transcribe(**provider_kwargs)
    _emit_transcript(payload, output=args.output, as_json=args.json)
    return 0


def _audit(
    args: argparse.Namespace,
    *,
    audio: Path,
    provider_kwargs: dict[str, Any],
) -> None:
    """Record execution controls without media bytes or transcript content."""
    write_request_audit(
        runtime_name=RUNTIME.name,
        payload={
            "command": "transcribe",
            "provider": args.provider,
            "audio": str(audio),
            "output": args.output,
            "options": {
                key: value for key, value in provider_kwargs.items() if key != "audio"
            },
        },
    )


def _emit_transcript(
    payload: dict[str, Any],
    *,
    output: str | None,
    as_json: bool,
) -> None:
    if as_json:
        content = json.dumps(payload, ensure_ascii=False)
    else:
        content = "\n".join(
            item["text"].strip()
            for item in payload.get("segments", [])
            if isinstance(item, dict)
            and isinstance(item.get("text"), str)
            and item["text"].strip()
        )
    if output:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
    else:
        print(content)
