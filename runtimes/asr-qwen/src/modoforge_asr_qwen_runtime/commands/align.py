"""``align`` subcommand."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any

from modoforge_runtime_common.audit import write_request_audit
from modoforge_runtime_common.request import assemble_provider_kwargs, build_request_bags
from modoforge_asr_qwen_runtime.errors import InvalidArgumentError
from modoforge_asr_qwen_runtime.providers import get_alignment_provider
from modoforge_asr_qwen_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "align")


def run(args: argparse.Namespace) -> int:
    audio = Path(args.audio)
    if not audio.is_file():
        raise InvalidArgumentError(f"audio file does not exist: {audio}")

    if args.language.strip().lower() == "auto":
        raise InvalidArgumentError("--language must be explicit (no 'auto')")

    input_payload = _read_input_payload(args.input_json)

    provider = get_alignment_provider(args.provider)
    bags = build_request_bags(
        top=vars(args), modoforge={}, extra_inference_args={}, load_options=None,
    )
    provider_kwargs = assemble_provider_kwargs(
        RUNTIME.parameters.provider_param_specs("align"),
        bags,
        fixed={
            "audio": audio,
            "input_payload": input_payload,
            "language": args.language.strip(),
        },
        provider_signature=inspect.signature(provider.align).parameters,
    )
    _audit(args, audio=audio, provider_kwargs=provider_kwargs, segment_count=len(input_payload.get("segments", [])))
    result = provider.align(**provider_kwargs)
    _emit_json(result, args.output)
    return 0


def _audit(
    args: argparse.Namespace,
    *,
    audio: Path,
    provider_kwargs: dict[str, Any],
    segment_count: int,
) -> None:
    """Record alignment controls without transcript text or request segments."""
    options = {
        key: value
        for key, value in provider_kwargs.items()
        if key not in {"audio", "input_payload", "language"}
    }
    write_request_audit(
        runtime_name=RUNTIME.name,
        payload={
            "command": "align",
            "provider": args.provider,
            "audio": str(audio),
            "input_json": args.input_json,
            "output": args.output,
            "language": args.language,
            "segment_count": segment_count,
            "options": options,
        },
    )


def _read_input_payload(value: str) -> dict[str, Any]:
    if value == "-":
        content = sys.stdin.read()
    else:
        input_path = Path(value)
        if not input_path.is_file():
            raise InvalidArgumentError(
                f"input segments JSON does not exist: {input_path}"
            )
        content = input_path.read_text(encoding="utf-8")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise InvalidArgumentError(f"input-json is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise InvalidArgumentError("input-json must contain a JSON object")
    return payload


def _emit_json(payload: dict, output: str | None) -> None:
    content = json.dumps(payload, ensure_ascii=False)
    if output:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
    else:
        print(content)
