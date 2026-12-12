"""``align`` subcommand."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_asr_runtime.providers import get_alignment_provider
from modoforge_asr_runtime.runtime import RUNTIME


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
    result = provider.align(
        audio=audio,
        input_payload=input_payload,
        model=args.model,
        device=args.device,
        language=args.language.strip(),
        batch_size=args.batch_size,
        window_size_sec=args.window_size_sec,
        context_size_sec=args.context_size_sec,
        max_audio_sec=args.max_audio_sec,
        max_dp_cells=args.max_dp_cells,
        ctc_chunk_by_anchors=args.ctc_chunk_by_anchors,
        ctc_min_anchor_gap_sec=args.ctc_min_anchor_gap_sec,
    )
    _emit_json(result, args.output)
    return 0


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
