"""CLI surface tests for the alignment subcommand of modoforge-asr-runtime.

These tests stub out the heavy ML providers and verify only the CLI
contract: input-json carries segment facts, language is a CLI flag, and
success is signalled by exit code 0.
"""

from __future__ import annotations

import json
import io
import sys
import types
from pathlib import Path

import pytest

# Ensure the runtime wheel src is importable under tests.
_RUNTIME_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_RUNTIME_SRC) not in sys.path:
    sys.path.insert(0, str(_RUNTIME_SRC))

from modoforge_asr_runtime import cli, providers  # noqa: E402
from modoforge_asr_runtime.providers.base import (  # noqa: E402
    ForcedAlignmentRuntimeProvider,
)


# ── Stub provider ───────────────────────────────────────────────────


class StubAlignmentProvider(ForcedAlignmentRuntimeProvider):
    name = "stub"
    last_call: dict | None = None
    download_calls: list[dict] = []

    def align(self, **kwargs):  # accept arbitrary kwargs from the CLI
        input_data = kwargs["input_payload"]
        StubAlignmentProvider.last_call = {
            "audio": str(kwargs["audio"]),
            "input_payload": input_data,
            "model": kwargs["model"],
            "device": kwargs["device"],
            "language": kwargs["language"],
            "batch_size": kwargs["batch_size"],
        }
        refined = []
        for seg in input_data["segments"]:
            start = float(seg["start"]) + 0.02
            end = float(seg["end"]) - 0.02
            refined.append({
                "index": seg["index"],
                "status": "aligned",
                "start": start,
                "end": end,
                "words": [
                {
                    "text": (seg.get("text") or "").strip() or "x",
                    "start": start,
                    "end": end,
                    "score": 0.9,
                }
                ],
            })
        return {
            "granularity": "word",
            "segments": refined,
        }

    def health_check(self):
        return True, "stub ready"

    def download_model(self, *, model, device):
        StubAlignmentProvider.download_calls.append(
            {"model": model, "device": device}
        )


def _write_input(path: Path, *, segments: list[dict] | None = None) -> None:
    payload = {"segments": segments or []}
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def stub_alignment(monkeypatch):
    monkeypatch.setitem(providers._ALIGNMENT_PROVIDERS, "stub",
                        StubAlignmentProvider)
    StubAlignmentProvider.last_call = None
    StubAlignmentProvider.download_calls = []
    return StubAlignmentProvider


# ── Align: argparse contract ────────────────────────────────────────


class TestAlignRequiresExplicitFlags:
    @pytest.mark.parametrize(
        "missing",
        ["--provider", "--model", "--language",
         "--audio", "--input-json"],
    )
    def test_missing_required_flag_fails(self, tmp_path, missing):
        audio = tmp_path / "a.wav"
        audio.write_bytes(b"x")
        input_json = tmp_path / "in.json"
        _write_input(input_json)
        argv = [
            "align",
            "--provider", "stub",
            "--model", "dummy",
            "--device", "cpu",
            "--language", "eng",
            "--audio", str(audio),
            "--input-json", str(input_json),
        ]
        idx = argv.index(missing)
        del argv[idx:idx + 2]
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code != 0

    @pytest.mark.parametrize(
        ("flag", "expected"),
        [
            ("--ctc-chunk-by-anchors", True),
            ("--no-ctc-chunk-by-anchors", False),
        ],
    )
    def test_ctc_chunk_by_anchors_is_a_boolean_flag(self, flag, expected):
        args = cli.build_parser().parse_args([
            "align",
            "--provider", "ctc",
            "--model", "dummy",
            "--language", "cmn",
            "--audio", "audio.wav",
            "--input-json", "segments.json",
            flag,
        ])

        assert args.ctc_chunk_by_anchors is expected


class TestAlignCommand:
    def test_writes_aligned_json(self, stub_alignment, tmp_path):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        input_json = tmp_path / "input_segments.json"
        _write_input(
            input_json,
            segments=[{"index": 0, "start": 0.0, "end": 1.5,
                       "text": "hello", "speaker_id": "UNKNOWN"}],
        )
        out_json = tmp_path / "out" / "aligned.json"

        rc = cli.main([
            "align",
            "--provider", "stub",
            "--model", "dummy",
            "--device", "cpu",
            "--language", "eng",
            "--audio", str(audio),
            "--input-json", str(input_json),
            "--output", str(out_json),
        ])
        assert rc == 0
        assert out_json.is_file()

        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert "text" not in data["segments"][0]
        assert data["segments"][0]["start"] == pytest.approx(0.02)
        assert data["segments"][0]["end"] == pytest.approx(1.48)
        assert data["segments"][0]["words"][0]["text"] == "hello"
        assert stub_alignment.last_call["model"] == "dummy"
        assert stub_alignment.last_call["device"] == "cpu"
        assert stub_alignment.last_call["language"] == "eng"
        # default batch size from argparse
        assert stub_alignment.last_call["batch_size"] == 16

    def test_prints_aligned_json(self, stub_alignment, tmp_path, capsys):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        input_json = tmp_path / "input.json"
        _write_input(input_json)

        rc = cli.main([
            "align",
            "--provider", "stub",
            "--model", "dummy",
            "--device", "cpu",
            "--language", "eng",
            "--audio", str(audio),
            "--input-json", str(input_json),
        ])

        assert rc == 0
        assert json.loads(capsys.readouterr().out) == {
            "granularity": "word", "segments": [],
        }

    def test_reads_input_json_from_stdin(
        self, stub_alignment, tmp_path, capsys, monkeypatch,
    ):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        input_payload = {"segments": []}
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(input_payload)))

        rc = cli.main([
            "align",
            "--provider", "stub",
            "--model", "dummy",
            "--device", "cpu",
            "--language", "eng",
            "--audio", str(audio),
            "--input-json", "-",
        ])

        assert rc == 0
        assert StubAlignmentProvider.last_call["input_payload"] == input_payload
        assert json.loads(capsys.readouterr().out)["granularity"] == "word"

    def test_batch_size_flag(self, stub_alignment, tmp_path):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        input_json = tmp_path / "input.json"
        _write_input(input_json)
        out_json = tmp_path / "out.json"
        rc = cli.main([
            "align",
            "--provider", "stub",
            "--model", "dummy",
            "--device", "cpu",
            "--language", "cmn",
            "--audio", str(audio),
            "--input-json", str(input_json),
            "--output", str(out_json),
            "--batch-size", "32",
        ])
        assert rc == 0
        assert stub_alignment.last_call["batch_size"] == 32

    def test_unknown_provider_returns_invalid_argument(self, capsys, tmp_path):
        audio = tmp_path / "a.wav"
        audio.write_bytes(b"x")
        input_json = tmp_path / "in.json"
        _write_input(input_json)
        rc = cli.main([
            "align",
            "--provider", "nope",
            "--model", "dummy",
            "--device", "cpu",
            "--language", "eng",
            "--audio", str(audio),
            "--input-json", str(input_json),
        ])
        assert rc == 20
        assert "unknown alignment provider" in capsys.readouterr().err

    def test_missing_audio_file_returns_invalid_argument(
        self, stub_alignment, tmp_path, capsys,
    ):
        input_json = tmp_path / "in.json"
        _write_input(input_json)
        rc = cli.main([
            "align",
            "--provider", "stub",
            "--model", "dummy",
            "--device", "cpu",
            "--language", "eng",
            "--audio", str(tmp_path / "missing.wav"),
            "--input-json", str(input_json),
        ])
        assert rc == 20
        assert "audio file does not exist" in capsys.readouterr().err

    def test_missing_input_json_returns_invalid_argument(
        self, stub_alignment, tmp_path, capsys,
    ):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        rc = cli.main([
            "align",
            "--provider", "stub",
            "--model", "dummy",
            "--device", "cpu",
            "--language", "eng",
            "--audio", str(audio),
            "--input-json", str(tmp_path / "missing.json"),
        ])
        assert rc == 20
        assert "input segments JSON does not exist" in capsys.readouterr().err


def test_funasr_aligner_runs_one_master_transcript_and_preserves_segments(
    monkeypatch, tmp_path,
):
    calls: list[dict] = []

    class FakeAutoModel:
        def __init__(self, **kwargs):
            calls.append({"load": kwargs})

        def generate(self, *, input, data_type):
            audio_path, transcript = input
            calls.append({
                "audio": audio_path,
                "transcript": transcript,
                "data_type": data_type,
            })
            return [{"timestamp": [[100, 200], [200, 350], [500, 650]]}]

    monkeypatch.setitem(sys.modules, "funasr", types.SimpleNamespace(AutoModel=FakeAutoModel))
    from modoforge_asr_runtime.providers.funasr_aligner import (
        FunASRForcedAlignmentProvider,
    )

    audio = tmp_path / "input.wav"
    audio.write_bytes(b"wav")
    segments = [
        {"index": 3, "start": 0.0, "end": 0.0, "text": "你好", "speaker_id": "A"},
        {"index": 8, "start": 0.0, "end": 0.0, "text": "啊", "speaker_id": "B"},
    ]

    payload = FunASRForcedAlignmentProvider().align(
        audio=audio,
        input_payload={"segments": segments},
        model="fa-zh",
        device="cpu",
        language="zh-CN",
        batch_size=16,
    )

    assert calls == [
        {"load": {"model": "fa-zh", "device": "cpu"}},
        {"audio": str(audio), "transcript": "你 好 啊", "data_type": ("sound", "text")},
    ]
    assert payload["granularity"] == "char"
    assert [segment["index"] for segment in payload["segments"]] == [3, 8]
    assert all("text" not in segment for segment in payload["segments"])
    assert payload["segments"][0]["start"] == pytest.approx(0.1)
    assert payload["segments"][0]["end"] == pytest.approx(0.35)
    assert [word["text"] for word in payload["segments"][0]["words"]] == ["你", "好"]
    assert all(word["score"] is None for word in payload["segments"][0]["words"])
    assert payload["segments"][1]["start"] == pytest.approx(0.5)
    assert payload["segments"][1]["end"] == pytest.approx(0.65)


def test_ctc_master_dp_uses_loaded_alignment_dictionary(monkeypatch, tmp_path):
    from modoforge_asr_runtime.providers.ctc import CTCForcedAlignmentProvider

    alignment_dictionary = {"hello": 1, "<star>": 2}
    calls: dict[str, object] = {}

    class FakeEmissions:
        def cpu(self):
            calls["emissions_cpu"] = True
            return "cpu-emissions"

    def preprocess_text(text, *, romanize, language):
        assert romanize is True
        assert language == "eng"
        return [1], ["hello"]

    def load_alignment_model(**kwargs):
        calls["load"] = kwargs
        tokenizer = types.SimpleNamespace(decode=lambda token_id: "<blank>")
        return "model", tokenizer, alignment_dictionary

    def generate_emissions(model, waveform, **kwargs):
        calls["emissions"] = (model, waveform, kwargs)
        return FakeEmissions(), 0.02

    def get_alignments(emissions, tokens, dictionary):
        calls["alignment"] = (emissions, tokens, dictionary)
        return "segments", 0

    fake_aligner = types.SimpleNamespace(
        generate_emissions=generate_emissions,
        get_alignments=get_alignments,
        get_spans=lambda tokens, segments, blank: calls.setdefault(
            "spans", (tokens, segments, blank)
        ) and "spans",
        load_alignment_model=load_alignment_model,
        postprocess_results=lambda text, spans, stride: [
            {"text": "hello", "start": 0.1, "end": 0.5}
        ],
        preprocess_text=preprocess_text,
    )
    monkeypatch.setitem(sys.modules, "ctc_forced_aligner", fake_aligner)

    result = CTCForcedAlignmentProvider()._run_master_dp(
        audio=tmp_path / "audio.wav",
        waveform="waveform",
        segments=[{"index": 4, "start": 0.0, "end": 1.0, "text": "hello"}],
        model="model-id",
        lang_preproc="eng",
        device="cpu",
        dtype="float32",
        batch_size=8,
        window_size_sec=30,
        context_size_sec=2,
    )

    assert calls["emissions_cpu"] is True
    assert calls["alignment"] == ("cpu-emissions", [1], alignment_dictionary)
    assert calls["spans"] == ([1], "segments", "<blank>")
    assert result[0]["index"] == 4
    assert result[0]["words"][0]["text"] == "hello"
    assert result[0]["words"][0]["score"] is None
