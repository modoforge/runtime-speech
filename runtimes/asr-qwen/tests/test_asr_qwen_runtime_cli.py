"""CLI surface and native Transformers provider tests for modoforge-asr-qwen-runtime."""

from __future__ import annotations

import io
import json
import sys
import types
from pathlib import Path

import pytest

from modoforge_asr_qwen_runtime import cli, providers
from modoforge_asr_qwen_runtime.manifest import model_scan_rules
from modoforge_asr_qwen_runtime.providers import qwen_aligner, qwen_asr
from modoforge_asr_qwen_runtime.providers.qwen_aligner import (
    QwenGPUForcedAlignmentRuntimeProvider,
)
from modoforge_asr_qwen_runtime.providers.qwen_asr import (
    QwenGPUASRRuntimeProvider,
    _segments_from_words,
)
from modoforge_asr_qwen_runtime.runtime import RUNTIME


def _install_fake_torch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cuda_available: bool,
    cuda_version: str | None = "12.8",
    version: str = "2.8.0+cu128",
) -> None:
    fake_torch = types.ModuleType("torch")
    setattr(fake_torch, "__version__", version)
    setattr(
        fake_torch,
        "cuda",
        types.SimpleNamespace(
            is_available=lambda: cuda_available,
            device_count=lambda: 1 if cuda_available else 0,
            get_device_name=lambda _index: "test-cuda",
        ),
    )
    setattr(fake_torch, "backends", types.SimpleNamespace())
    setattr(fake_torch, "version", types.SimpleNamespace(cuda=cuda_version))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


class StubASRProvider:
    name = "qwen"
    last_call: dict | None = None

    def transcribe(self, **kwargs):
        StubASRProvider.last_call = {
            "audio": str(kwargs["audio"]),
            "model": kwargs["model"],
            "device": kwargs["device"],
            "compute_type": kwargs["compute_type"],
            "language": kwargs.get("language"),
            "max_new_tokens": kwargs.get("max_new_tokens"),
            "attn_implementation": kwargs.get("attn_implementation"),
            "enable_timestamps": kwargs.get("enable_timestamps", False),
            "aligner_model": kwargs.get("aligner_model"),
            "aligner_compute_type": kwargs.get("aligner_compute_type"),
        }
        return {
            "language": kwargs.get("language") or "und",
            "language_probability": None,
            "segments": [
                {"index": 0, "start": 0.0, "end": 0.0, "text": "hello"}
            ],
        }

    def health_check(self, *, environment_only: bool = False):
        return True, "stub asr"

    def download_model(self, *, model):
        return None


class StubAlignerProvider:
    name = "qwen-aligner"
    last_call: dict | None = None

    def align(self, **kwargs):
        in_data = kwargs["input_payload"]
        StubAlignerProvider.last_call = {
            "audio": str(kwargs["audio"]),
            "model": kwargs["model"],
            "device": kwargs["device"],
            "language": kwargs["language"],
            "batch_size": kwargs["batch_size"],
            "compute_type": kwargs.get("compute_type"),
            "input_payload": in_data,
        }
        refined = []
        for seg in in_data["segments"]:
            start = float(seg["start"]) + 0.01
            end = float(seg["end"]) - 0.01
            refined.append({
                "index": seg["index"],
                "status": "aligned",
                "start": start,
                "end": end,
                "words": [
                    {
                        "text": (seg.get("text") or "x").strip(),
                        "start": start,
                        "end": end,
                        "score": None,
                    }
                ],
            })
        return {
            "granularity": "word",
            "segments": refined,
        }

    def health_check(self, *, environment_only: bool = False):
        return True, "stub aligner"

    def download_model(self, *, model):
        return None


@pytest.fixture(autouse=True)
def _patch_providers(monkeypatch: pytest.MonkeyPatch):
    _install_fake_torch(monkeypatch, cuda_available=True)
    monkeypatch.setitem(providers._ASR_PROVIDERS, "qwen", StubASRProvider)
    monkeypatch.setitem(
        providers._ALIGNMENT_PROVIDERS, "qwen-aligner", StubAlignerProvider,
    )
    StubASRProvider.last_call = None
    StubAlignerProvider.last_call = None


def _write_align_input(path: Path) -> None:
    payload = {
        "segments": [
            {
                "index": 0,
                "start": 0.5,
                "end": 1.5,
                "text": "こんにちは",
                "speaker_id": "SPEAKER_00",
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_runtime_owns_model_root_and_scan_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path))
    assert RUNTIME.models_root == tmp_path / "asr"
    assert set(model_scan_rules(RUNTIME.models_root)) == {
        ("asr", "qwen"),
        ("alignment", "qwen-aligner"),
    }


def test_cuda_only_runtime_fails_structurally_when_cuda_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys,
):
    _install_fake_torch(monkeypatch, cuda_available=False)
    audio = tmp_path / "input.wav"
    audio.write_bytes(b"wav")
    rc = cli.main([
        "transcribe",
        "--envelope-error",
        "--model", "Qwen/Qwen3-ASR-0.6B-hf",
        "--audio", str(audio),
    ])

    assert rc == 20
    payload = json.loads(capsys.readouterr().err)
    assert payload["error"]["reason"] == "device_unavailable"


class TestTranscribeCli:
    def test_writes_transcript(self, tmp_path: Path):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")
        out = tmp_path / "out.json"
        rc = cli.main([
            "transcribe",
            "--model", "Qwen/Qwen3-ASR-0.6B-hf",
            "--device", "cuda:0",
            "--compute-type", "bfloat16",
            "--language", "ja",
            "--audio", str(audio),
            "--output", str(out),
            "--json",
        ])
        assert rc == 0
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["language"] == "ja"
        assert payload["segments"][0]["text"] == "hello"
        assert StubASRProvider.last_call["model"] == "Qwen/Qwen3-ASR-0.6B-hf"

    def test_prints_text_without_output_or_json(self, tmp_path: Path, capsys):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")

        rc = cli.main([
            "transcribe",
            "--model", "Qwen/Qwen3-ASR-0.6B-hf",
            "--audio", str(audio),
        ])

        assert rc == 0
        assert capsys.readouterr().out == "hello\n"

    def test_missing_audio_fails(self, tmp_path: Path, capsys):
        rc = cli.main([
            "transcribe",
            "--model", "Qwen/Qwen3-ASR-0.6B-hf",
            "--audio", str(tmp_path / "nope.wav"),
        ])
        assert rc == 20
        assert "audio file does not exist" in capsys.readouterr().err


class TestAlignCli:
    def test_writes_aligned(self, tmp_path: Path):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")
        in_json = tmp_path / "in.json"
        out_json = tmp_path / "out.json"
        _write_align_input(in_json)

        rc = cli.main([
            "align",
            "--model", "Qwen/Qwen3-ForcedAligner-0.6B-hf",
            "--device", "cuda:0",
            "--language", "ja",
            "--audio", str(audio),
            "--input-json", str(in_json),
            "--output", str(out_json),
        ])
        assert rc == 0
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["segments"][0]["words"][0]["text"] == "こんにちは"
        assert StubAlignerProvider.last_call["batch_size"] == 8

    def test_prints_aligned_json(self, tmp_path: Path, capsys):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")
        in_json = tmp_path / "in.json"
        _write_align_input(in_json)

        rc = cli.main([
            "align",
            "--language", "ja",
            "--audio", str(audio),
            "--input-json", str(in_json),
        ])

        assert rc == 0
        assert (
            json.loads(capsys.readouterr().out)["segments"][0]["words"][0]["text"]
            == "こんにちは"
        )

    def test_reads_input_json_from_stdin(
        self, tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch,
    ):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")
        input_payload = {"segments": []}
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(input_payload)))

        rc = cli.main([
            "align",
            "--language", "ja",
            "--audio", str(audio),
            "--input-json", "-",
        ])

        assert rc == 0
        assert StubAlignerProvider.last_call["input_payload"] == input_payload
        assert json.loads(capsys.readouterr().out)["granularity"] == "word"

    def test_auto_language_rejected(self, tmp_path: Path, capsys):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")
        in_json = tmp_path / "in.json"
        _write_align_input(in_json)
        rc = cli.main([
            "align",
            "--model", "auto",
            "--device", "cuda:0",
            "--language", "auto",
            "--audio", str(audio),
            "--input-json", str(in_json),
            "--output", str(tmp_path / "out.json"),
        ])
        assert rc == 20
        assert "no 'auto'" in capsys.readouterr().err


class TestInspectionCli:
    def test_providers_list_and_doctor_report_qwen(self, capsys):
        assert cli.main(["providers", "list"]) == 0
        records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert [record["provider"] for record in records] == ["qwen", "qwen-aligner"]
        assert records[1]["features"]["supported_languages"] == [
            "de", "en", "es", "fr", "it", "ja", "ko", "pt", "ru", "yue", "zh",
        ]

        assert cli.main(["doctor"]) == 0
        out = capsys.readouterr().out
        lines = out.splitlines()
        assert lines[0] == f"modoforge-asr-qwen-runtime {RUNTIME.version}"
        assert "torch:" in lines
        assert "qwen:" in out
        assert "qwen-aligner:" in out


class TestQwenAdvancedFlags:
    def test_transcribe_forwards_qwen_kwargs(self, tmp_path: Path):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")
        out = tmp_path / "out.json"
        rc = cli.main([
            "transcribe",
            "--model", "Qwen/Qwen3-ASR-1.7B-hf",
            "--device", "cuda:0",
            "--language", "en",
            "--audio", str(audio),
            "--output", str(out),
            "--json",
            "--max-new-tokens", "1024",
            "--attn-implementation", "flash_attention_2",
            "--enable-timestamps",
            "--aligner-model", "Qwen/Qwen3-ForcedAligner-0.6B-hf",
            "--aligner-compute-type", "bfloat16",
        ])
        assert rc == 0
        call = StubASRProvider.last_call
        assert call["max_new_tokens"] == 1024
        assert call["attn_implementation"] == "flash_attention_2"
        assert call["enable_timestamps"] is True
        assert call["aligner_model"] == "Qwen/Qwen3-ForcedAligner-0.6B-hf"
        assert call["aligner_compute_type"] == "bfloat16"

    def test_transcribe_uses_default_qwen_kwargs(self, tmp_path: Path):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")
        out = tmp_path / "out.json"
        rc = cli.main([
            "transcribe",
            "--model", "Qwen/Qwen3-ASR-0.6B-hf",
            "--audio", str(audio),
            "--output", str(out),
            "--json",
        ])
        assert rc == 0
        call = StubASRProvider.last_call
        assert call["max_new_tokens"] == 256
        assert call["attn_implementation"] is None
        assert call["enable_timestamps"] is False

    def test_align_forwards_compute_type(self, tmp_path: Path):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")
        in_json = tmp_path / "in.json"
        out_json = tmp_path / "out.json"
        _write_align_input(in_json)
        rc = cli.main([
            "align",
            "--model", "auto",
            "--device", "cuda:0",
            "--language", "ja",
            "--audio", str(audio),
            "--input-json", str(in_json),
            "--output", str(out_json),
            "--compute-type", "float16",
        ])
        assert rc == 0
        assert StubAlignerProvider.last_call["compute_type"] == "float16"


def _install_fake_native_transformers(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    calls: dict[str, list] = {
        "processors": [],
        "asr_models": [],
        "aligner_models": [],
        "transcription_requests": [],
        "generate": [],
        "alignment_requests": [],
    }

    class _Tensor:
        shape = (1, 3)

        def __getitem__(self, _key):
            return self

    class _Batch(dict):
        def __init__(self):
            super().__init__(input_ids=_Tensor())

        def to(self, _device, _dtype):
            return self

    class _Model:
        device = "cuda:0"
        dtype = "bfloat16"
        config = types.SimpleNamespace(timestamp_token_id=42)

        def generate(self, **kwargs):
            calls["generate"].append(kwargs)
            return _Tensor()

        def __call__(self, **_kwargs):
            return types.SimpleNamespace(logits="logits")

    class _Processor:
        def apply_transcription_request(self, **kwargs):
            calls["transcription_requests"].append(kwargs)
            return _Batch()

        def decode(self, _ids, *, return_format):
            assert return_format == "parsed"
            return [{"language": "English", "transcription": "Hello world."}]

        def prepare_forced_aligner_inputs(self, **kwargs):
            calls["alignment_requests"].append(kwargs)
            return _Batch(), [["Hello", "world."]]

        def decode_forced_alignment(self, **kwargs):
            assert kwargs["timestamp_token_id"] == 42
            return [[
                {"text": "Hello", "start_time": 0.1, "end_time": 0.4},
                {"text": " world.", "start_time": 0.4, "end_time": 0.9},
            ]]

    class _AutoProcessor:
        @staticmethod
        def from_pretrained(model):
            calls["processors"].append(model)
            return _Processor()

    class _AutoModelForMultimodalLM:
        @staticmethod
        def from_pretrained(model, **kwargs):
            calls["asr_models"].append((model, kwargs))
            return _Model()

    class _AutoModelForTokenClassification:
        @staticmethod
        def from_pretrained(model, **kwargs):
            calls["aligner_models"].append((model, kwargs))
            return _Model()

    class _InferenceMode:
        def __enter__(self):
            return None

        def __exit__(self, *_args):
            return False

    fake_torch = types.ModuleType("torch")
    setattr(fake_torch, "bfloat16", "bfloat16")
    setattr(fake_torch, "float16", "float16")
    setattr(fake_torch, "float32", "float32")
    setattr(fake_torch, "cuda", types.SimpleNamespace(is_available=lambda: True))
    setattr(fake_torch, "inference_mode", _InferenceMode)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fake_transformers = types.ModuleType("transformers")
    setattr(fake_transformers, "AutoModelForMultimodalLM", _AutoModelForMultimodalLM)
    setattr(
        fake_transformers,
        "AutoModelForTokenClassification",
        _AutoModelForTokenClassification,
    )
    setattr(fake_transformers, "AutoProcessor", _AutoProcessor)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    return calls


class TestNativeTransformersProviders:
    def test_transcribe_uses_hf_models_and_native_forced_alignment(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ):
        calls = _install_fake_native_transformers(monkeypatch)

        audio = tmp_path / "input.wav"
        audio.write_bytes(b"wav")
        payload = QwenGPUASRRuntimeProvider().transcribe(
            audio=audio,
            model="Qwen/Qwen3-ASR-0.6B-hf",
            device="cuda:0",
            compute_type="bfloat16",
            language="en-US",
            max_new_tokens=512,
            attn_implementation="sdpa",
            enable_timestamps=True,
            aligner_model="Qwen/Qwen3-ForcedAligner-0.6B-hf",
        )

        assert calls["asr_models"][0][0] == "Qwen/Qwen3-ASR-0.6B-hf"
        assert calls["asr_models"][0][1]["attn_implementation"] == "sdpa"
        assert calls["aligner_models"][0][0] == "Qwen/Qwen3-ForcedAligner-0.6B-hf"
        assert "attn_implementation" not in calls["aligner_models"][0][1]
        assert calls["transcription_requests"] == [
            {"audio": str(audio), "language": "English"}
        ]
        assert calls["generate"][0]["max_new_tokens"] == 512
        assert calls["alignment_requests"][0]["transcript"] == "Hello world."
        assert calls["alignment_requests"][0]["language"] == "English"
        assert payload["language"] == "en"
        assert payload["metadata"]["timestamps_source"] == "qwen_forced_aligner"
        assert payload["segments"][0]["words"][0]["text"] == "Hello"

    def test_standalone_aligner_uses_native_token_classification(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ):
        calls = _install_fake_native_transformers(monkeypatch)

        audio = tmp_path / "input.wav"
        audio.write_bytes(b"wav")
        input_json = tmp_path / "input.json"
        _write_align_input(input_json)
        payload = QwenGPUForcedAlignmentRuntimeProvider().align(
            audio=audio,
            input_payload=json.loads(input_json.read_text(encoding="utf-8")),
            model="Qwen/Qwen3-ForcedAligner-0.6B-hf",
            device="cuda:0",
            language="ja-JP",
            batch_size=8,
        )

        assert calls["aligner_models"][0][0] == "Qwen/Qwen3-ForcedAligner-0.6B-hf"
        assert "attn_implementation" not in calls["aligner_models"][0][1]
        assert calls["alignment_requests"][0]["transcript"] == "こんにちは"
        assert payload["granularity"] == "word"
        assert "text" not in payload["segments"][0]
        assert payload["segments"][0]["words"][0]["start"] == 0.1
        assert payload["segments"][0]["words"][0]["score"] is None


class TestQwenTimestampParsing:
    def test_segments_from_time_stamps_splits_on_punctuation(self):
        words = [
            types.SimpleNamespace(text="Hello", start_time=0.0, end_time=0.4),
            types.SimpleNamespace(text=" world.", start_time=0.5, end_time=0.9),
            types.SimpleNamespace(text=" Bye", start_time=1.2, end_time=1.4),
            types.SimpleNamespace(text="!", start_time=1.4, end_time=1.5),
        ]

        segs = _segments_from_words(words, fallback_text="")
        assert len(segs) == 2
        assert segs[0]["start"] == 0.0
        assert segs[0]["end"] == 0.9
        assert segs[0]["text"] == "Helloworld."
        assert segs[0]["words"][0]["text"] == "Hello"
        assert segs[1]["text"] == "Bye!"
        assert segs[1]["end"] == 1.5

    def test_segments_preserve_raw_text_when_no_time_stamps(self):
        segs = _segments_from_words([], fallback_text="hi. bye.")
        assert [s["text"] for s in segs] == ["hi. bye."]
        assert all(s["start"] == 0.0 and s["end"] == 0.0 for s in segs)


def test_qwen_provider_health_check_environment_only_without_gpu(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(qwen_asr, "_check_transformers", lambda: None)
    monkeypatch.setattr(qwen_aligner, "_check_transformers", lambda: None)
    _install_fake_torch(
        monkeypatch, cuda_available=False, cuda_version="12.8", version="2.8.0+cu128",
    )

    asr = QwenGPUASRRuntimeProvider()
    aligner = QwenGPUForcedAlignmentRuntimeProvider()
    assert asr.health_check() == (False, "CUDA is not available")
    assert aligner.health_check() == (False, "CUDA is not available")
    assert asr.health_check(environment_only=True) == (
        True, "native Transformers Qwen3-ASR available (CUDA 12.8 build; no GPU detected)",
    )
    assert aligner.health_check(environment_only=True) == (
        True, "qwen forced aligner available (CUDA 12.8 build; no GPU detected)",
    )

    _install_fake_torch(
        monkeypatch, cuda_available=False, cuda_version=None, version="2.8.0",
    )
    assert asr.health_check(environment_only=True) == (False, "CUDA-enabled PyTorch is required")
    assert aligner.health_check(environment_only=True) == (
        False, "CUDA-enabled PyTorch is required",
    )
