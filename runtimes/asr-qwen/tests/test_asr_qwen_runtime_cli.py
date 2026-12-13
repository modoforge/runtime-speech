"""CLI surface tests for the asr-qwen runtime."""

from __future__ import annotations

import io
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

import modoforge_runtime_common
from modoforge_asr_qwen_runtime import cli, providers
from modoforge_asr_qwen_runtime.runtime import RUNTIME

_ROOT = Path(__file__).resolve().parents[1]
_RUNTIME_SRC = _ROOT / "src"


def test_runtime_common_is_shared_and_used_by_asr_qwen():
    assert not (_RUNTIME_SRC / "modoforge_runtime_common").exists()
    assert cli.RuntimeCLI is modoforge_runtime_common.RuntimeCLI


def test_asr_qwen_declares_shared_runtime_common():
    pyproject = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"modoforge-runtime-common==0.1.0"' in pyproject
    assert 'requires-python = ">=3.10,<3.14"' in pyproject
    assert '"transformers==5.14.1"' in pyproject
    assert "qwen-asr" not in pyproject
    assert '"torch==2.8.*"' in pyproject


def test_runtime_is_assembled_from_modular_declarations():
    package = _ROOT / "src/modoforge_asr_qwen_runtime"
    assert RUNTIME.name == "asr-qwen"
    assert RUNTIME.provider_identities() == (
        ("asr", "qwen"), ("alignment", "qwen-aligner"),
    )
    assert RUNTIME.package == "modoforge-asr-qwen-runtime"
    assert RUNTIME.version
    assert "Qwen GPU ASR" in RUNTIME.description
    assert (package / "param.py").is_file()
    assert (package / "manifest.py").is_file()
    assert (package / "runtime.py").is_file()
    assert not (package / "runtime_spec.py").exists()
    assert not (package / "commands/_params.py").exists()
    runtime_source = (package / "runtime.py").read_text(encoding="utf-8")
    assert "create_runtime(" in runtime_source


def test_runtime_owns_model_root_and_scan_rules(tmp_path, monkeypatch):
    monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path))
    from modoforge_asr_qwen_runtime.manifest import model_scan_rules

    assert RUNTIME.models_root.name == "asr"
    assert set(model_scan_rules(tmp_path / "asr")) == {
        ("asr", "qwen"), ("alignment", "qwen-aligner"),
    }


def test_cli_uses_explicit_runtime_registry():
    source = (
        _ROOT / "src/modoforge_asr_qwen_runtime/cli.py"
    ).read_text(encoding="utf-8")

    assert "RuntimeCLI(" in source
    assert 'register_command(\n        "transcribe"' in source
    assert "register_manifest_provider()" in source
    assert "register_manifest_install()" in source
    assert "register_doctor(doctor.CHECKS)" in source
    assert "register_providers_list()" in source
    assert "register_model_list(model_scan_rules(RUNTIME.models_root))" in source
    assert "register_model_pull(models_pull)" in source
    assert ".add_parser(" not in source


def test_runtime_common_core_does_not_import_server_dependencies():
    source = _ROOT.parents[1] / "runtime-common/src/modoforge_runtime_common/__init__.py"
    spec = importlib.util.spec_from_file_location(
        "modoforge_runtime_common_boundary_test",
        source,
        submodule_search_locations=[str(source.parent)],
    )
    assert spec is not None and spec.loader is not None
    before = set(sys.modules)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        loaded = set(sys.modules) - before
    finally:
        for name in set(sys.modules) - before:
            sys.modules.pop(name, None)
    assert not ({"fastapi", "uvicorn", "pydantic"} & loaded)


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
    version = "stub-1.0"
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
                "words": [{
                "text": (seg.get("text") or "x").strip(),
                "start": start, "end": end, "score": None,
                }],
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
def _patch_providers(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        __version__="test",
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_name=lambda _index: "test-cuda",
        ),
        backends=types.SimpleNamespace(),
    ))
    monkeypatch.setitem(providers._ASR_PROVIDERS, "qwen", StubASRProvider)
    monkeypatch.setitem(
        providers._ALIGNMENT_PROVIDERS, "qwen-aligner", StubAlignerProvider)
    # ``cli.main`` calls ``configure_runtime_environment`` which mutates
    # ``os.environ`` permanently. Pin every Modoforge env var to a
    # per-test sandbox and snapshot ``os.environ`` so any new keys the
    # runtime sets are scrubbed at teardown (otherwise sibling tests,
    # notably the subprocess-based runtime CLI tests, see leaked state).
    import os
    sandbox = tmp_path / "modoforge-sandbox"
    sandbox.mkdir()
    monkeypatch.setenv("MODOFORGE_HOME", str(sandbox))
    snapshot = dict(os.environ)
    yield
    # Drop keys the test added.
    for key in list(os.environ):
        if key not in snapshot:
            os.environ.pop(key, None)
    # Restore values the test mutated.
    for key, value in snapshot.items():
        if os.environ.get(key) != value:
            os.environ[key] = value


def test_cuda_only_runtime_fails_structurally_when_cuda_unavailable(
    monkeypatch, tmp_path, capsys,
):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(),
    ))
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


def _write_align_input(path: Path) -> None:
    payload = {
        "segments": [{
            "index": 0,
            "start": 0.5, "end": 1.5,
            "text": "こんにちは",
            "speaker_id": "SPEAKER_00",
        }],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


class TestTranscribeCli:
    def test_writes_transcript(self, tmp_path):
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

    def test_prints_text_without_output_or_json(self, tmp_path, capsys):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")

        rc = cli.main([
            "transcribe",
            "--model", "Qwen/Qwen3-ASR-0.6B-hf",
            "--audio", str(audio),
        ])

        assert rc == 0
        assert capsys.readouterr().out == "hello\n"

    def test_missing_audio_fails(self, tmp_path, capsys):
        rc = cli.main([
            "transcribe",
            "--model", "Qwen/Qwen3-ASR-0.6B-hf",
            "--audio", str(tmp_path / "nope.wav"),
        ])
        assert rc == 20  # InvalidArgumentError exit code
        assert "audio file does not exist" in capsys.readouterr().err


class TestAlignCli:
    def test_writes_aligned(self, tmp_path):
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

    def test_prints_aligned_json(self, tmp_path, capsys):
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
        assert json.loads(capsys.readouterr().out)["segments"][0]["words"][0]["text"] == "こんにちは"

    def test_reads_input_json_from_stdin(self, tmp_path, capsys, monkeypatch):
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

    def test_language_flag_is_the_only_language_input(self, tmp_path):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")
        in_json = tmp_path / "in.json"
        out_json = tmp_path / "out.json"
        _write_align_input(in_json)

        rc = cli.main([
            "align",
            "--model", "auto",
            "--device", "cuda:0",
            "--language", "en",
            "--audio", str(audio),
            "--input-json", str(in_json),
                "--output", str(out_json),
        ])
        assert rc == 0
        assert StubAlignerProvider.last_call["language"] == "en"

    def test_auto_language_rejected(self, tmp_path, capsys):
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


class TestProvidersCli:
    def test_list_includes_qwen(self, capsys):
        rc = cli.main(["providers", "list"])
        assert rc == 0
        records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert [record["provider"] for record in records] == ["qwen", "qwen-aligner"]
        assert records[0]["features"] == dict(
            RUNTIME.provider_metadata("asr", "qwen")["features"]
        )
        assert records[1]["features"] == json.loads(json.dumps(dict(
            RUNTIME.provider_metadata("alignment", "qwen-aligner")["features"]
        )))
        assert records[1]["features"]["supported_languages"] == [
            "de", "en", "es", "fr", "it", "ja", "ko", "pt", "ru", "yue", "zh",
        ]


class TestDoctorCli:
    def test_common_header_precedes_checks(self, capsys):
        rc = cli.main(["doctor"])

        assert rc == 0
        lines = capsys.readouterr().out.splitlines()
        assert lines[0] == f"modoforge-asr-qwen-runtime {RUNTIME.version}"
        assert lines[1].startswith(f"python {sys.version.split()[0]} on ")
        assert lines[2] == "torch:"


class TestManifestCli:
    def test_default_install_uses_runtime_identity(self, tmp_path):
        source = tmp_path / "base.json"
        output = tmp_path / "installed.json"
        source.write_text('{"schemaVersion": 1}', encoding="utf-8")

        rc = cli.main([
            "manifest", "install", "--input", str(source), "--output", str(output),
        ])

        assert rc == 0
        payload = json.loads(output.read_text(encoding="utf-8"))
        assert payload["modelsRoot"] == str(RUNTIME.models_root)
        assert payload["runtime"] == {
            "name": RUNTIME.name,
            "package": RUNTIME.package,
            "version": RUNTIME.version,
        }

    def test_provider_manifest_excludes_parameter_catalogue(self, capsys):
        rc = cli.main([
            "manifest", "provider", "--kind", "asr", "--provider", "qwen",
        ])

        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["runtime"] == "asr-qwen"
        assert payload["provider"] == "qwen"
        assert "supported_models" not in payload
        assert "parameters" not in payload

    def test_provider_can_include_supported_models(self, capsys):
        rc = cli.main([
            "manifest", "provider", "--kind", "alignment",
            "--provider", "qwen-aligner",
            "--include-supported-models",
        ])

        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert "parameters" not in payload
        assert payload["supported_models"][0]["id"] == "Qwen/Qwen3-ForcedAligner-0.6B-hf"


class TestQwenAdvancedFlags:
    def test_transcribe_forwards_qwen_kwargs(self, tmp_path):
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

    def test_transcribe_default_qwen_kwargs_are_none(self, tmp_path):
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

    def test_align_forwards_compute_type(self, tmp_path):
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
        call = StubAlignerProvider.last_call
        assert call["compute_type"] == "float16"


def _install_fake_native_transformers(monkeypatch):
    calls: dict[str, list] = {
        "processors": [], "asr_models": [], "aligner_models": [],
        "transcription_requests": [], "generate": [], "alignment_requests": [],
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

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        bfloat16="bfloat16",
        float16="float16",
        float32="float32",
        cuda=types.SimpleNamespace(is_available=lambda: True),
        inference_mode=_InferenceMode,
    ))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoModelForMultimodalLM=_AutoModelForMultimodalLM,
        AutoModelForTokenClassification=_AutoModelForTokenClassification,
        AutoProcessor=_AutoProcessor,
    ))
    return calls


class TestNativeTransformersProviders:
    def test_transcribe_uses_hf_models_and_native_forced_alignment(
        self, monkeypatch, tmp_path,
    ):
        calls = _install_fake_native_transformers(monkeypatch)
        from modoforge_asr_qwen_runtime.providers.qwen_asr import (
            QwenGPUASRRuntimeProvider,
        )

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
        assert calls["transcription_requests"] == [{
            "audio": str(audio), "language": "English",
        }]
        assert calls["generate"][0]["max_new_tokens"] == 512
        assert calls["alignment_requests"][0]["transcript"] == "Hello world."
        assert calls["alignment_requests"][0]["language"] == "English"
        assert payload["language"] == "en"
        assert payload["metadata"]["timestamps_source"] == "qwen_forced_aligner"
        assert payload["segments"][0]["words"][0]["text"] == "Hello"

    def test_standalone_aligner_uses_native_token_classification(
        self, monkeypatch, tmp_path,
    ):
        calls = _install_fake_native_transformers(monkeypatch)
        from modoforge_asr_qwen_runtime.providers.qwen_aligner import (
            QwenGPUForcedAlignmentRuntimeProvider,
        )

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
        from modoforge_asr_qwen_runtime.providers.qwen_asr import (
            _segments_from_words,
        )

        class _W:
            def __init__(self, text, s, e):
                self.text = text
                self.start_time = s
                self.end_time = e

        words = [
            _W("Hello", 0.0, 0.4),
            _W(" world.", 0.5, 0.9),
            _W(" Bye", 1.2, 1.4),
            _W("!", 1.4, 1.5),
        ]

        segs = _segments_from_words(words, fallback_text="")
        assert len(segs) == 2
        assert segs[0]["start"] == 0.0
        assert segs[0]["end"] == 0.9
        assert "Hello" in segs[0]["text"]
        assert segs[0]["words"] and segs[0]["words"][0]["text"] == "Hello"
        assert segs[1]["end"] == 1.5

    def test_segments_preserve_raw_text_when_no_time_stamps(self):
        from modoforge_asr_qwen_runtime.providers.qwen_asr import (
            _segments_from_words,
        )

        segs = _segments_from_words([], fallback_text="hi. bye.")
        assert [s["text"] for s in segs] == ["hi. bye."]
        assert all(s["start"] == 0.0 and s["end"] == 0.0 for s in segs)


def test_qwen_provider_health_check_environment_only_without_gpu(monkeypatch):
    from modoforge_asr_qwen_runtime.providers import qwen_aligner, qwen_asr

    monkeypatch.setattr(qwen_asr, "_check_transformers", lambda: None)
    monkeypatch.setattr(qwen_aligner, "_check_transformers", lambda: None)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        __version__="2.8.0+cu128",
        cuda=types.SimpleNamespace(is_available=lambda: False),
        version=types.SimpleNamespace(cuda="12.8"),
    ))

    asr = qwen_asr.QwenGPUASRRuntimeProvider()
    aligner = qwen_aligner.QwenGPUForcedAlignmentRuntimeProvider()
    assert asr.health_check() == (False, "CUDA is not available")
    assert aligner.health_check() == (False, "CUDA is not available")
    assert asr.health_check(environment_only=True) == (
        True, "native Transformers Qwen3-ASR available (CUDA 12.8 build; no GPU detected)",
    )
    assert aligner.health_check(environment_only=True) == (
        True, "qwen forced aligner available (CUDA 12.8 build; no GPU detected)",
    )

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        __version__="2.8.0",
        cuda=types.SimpleNamespace(is_available=lambda: False),
        version=types.SimpleNamespace(cuda=None),
    ))
    assert asr.health_check(environment_only=True) == (False, "CUDA-enabled PyTorch is required")
    assert aligner.health_check(environment_only=True) == (False, "CUDA-enabled PyTorch is required")
