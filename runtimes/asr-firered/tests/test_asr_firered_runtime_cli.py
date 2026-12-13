"""CLI surface tests for the asr-firered runtime.

Stubs out the FireRed providers so the tests run on any host (no CUDA
or FireRed upstream code required) and verify only the CLI contract.
"""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest

import modoforge_runtime_common
from modoforge_asr_firered_runtime import cli, providers
from modoforge_asr_firered_runtime.runtime import RUNTIME

_ROOT = Path(__file__).resolve().parents[1]
_RUNTIME_SRC = _ROOT / "src"


def test_runtime_common_is_shared_and_used():
    assert not (_RUNTIME_SRC / "modoforge_runtime_common").exists()
    assert cli.RuntimeCLI is modoforge_runtime_common.RuntimeCLI


def test_runtime_uses_modular_declarations():
    pyproject = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    package = _RUNTIME_SRC / "modoforge_asr_firered_runtime"
    assert '"modoforge-runtime-common==0.1.0"' in pyproject
    assert 'requires-python = ">=3.10,<3.11"' in pyproject
    assert '"torch==2.1.0"' in pyproject
    assert '"torchaudio==2.1.0"' in pyproject
    assert '"transformers==4.51.3"' in pyproject
    assert '"numpy==1.26.1"' in pyproject
    assert RUNTIME.name == "asr-firered"
    assert RUNTIME.provider_identities() == (
        ("asr", "firered-asr"), ("vad", "firered-vad"),
    )
    assert (package / "param.py").is_file()
    assert (package / "runtime.py").is_file()
    assert "create_runtime(" in (package / "runtime.py").read_text(encoding="utf-8")


def test_cli_uses_explicit_runtime_registry():
    source = (_RUNTIME_SRC / "modoforge_asr_firered_runtime/cli.py").read_text(encoding="utf-8")
    assert "RuntimeCLI(" in source
    assert "register_manifest_provider()" in source
    assert "register_doctor(doctor.CHECKS)" in source
    assert "register_model_list(model_scan_rules(RUNTIME.models_root))" in source
    assert ".add_parser(" not in source


class StubASRProvider:
    name = "firered-asr"
    last_call: dict | None = None

    def transcribe(self, **kwargs):
        StubASRProvider.last_call = {
            "audio": str(kwargs["audio"]),
            "model": kwargs["model"],
            "device": kwargs["device"],
            "compute_type": kwargs["compute_type"],
            "language": kwargs["language"],
            "options": dict(kwargs.get("options") or {}),
        }
        return {
            "language": kwargs["language"],
            "language_probability": None,
            "segments": [
                {"index": 0, "start": 0.0, "end": 0.0, "text": "hello"}
            ],
        }

    def health_check(self, *, environment_only: bool = False):
        return True, "stub asr"

    def download_model(self, *, model):
        StubASRProvider.last_call = {"download": model}


class StubVADProvider:
    name = "firered-vad"
    last_call: dict | None = None

    def detect(self, **kwargs):
        StubVADProvider.last_call = {
            "audio": str(kwargs["audio"]),
            "model": kwargs["model"],
            "device": kwargs["device"],
            "options": dict(kwargs.get("options") or {}),
        }
        return {
            "speech_windows": [[0.0, 1.5], [2.0, 3.4]],
        }

    def health_check(self, *, environment_only: bool = False):
        return True, "stub vad"

    def download_model(self, *, model):
        StubVADProvider.last_call = {"download": model}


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
    monkeypatch.setitem(providers._ASR_PROVIDERS, "firered-asr", StubASRProvider)
    monkeypatch.setitem(providers._VAD_PROVIDERS, "firered-vad", StubVADProvider)
    sandbox = tmp_path / "modoforge-sandbox"
    sandbox.mkdir()
    monkeypatch.setenv("MODOFORGE_HOME", str(sandbox))
    snapshot = dict(os.environ)
    yield
    for key in list(os.environ):
        if key not in snapshot:
            os.environ.pop(key, None)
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
        "--model", "FireRedTeam/FireRedASR2-AED",
        "--audio", str(audio),
    ])

    assert rc == 20
    payload = json.loads(capsys.readouterr().err)
    assert payload["error"]["reason"] == "device_unavailable"


class TestTranscribeCli:
    def test_writes_transcript(self, tmp_path):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")
        out = tmp_path / "out.json"
        rc = cli.main([
            "transcribe",
            "--model", "FireRedTeam/FireRedASR2-AED",
            "--device", "cuda:0",
            "--compute-type", "float16",
            "--language", "zh-CN",
            "--audio", str(audio),
            "--output", str(out),
            "--json",
        ])
        assert rc == 0
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["language"] == "zh-CN"
        assert payload["segments"][0]["text"] == "hello"
        assert StubASRProvider.last_call["model"] == "FireRedTeam/FireRedASR2-AED"

    def test_prints_text_without_output_or_json(self, tmp_path, capsys):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")

        rc = cli.main([
            "transcribe",
            "--model", "FireRedTeam/FireRedASR2-AED",
            "--audio", str(audio),
        ])

        assert rc == 0
        assert capsys.readouterr().out == "hello\n"

    def test_routes_firered_specific_options(self, tmp_path):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")
        out = tmp_path / "out.json"
        rc = cli.main([
            "transcribe",
            "--model", "FireRedTeam/FireRedASR2-AED",
            "--audio", str(audio),
            "--output", str(out),
            "--json",
            "--asr-type", "aed",
            "--use-half",
            "--no-return-timestamps",
            "--beam-size", "5",
            "--nbest", "2",
            "--decode-max-len", "128",
            "--softmax-smoothing", "1.5",
            "--aed-length-penalty", "0.7",
            "--eos-penalty", "0.9",
        ])
        assert rc == 0
        opts = StubASRProvider.last_call["options"]
        assert opts["asr_type"] == "aed"
        assert opts["use_half"] is True
        assert opts["return_timestamp"] is False
        assert opts["beam_size"] == 5
        assert opts["nbest"] == 2
        assert opts["decode_max_len"] == 128
        assert opts["softmax_smoothing"] == 1.5
        assert opts["aed_length_penalty"] == 0.7
        assert opts["eos_penalty"] == 0.9

    def test_routes_llm_specific_options(self, tmp_path):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")
        out = tmp_path / "out.json"
        rc = cli.main([
            "transcribe",
            "--model", "FireRedTeam/FireRedASR2-LLM",
            "--audio", str(audio),
            "--output", str(out),
            "--json",
            "--asr-type", "llm",
            "--decode-min-len", "4",
            "--repetition-penalty", "3.0",
            "--llm-length-penalty", "1.1",
            "--temperature", "0.8",
        ])
        assert rc == 0
        opts = StubASRProvider.last_call["options"]
        assert opts["asr_type"] == "llm"
        assert opts["decode_min_len"] == 4
        assert opts["repetition_penalty"] == 3.0
        assert opts["llm_length_penalty"] == 1.1
        assert opts["temperature"] == 0.8

    def test_missing_audio_fails(self, tmp_path, capsys):
        rc = cli.main([
            "transcribe",
            "--model", "FireRedTeam/FireRedASR2-AED",
            "--audio", str(tmp_path / "nope.wav"),
        ])
        assert rc == 20
        assert "audio file does not exist" in capsys.readouterr().err

    def test_unknown_provider_fails(self, tmp_path, capsys):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")
        rc = cli.main([
            "transcribe",
            "--provider", "nope",
            "--model", "FireRedTeam/FireRedASR2-AED",
            "--audio", str(audio),
        ])
        assert rc == 20
        assert "unknown ASR provider" in capsys.readouterr().err


class TestVadCli:
    def test_writes_vad(self, tmp_path):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")
        out = tmp_path / "vad.json"
        rc = cli.main([
            "vad",
            "--model", "FireRedTeam/FireRedVAD",
            "--device", "cuda:0",
            "--audio", str(audio),
              "--output", str(out),
        ])
        assert rc == 0
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["speech_windows"] == [[0.0, 1.5], [2.0, 3.4]]
        assert StubVADProvider.last_call["model"] == "FireRedTeam/FireRedVAD"

    def test_prints_vad_json(self, tmp_path, capsys):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")

        rc = cli.main([
            "vad",
            "--model", "FireRedTeam/FireRedVAD",
            "--audio", str(audio),
        ])

        assert rc == 0
        assert json.loads(capsys.readouterr().out)["speech_windows"] == [
            [0.0, 1.5], [2.0, 3.4],
        ]

    def test_routes_firered_vad_options(self, tmp_path):
        audio = tmp_path / "in.wav"
        audio.write_bytes(b"x")
        out = tmp_path / "vad.json"
        rc = cli.main([
            "vad",
            "--model", "FireRedTeam/FireRedVAD",
            "--audio", str(audio),
                "--output", str(out),
            "--smooth-window-size", "7",
            "--speech-threshold", "0.55",
            "--min-speech-frame", "30",
            "--max-speech-frame", "3000",
            "--min-silence-frame", "25",
            "--merge-silence-frame", "4",
            "--extend-speech-frame", "2",
            "--chunk-max-frame", "40000",
        ])
        assert rc == 0
        opts = StubVADProvider.last_call["options"]
        assert opts == {
            "smooth_window_size": 7,
            "speech_threshold": 0.55,
            "min_speech_frame": 30,
            "max_speech_frame": 3000,
            "min_silence_frame": 25,
            "merge_silence_frame": 4,
            "extend_speech_frame": 2,
            "chunk_max_frame": 40000,
        }

    def test_missing_audio_fails(self, tmp_path, capsys):
        rc = cli.main([
            "vad",
            "--model", "FireRedTeam/FireRedVAD",
            "--audio", str(tmp_path / "nope.wav"),
        ])
        assert rc == 20
        assert "audio file does not exist" in capsys.readouterr().err


class TestProvidersListCli:
    def test_list_includes_firered(self, capsys):
        rc = cli.main(["providers", "list"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "firered-asr" in out
        assert "firered-vad" in out


class TestModelsPullCli:
    def test_pull_asr(self, capsys):
        rc = cli.main([
            "models", "pull",
            "--kind", "asr",
            "--provider", "firered-asr",
            "--model", "FireRedTeam/FireRedASR2-AED",
        ])
        assert rc == 0
        assert StubASRProvider.last_call == {"download": "FireRedTeam/FireRedASR2-AED"}
        out = capsys.readouterr().out
        assert "Model downloads" in out
        assert "runtime   asr-firered" in out
        assert "[1/1] firered-asr" in out
        assert "model    FireRedTeam/FireRedASR2-AED" in out
        assert "status   OK ready" in out

    def test_pull_vad(self, capsys):
        rc = cli.main([
            "models", "pull",
            "--kind", "vad",
            "--provider", "firered-vad",
            "--model", "FireRedTeam/FireRedVAD",
        ])
        assert rc == 0
        assert StubVADProvider.last_call == {"download": "FireRedTeam/FireRedVAD"}

    def test_pull_unknown_provider_fails(self, capsys):
        with pytest.raises(SystemExit, match="2"):
            cli.main([
                "models", "pull",
                "--kind", "asr",
                "--provider", "nope",
                "--model", "x",
            ])
        assert "invalid choice" in capsys.readouterr().err


class TestDoctorCli:
    def test_doctor_runs(self, capsys):
        rc = cli.main(["doctor"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "modoforge-asr-firered-runtime" in out
        assert "firered-asr" in out
        assert "firered-vad" in out

    def test_provider_health_check_environment_only_without_gpu(self, monkeypatch):
        from modoforge_asr_firered_runtime.providers.firered_asr import FireRedASRRuntimeProvider
        from modoforge_asr_firered_runtime.providers.firered_vad import FireRedVADRuntimeProvider

        monkeypatch.setitem(sys.modules, "fireredasr2s", types.ModuleType("fireredasr2s"))
        monkeypatch.setitem(sys.modules, "fireredasr2s.fireredasr2", types.ModuleType("fireredasr2s.fireredasr2"))
        monkeypatch.setitem(sys.modules, "fireredasr2s.fireredvad", types.ModuleType("fireredasr2s.fireredvad"))
        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
            __version__="2.1.0+cu118",
            cuda=types.SimpleNamespace(is_available=lambda: False),
            version=types.SimpleNamespace(cuda="11.8"),
        ))

        asr = FireRedASRRuntimeProvider()
        vad = FireRedVADRuntimeProvider()
        assert asr.health_check() == (False, "CUDA is not available")
        assert vad.health_check() == (False, "CUDA is not available")
        assert asr.health_check(environment_only=True) == (
            True, "fireredasr2 (v2) available (CUDA 11.8 build; no GPU detected)",
        )
        assert vad.health_check(environment_only=True) == (
            True, "fireredvad (v2) available (CUDA 11.8 build; no GPU detected)",
        )

        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
            __version__="2.1.0",
            cuda=types.SimpleNamespace(is_available=lambda: False),
            version=types.SimpleNamespace(cuda=None),
        ))
        assert asr.health_check(environment_only=True) == (False, "CUDA-enabled PyTorch is required")
        assert vad.health_check(environment_only=True) == (False, "CUDA-enabled PyTorch is required")


class TestErrorEnvelope:
    def test_envelope_emitted_on_known_error(self, tmp_path, capsys):
        rc = cli.main([
            "transcribe",
            "--envelope-error",
            "--model", "x",
            "--audio", str(tmp_path / "missing.wav"),
        ])
        assert rc == 20
        payload = json.loads(capsys.readouterr().err)
        assert payload["error"]["type"] == "invalid_argument"
        assert payload["error"]["reason"] == "invalid_argument"
