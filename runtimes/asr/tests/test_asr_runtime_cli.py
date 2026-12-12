"""CLI surface tests for modoforge-asr-runtime.

These tests stub out the heavy ML providers and only verify that the CLI
contract is honoured:

- every operational parameter must be passed via explicit flags
- success is signalled by exit code 0 and the explicit output paths
- failures map to the documented exit codes
"""

from __future__ import annotations

import json
import os
import sys
import types

import pytest

from modoforge_asr_runtime import cli, providers
from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_asr_runtime.providers.base import (
    ASRRuntimeProvider,
    VADRuntimeProvider,
)
from modoforge_asr_runtime.providers.faster_whisper import FasterWhisperGPUASRProvider
from modoforge_asr_runtime.providers.faster_whisper import _resolve_language
from modoforge_asr_runtime.device import resolve_compute_type, resolve_device
from modoforge_asr_runtime.runtime import RUNTIME


# ── Stub providers ──────────────────────────────────────────────────


class StubASRProvider(ASRRuntimeProvider):
    name = "stub"
    last_call: dict | None = None
    download_calls: list[dict] = []

    def transcribe(
        self, *, audio, model, device, compute_type,
        language, beam_size, word_timestamps,
    ):
        StubASRProvider.last_call = {
            "audio": str(audio),
            "model": model,
            "device": device,
            "compute_type": compute_type,
            "language": language,
            "beam_size": beam_size,
            "word_timestamps": word_timestamps,
        }
        return {
            "language": language,
            "language_probability": 0.99,
            "segments": [
                {"index": 0, "start": 0.0, "end": 1.5, "text": "hello world"},
                {"index": 1, "start": 1.5, "end": 2.5, "text": " second line "},
                {"index": 2, "start": 2.5, "end": 3.0, "text": " "},
            ],
        }

    def health_check(self):
        return True, "stub ready"

    def download_model(self, *, model, device):
        StubASRProvider.download_calls.append({"model": model, "device": device})


class StubVADProvider(VADRuntimeProvider):
    name = "stub"
    last_call: dict | None = None
    download_calls: list[dict] = []

    def detect(
        self, *, audio, model, device, min_speech_sec,
        min_silence_sec, sample_rate, threshold,
    ):
        StubVADProvider.last_call = {
            "audio": str(audio),
            "model": model,
            "device": device,
            "min_speech_sec": min_speech_sec,
            "min_silence_sec": min_silence_sec,
            "sample_rate": sample_rate,
            "threshold": threshold,
        }
        return {"speech_windows": [[0.0, 1.5], [2.0, 3.5]]}

    def health_check(self):
        return True, "stub ready"

    def download_model(self, *, model, device):
        StubVADProvider.download_calls.append({"model": model, "device": device})


@pytest.mark.parametrize(
    ("cuda_available", "mps_available", "expected_device", "expected_compute_type"),
    [
        (True, True, "cuda", "float16"),
        (False, True, "mps", "float32"),
        (False, False, "cpu", "int8"),
    ],
)
def test_device_and_compute_type_follow_runtime_hardware(
    monkeypatch, cuda_available, mps_available, expected_device, expected_compute_type,
):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda_available),
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: mps_available),
        ),
    ))

    device = resolve_device(None)

    assert device == expected_device
    assert resolve_compute_type(None, device) == expected_compute_type


def test_explicit_cpu_is_not_upgraded(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True),
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: True),
        ),
    ))

    assert resolve_device("cpu") == "cpu"


def test_explicit_unavailable_cuda_fails_without_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: True),
        ),
    ))

    with pytest.raises(InvalidArgumentError, match="not available"):
        resolve_device("cuda")


class StubWhisperModel:
    calls: list[dict] = []

    def __init__(self, model, **kwargs):
        self.calls.append({"model": model, **kwargs})


# ── Fixtures ────────────────────────────────────────────────────────


@pytest.fixture
def stub_asr(monkeypatch):
    monkeypatch.setitem(providers._ASR_PROVIDERS, "stub", StubASRProvider)
    StubASRProvider.last_call = None
    StubASRProvider.download_calls = []
    return StubASRProvider


@pytest.fixture
def stub_vad(monkeypatch):
    monkeypatch.setitem(providers._VAD_PROVIDERS, "stub", StubVADProvider)
    StubVADProvider.last_call = None
    StubVADProvider.download_calls = []
    return StubVADProvider


@pytest.fixture
def stub_faster_whisper(monkeypatch):
    StubWhisperModel.calls = []
    module = type("FasterWhisperModule", (), {"WhisperModel": StubWhisperModel})()
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return StubWhisperModel


def test_faster_whisper_runtime_download_uses_provider_model_dir(
    stub_faster_whisper,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path / "models"))

    FasterWhisperGPUASRProvider().download_model(model="tiny", device="cpu")

    expected = RUNTIME.models_root / "faster-whisper"
    assert stub_faster_whisper.calls == [
        {
            "model": "tiny",
            "device": "cpu",
            "compute_type": "int8",
            "download_root": str(expected),
        }
    ]


def test_faster_whisper_resolves_bcp47_at_provider_boundary():
    assert _resolve_language(None) is None
    assert _resolve_language("zh-CN") == "zh"
    assert _resolve_language("yue-Hant-HK") == "yue"


def test_funasr_accepts_but_does_not_forward_language(monkeypatch, tmp_path):
    calls: list[dict] = []

    class FakeAutoModel:
        def __init__(self, **kwargs):
            calls.append({"load": kwargs})

        def generate(self, **kwargs):
            calls.append({"generate": kwargs})
            return [{"text": "hello"}]

    monkeypatch.setitem(sys.modules, "funasr", types.SimpleNamespace(AutoModel=FakeAutoModel))
    from modoforge_asr_runtime.providers.funasr import FunASRASRProvider

    audio = tmp_path / "input.wav"
    audio.write_bytes(b"wav")
    payload = FunASRASRProvider().transcribe(
        audio=audio,
        model="iic/SenseVoiceSmall",
        device="cpu",
        compute_type="float32",
        language="zh-CN",
        beam_size=5,
        word_timestamps=False,
    )

    assert calls == [
        {"load": {"model": "iic/SenseVoiceSmall", "device": "cpu"}},
        {"generate": {"input": str(audio)}},
    ]
    assert payload["language"] == "zh-CN"


# ── Transcribe: argparse contract ───────────────────────────────────


class TestTranscribeRequiresExplicitFlags:
    @pytest.mark.parametrize(
        "missing",
        ["--provider", "--model", "--audio"],
    )
    def test_missing_required_flag_fails(self, tmp_path, missing):
        audio = tmp_path / "a.wav"
        audio.write_bytes(b"x")
        argv = [
            "transcribe",
            "--provider", "stub",
            "--model", "small",
            "--device", "cpu",
            "--compute-type", "int8",
            "--audio", str(audio),
        ]
        idx = argv.index(missing)
        del argv[idx:idx + 2]
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code != 0


class TestTranscribeCommand:
    @pytest.mark.parametrize(
        ("cuda_available", "mps_available", "expected_device", "expected_compute_type"),
        [
            (True, False, "cuda", "float16"),
            (False, True, "mps", "float32"),
            (False, False, "cpu", "int8"),
        ],
    )
    def test_missing_device_resolves_matching_compute_type(
        self, stub_asr, monkeypatch, tmp_path,
        cuda_available, mps_available, expected_device, expected_compute_type,
    ):
        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: cuda_available),
            backends=types.SimpleNamespace(
                mps=types.SimpleNamespace(is_available=lambda: mps_available),
            ),
        ))
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")

        rc = cli.main([
            "transcribe",
            "--provider", "stub",
            "--model", "small",
            "--audio", str(audio),
        ])

        assert rc == 0
        assert stub_asr.last_call["device"] == expected_device
        assert stub_asr.last_call["compute_type"] == expected_compute_type

    def test_writes_transcript_json(self, stub_asr, tmp_path):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        out_json = tmp_path / "out" / "transcript.json"
        rc = cli.main([
            "transcribe",
            "--provider", "stub",
            "--model", "small",
            "--device", "cpu",
            "--compute-type", "int8",
            "--audio", str(audio),
            "--output", str(out_json),
            "--json",
        ])
        assert rc == 0
        assert out_json.is_file()
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert "segments" in data
        assert data["segments"][0]["text"] == "hello world"
        assert stub_asr.last_call["model"] == "small"
        assert stub_asr.last_call["device"] == "cpu"
        assert stub_asr.last_call["compute_type"] == "int8"
        assert stub_asr.last_call["language"] is None

    def test_writes_transcript_text(self, stub_asr, tmp_path):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        output = tmp_path / "nested" / "transcript.txt"

        rc = cli.main([
            "transcribe",
            "--provider", "stub",
            "--model", "small",
            "--device", "cpu",
            "--compute-type", "int8",
            "--audio", str(audio),
            "--output", str(output),
        ])

        assert rc == 0
        assert output.read_text(encoding="utf-8") == "hello world\nsecond line"

    def test_prints_transcript_text_by_default(self, stub_asr, tmp_path, capsys):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")

        rc = cli.main([
            "transcribe",
            "--provider", "stub",
            "--model", "small",
            "--device", "cpu",
            "--compute-type", "int8",
            "--audio", str(audio),
        ])

        assert rc == 0
        assert capsys.readouterr().out == "hello world\nsecond line\n"

    def test_prints_transcript_json(self, stub_asr, tmp_path, capsys):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")

        rc = cli.main([
            "transcribe",
            "--provider", "stub",
            "--model", "small",
            "--device", "cpu",
            "--compute-type", "int8",
            "--audio", str(audio),
            "--json",
        ])

        assert rc == 0
        assert json.loads(capsys.readouterr().out)["segments"][0]["text"] == "hello world"

    def test_word_timestamps_flag(self, stub_asr, tmp_path):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        out_json = tmp_path / "out.json"
        rc = cli.main([
            "transcribe",
            "--provider", "stub",
            "--model", "small",
            "--device", "cpu",
            "--compute-type", "int8",
            "--language", "zh-CN",
            "--audio", str(audio),
            "--output", str(out_json),
            "--json",
            "--word-timestamps",
        ])
        assert rc == 0
        assert stub_asr.last_call["word_timestamps"] is True
        assert stub_asr.last_call["language"] == "zh-CN"

    def test_beam_size_flag(self, stub_asr, tmp_path):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        out_json = tmp_path / "out.json"
        rc = cli.main([
            "transcribe",
            "--provider", "stub",
            "--model", "small",
            "--device", "cpu",
            "--compute-type", "int8",
            "--audio", str(audio),
            "--output", str(out_json),
            "--json",
            "--beam-size", "10",
        ])
        assert rc == 0
        assert stub_asr.last_call["beam_size"] == 10

    def test_unknown_provider_returns_invalid_argument(self, capsys, tmp_path):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        rc = cli.main([
            "transcribe",
            "--provider", "nope",
            "--model", "m",
            "--device", "cpu",
            "--compute-type", "int8",
            "--audio", str(audio),
        ])
        assert rc == 20
        assert "unknown ASR provider" in capsys.readouterr().err

    def test_missing_audio_file_returns_invalid_argument(
        self, stub_asr, tmp_path, capsys,
    ):
        rc = cli.main([
            "transcribe",
            "--provider", "stub",
            "--model", "m",
            "--device", "cpu",
            "--compute-type", "int8",
            "--audio", str(tmp_path / "missing.wav"),
        ])
        assert rc == 20
        assert "audio file does not exist" in capsys.readouterr().err


# ── VAD command ─────────────────────────────────────────────────────


class TestVADRequiresExplicitFlags:
    @pytest.mark.parametrize(
        "missing",
        ["--provider", "--model", "--audio"],
    )
    def test_missing_required_flag_fails(self, tmp_path, missing):
        audio = tmp_path / "a.wav"
        audio.write_bytes(b"x")
        argv = [
            "vad",
            "--provider", "stub",
            "--model", "fsmn-vad",
            "--device", "cpu",
            "--audio", str(audio),
        ]
        idx = argv.index(missing)
        del argv[idx:idx + 2]
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code != 0


class TestVADCommand:
    def test_writes_speech_windows(self, stub_vad, tmp_path):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        out_json = tmp_path / "out" / "vad.json"
        rc = cli.main([
            "vad",
            "--provider", "stub",
            "--model", "fsmn-vad",
            "--device", "cpu",
            "--audio", str(audio),
            "--output", str(out_json),
            "--min-speech-sec", "0.4",
            "--min-silence-sec", "0.35",
            "--sample-rate", "8000",
            "--threshold", "0.6",
        ])
        assert rc == 0
        assert out_json.is_file()
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert "speech_windows" in data
        assert len(data["speech_windows"]) == 2
        assert stub_vad.last_call["model"] == "fsmn-vad"
        assert stub_vad.last_call["device"] == "cpu"
        assert stub_vad.last_call["min_speech_sec"] == 0.4
        assert stub_vad.last_call["min_silence_sec"] == 0.35
        assert stub_vad.last_call["sample_rate"] == 8000
        assert stub_vad.last_call["threshold"] == 0.6

    def test_prints_speech_windows(self, stub_vad, tmp_path, capsys):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")

        rc = cli.main([
            "vad",
            "--provider", "stub",
            "--model", "fsmn-vad",
            "--audio", str(audio),
        ])

        assert rc == 0
        assert json.loads(capsys.readouterr().out)["speech_windows"] == [
            [0.0, 1.5], [2.0, 3.5],
        ]

    def test_unknown_vad_provider_returns_invalid_argument(self, capsys, tmp_path):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        rc = cli.main([
            "vad",
            "--provider", "nope",
            "--model", "m",
            "--device", "cpu",
            "--audio", str(audio),
        ])
        assert rc == 20
        assert "unknown VAD provider" in capsys.readouterr().err

    def test_missing_audio_file_returns_invalid_argument(
        self, stub_vad, tmp_path, capsys,
    ):
        rc = cli.main([
            "vad",
            "--provider", "stub",
            "--model", "m",
            "--device", "cpu",
            "--audio", str(tmp_path / "missing.wav"),
        ])
        assert rc == 20
        assert "audio file does not exist" in capsys.readouterr().err


# ── Inspection commands ─────────────────────────────────────────────


class TestInspectionCommands:
    def test_funasr_models_are_scoped_by_operation(self):
        assert RUNTIME.model_ids("asr", "funasr") == (
            "iic/SenseVoiceSmall",
            "FunAudioLLM/Fun-ASR-Nano-2512",
            "FunAudioLLM/Fun-ASR-MLT-Nano-2512",
            "iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
        )
        assert RUNTIME.model_ids("vad", "funasr") == (
            "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
        )

    def test_cli_configures_runtime_environment(self, tmp_path, monkeypatch):
        install_dir = tmp_path / "runtime-home"
        models_dir = tmp_path / "models"
        monkeypatch.setenv("MODOFORGE_ASR_HOME", str(install_dir))
        monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(models_dir))
        monkeypatch.delenv("MODOFORGE_HOME", raising=False)
        monkeypatch.delenv("MODOFORGE_RUNTIMES_DIR", raising=False)
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        monkeypatch.delenv("HF_HOME", raising=False)
        monkeypatch.delenv("HF_HUB_CACHE", raising=False)
        monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
        monkeypatch.delenv("MODELSCOPE_CACHE", raising=False)

        rc = cli.main(["doctor"])

        assert rc == 0
        assert not install_dir.exists()
        assert RUNTIME.models_root.is_dir()
        cache_dir = RUNTIME.models_root / "_cache"
        assert cache_dir.is_dir()
        assert os.environ["MODOFORGE_ASR_HOME"] == str(install_dir)
        assert os.environ["MODOFORGE_MODELS_DIR"] == str(models_dir)
        assert "MODOFORGE_HOME" not in os.environ
        assert "MODOFORGE_RUNTIMES_DIR" not in os.environ
        assert os.environ["XDG_CACHE_HOME"] == str(cache_dir)
        assert os.environ["HF_HOME"] == str(cache_dir / "huggingface")

    def test_configure_runtime_environment_does_not_inject_modoforge_vars(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MODOFORGE_HOME", str(tmp_path / "ambient-home"))
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        monkeypatch.delenv("HF_HOME", raising=False)
        monkeypatch.delenv("HF_HUB_CACHE", raising=False)
        monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
        monkeypatch.delenv("MODELSCOPE_CACHE", raising=False)
        from modoforge_asr_runtime.runtime import configure_runtime_environment

        configure_runtime_environment()

        assert "MODOFORGE_ASR_HOME" not in os.environ
        assert "MODOFORGE_RUNTIMES_DIR" not in os.environ
        assert "MODOFORGE_MODELS_DIR" not in os.environ
        assert os.environ["MODOFORGE_HOME"] == str(tmp_path / "ambient-home")
        assert os.environ["XDG_CACHE_HOME"] == str(RUNTIME.models_root / "_cache")
        assert "TORCH_HOME" not in os.environ

    def test_cli_preserves_explicit_runtime_environment(self, tmp_path, monkeypatch):
        install_dir = tmp_path / "runtime-home"
        models_dir = tmp_path / "models"
        external_home = tmp_path / "external-home"
        external_runtimes = tmp_path / "external-runtimes"
        external_xdg = tmp_path / "external-cache"
        external_hf = tmp_path / "external-hf"
        external_hub = tmp_path / "external-hub"
        external_modelscope = tmp_path / "external-modelscope"
        monkeypatch.setenv("MODOFORGE_ASR_HOME", str(install_dir))
        monkeypatch.setenv("MODOFORGE_HOME", str(external_home))
        monkeypatch.setenv("MODOFORGE_RUNTIMES_DIR", str(external_runtimes))
        monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(models_dir))
        monkeypatch.setenv("XDG_CACHE_HOME", str(external_xdg))
        monkeypatch.setenv("HF_HOME", str(external_hf))
        monkeypatch.setenv("HF_HUB_CACHE", str(external_hub))
        monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(external_hub))
        monkeypatch.setenv("MODELSCOPE_CACHE", str(external_modelscope))

        rc = cli.main(["doctor"])

        assert rc == 0
        assert not install_dir.exists()
        cache_dir = RUNTIME.models_root / "_cache"
        assert cache_dir.is_dir()
        assert os.environ["MODOFORGE_ASR_HOME"] == str(install_dir)
        assert os.environ["MODOFORGE_HOME"] == str(external_home)
        assert os.environ["MODOFORGE_RUNTIMES_DIR"] == str(external_runtimes)
        assert os.environ["MODOFORGE_MODELS_DIR"] == str(models_dir)
        assert os.environ["XDG_CACHE_HOME"] == str(cache_dir)
        assert os.environ["HF_HOME"] == str(cache_dir / "huggingface")
        assert os.environ["HF_HUB_CACHE"] == str(cache_dir / "huggingface" / "hub")
        assert os.environ["HUGGINGFACE_HUB_CACHE"] == str(cache_dir / "huggingface" / "hub")
        assert os.environ["MODELSCOPE_CACHE"] == str(cache_dir / "modelscope")
        assert not external_xdg.exists()
        assert not external_hf.exists()
        assert not external_hub.exists()
        assert not external_modelscope.exists()

    def test_doctor_runs(self, capsys):
        rc = cli.main(["doctor"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "modoforge-asr-runtime" in out
        assert "asr providers:" in out
        assert "vad providers:" in out

    def test_providers_list_outputs_known_providers(self, capsys):
        rc = cli.main(["providers", "list"])
        assert rc == 0
        records = [
            json.loads(line) for line in capsys.readouterr().out.splitlines()
        ]
        identities = {
            (record["kind"], record["provider"]) for record in records
        }
        assert ("asr", "faster-whisper") in identities
        assert ("asr", "funasr") in identities
        assert ("vad", "funasr") in identities
        assert ("vad", "silero") in identities

    def test_models_list_requires_and_returns_full_provider_identity(self, capsys):
        with pytest.raises(SystemExit) as exc:
            cli.main(["models", "list", "--validated"])
        assert exc.value.code == 2
        error = capsys.readouterr().err.splitlines()[-1]
        assert "--kind" in error and "--provider" in error

        rc = cli.main([
            "models", "list",
            "--kind", "vad",
            "--provider", "funasr",
            "--validated",
        ])

        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["kind"] == "vad"
        assert payload["provider"] == "funasr"

    def test_manifest_provider_uses_full_provider_identity(self, capsys):
        rc = cli.main([
            "manifest", "provider",
            "--kind", "asr",
            "--provider", "faster-whisper",
        ])

        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["kind"] == "asr"
        assert payload["provider"] == "faster-whisper"
        assert "parameters" not in payload

    def test_install_manifest_writes_runtime_metadata(self, tmp_path, monkeypatch):
        manifest_path = tmp_path / "install" / "manifest.json"
        manifest_path.parent.mkdir(parents=True)
        monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path / "home" / "models"))
        manifest_path.write_text(
            json.dumps({
                "package": "modoforge-asr-runtime",
                "profile": "cpu",
                "venv": str(tmp_path / "install" / ".venv"),
                "bin": str(tmp_path / "install" / "bin"),
                "modoforgeHome": str(tmp_path / "home"),
                "installDir": str(tmp_path / "install"),
                "python": {
                    "executable": "runtime-python",
                    "version": "3.12.0",
                },
                "installed_at": "2026-07-10T00:00:00Z",
            }),
            encoding="utf-8",
        )

        rc = cli.main([
            "manifest", "install",
            "--input", str(manifest_path),
            "--output", str(manifest_path),
        ])

        assert rc == 0
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert payload["package"] == "modoforge-asr-runtime"
        assert payload["profile"] == "cpu"
        assert "cudaTag" not in payload
        assert payload["runtime"] == {
            "name": "asr",
            "package": "modoforge-asr-runtime",
            "version": "0.1.0",
        }
        assert payload["python"] == {
            "executable": "runtime-python",
            "version": "3.12.0",
        }
        assert payload["installed_at"] == "2026-07-10T00:00:00Z"
        assert payload["modelsRoot"] == str(RUNTIME.models_root)
        assert "domainModels" not in payload
        assert isinstance(payload["dependencies"], list)

    def test_models_prefetch_downloads_for_selected_providers(
        self, stub_asr, monkeypatch, capsys,
    ):
        monkeypatch.setitem(
            providers._ASR_PROVIDERS, "funasr", StubASRProvider,
        )
        rc = cli.main([
            "models", "prefetch",
            "--providers", "asr:funasr",
        ])
        assert rc == 0
        assert stub_asr.download_calls == [
            {"model": model, "device": "cpu"}
            for model in RUNTIME.model_ids("asr", "funasr")
        ]
        out = capsys.readouterr().out
        assert "Model downloads" in out
        assert "runtime   asr" in out
        assert "[1/4] funasr  device=cpu" in out
        assert "model    iic/SenseVoiceSmall" in out
        assert "model    FunAudioLLM/Fun-ASR-Nano-2512" in out
        assert "model    FunAudioLLM/Fun-ASR-MLT-Nano-2512" in out
        assert "[4/4] funasr  device=cpu" in out
        assert "status   OK ready" in out

    def test_models_prefetch_downloads_vad_only_provider(
        self, stub_vad, monkeypatch, capsys,
    ):
        monkeypatch.setitem(providers._VAD_PROVIDERS, "stub-vad", StubVADProvider)

        rc = cli.main([
            "models", "prefetch",
            "--providers", "stub-vad",
        ])

        assert rc == 20
        assert stub_vad.download_calls == []
        assert "must identify one of" in capsys.readouterr().err

    def test_models_prefetch_skips_missing_deps_implicitly(self, capsys):
        rc = cli.main(["models", "prefetch"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "SKIP" in out


# ── Error mapping ───────────────────────────────────────────────────


class TestErrorExitCodes:
    def test_missing_dependency_maps_to_exit_code(self, capsys, tmp_path):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        rc = cli.main([
            "transcribe",
            "--provider", "faster-whisper",
            "--model", "small",
            "--device", "cpu",
            "--compute-type", "int8",
            "--audio", str(audio),
        ])
        assert rc == 10
        assert "faster-whisper is not installed" in capsys.readouterr().err


def _smoke_enabled() -> bool:
    return os.environ.get("MODOFORGE_ASR_RUNTIME_SMOKE") == "1"


def _smoke_audio_path() -> str | None:
    return os.environ.get("MODOFORGE_ASR_RUNTIME_SMOKE_AUDIO")


@pytest.mark.integration
@pytest.mark.slow
def test_faster_whisper_real_smoke(tmp_path):
    if not _smoke_enabled():
        pytest.skip("set MODOFORGE_ASR_RUNTIME_SMOKE=1 to enable real runtime smoke tests")

    audio_path = _smoke_audio_path()
    if not audio_path:
        pytest.skip("set MODOFORGE_ASR_RUNTIME_SMOKE_AUDIO to a local audio file")

    pytest.importorskip("faster_whisper")

    out_json = tmp_path / "transcript.json"
    rc = cli.main([
        "transcribe",
        "--provider", "faster-whisper",
        "--model", "tiny",
        "--device", "cpu",
        "--compute-type", "int8",
        "--audio", audio_path,
        "--output", str(out_json),
        "--json",
    ])

    assert rc == 0
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "segments" in payload


@pytest.mark.integration
@pytest.mark.slow
def test_funasr_real_smoke(tmp_path):
    if not _smoke_enabled():
        pytest.skip("set MODOFORGE_ASR_RUNTIME_SMOKE=1 to enable real runtime smoke tests")

    audio_path = _smoke_audio_path()
    if not audio_path:
        pytest.skip("set MODOFORGE_ASR_RUNTIME_SMOKE_AUDIO to a local audio file")

    pytest.importorskip("funasr")

    out_json = tmp_path / "transcript.json"
    rc = cli.main([
        "transcribe",
        "--provider", "funasr",
        "--model", "SenseVoiceSmall",
        "--device", "cpu",
        "--compute-type", "float32",
        "--audio", audio_path,
        "--output", str(out_json),
        "--json",
    ])

    assert rc == 0
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "segments" in payload
