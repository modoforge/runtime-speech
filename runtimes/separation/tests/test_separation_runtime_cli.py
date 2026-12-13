"""CLI surface tests for modoforge-separation-runtime."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from modoforge_separation_runtime import cli, providers
from modoforge_separation_runtime.providers.base import SeparationRuntimeProvider
from modoforge_separation_runtime.runtime import RUNTIME


class StubSeparationProvider(SeparationRuntimeProvider):
    name = "stub"
    last_call: dict | None = None
    download_calls: list[dict] = []

    def separate(self, *, audio, output_vocals, output_background, model, device):
        StubSeparationProvider.last_call = {
            "audio": str(audio),
            "vocals": str(output_vocals),
            "background": str(output_background) if output_background else None,
            "model": model,
            "device": device,
        }
        output_vocals.parent.mkdir(parents=True, exist_ok=True)
        output_vocals.write_bytes(b"vocals")
        if output_background is not None:
            output_background.parent.mkdir(parents=True, exist_ok=True)
            output_background.write_bytes(b"background")

    def health_check(self):
        return True, "stub ready"

    def download_model(self, *, model, device):
        StubSeparationProvider.download_calls.append({
            "model": model,
            "device": device,
        })
        return None


class StubDiarizationProvider:
    name = "stub-dia"
    last_call: dict | None = None
    download_calls: list[dict] = []

    def diarize(
        self,
        *,
        audio,
        model,
        device,
        hf_token,
        num_speakers,
        min_speakers,
        max_speakers,
    ):
        StubDiarizationProvider.last_call = {
            "audio": str(audio),
            "model": model,
            "device": device,
            "hf_token": hf_token,
            "num_speakers": num_speakers,
        }
        return "SPEAKER sample 1 0.000 1.000 <NA> <NA> SPEAKER_00 <NA> <NA>\n"

    def health_check(self):
        return True, "stub-dia ready"

    def download_model(self, *, model, device, hf_token):
        StubDiarizationProvider.download_calls.append({
            "model": model,
            "device": device,
            "hf_token": hf_token,
        })
        return None


@pytest.fixture
def stub_separation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(providers._SEPARATION_PROVIDERS, "stub", StubSeparationProvider)
    StubSeparationProvider.last_call = None
    StubSeparationProvider.download_calls = []
    return StubSeparationProvider


@pytest.fixture
def stub_diarization(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(
        providers._DIARIZATION_PROVIDERS, "stub-dia", StubDiarizationProvider,
    )
    StubDiarizationProvider.last_call = None
    StubDiarizationProvider.download_calls = []
    return StubDiarizationProvider


class TestSeparateRequiresExplicitFlags:
    @pytest.mark.parametrize(
        "missing",
        ["--provider", "--model", "--audio", "--output-vocals"],
    )
    def test_missing_required_flag_fails(self, tmp_path: Path, missing: str, capsys):
        audio = tmp_path / "a.wav"
        audio.write_bytes(b"x")
        argv = [
            "separate",
            "--provider", "stub",
            "--model", "m",
            "--device", "cpu",
            "--audio", str(audio),
            "--output-vocals", str(tmp_path / "out" / "vocals.wav"),
        ]
        idx = argv.index(missing)
        del argv[idx:idx + 2]
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 2
        assert missing in capsys.readouterr().err


class TestSeparateCommand:
    def test_writes_vocals_and_background(self, stub_separation, tmp_path: Path):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        out_dir = tmp_path / "out"
        rc = cli.main([
            "separate",
            "--provider", "stub",
            "--model", "m",
            "--device", "cpu",
            "--audio", str(audio),
            "--output-vocals", str(out_dir / "vocals.wav"),
            "--output-background", str(out_dir / "background.wav"),
        ])
        assert rc == 0
        assert (out_dir / "vocals.wav").is_file()
        assert (out_dir / "background.wav").is_file()
        assert stub_separation.last_call["model"] == "m"
        assert stub_separation.last_call["device"] == "cpu"
        assert stub_separation.last_call["background"] == str(out_dir / "background.wav")

    def test_vocals_only(self, stub_separation, tmp_path: Path):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        out_dir = tmp_path / "out"
        rc = cli.main([
            "separate",
            "--provider", "stub",
            "--model", "m",
            "--device", "cpu",
            "--audio", str(audio),
            "--output-vocals", str(out_dir / "vocals.wav"),
        ])
        assert rc == 0
        assert (out_dir / "vocals.wav").is_file()
        assert not (out_dir / "background.wav").exists()
        assert stub_separation.last_call["background"] is None

    def test_unknown_provider_returns_invalid_argument(self, capsys, tmp_path: Path):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        rc = cli.main([
            "separate",
            "--provider", "nope",
            "--model", "m",
            "--device", "cpu",
            "--audio", str(audio),
            "--output-vocals", str(tmp_path / "out" / "vocals.wav"),
        ])
        assert rc == 20
        assert "unknown separation provider" in capsys.readouterr().err

    def test_missing_audio_file_returns_invalid_argument(
        self, stub_separation, tmp_path: Path, capsys,
    ):
        rc = cli.main([
            "separate",
            "--provider", "stub",
            "--model", "m",
            "--device", "cpu",
            "--audio", str(tmp_path / "missing.wav"),
            "--output-vocals", str(tmp_path / "out" / "vocals.wav"),
        ])
        assert rc == 20
        assert "audio file does not exist" in capsys.readouterr().err


class TestDiarizeCommand:
    def test_writes_rttm_with_explicit_flags(
        self, stub_diarization, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setenv("HF_TOKEN", "tok")
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        rttm = tmp_path / "out" / "diar.rttm"
        rc = cli.main([
            "diarize",
            "--provider", "stub-dia",
            "--model", "m",
            "--device", "cpu",
            "--audio", str(audio),
            "--output", str(rttm),
            "--num-speakers", "2",
        ])
        assert rc == 0
        assert rttm.is_file()
        assert "SPEAKER" in rttm.read_text(encoding="utf-8")
        assert stub_diarization.last_call["hf_token"] == "tok"
        assert stub_diarization.last_call["num_speakers"] == 2

    def test_prints_rttm_by_default(self, stub_diarization, tmp_path: Path, capsys):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")

        rc = cli.main([
            "diarize",
            "--provider", "stub-dia",
            "--model", "m",
            "--audio", str(audio),
        ])

        assert rc == 0
        assert capsys.readouterr().out.startswith("SPEAKER sample")

    @pytest.mark.parametrize("missing", ["--provider", "--model", "--audio"])
    def test_missing_required_flag_fails(self, tmp_path: Path, missing: str, capsys):
        audio = tmp_path / "a.wav"
        audio.write_bytes(b"x")
        argv = [
            "diarize",
            "--provider", "stub-dia",
            "--model", "m",
            "--device", "cpu",
            "--audio", str(audio),
        ]
        idx = argv.index(missing)
        del argv[idx:idx + 2]
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 2
        assert missing in capsys.readouterr().err


class TestInspectionCommands:
    def test_cli_configures_runtime_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        install_dir = tmp_path / "runtime-home"
        models_dir = tmp_path / "models"
        monkeypatch.setenv("MODOFORGE_SEPARATION_HOME", str(install_dir))
        monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(models_dir))

        rc = cli.main(["providers", "list"])

        cache_dir = models_dir / "separation" / "_cache"
        assert rc == 0
        assert (models_dir / "separation" / "roformer").is_dir()
        assert os.environ["MODOFORGE_SEPARATION_HOME"] == str(install_dir)
        assert os.environ["MODOFORGE_MODELS_DIR"] == str(models_dir)
        assert os.environ["XDG_CACHE_HOME"] == str(cache_dir)
        assert os.environ["HF_HOME"] == str(cache_dir / "huggingface")
        assert os.environ["AUDIO_SEPARATOR_MODEL_DIR"] == str(
            models_dir / "separation" / "roformer"
        )

    def test_doctor_and_providers_list_report_separation_providers(self, capsys):
        assert cli.main(["doctor"]) == 0
        out = capsys.readouterr().out
        assert "modoforge-separation-runtime" in out
        assert "separation providers:" in out
        assert "diarization providers:" in out
        assert "demucs:" in out
        assert "pyannote:" in out

        assert cli.main(["providers", "list"]) == 0
        records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert [record["provider"] for record in records] == [
            "demucs", "roformer", "pyannote",
        ]
        assert records[0] == {
            "provider": "demucs",
            "kind": "separation",
            "models": ["htdemucs", "htdemucs_ft", "mdx_extra"],
            "features": {"supports_background": True},
        }
        assert records[2]["features"] == {}

    def test_models_prefetch_downloads_all_models_for_selected_providers(
        self,
        stub_separation,
        stub_diarization,
        monkeypatch: pytest.MonkeyPatch,
        capsys,
    ):
        monkeypatch.setenv("HF_TOKEN", "tok")
        monkeypatch.setitem(providers._SEPARATION_PROVIDERS, "demucs", StubSeparationProvider)
        monkeypatch.setitem(providers._DIARIZATION_PROVIDERS, "pyannote", StubDiarizationProvider)

        rc = cli.main([
            "models", "prefetch",
            "--providers", "demucs,pyannote",
            "--device", "cpu",
        ])

        expected_demucs = RUNTIME.model_ids("separation", "demucs")
        expected_pyannote = RUNTIME.model_ids("diarization", "pyannote")
        assert rc == 0
        assert stub_separation.download_calls == [
            {"model": model, "device": "cpu"} for model in expected_demucs
        ]
        assert stub_diarization.download_calls == [
            {"model": model, "device": "cpu", "hf_token": "tok"}
            for model in expected_pyannote
        ]
        out = capsys.readouterr().out
        assert "Model downloads" in out
        assert "runtime   separation" in out
        assert "[1/4] demucs  device=cpu" in out
        assert f"model    {expected_demucs[0]}" in out
        assert "[4/4] pyannote  device=cpu" in out
        assert f"model    {expected_pyannote[0]}" in out
        assert "status   OK ready" in out

    def test_models_prefetch_skips_gated_provider_without_token(
        self, monkeypatch: pytest.MonkeyPatch, capsys,
    ):
        for module_name in ("demucs", "audio_separator"):
            monkeypatch.setitem(sys.modules, module_name, None)

        rc = cli.main(["models", "prefetch", "--device", "cpu"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "SKIP pyannote" in out
        assert "HF_TOKEN" in out


class TestErrorExitCodes:
    def test_missing_dependency_maps_to_exit_code_10(
        self, monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path,
    ):
        monkeypatch.setitem(sys.modules, "demucs", None)
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        rc = cli.main([
            "separate",
            "--provider", "demucs",
            "--model", "htdemucs",
            "--device", "cpu",
            "--audio", str(audio),
            "--output-vocals", str(tmp_path / "out" / "vocals.wav"),
        ])
        assert rc == 10
        assert "demucs is not installed" in capsys.readouterr().err
