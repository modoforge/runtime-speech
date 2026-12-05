"""CLI surface tests for modoforge-separation-runtime.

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
from pathlib import Path

import pytest

RUNTIME_SRC = Path(__file__).resolve().parents[1] / "src"
ROOT = Path(__file__).resolve().parents[1]
if str(RUNTIME_SRC) not in sys.path:
    sys.path.insert(0, str(RUNTIME_SRC))
else:
    sys.path.remove(str(RUNTIME_SRC))
    sys.path.insert(0, str(RUNTIME_SRC))
for module_name in list(sys.modules):
    if module_name == "modoforge_runtime_common" or module_name.startswith("modoforge_runtime_common."):
        sys.modules.pop(module_name, None)

import modoforge_runtime_common  # noqa: E402
from modoforge_runtime_common.runtime import create_runtime  # noqa: E402
from modoforge_separation_runtime import cli, providers  # noqa: E402
from modoforge_separation_runtime.commands import models_prefetch  # noqa: E402
from modoforge_separation_runtime.manifest import PROVIDERS  # noqa: E402
from modoforge_separation_runtime.param import COMMANDS, PARAMS  # noqa: E402
from modoforge_separation_runtime.providers.base import (  # noqa: E402
    DiarizationRuntimeProvider,
    SeparationRuntimeProvider,
)
from modoforge_separation_runtime.runtime import RUNTIME  # noqa: E402


def test_runtime_common_is_vendored_and_used_by_separation():
    common_path = Path(modoforge_runtime_common.__file__).resolve()
    assert common_path.is_relative_to(RUNTIME_SRC / "modoforge_runtime_common")
    assert cli.RuntimeCLI is modoforge_runtime_common.RuntimeCLI


def test_runtime_is_assembled_from_modular_declarations():
    package = RUNTIME_SRC / "modoforge_separation_runtime"
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"src/modoforge_runtime_common"' in pyproject
    assert RUNTIME.name == "separation"
    assert RUNTIME.provider_identities() == (
        ("separation", "demucs"),
        ("separation", "roformer"),
        ("diarization", "pyannote"),
    )
    assert (package / "param.py").is_file()
    assert (package / "runtime.py").is_file()
    assert not (package / "environment.py").exists()
    assert not (package / "model_scan.py").exists()
    assert "create_runtime(" in (package / "runtime.py").read_text(encoding="utf-8")


def test_cli_uses_explicit_runtime_registry():
    source = (RUNTIME_SRC / "modoforge_separation_runtime/cli.py").read_text(encoding="utf-8")
    assert "RuntimeCLI(" in source
    assert "register_manifest_provider()" in source
    assert "register_manifest_install()" in source
    assert "register_doctor(doctor.CHECKS)" in source
    assert "register_providers_list()" in source
    assert "register_model_list(model_scan_rules(RUNTIME.models_root))" in source
    assert ".add_parser(" not in source


# ── Stub providers ──────────────────────────────────────────────────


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


class StubDiarizationProvider(DiarizationRuntimeProvider):
    name = "stub-dia"
    last_call: dict | None = None
    download_calls: list[dict] = []

    def diarize(self, *, audio, model, device, hf_token,
                num_speakers, min_speakers, max_speakers):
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
def stub_separation(monkeypatch):
    monkeypatch.setitem(
        providers._SEPARATION_PROVIDERS, "stub", StubSeparationProvider,
    )
    StubSeparationProvider.last_call = None
    StubSeparationProvider.download_calls = []
    return StubSeparationProvider


@pytest.fixture
def stub_diarization(monkeypatch):
    monkeypatch.setitem(
        providers._DIARIZATION_PROVIDERS, "stub-dia", StubDiarizationProvider,
    )
    StubDiarizationProvider.last_call = None
    StubDiarizationProvider.download_calls = []
    return StubDiarizationProvider


# ── argparse contract ───────────────────────────────────────────────


class TestSeparateRequiresExplicitFlags:
    @pytest.mark.parametrize(
        "missing",
        ["--provider", "--model", "--audio", "--output-vocals"],
    )
    def test_missing_required_flag_fails(self, capsys, tmp_path, missing):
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
        # remove the flag and its value
        idx = argv.index(missing)
        del argv[idx:idx + 2]
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code != 0


class TestSeparateCommand:
    def test_writes_vocals_and_background(self, stub_separation, tmp_path):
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
        assert stub_separation.last_call["background"] is not None

    def test_vocals_only(self, stub_separation, tmp_path):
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

    def test_unknown_provider_returns_invalid_argument(self, capsys, tmp_path):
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
        err = capsys.readouterr().err
        assert "unknown separation provider" in err

    def test_missing_audio_file_returns_invalid_argument(self, stub_separation, tmp_path, capsys):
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
    def test_writes_rttm_with_explicit_flags(self, stub_diarization, tmp_path, monkeypatch):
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

    def test_prints_rttm_by_default(self, stub_diarization, tmp_path, capsys):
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

    @pytest.mark.parametrize(
        "missing",
        ["--provider", "--model", "--audio"],
    )
    def test_missing_required_flag_fails(self, tmp_path, missing):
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
        assert exc.value.code != 0


# ── Inspection commands ─────────────────────────────────────────────


class TestInspectionCommands:
    def test_cli_configures_runtime_environment(self, tmp_path, monkeypatch):
        install_dir = tmp_path / "runtime-home"
        models_dir = tmp_path / "models"
        monkeypatch.setenv("MODOFORGE_SEPARATION_HOME", str(install_dir))
        monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(models_dir))
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        monkeypatch.delenv("HF_HOME", raising=False)
        monkeypatch.delenv("AUDIO_SEPARATOR_MODEL_DIR", raising=False)
        runtime = create_runtime(
            name="separation",
            package="modoforge_separation_runtime",
            description=RUNTIME.description,
            providers=PROVIDERS,
            params=PARAMS,
            commands=COMMANDS,
        )
        monkeypatch.setattr(cli, "RUNTIME", runtime)
        monkeypatch.setattr(
            sys.modules["modoforge_separation_runtime.runtime"], "RUNTIME", runtime,
        )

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

    def test_doctor_runs_and_lists_providers(self, capsys):
        rc = cli.main(["doctor"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "modoforge-separation-runtime" in out
        assert "separation providers:" in out
        assert "diarization providers:" in out
        assert "demucs:" in out
        assert "pyannote:" in out

    def test_providers_list_uses_common_ndjson_shape(self, capsys):
        rc = cli.main(["providers", "list"])
        assert rc == 0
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
        monkeypatch,
        capsys,
    ):
        monkeypatch.setenv("HF_TOKEN", "tok")
        stub_providers = {
            "stub": {
                "kind": "separation",
                "extras": "stub",
                "supported_models": ["sep-a", "sep-b"],
                "supports_background": True,
            },
            "stub-dia": {
                "kind": "diarization",
                "extras": "stub-dia",
                "supported_models": ["dia-a"],
                "supports_background": False,
            },
        }

        class StubRuntime:
            name = "separation"
            providers = stub_providers

            @staticmethod
            def provider_identities():
                return (
                    ("separation", "stub"),
                    ("diarization", "stub-dia"),
                )

            @staticmethod
            def model_ids(kind, provider_name):
                del kind
                return tuple(
                    item["id"] if isinstance(item, dict) else item
                    for item in stub_providers[provider_name]["supported_models"]
                )

        monkeypatch.setattr(models_prefetch, "RUNTIME", StubRuntime())

        rc = cli.main([
            "models",
            "prefetch",
            "--providers",
            "stub,stub-dia",
            "--device",
            "cpu",
        ])

        assert rc == 0
        assert stub_separation.download_calls == [
            {"model": "sep-a", "device": "cpu"},
            {"model": "sep-b", "device": "cpu"},
        ]
        assert stub_diarization.download_calls == [
            {"model": "dia-a", "device": "cpu", "hf_token": "tok"},
        ]
        out = capsys.readouterr().out
        assert "Model downloads" in out
        assert "runtime   separation" in out
        assert "[1/3] stub  device=cpu" in out
        assert "model    sep-a" in out
        assert "[3/3] stub-dia  device=cpu" in out
        assert "model    dia-a" in out
        assert "status   OK ready" in out

    def test_models_prefetch_skips_gated_provider_without_token(self, monkeypatch, capsys):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        rc = cli.main(["models", "prefetch", "--device", "cpu"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "SKIP pyannote" in out


class TestManifestCommands:
    def test_install_uses_runtime_identity(self, tmp_path, capsys):
        source = tmp_path / "base.json"
        output = tmp_path / "installed.json"
        source.write_text('{"schemaVersion": 1}', encoding="utf-8")

        rc = cli.main([
            "manifest", "install", "--input", str(source), "--output", str(output),
        ])

        assert rc == 0
        assert capsys.readouterr().err == ""
        payload = json.loads(output.read_text(encoding="utf-8"))
        assert payload["runtime"] == {
            "name": RUNTIME.name,
            "package": RUNTIME.package,
            "version": RUNTIME.version,
        }

    def test_provider_manifest_excludes_parameter_catalogue(self, capsys):
        rc = cli.main([
            "manifest", "provider", "--kind", "diarization",
            "--provider", "pyannote",
        ])

        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["runtime"] == "separation"
        assert payload["provider"] == "pyannote"
        assert "parameters" not in payload


# ── Error mapping ───────────────────────────────────────────────────


class TestErrorExitCodes:
    def test_missing_dependency_maps_to_exit_code_10(self, capsys, tmp_path):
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
