"""CLI surface tests for modoforge-speech-enhancement-runtime."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SRC = _ROOT / "src"
if str(RUNTIME_SRC) not in sys.path:
    sys.path.insert(0, str(RUNTIME_SRC))

import modoforge_runtime_common  # noqa: E402
from modoforge_speech_enhancement_runtime import cli, providers  # noqa: E402
from modoforge_speech_enhancement_runtime.commands import models_prefetch  # noqa: E402
from modoforge_speech_enhancement_runtime.providers.base import (  # noqa: E402
    SpeechEnhancementProvider,
)
from modoforge_speech_enhancement_runtime.providers.clearvoice import (  # noqa: E402
    ClearVoiceProvider,
)
from modoforge_speech_enhancement_runtime.runtime import RUNTIME  # noqa: E402


@pytest.fixture
def runtime_models_dir(tmp_path):
    original_root = RUNTIME.models_root
    models_dir = tmp_path / "models"
    object.__setattr__(RUNTIME, "models_root", models_dir / RUNTIME.model_domain)
    try:
        yield models_dir
    finally:
        object.__setattr__(RUNTIME, "models_root", original_root)


def test_runtime_common_is_vendored_and_used():
    assert (RUNTIME_SRC / "modoforge_runtime_common/__init__.py").is_file()
    assert cli.RuntimeCLI is modoforge_runtime_common.RuntimeCLI


def test_wheel_and_runtime_use_modular_declarations():
    pyproject = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    package = RUNTIME_SRC / "modoforge_speech_enhancement_runtime"
    assert '"src/modoforge_runtime_common"' in pyproject
    assert RUNTIME.name == "speech-enhancement"
    assert RUNTIME.provider_identities() == (
        ("speech-enhancement", "clearvoice"),
    )
    assert (package / "param.py").is_file()
    assert (package / "runtime.py").is_file()
    assert "create_runtime(" in (package / "runtime.py").read_text(encoding="utf-8")


def test_cli_uses_explicit_runtime_registry():
    source = (RUNTIME_SRC / "modoforge_speech_enhancement_runtime/cli.py").read_text(encoding="utf-8")
    assert "RuntimeCLI(" in source
    assert "register_manifest_provider()" in source
    assert "register_doctor(doctor.CHECKS)" in source
    assert "register_model_list(model_scan_rules(RUNTIME.models_root))" in source
    assert ".add_parser(" not in source


class StubEnhancementProvider(SpeechEnhancementProvider):
    name = "stub"
    last_call: dict | None = None
    download_calls: list[dict] = []

    def enhance(self, *, audio, output_audio, model, device):
        StubEnhancementProvider.last_call = {
            "audio": str(audio),
            "output": str(output_audio),
            "model": model,
            "device": device,
        }
        output_audio.parent.mkdir(parents=True, exist_ok=True)
        output_audio.write_bytes(b"enhanced")

    def health_check(self):
        return True, "stub ready"

    def download_model(self, *, model, device):
        StubEnhancementProvider.download_calls.append({
            "model": model,
            "device": device,
        })


@pytest.fixture
def stub_provider(monkeypatch):
    monkeypatch.setitem(providers._PROVIDERS, "stub", StubEnhancementProvider)
    class StubRuntime:
        name = "speech-enhancement"
        providers = ({
            "provider": "stub",
            "kind": "speech-enhancement",
            "supported_models": ["m-a", "m-b"],
            "supports_background": False,
        },)

        @staticmethod
        def provider_names(*, kind):
            assert kind == "speech-enhancement"
            return ("stub",)

        @staticmethod
        def model_ids(kind, provider_name):
            assert kind == "speech-enhancement"
            assert provider_name == "stub"
            return ("m-a", "m-b")

    monkeypatch.setattr(models_prefetch, "RUNTIME", StubRuntime())
    StubEnhancementProvider.last_call = None
    StubEnhancementProvider.download_calls = []
    return StubEnhancementProvider


class TestSeparateCommand:
    @pytest.mark.parametrize(
        "missing",
        ["--provider", "--model", "--audio", "--output-vocals"],
    )
    def test_missing_required_flag_fails(self, tmp_path, missing):
        audio = tmp_path / "a.wav"
        audio.write_bytes(b"x")
        argv = [
            "separate",
            "--provider", "stub",
            "--model", "m",
            "--device", "cpu",
            "--audio", str(audio),
            "--output-vocals", str(tmp_path / "out.wav"),
        ]
        idx = argv.index(missing)
        del argv[idx:idx + 2]
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code != 0

    def test_writes_enhanced_audio(self, stub_provider, tmp_path):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        output = tmp_path / "out" / "enhanced.wav"

        rc = cli.main([
            "separate",
            "--provider", "stub",
            "--model", "m",
            "--device", "cpu",
            "--audio", str(audio),
            "--output-vocals", str(output),
        ])

        assert rc == 0
        assert output.is_file()
        assert stub_provider.last_call["model"] == "m"
        assert stub_provider.last_call["device"] == "cpu"

    def test_background_output_is_rejected(self, stub_provider, tmp_path, capsys):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")

        rc = cli.main([
            "separate",
            "--provider", "stub",
            "--model", "m",
            "--device", "cpu",
            "--audio", str(audio),
            "--output-vocals", str(tmp_path / "enhanced.wav"),
            "--output-background", str(tmp_path / "background.wav"),
        ])

        assert rc == 40
        assert "does not produce a background stem" in capsys.readouterr().err


class TestInspectionCommands:
    def test_cli_configures_runtime_environment(
        self, tmp_path, monkeypatch, runtime_models_dir,
    ):
        install_dir = tmp_path / "runtime-home"
        models_dir = runtime_models_dir
        monkeypatch.setenv("MODOFORGE_SPEECH_ENHANCEMENT_HOME", str(install_dir))
        monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(models_dir))
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        monkeypatch.delenv("HF_HOME", raising=False)

        rc = cli.main(["providers", "list"])

        cache_dir = models_dir / "speech_enhancement" / "_cache"
        assert rc == 0
        assert (models_dir / "speech_enhancement" / "clearvoice").is_dir()
        assert os.environ["MODOFORGE_SPEECH_ENHANCEMENT_HOME"] == str(install_dir)
        assert os.environ["MODOFORGE_MODELS_DIR"] == str(models_dir)
        assert os.environ["XDG_CACHE_HOME"] == str(cache_dir)
        assert os.environ["HF_HOME"] == str(cache_dir / "huggingface")

    def test_providers_list_outputs_clearvoice(self, capsys):
        rc = cli.main(["providers", "list"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "clearvoice" in out
        assert "speech-enhancement" in out

    def test_models_prefetch_downloads_selected_provider(self, stub_provider, capsys):
        rc = cli.main([
            "models",
            "prefetch",
            "--providers",
            "stub",
            "--device",
            "cpu",
        ])

        assert rc == 0
        assert stub_provider.download_calls == [
            {"model": "m-a", "device": "cpu"},
            {"model": "m-b", "device": "cpu"},
        ]
        output = capsys.readouterr().out
        assert "Model downloads" in output
        assert "runtime   speech-enhancement" in output
        assert "[1/2] stub  device=cpu" in output
        assert "model    m-a" in output
        assert "status   OK ready" in output

    def test_clearvoice_prefetch_repairs_partial_checkpoint_in_model_root(
        self,
        tmp_path,
        monkeypatch,
        runtime_models_dir,
    ):
        models_dir = runtime_models_dir
        caller_dir = tmp_path / "caller"
        caller_dir.mkdir()
        monkeypatch.chdir(caller_dir)
        monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(models_dir))
        monkeypatch.setenv(
            "MODOFORGE_SPEECH_ENHANCEMENT_HOME", str(tmp_path / "runtime")
        )

        checkpoint_dir = (
            models_dir
            / "speech_enhancement"
            / "clearvoice"
            / "checkpoints"
            / "MossFormer2_SE_48K"
        )
        checkpoint_dir.mkdir(parents=True)
        (checkpoint_dir / "last_best_checkpoint").write_text(
            "last_best_checkpoint.pt\n", encoding="utf-8"
        )
        (checkpoint_dir / "last_best_checkpoint.pt").write_text(
            "version https://git-lfs.github.com/spec/v1\n", encoding="utf-8"
        )

        calls = []
        fake_hub = types.ModuleType("huggingface_hub")

        def snapshot_download(*, repo_id, local_dir):
            calls.append({"repo_id": repo_id, "local_dir": local_dir})
            target = Path(local_dir)
            target.mkdir(parents=True, exist_ok=True)
            (target / "last_best_checkpoint").write_text(
                "last_best_checkpoint.pt\n", encoding="utf-8"
            )
            (target / "last_best_checkpoint.pt").write_bytes(b"checkpoint")

        fake_hub.snapshot_download = snapshot_download
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

        ClearVoiceProvider().download_model(model="MossFormer2_SE_48K", device="cpu")

        assert calls == [
            {
                "repo_id": "alibabasglab/MossFormer2_SE_48K",
                "local_dir": str(checkpoint_dir),
            }
        ]
        assert (checkpoint_dir / "last_best_checkpoint.pt").is_file()
        assert not (caller_dir / "checkpoints").exists()

    def test_clearvoice_enhance_runs_with_clearvoice_model_root_as_cwd(
        self,
        tmp_path,
        monkeypatch,
        runtime_models_dir,
    ):
        models_dir = runtime_models_dir
        caller_dir = tmp_path / "caller"
        caller_dir.mkdir()
        monkeypatch.chdir(caller_dir)
        monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(models_dir))
        monkeypatch.setenv(
            "MODOFORGE_SPEECH_ENHANCEMENT_HOME", str(tmp_path / "runtime")
        )

        checkpoint_dir = (
            models_dir
            / "speech_enhancement"
            / "clearvoice"
            / "checkpoints"
            / "MossFormer2_SE_48K"
        )
        checkpoint_dir.mkdir(parents=True)
        (checkpoint_dir / "last_best_checkpoint").write_text(
            "last_best_checkpoint.pt\n", encoding="utf-8"
        )
        (checkpoint_dir / "last_best_checkpoint.pt").write_bytes(b"checkpoint")

        seen_cwd = []
        fake_clearvoice = types.ModuleType("clearvoice")

        class FakeClearVoice:
            def __init__(self, *, task, model_names):
                seen_cwd.append(Path.cwd())
                self.task = task
                self.model_names = model_names

            def __call__(self, *, input_path, online_write):
                seen_cwd.append(Path.cwd())
                return b"enhanced"

        fake_clearvoice.ClearVoice = FakeClearVoice
        monkeypatch.setitem(sys.modules, "clearvoice", fake_clearvoice)
        monkeypatch.setattr(
            ClearVoiceProvider,
            "_write_wav",
            staticmethod(lambda wav, output_path, *, model: output_path.write_bytes(wav)),
        )

        output = tmp_path / "enhanced.wav"
        ClearVoiceProvider().enhance(
            audio=tmp_path / "input.wav",
            output_audio=output,
            model="MossFormer2_SE_48K",
            device="cpu",
        )

        clearvoice_root = models_dir / "speech_enhancement" / "clearvoice"
        assert seen_cwd == [clearvoice_root, clearvoice_root]
        assert Path.cwd() == caller_dir
        assert output.read_bytes() == b"enhanced"


class TestErrorExitCodes:
    def test_unknown_provider_returns_invalid_argument(self, tmp_path, capsys):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"x")
        rc = cli.main([
            "separate",
            "--provider", "nope",
            "--model", "m",
            "--device", "cpu",
            "--audio", str(audio),
            "--output-vocals", str(tmp_path / "out.wav"),
        ])
        assert rc == 20
        assert "unknown speech enhancement provider" in capsys.readouterr().err
