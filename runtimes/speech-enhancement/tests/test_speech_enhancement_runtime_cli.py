"""CLI surface and ClearVoice provider tests for modoforge-speech-enhancement-runtime."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest

from modoforge_speech_enhancement_runtime import cli, providers
from modoforge_speech_enhancement_runtime.providers.clearvoice import (
    ClearVoiceProvider,
)
from modoforge_speech_enhancement_runtime.runtime import RUNTIME


class StubEnhancementProvider:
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
def stub_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(providers._PROVIDERS, "stub", StubEnhancementProvider)
    StubEnhancementProvider.last_call = None
    StubEnhancementProvider.download_calls = []
    return StubEnhancementProvider


def _write_clearvoice_checkpoint(
    models_dir: Path,
    *,
    model: str = "MossFormer2_SE_48K",
    weights: bytes,
) -> Path:
    checkpoint_dir = models_dir / "speech_enhancement" / "clearvoice" / "checkpoints" / model
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (checkpoint_dir / "last_best_checkpoint").write_text(
        "last_best_checkpoint.pt\n", encoding="utf-8",
    )
    (checkpoint_dir / "last_best_checkpoint.pt").write_bytes(weights)
    return checkpoint_dir


class TestSeparateCommand:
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
            "--output-vocals", str(tmp_path / "out.wav"),
        ]
        idx = argv.index(missing)
        del argv[idx:idx + 2]
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 2
        assert missing in capsys.readouterr().err

    def test_writes_enhanced_audio(self, stub_provider, tmp_path: Path):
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

    def test_background_output_is_rejected(self, stub_provider, tmp_path: Path, capsys):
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
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        install_dir = tmp_path / "runtime-home"
        models_dir = tmp_path / "models"
        monkeypatch.setenv("MODOFORGE_SPEECH_ENHANCEMENT_HOME", str(install_dir))
        monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(models_dir))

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
        records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert [(r["kind"], r["provider"]) for r in records] == [
            ("speech-enhancement", "clearvoice"),
        ]

    def test_models_prefetch_downloads_selected_provider(
        self, stub_provider, monkeypatch: pytest.MonkeyPatch, capsys,
    ):
        monkeypatch.setitem(providers._PROVIDERS, "clearvoice", StubEnhancementProvider)

        rc = cli.main([
            "models", "prefetch",
            "--providers", "clearvoice",
            "--device", "cpu",
        ])

        expected_models = RUNTIME.model_ids("speech-enhancement", "clearvoice")
        assert rc == 0
        assert stub_provider.download_calls == [
            {"model": model, "device": "cpu"} for model in expected_models
        ]
        output = capsys.readouterr().out
        assert "Model downloads" in output
        assert "runtime   speech-enhancement" in output
        assert "[1/1] clearvoice  device=cpu" in output
        assert f"model    {expected_models[0]}" in output
        assert "status   OK ready" in output

    def test_clearvoice_prefetch_repairs_partial_checkpoint_in_model_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        models_dir = tmp_path / "models"
        caller_dir = tmp_path / "caller"
        caller_dir.mkdir()
        monkeypatch.chdir(caller_dir)
        monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(models_dir))

        checkpoint_dir = _write_clearvoice_checkpoint(
            models_dir,
            weights=b"version https://git-lfs.github.com/spec/v1\n",
        )

        calls: list[dict[str, str]] = []
        fake_hub = types.ModuleType("huggingface_hub")

        def snapshot_download(*, repo_id: str, local_dir: str) -> None:
            calls.append({"repo_id": repo_id, "local_dir": local_dir})
            target = Path(local_dir)
            target.mkdir(parents=True, exist_ok=True)
            (target / "last_best_checkpoint").write_text(
                "last_best_checkpoint.pt\n", encoding="utf-8",
            )
            (target / "last_best_checkpoint.pt").write_bytes(b"checkpoint")

        setattr(fake_hub, "snapshot_download", snapshot_download)
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

        ClearVoiceProvider().download_model(model="MossFormer2_SE_48K", device="cpu")

        assert calls == [
            {
                "repo_id": "alibabasglab/MossFormer2_SE_48K",
                "local_dir": str(checkpoint_dir),
            }
        ]
        assert (checkpoint_dir / "last_best_checkpoint.pt").read_bytes() == b"checkpoint"
        assert not (caller_dir / "checkpoints").exists()

    def test_clearvoice_enhance_runs_with_clearvoice_model_root_as_cwd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        models_dir = tmp_path / "models"
        caller_dir = tmp_path / "caller"
        caller_dir.mkdir()
        monkeypatch.chdir(caller_dir)
        monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(models_dir))

        _write_clearvoice_checkpoint(models_dir, weights=b"checkpoint")

        seen_cwd: list[Path] = []
        fake_clearvoice = types.ModuleType("clearvoice")

        class FakeClearVoice:
            def __init__(self, *, task, model_names):
                seen_cwd.append(Path.cwd())
                self.task = task
                self.model_names = model_names

            def __call__(self, *, input_path, online_write):
                seen_cwd.append(Path.cwd())
                return b"enhanced"

        setattr(fake_clearvoice, "ClearVoice", FakeClearVoice)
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
    def test_unknown_provider_returns_invalid_argument(self, tmp_path: Path, capsys):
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
