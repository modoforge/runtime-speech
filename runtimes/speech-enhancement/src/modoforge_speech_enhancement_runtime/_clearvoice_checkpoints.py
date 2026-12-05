"""ClearVoice checkpoint completeness checks."""

from __future__ import annotations

from pathlib import Path


def checkpoint_complete(checkpoint_dir: Path) -> bool:
    marker = checkpoint_dir / "last_best_checkpoint"
    if not marker.is_file():
        return False
    try:
        names = [line.strip() for line in marker.read_text(encoding="utf-8").splitlines()]
    except OSError:
        return False
    names = [name for name in names if name]
    return bool(names) and all(_checkpoint_file_ready(checkpoint_dir / name) for name in names)


def _checkpoint_file_ready(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open("rb") as file:
            prefix = file.read(128)
    except OSError:
        return False
    if not prefix:
        return False
    return not prefix.startswith(b"version https://git-lfs.github.com/spec/v1")


__all__ = ["checkpoint_complete"]