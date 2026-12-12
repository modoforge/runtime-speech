"""Register FireRed upstream source checkouts in site-packages via a .pth file."""

import site
import sys
from pathlib import Path


def main(upstream_dir: str) -> int:
    upstream = Path(upstream_dir)
    paths = [upstream / "FireRedASR", upstream / "FireRedASR2S"]
    Path(site.getsitepackages()[0], "modoforge-firered.pth").write_text(
        "".join(f"{path}\n" for path in paths),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
