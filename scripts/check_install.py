"""Check the installed speech runtime CLI against its shipped provider declarations."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main(runtime: Path) -> None:
    executable = f"modoforge-{runtime.name}-runtime"
    with tempfile.TemporaryDirectory() as work:
        def run(*args: str) -> str:
            return subprocess.check_output([executable, *args], cwd=work, text=True)

        run("--help")
        providers = [json.loads(line) for line in run("providers", "list").splitlines()]
        files = {p.name for p in (runtime / "manifests").glob("*.json")}
        expected = {f"{p['kind']}-{p['provider']}.json" for p in providers}
        if not providers or files != expected or len(expected) != len(providers):
            raise ValueError(f"{runtime.name}: manifest files and provider identities differ")
        for provider in providers:
            kind, name = provider["kind"], provider["provider"]
            actual = json.loads(run("manifest", "provider", "--kind", kind, "--provider", name,
                                    "--include-supported-models"))
            path = runtime / "manifests" / f"{kind}-{name}.json"
            if actual.pop("runtime") != runtime.name or actual != json.loads(path.read_text()):
                raise ValueError(f"Installed CLI disagrees with {path}")
        print(f"{runtime.name}: verified installed CLI and {len(files)} provider manifests")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
