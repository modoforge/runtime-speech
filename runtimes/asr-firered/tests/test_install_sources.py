import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("failure", ["FireRedASR", "FireRedASR2S", "none"])
def test_checkout_failure_stops_source_preparation(failure):
    hooks = Path(__file__).resolve().parents[1] / "scripts/install/deps"
    result = subprocess.run(
        ["bash", "-euc", """
        RUNTIME_DEPS_HOOK_DIR="$1"
        INSTALL_DIR=/unused
        THIRD_PARTY_DIR=/unused
        failure="$2"
        source "$RUNTIME_DEPS_HOOK_DIR/deps.sh"
        installer_checkout_source() {
            echo "${2##*/}"
            if [[ "${2##*/}" == "$failure" ]]; then return 42; fi
        }
        runtime_prepare_sources || exit $?
        """, "test", str(hooks), failure],
        capture_output=True, text=True,
    )
    assert result.returncode == (0 if failure == "none" else 42), result.stderr
    expected = ["FireRedASR"] if failure == "FireRedASR" else ["FireRedASR", "FireRedASR2S"]
    assert result.stdout.splitlines() == expected
