#!/usr/bin/env bash
# Install the CUDA-only FireRed ASR runtime and pinned upstream sources.

set -euo pipefail

RUNTIME_NAME="asr-firered"
RUNTIME_MODEL_DOMAIN="asr"

RUNTIME_PROFILES=(cuda)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_PYTHON_MAX_EXCLUSIVE="3.11"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.10}"
RUNTIME_DEFAULT_CUDA_TAG="cu118"
RUNTIME_CUDA_TAGS=(cu118)
RUNTIME_PREPARE_SOURCES_AFTER_DEPENDENCIES=1

RUNTIME_LAUNCHERS=(
  transcribe transcribe
  vad vad
  doctor doctor
  providers providers
  models-list "models list"
  models-pull "models pull"
  models-prefetch "models prefetch"
)

FIRERED_ASR_REPO="${FIRERED_ASR_REPO:-https://github.com/FireRedTeam/FireRedASR.git}"
FIRERED_ASR2S_REPO="${FIRERED_ASR2S_REPO:-https://github.com/FireRedTeam/FireRedASR2S.git}"
FIRERED_ASR_REF="${FIRERED_ASR_REF:-834635e4cf277ed8ca92049fc375b17c3dc20748}"
FIRERED_ASR2S_REF="${FIRERED_ASR2S_REF:-4e7d9aaf4482a47cec1724807026b9b151926eb5}"

runtime_usage_extra() {
  echo "  --firered-asr-repo <url>   FireRedASR repository"
  echo "  --firered-asr2s-repo <url> FireRedASR2S repository"
}

runtime_parse_option() {
  case "$1" in
    --firered-asr-repo)
      [[ -n "${2:-}" ]] || { echo "error: --firered-asr-repo requires a URL" >&2; return 64; }
      FIRERED_ASR_REPO="$2"
      RUNTIME_OPTION_CONSUMED=2
      ;;
    --firered-asr2s-repo)
      [[ -n "${2:-}" ]] || { echo "error: --firered-asr2s-repo requires a URL" >&2; return 64; }
      FIRERED_ASR2S_REPO="$2"
      RUNTIME_OPTION_CONSUMED=2
      ;;
    *) echo "error: unknown flag: $1" >&2; return 64 ;;
  esac
}

runtime_validate_host() {
  [[ "$(uname -s)" == "Linux" ]] || {
    echo "asr-firered runtime is Linux-only; got $(uname -s)" >&2
    return 1
  }
}

runtime_print_python_hint() {
  cat >&2 <<'EOF'
================================================================
Please install Python 3.10, then re-run this script.
Examples: uv python install 3.10, or set PYTHON_BIN explicitly.
================================================================
EOF
}

runtime_prepare_sources() {
  UPSTREAM_DIR="${INSTALL_DIR}/upstream"
  FIRERED_ASR_DIR="${UPSTREAM_DIR}/FireRedASR"
  FIRERED_ASR2S_DIR="${UPSTREAM_DIR}/FireRedASR2S"
  installer_checkout_source "${FIRERED_ASR_REPO}" "${FIRERED_ASR_DIR}" "${FIRERED_ASR_REF}" false true
  installer_checkout_source "${FIRERED_ASR2S_REPO}" "${FIRERED_ASR2S_DIR}" "${FIRERED_ASR2S_REF}" false true
}

runtime_install_dependencies() {
  installer_venv_pip install --upgrade pip wheel || return $?
  installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
    "torch==2.1.0" "torchaudio==2.1.0" || return $?
  installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}" \
    "torch==2.1.0" "torchaudio==2.1.0" || return $?
}

runtime_configure_launchers() {
  RUNTIME_LAUNCHER_PREPEND_PATH_NAMES=(PYTHONPATH)
  RUNTIME_LAUNCHER_PREPEND_PATH_VALUES=("${FIRERED_ASR_DIR}:${FIRERED_ASR2S_DIR}")
}

runtime_manifest_extra_json() {
  INSTALLER_UPSTREAM="${UPSTREAM_DIR}" "${VENV_PY}" - <<'PY'
import json, os
print(json.dumps({"upstream": os.environ["INSTALLER_UPSTREAM"]}))
PY
}

runtime_print_summary_extra() {
  echo "  upstream: ${UPSTREAM_DIR}"
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"
