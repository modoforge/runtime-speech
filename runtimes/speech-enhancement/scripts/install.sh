#!/usr/bin/env bash
# Install the speech enhancement runtime into its own dedicated venv.

set -euo pipefail

RUNTIME_NAME="speech-enhancement"

RUNTIME_PROFILES=(cpu apple-silicon cuda)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"

RUNTIME_DEFAULT_CUDA_TAG="cu124"
RUNTIME_CUDA_TAGS=(cu124)

RUNTIME_LAUNCHERS=(
  enhance separate
  separate separate
  doctor doctor
  providers providers
  models-list "models list"
  models-pull "models pull"
  models-prefetch "models prefetch"
)

runtime_install_dependencies() {
  installer_venv_pip install --upgrade pip wheel || return $?
  case "${PROFILE}" in
    cpu)
      installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/cpu" \
        "torch==2.6.0" "torchaudio==2.6.0" || return $?
      ;;
    cuda)
      installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
        "torch==2.6.0" "torchaudio==2.6.0" || return $?
      ;;
    apple-silicon)
      installer_venv_pip install "torch==2.6.0" "torchaudio==2.6.0" || return $?
      ;;
  esac
  installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}" \
    "torch==2.6.0" "torchaudio==2.6.0" || return $?
}

runtime_manifest_extra_json() {
  printf '{"mode":"local"}'
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"
