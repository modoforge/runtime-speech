#!/usr/bin/env bash
# Install the ASR runtime into its own dedicated venv.

set -euo pipefail

RUNTIME_NAME="asr"

RUNTIME_PROFILES=(cpu apple-silicon cuda)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_PYTHON_MAX_EXCLUSIVE="3.14"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"
RUNTIME_DEFAULT_CUDA_TAG="cu128"
RUNTIME_CUDA_TAGS=(cu126 cu128 cu129)

RUNTIME_LAUNCHERS=(
  transcribe transcribe
  vad vad
  align align
  doctor doctor
  providers providers
  models-list "models list"
  models-pull "models pull"
  models-prefetch "models prefetch"
)

runtime_validate_host() {
  installer_require_cpp_compiler c++ g++ clang++ || {
    cat >&2 <<'EOF'
ctc-forced-aligner builds a pybind11 C++ extension during installation.
Install a C++ compiler (for example, g++ from build-essential on Debian/Ubuntu)
and rerun the installer.
EOF
    return 64
  }
}

runtime_install_dependencies() {
  installer_venv_pip install --upgrade pip wheel || return $?
  case "${PROFILE}" in
    cpu)
      installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/cpu" \
        "torch==2.8.0" "torchaudio==2.8.0" || return $?
      ;;
    cuda)
      installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
        "torch==2.8.0" "torchaudio==2.8.0" || return $?
      ;;
    apple-silicon)
      installer_venv_pip install "torch==2.8.0" "torchaudio==2.8.0" || return $?
      ;;
  esac
  installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}" \
    "torch==2.8.0" "torchaudio==2.8.0" || return $?
  installer_venv_pip check || return $?
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"
