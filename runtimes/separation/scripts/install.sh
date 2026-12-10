#!/usr/bin/env bash
# Install the separation runtime into its own dedicated venv.

set -euo pipefail

RUNTIME_NAME="separation"

RUNTIME_PROFILES=(cpu apple-silicon cuda)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"

RUNTIME_DEFAULT_CUDA_TAG="cu128"
RUNTIME_CUDA_TAGS=(cu126 cu128 cu129)

RUNTIME_LAUNCHERS=(
  separate separate
  diarize diarize
  doctor doctor
  providers providers
  models-list "models list"
  models-pull "models pull"
  models-prefetch "models prefetch"
)

runtime_configure_launchers() {
  [[ "${PROFILE}" == "cuda" ]] || return 0

  local site_packages
  site_packages="$(printf '%s\n' "${VENV_DIR}"/lib/python*/site-packages | head -n 1)"
  # Driver-owned libraries must win over bundled CUDA copies. In WSL this is
  # also where libcuda and host NPP libraries are exposed; putting the venv
  # directories first can mix CUDA/NPP minor versions and break dynamic loading.
  local -a library_directories=()
  local directory

  for directory in /usr/lib/wsl/lib /usr/lib/x86_64-linux-gnu; do
    [[ -d "${directory}" ]] && library_directories+=("${directory}")
  done
  library_directories+=("${site_packages}/torch/lib")

  for directory in "${site_packages}"/nvidia/*/lib; do
    [[ -d "${directory}" ]] && library_directories+=("${directory}")
  done

  RUNTIME_LAUNCHER_PREPEND_PATH_NAMES=(LD_LIBRARY_PATH)
  RUNTIME_LAUNCHER_PREPEND_PATH_VALUES=("$(IFS=:; echo "${library_directories[*]}")")
}

runtime_install_dependencies() {
  local constraints="${PACKAGE_ROOT}/constraints.txt"
  local extra
  installer_venv_pip install --upgrade pip wheel || return $?
  case "${PROFILE}" in
    cpu)
      installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/cpu" \
        "torch==2.8.0" "torchaudio==2.8.0" "torchcodec==0.7.0" || return $?
      ;;
    cuda)
      installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
        "torch==2.8.0" "torchaudio==2.8.0" "torchcodec==0.7.0" || return $?
      ;;
    apple-silicon)
      installer_venv_pip install \
        "torch==2.8.0" "torchaudio==2.8.0" "torchcodec==0.7.0" || return $?
      ;;
  esac
  installer_venv_pip install -c "${constraints}" \
    "numpy>=2.0,<3.0" "scipy>=1.15" || return $?
  installer_venv_pip install -c "${constraints}" \
    "rotary-embedding-torch>=0.6.1,<0.7.0" || return $?
  # Install the modern Numba pair before audio-separator. The same constraints
  # remain active for the provider install below, so a stale librosa metadata
  # path cannot silently select llvmlite 0.36 on Python 3.10+.
  installer_venv_pip install -c "${constraints}" \
    "numba==0.61.2" "llvmlite==0.44.0" || return $?
  for extra in demucs roformer diarization; do
    installer_venv_pip install -c "${constraints}" "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}[${extra}]" \
      "torch==2.8.0" "torchaudio==2.8.0" "torchcodec==0.7.0" || return $?
  done
}

runtime_manifest_extra_json() {
  printf '{"extras":"full"}'
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"
