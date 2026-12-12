#!/usr/bin/env bash

runtime_configure_launchers() {
  if installer_is_image_mode || [[ "${PROFILE}" != "cuda" ]]; then
    return 0
  fi

  local site_packages
  site_packages="$(printf '%s\n' "${VENV_DIR}"/lib/python*/site-packages | head -n 1)"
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

runtime_manifest_extra_json() {
  printf '{"extras":"full"}'
}
