#!/usr/bin/env bash

RUNTIME_MODEL_DOMAIN="asr"

runtime_configure_launchers() {
  if ! installer_is_image_mode; then
    local upstream="${INSTALL_DIR}/upstream"
    RUNTIME_LAUNCHER_PREPEND_PATH_NAMES=(PYTHONPATH)
    RUNTIME_LAUNCHER_PREPEND_PATH_VALUES=("${upstream}/FireRedASR:${upstream}/FireRedASR2S")
  fi
}

runtime_manifest_extra_json() {
  installer_python - "${INSTALL_DIR}/upstream" <<'PY'
import json, sys
print(json.dumps({"upstream": sys.argv[1]}))
PY
}

runtime_print_summary_extra() {
  echo "  upstream: ${INSTALL_DIR}/upstream"
}
