#!/usr/bin/env bash
# Checkout pinned FireRedASR / FireRedASR2S upstream sources.

RUNTIME_PREPARE_SOURCES_PHASE=after-dependencies

source "${RUNTIME_DEPS_HOOK_DIR}/firered-sources.sh"

runtime_usage_extra() {
  echo "  --firered-asr-repo <url>   FireRedASR repository"
  echo "  --firered-asr2s-repo <url> FireRedASR2S repository"
}

runtime_parse_option() {
  case "$1" in
    --firered-asr-repo)
      [[ -n "${2:-}" ]] || { installer_error "--firered-asr-repo requires a URL"; return 64; }
      FIRERED_ASR_REPO="$2"
      RUNTIME_OPTION_CONSUMED=2
      ;;
    --firered-asr2s-repo)
      [[ -n "${2:-}" ]] || { installer_error "--firered-asr2s-repo requires a URL"; return 64; }
      FIRERED_ASR2S_REPO="$2"
      RUNTIME_OPTION_CONSUMED=2
      ;;
    *) installer_error "unknown flag: $1"; return 64 ;;
  esac
}

runtime_prepare_sources() {
  UPSTREAM_DIR="${INSTALL_DIR}/upstream"
  FIRERED_ASR_DIR="${UPSTREAM_DIR}/FireRedASR"
  FIRERED_ASR2S_DIR="${UPSTREAM_DIR}/FireRedASR2S"
  installer_checkout_source "${FIRERED_ASR_REPO}" "${FIRERED_ASR_DIR}" "${FIRERED_ASR_REF}" false true || return $?
  installer_checkout_source "${FIRERED_ASR2S_REPO}" "${FIRERED_ASR2S_DIR}" "${FIRERED_ASR2S_REF}" false true || return $?
}

runtime_after_deps() {
  if installer_is_image_mode; then
    installer_python "${RUNTIME_DEPS_HOOK_DIR}/write_pth.py" "${INSTALL_DIR}/upstream"
  fi
}
