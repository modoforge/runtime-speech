#!/usr/bin/env bash
# Pre-install ordered numeric/numba pins before audio-separator resolves librosa.

runtime_install_extra_deps() {
  installer_pip install "numpy>=2.0,<2.3" "scipy>=1.15" || return $?
  installer_pip install "rotary-embedding-torch>=0.6.1,<0.7.0" || return $?
  installer_pip install "numba==0.61.2" "llvmlite==0.44.0" || return $?
}
