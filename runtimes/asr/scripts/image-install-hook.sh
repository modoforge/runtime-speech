#!/usr/bin/env bash
# Build ctc-forced-aligner's pybind11 extension, then remove the toolchain.
runtime_image_install_dependencies() {
  image_apt_install_build build-essential
  image_require_cpp_compiler
}