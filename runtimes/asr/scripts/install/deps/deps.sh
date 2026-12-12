#!/usr/bin/env bash
# ctc-forced-aligner builds a pybind11 C++ extension during installation.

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

runtime_install_extra_deps() {
  if installer_is_image_mode; then
    installer_require_cpp_compiler c++
  fi
}
