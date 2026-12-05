#!/usr/bin/env bash
# Install every optional separation provider under the runtime compatibility
# constraints before the common image installer finalizes the runtime package.
runtime_image_install_dependencies() {
  image_pip_install \
    --constraint "${PACKAGE_ROOT}/constraints.txt" \
    "${PACKAGE_ROOT}[full]"
}
