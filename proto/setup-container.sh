#!/bin/bash
# Installs the build tools for the PS4 native prototype inside the ps4-native-dev distrobox.
set -e
sudo pacman -Syu --noconfirm --needed base-devel git cmake ninja meson python-mako python-yaml \
  python-packaging bison flex clang llvm lld libdrm zlib zstd expat spirv-headers spirv-tools \
  glslang vulkan-headers vulkan-icd-loader vulkan-tools boost fmt robin-map \
  linux-api-headers libelf libx11 libxcb wayland wayland-protocols libxrandr libxshmfence
