#!/bin/bash
# shadPS4 with the BCPS capture hook (inside the ps4-native-dev container).
# Output: ~/Projects/BCPS/src/shadPS4/build-capture/shadps4. Uses the pinned checkout from fetch-sources.sh
# with its submodules (mesa-kosmickrisp is macOS-only and skipped).
set -e
SRC=~/Projects/BCPS/src/shadPS4
sudo pacman -S --needed --noconfirm clang lld cmake ninja pkgconf alsa-lib libpulse pipewire jack2 sndio \
    libx11 libxext libxrandr libxcursor libxi libxss libxtst libxkbcommon wayland wayland-protocols libdecor \
    systemd-libs libevdev libdrm mesa dbus libusb >/dev/null
cd "$SRC"
git -c submodule.externals/mesa-kosmickrisp.update=none submodule update --init --recursive --jobs 8
~/Projects/BCPS/capture/apply.sh "$SRC"
cmake -S . -B build-capture -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DENABLE_DISCORD_RPC=OFF -DENABLE_UPDATER=OFF
cmake --build build-capture -j"$(nproc)"
ls -la build-capture/shadps4
