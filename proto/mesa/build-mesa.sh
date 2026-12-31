#!/bin/bash
# Builds RADV only (no GL, no LLVM) with the dump patch into ~/Projects/BCPS/mesa-install.
set -e
M=~/Projects/BCPS/src/mesa
python3 ~/Projects/BCPS/mesa/apply_dump_patch.py $M
cd $M
if [ ! -d build ]; then
  meson setup build --prefix=$HOME/Projects/BCPS/mesa-install --buildtype=debugoptimized \
    -Dvulkan-drivers=amd -Dgallium-drivers= -Dplatforms= -Dglx=disabled -Degl=disabled -Dgles1=disabled \
    -Dgles2=disabled -Dopengl=false -Dllvm=disabled -Dvideo-codecs= -Dvulkan-layers= -Dtools= \
    -Dbuild-tests=false -Damd-options=[]
fi
ninja -C build install
ls ~/Projects/BCPS/mesa-install/share/vulkan/icd.d/
