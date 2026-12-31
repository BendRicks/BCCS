#!/bin/bash
# Places ps4_aco into the Mesa tree as src/amd/ps4proto and builds it with the existing build dir.
set -e
M=~/Projects/BCPS/src/mesa
mkdir -p $M/src/amd/ps4proto
cp ~/Projects/BCPS/aco/ps4_aco.c ~/Projects/BCPS/aco/ps4_aco.h ~/Projects/BCPS/aco/ps4_dsurf.c ~/Projects/BCPS/aco/meson.build $M/src/amd/ps4proto/
grep -q "subdir('ps4proto')" $M/src/amd/meson.build || printf "\nif with_amd_vk\n  subdir('ps4proto')\nendif\n" >> $M/src/amd/meson.build
python3 ~/Projects/BCPS/mesa/apply_addrlib_lut_patch.py $M
python3 ~/Projects/BCPS/mesa/apply_movrels_patch.py $M
ninja -C $M/build src/amd/ps4proto/ps4_aco src/amd/ps4proto/libps4aco.so src/amd/ps4proto/ps4_dsurf > /tmp/ps4proto-ninja.log 2>&1 || { grep -E "error|undefined|FAILED" /tmp/ps4proto-ninja.log | head -40; exit 1; }
ls -la $M/build/src/amd/ps4proto/ps4_aco $M/build/src/amd/ps4proto/libps4aco.so $M/build/src/amd/ps4proto/ps4_dsurf
# The same version as a release build, for playing: without the debug build's checks after every step a shader compiles
# twice as fast (28 to 14 ms), and the code is the same (2026-12-23, 60 large shaders). build/ stays for investigations.
# What ships is build-pgo (build_pgo.sh): the release build once more, with a profile of real shaders.
R=$M/build-rel
[ -d $R ] || (cd $M && meson setup build-rel --prefix=$HOME/Projects/BCPS/mesa-rel --buildtype=release -Db_ndebug=true \
	-Dvulkan-drivers=amd -Dgallium-drivers= -Dplatforms= -Dglx=disabled -Degl=disabled -Dgles1=disabled -Dgles2=disabled \
	-Dopengl=false -Dllvm=disabled -Dvideo-codecs= -Dvulkan-layers= -Dtools= -Dbuild-tests=false > /tmp/ps4proto-rel.log 2>&1) || { tail -5 /tmp/ps4proto-rel.log; exit 1; }
ninja -C $R src/amd/ps4proto/libps4aco.so src/amd/ps4proto/ps4_dsurf > /tmp/ps4proto-ninja-rel.log 2>&1 || { grep -E "error|undefined|FAILED" /tmp/ps4proto-ninja-rel.log | head -40; exit 1; }
ls -la $R/src/amd/ps4proto/libps4aco.so
