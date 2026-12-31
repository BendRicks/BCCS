#!/bin/bash
# The library that ships: a release build for the BC-250's Zen 2 cores, laid out by a profile of real shaders. 23.7 -> 17.5 ms a shader together
# with the pass order in ps4_aco.c (2026-12-27); the code it makes is the same bit for bit.
# build_pgo.sh DIR: DIR holds shaders of a game, dumped by a run with BCPS_SHC_DUMP=DIR BCPS_NATIVE_SPV_CACHE=0 (they stay on the board).
# After it, plain builds go on with: ninja -C build-pgo src/amd/ps4proto/libps4aco.so (the profile stays valid while ps4_aco.c changes little).
set -eo pipefail
M=~/Projects/BCPS/src/mesa; A=~/Projects/BCPS/aco; L=src/amd/ps4proto/libps4aco.so
[ -d "${1:?directory with dumped shaders}" ]
cp $A/{ps4_aco.c,ps4_aco.h,ps4_dsurf.c,meson.build} $M/src/amd/ps4proto/
cd $M
[ -d build-pgo ] || meson setup build-pgo --prefix=$HOME/Projects/BCPS/mesa-rel --buildtype=release -Db_ndebug=true -Dc_args=-march=znver2 -Dcpp_args=-march=znver2 \
	-Dvulkan-drivers=amd -Dgallium-drivers= -Dplatforms= -Dglx=disabled -Degl=disabled -Dgles1=disabled -Dgles2=disabled \
	-Dopengl=false -Dllvm=disabled -Dvideo-codecs= -Dvulkan-layers= -Dtools= -Dbuild-tests=false > /tmp/ps4proto-pgo.log
meson configure build-pgo -Db_pgo=generate; ninja -C build-pgo $L | tail -1
R=2 python3 $A/time_shaders.py build-pgo/$L "$1" 150 | tail -1
meson configure build-pgo -Db_pgo=use; ninja -C build-pgo $L | tail -1
python3 $A/time_shaders.py build-pgo/$L "$1" 60 | tail -1
