#!/bin/bash
# rare_test.sh (on the board, in the container): builds and runs rare_test.c against the layer just built. A timeout holds it.
set -e
cd ~/Projects/BCPS
for n in rare_vs rare_pt test_ps; do
  llvm-mc -triple=amdgcn -mcpu=gfx701 -filetype=obj shaders/$n.s -o /tmp/$n.o && llvm-objcopy -O binary --only-section=.text /tmp/$n.o shaders/$n.gcn7.bin
done
SO=$(find shc/build -name libbcps_shadow.so | head -1)
cc -O1 -w -o /tmp/rare_test shadow/rare_test.c native/ps4gfx.c native/ps4state.c "$SO" -lm -lpthread -Wl,-rpath,$(realpath $(dirname "$SO"))
BCPS_PS4ACO=${BCPS_PS4ACO:-$HOME/Projects/BCCS/out-ps4/lib/libps4aco.so} timeout 60 /tmp/rare_test gfx shaders 2>/tmp/rare_test.err || echo "exit $?"
