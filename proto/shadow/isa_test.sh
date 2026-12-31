#!/bin/bash
# isa_test.sh (on the board, in the container): isa_cases.py's shaders against the layer just built. ONLY=text: cases with it.
set -e
cd ~/Projects/BCPS
T=/tmp/isa; mkdir -p $T; rm -f $T/isa.o $T/isa.bin
python3 -I shadow/isa_cases.py $T
llvm-mc -triple=amdgcn -mcpu=gfx701 -filetype=obj $T/isa.s -o $T/isa.o
llvm-objcopy -O binary --only-section=.text $T/isa.o $T/isa.bin
SO=$(find shc/build -name libbcps_shadow.so | head -1)
cc -O1 -w -o $T/isa_test shadow/isa_test.c "$SO" -lm -lpthread -Wl,-rpath,$(realpath $(dirname "$SO"))
BCPS_PS4ACO=${BCPS_PS4ACO:-$HOME/Projects/BCCS/out-ps4/lib/libps4aco.so} timeout 60 $T/isa_test $T 2>$T/err || echo "exit $?"
