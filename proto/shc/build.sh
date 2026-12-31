#!/bin/bash
set -e
cd ~/Projects/BCPS/shc
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER=clang++ >/dev/null
ninja -C build -k 0 2>&1 | grep -E "error|Error|undefined reference|FAILED" | head -40
ls -la build/ps4_shc 2>/dev/null
