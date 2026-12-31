#!/bin/bash
# In the board's ps4-native-dev container: build-kyty.sh OUT.so
set -e
cd "$(dirname "$0")"
gcc -std=gnu11 -O2 -Wall -Wno-attributes -fPIC -shared -fvisibility=hidden -Wl,-Bsymbolic -Wl,--no-undefined -I. -o "$1" kyty_helix.c pe_host.c -lpthread -ldl -lm
objdump -T "$1" | grep -o 'GLIBC_[0-9.]*' | sort -Vu | tail -1
