#!/bin/bash
# On the board, inside the ps4-native-dev container: collects the PS4 layer into one folder that runs on SteamOS itself,
# without the container and without ~/Projects/BCPS.
#   make-runtime.sh OUT [VERSION]
# Inside OUT: bin/ (shadPS4 with our hook), lib/ (our libraries, and the container's C and C++ runtime with its own loader:
# newer than SteamOS has), lib-fallback/ (used only where the system lacks one), run-ps4.sh, fast.env.
set -euo pipefail
OUT=${1:?output folder} VERSION=${2:-dev}
P=${BCPS:-$HOME/Projects/BCPS}
HERE=$(cd "$(dirname "$0")" && pwd)
[ -e "$OUT" ] && { echo "$OUT is there already"; exit 1; }
mkdir -p "$OUT"/{bin,lib,lib-fallback,licenses}

put() { strip --strip-unneeded -o "$2" "$1"; chmod 755 "$2"; }
put "$P/src/shadPS4/build-capture/shadps4" "$OUT/bin/shadps4"
put "$P/shc/build/bcps_aco_server" "$OUT/bin/bcps_aco_server.bin"
put "$P/src/mesa/build-rel/src/amd/ps4proto/ps4_dsurf" "$OUT/bin/ps4_dsurf.bin"
# The pad's motion sensor out of Steam's library: started by the system's own loader, as that library needs the system's.
gcc -O2 -o "$OUT/bin/bccs-motion" "$P/motion/steam_motion.c" -ldl && strip "$OUT/bin/bccs-motion"
[ "$(objdump -T "$OUT/bin/bccs-motion" | grep -oE 'GLIBC_[0-9.]+' | cat - <(echo GLIBC_2.38) | sort -V | tail -1)" = GLIBC_2.38 ] || { echo "bccs-motion needs a newer glibc than SteamOS has"; exit 1; }
put "$P/shc/build/libbcps_shadow.so" "$OUT/lib/libbcps_shadow.so"
put "$P/src/mesa/build-pgo/src/amd/ps4proto/libps4aco.so" "$OUT/lib/libps4aco.so"
# For PS5 games: runs in Kyty with the system's own glibc (needs 2.38), the plugin puts it beside HelixSR.
bash "$P/helix/build-kyty.sh" "$OUT/lib/kyty_helix.so" && strip --strip-unneeded "$OUT/lib/kyty_helix.so"

# All of glibc: its parts only fit the loader they were built with.
for f in $(pacman -Qlq glibc | grep -E '^/usr/lib/[^/]+\.so(\.[0-9]+)*$'); do
    [ -L "$f" ] || head -c 4 "$f" | grep -q ELF || continue
    cp -L "$f" "$OUT/lib/"
done
cp -L /usr/lib/ld-linux-x86-64.so.2 "$OUT/lib/"
cp -a /usr/lib/gconv "$OUT/lib/gconv"
for f in libstdc++.so.6 libgcc_s.so.1 libfmt.so.12 libSPIRV-Tools.so; do cp -L "/usr/lib/$f" "$OUT/lib/"; done
for f in libuuid.so.1 libudev.so.1 libz.so.1 libdrm.so.2 libdrm_amdgpu.so.1 libcap.so.2 libxcb.so.1 libxcb-dri3.so.0 libxcb-present.so.0 libXau.so.6 libXdmcp.so.6; do
    cp -L "/usr/lib/$f" "$OUT/lib-fallback/"
done

# A program is started through our loader: this is how the kernel's own choice of loader is avoided.
for t in bcps_aco_server ps4_dsurf; do
    printf '#!/bin/sh\nd=${0%%/bin/*}\nexec "$d/lib/ld-linux-x86-64.so.2" --library-path "$d/lib:/usr/lib:/usr/lib64:$d/lib-fallback" "$d/bin/%s.bin" "$@"\n' "$t" > "$OUT/bin/$t"
    chmod 755 "$OUT/bin/$t"
done

cp "$HERE/run-ps4.sh" "$HERE/bccs_ps4game.py" "$HERE/../steam/steam_lean.py" "$HERE/../steam/after_game.sh" "$HERE/../steam/steam_away.sh" "$P/capture/fast.env" "$OUT/"; chmod 755 "$OUT/run-ps4.sh" "$OUT/after_game.sh" "$OUT/steam_away.sh"
cp "$P/src/shadPS4/LICENSE" "$OUT/licenses/shadPS4-GPL-2.0.txt"
for p in glibc gcc-libs libstdc++ libgcc fmt spirv-tools; do
    [ -d "/usr/share/licenses/$p" ] && cp -rL "/usr/share/licenses/$p" "$OUT/licenses/$p"
done
{
    echo "shadPS4 $(git -C "$P/src/shadPS4" rev-parse HEAD) + BCPS proto/capture/apply.sh"
    echo "Mesa $(git -C "$P/src/mesa" rev-parse HEAD) + BCPS proto/mesa, proto/aco"
    pacman -Q glibc fmt spirv-tools
} > "$OUT/licenses/SOURCES.txt"
echo "$VERSION" > "$OUT/VERSION"
du -sh "$OUT"
