#!/bin/bash
# In the board's container (ps4-native-dev): KytyPS5-Native with our changes, the *.patch files here, in its own release's package.
#   make-kyty.sh SOURCES_FOLDER WORK_FOLDER OUT_FOLDER     (what is in SOURCES_FOLDER: ../kyty.sha256)
# Only kyty_emulator is built; the rest of the package stays the release's. The licence (GPL 2) wants the changes with it: licenses/bccs.
set -euo pipefail
SRC=$(cd "${1:?folder with the sources}" && pwd) WORK=${2:?work folder} OUT=${3:?output folder}
HERE=$(cd "$(dirname "$0")" && pwd)
(cd "$SRC" && sha256sum -c "$HERE/../kyty.sha256")
RELEASE=$(awk '/-Linux-x86_64\.tar\.gz$/ {print $2}' "$HERE/../kyty.sha256") SOURCES=$(awk '/-sources\.tar\.xz$/ {print $2}' "$HERE/../kyty.sha256")
VERSION=$(cat "$HERE/VERSION")
mkdir -p "$WORK" "$OUT"; WORK=$(cd "$WORK" && pwd) OUT=$(cd "$OUT" && pwd)
WANT=$(cat "$HERE/../kyty.sha256" "$HERE"/*.patch | sha256sum)
if [ "$(cat "$WORK/src/.patched" 2>/dev/null)" != "$WANT" ]; then
	rm -rf "$WORK/src" "$WORK/build"; mkdir "$WORK/src"
	tar -xJf "$SRC/$SOURCES" -C "$WORK/src" --strip-components=1
	for p in "$HERE"/*.patch; do patch -d "$WORK/src" -p1 -s --no-backup-if-mismatch < "$p"; done
	echo "$WANT" > "$WORK/src/.patched"
fi
rm -rf "$WORK/package"; mkdir "$WORK/package"; tar -xzf "$SRC/$RELEASE" -C "$WORK/package"

# At link time libm.so.6 is a stand-in that has every function under its newest version up to glibc 2.38: the container's glibc
# is newer than SteamOS', and nothing in Kyty needs more. libstdc++ is linked in for the same reason.
if [ ! -f "$WORK/stub/libm-old.so" ]; then
	mkdir -p "$WORK/stub"; cd "$WORK/stub"
	objdump -T /usr/lib/libm.so.6 | awk '/ \.text/ {v=$(NF-1); gsub(/[()]/,"",v); if (v ~ /^GLIBC_2\./) {split(substr(v,7),a,"."); m=a[2]+0; if (m<=38 && m>=b[$NF]+0) {b[$NF]=m; best[$NF]=v}}} END{for(f in best) print f, best[f]}' | sort > list
	[ "$(wc -l < list)" -gt 500 ] || { echo "libm's list looks wrong"; exit 1; }
	awk '{print "int " $1 "(void){return 0;}"}' list > s.c
	awk '{a[$2]=a[$2] " " $1 ";"} END{for(v in a) print v " { global:" a[v] " };"}' list | sort -V > s.map
	gcc -shared -fPIC -fno-builtin -w -Wl,--version-script=s.map -Wl,-soname,libm.so.6 -o libm-old.so s.c
fi
B=$WORK/build D=$WORK/src/deps
# The fonts CMake would fetch are in the release's package; it checks their sums either way.
mkdir -p "$B/_deps/noto-sans"; cp -n "$WORK"/package/assets/fonts/NotoSans-*.ttf "$B/_deps/noto-sans/" || true
[ -f "$B/build.ninja" ] || cmake -S "$WORK/src" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON \
	-DKYTY_BUILD_ORIGIN=Fork -DKYTY_BUILD_REPOSITORY=superkeka/KytyPS5-Native -DKYTY_BUILD_LAUNCHER=OFF -DFFMPEG_PREBUILT_DIR="$D/ffmpeg" \
	"-DCMAKE_EXE_LINKER_FLAGS=$WORK/stub/libm-old.so -Wl,--allow-shlib-undefined -static-libstdc++ -static-libgcc" \
	-DFETCHCONTENT_SOURCE_DIR_OPUS="$D/opus" -DFETCHCONTENT_SOURCE_DIR_OPENXR="$D/openxr" -DFETCHCONTENT_SOURCE_DIR_XBYAK="$D/xbyak" \
	-DFETCHCONTENT_SOURCE_DIR_ZYDIS="$D/zydis" -DFETCHCONTENT_SOURCE_DIR_ZSTD="$D/zstd" -DFETCHCONTENT_SOURCE_DIR_ZARCHIVE_SOURCE="$D/zarchive" \
	-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
TESTS="guest_mutex_tests host_input_tests $(grep -oE 'native_gpu_(rewind_holds|pm4_forwarder|label_map|safe_forms)_tests|video_out_vrr_tests' "$WORK"/src/CMakeLists.txt "$WORK"/src/src/graphics/native_gpu/*.cmake -h 2>/dev/null | sort -u | xargs)"
nice ninja -j 12 -C "$B" kyty_emulator $TESTS
for t in $TESTS; do timeout 120 "$(find "$B" -name "$t" -type f | head -1)" | tail -1; done
timeout 120 "$(find "$B" -name host_input_tests -type f | head -1)" pad | tail -1

E=$B/kyty_emulator
NEED=$(objdump -T "$E" | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1)
echo "needs: $NEED"; objdump -p "$E" | awk '/NEEDED/ {print $2}' | xargs
[ "$(printf '%s\nGLIBC_2.38\n' "$NEED" | sort -V | tail -1)" = GLIBC_2.38 ] || { echo "needs a newer glibc than SteamOS has"; exit 1; }
install -m755 "$E" "$WORK/package/kyty_emulator"; strip "$WORK/package/kyty_emulator"
install -m755 "$WORK/src/tools/kytyps5-native/kytyps5-run.sh" "$WORK/package/"
install -m644 "$HERE/../steam/steam_lean.py" "$WORK/package/"
install -m755 "$HERE/../steam/after_game.sh" "$WORK/package/"
gcc -O2 -s -o "$WORK/package/bccs-motion" "$WORK/src/src/graphics/presentation/motion/steam_motion.c" -ldl
[ "$(objdump -T "$WORK/package/bccs-motion" | grep -oE 'GLIBC_[0-9.]+' | cat - <(echo GLIBC_2.38) | sort -V | tail -1)" = GLIBC_2.38 ] || { echo "bccs-motion needs a newer glibc than SteamOS has"; exit 1; }
mkdir -p "$WORK/package/licenses/bccs"
cp "$HERE"/*.patch "$HERE/make-kyty.sh" "$HERE/../kyty.sha256" "$WORK/src/LICENSE" "$WORK/package/licenses/bccs/"
cat > "$WORK/package/licenses/bccs/README.txt" <<T
kyty_emulator in this package is KytyPS5-Native (https://github.com/superkeka/KytyPS5-Native, GNU GPL version 2, LICENSE) at the
commit of the release named in kyty.sha256, changed by BCCS on 2026-12-24 with the *.patch files here and built with make-kyty.sh.
Everything else is that release's own.
T
rm -f "$OUT"/*-Linux-x86_64.tar.gz
tar -C "$WORK/package" --owner=0 --group=0 --sort=name -czf "$OUT/$VERSION-Linux-x86_64.tar.gz" .
ls -lh "$OUT"
