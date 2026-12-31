#!/bin/bash
# In the board's container (ps4-native-dev): the graphics driver with mesh shaders for the BC-250, out of Mesa's release and the
# DirectMesh patch named in ../driver.sha256.   make-driver.sh SOURCES_FOLDER WORK_FOLDER OUT_FOLDER
# Our own changes to it are the *.patch files here. Only RADV, 64 bit. What a SteamOS may have in another version (libstdc++, libdrm, SPIRV-Tools) is linked in or left out.
set -euo pipefail
SRC=$(cd "${1:?folder with the sources}" && pwd) WORK=${2:?work folder} OUT=${3:?output folder}
HERE=$(cd "$(dirname "$0")" && pwd)
(cd "$SRC" && sha256sum -c "$HERE/driver.sha256")
MESA=$(awk '/mesa-.*\.tar/ {print $2}' "$HERE/driver.sha256") PATCH=$(awk '/\.patch$/ {print $2}' "$HERE/driver.sha256")
mkdir -p "$WORK"; WORK=$(cd "$WORK" && pwd)
WANT=$(cat "$HERE/driver.sha256" "$HERE"/*.patch | sha256sum)
if [ "$(cat "$WORK/src/.patched" 2>/dev/null)" != "$WANT" ]; then
	rm -rf "$WORK/src" "$WORK/build"; mkdir "$WORK/src"
	tar xJf "$SRC/$MESA" -C "$WORK/src" --strip-components=1
	patch -d "$WORK/src" -p1 -s --no-backup-if-mismatch < "$SRC/$PATCH"
	for p in "$HERE"/*.patch; do patch -d "$WORK/src" -p1 -s --no-backup-if-mismatch < "$p"; done
	echo "$WANT" > "$WORK/src/.patched"
fi
cd "$WORK"
[ -f build/build.ninja ] || meson setup build src --prefix=/driver --libdir=lib --datadir=/usr/share --sysconfdir=/etc -Dbuildtype=release -Db_ndebug=true -Dstrip=true \
	-Dvulkan-drivers=amd -Dgallium-drivers= -Dplatforms=x11,wayland -Dllvm=disabled -Dvideo-codecs= -Dvulkan-layers= -Dtools= \
	-Dglx=disabled -Degl=disabled -Dgbm=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled -Dbuild-tests=false \
	-Dvalgrind=disabled -Dlibunwind=disabled -Dlmsensors=disabled -Ddisplay-info=disabled -Dspirv-tools=disabled -Dxlib-lease=disabled \
	-Dcpp_link_args="-static-libstdc++ -static-libgcc" -Dc_link_args=-static-libgcc \
	-Dallow-fallback-for=libdrm --force-fallback-for=libdrm -Dlibdrm:default_library=static \
	$(for x in intel radeon nouveau vmwgfx freedreno vc4 etnaviv exynos omap tegra cairo-tests man-pages valgrind; do echo "-Dlibdrm:$x=disabled"; done) -Dlibdrm:tests=false
nice ninja -C build
rm -rf "$WORK/inst" "$OUT"; DESTDIR=$WORK/inst meson install -C build --no-rebuild --quiet
mkdir -p "$OUT/licenses"
install -m755 "$WORK"/inst/driver/lib/libvulkan_radeon.so "$OUT/"
[ -d "$WORK/inst/usr/share/drirc.d" ] && cp -r "$WORK/inst/usr/share/drirc.d" "$OUT/"
api=$(python3 -c 'import json,glob,sys;print(json.load(open(glob.glob(sys.argv[1])[0]))["ICD"]["api_version"])' "$WORK/inst/usr/share/vulkan/icd.d/radeon_icd*.json")
# library_path is relative to the manifest: the folder works wherever it lies
printf '{"file_format_version": "1.0.1", "ICD": {"library_path": "./libvulkan_radeon.so", "library_arch": "64", "api_version": "%s"}}\n' "$api" > "$OUT/radeon_icd.x86_64.json"
cp "$WORK/src/docs/license.rst" "$OUT/licenses/mesa.rst"
sed '/^diff --git/,$d' "$SRC/$PATCH" > "$OUT/licenses/directmesh.txt"
install -m755 "$HERE/guard.sh" "$OUT/"
install -m644 "$HERE/driver.env" "$HERE/VERSION" "$OUT/"
echo "needs: $(objdump -T "$OUT/libvulkan_radeon.so" | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1)"
objdump -p "$OUT/libvulkan_radeon.so" | awk '/NEEDED/ {print $2}' | xargs
du -sh "$OUT"
