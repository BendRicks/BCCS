#!/bin/bash
# On the Mac: everything Kyty is built from, as one archive, out of a git checkout with its submodules and the folder with the
# libraries its CMakeLists.txt pins:   pack-sources.sh CHECKOUT COMMIT LIBRARIES OUT_FOLDER   (its sum goes into kyty.sha256)
set -euo pipefail
SRC=$(cd "$1" && pwd) C=$2 LIBS=$(cd "$3" && pwd) OUT=$(cd "$4" && pwd)
N=KytyPS5-Native-$(git -C "$SRC" rev-parse --short=7 "$C")-sources
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/$N/deps"
git -C "$SRC" archive "$C" | tar -xf - -C "$T/$N"
git -C "$SRC" submodule foreach --quiet --recursive 'echo "$displaypath $(git rev-parse HEAD)"' | while read -r path rev; do
	[ "$(git -C "$SRC/$path" rev-parse HEAD)" = "$rev" ]
	git -C "$SRC/$path" archive "$rev" | tar -xf - -C "$T/$N/$path"
done
for l in opus openxr xbyak zydis zstd zarchive; do mkdir "$T/$N/deps/$l"; tar -C "$LIBS/$l" --exclude .git --no-xattrs -cf - . | tar -xf - -C "$T/$N/deps/$l"; done
mkdir "$T/$N/deps/ffmpeg"; unzip -q "$LIBS/ffmpeg-dl/ffmpeg-linux-x64.zip" -d "$T/$N/deps/ffmpeg"
(cd "$T" && find "$N" -exec touch -h -t 202612180000 {} + && find "$N" | LC_ALL=C sort | COPYFILE_DISABLE=1 tar --no-xattrs --no-recursion --uid 0 --gid 0 -cf - -T - | xz -T0 -6 > "$OUT/$N.tar.xz")
ls -lh "$OUT/$N.tar.xz"
