#!/bin/bash
# On the Mac: the whole BCCS plugin as one zip for Decky ("Install Plugin from ZIP"), in BCCS/release/.
#   BCCS/build.sh VERSION KYTY_FOLDER HELIX_FOLDER DRIVER_FOLDER [PS4_RUNTIME.tar.gz]
# KYTY_FOLDER: the files named in kyty.sha256: two of a KytyPS5-Native release (https://github.com/superkeka/KytyPS5-Native/releases)
# and its sources in one archive (kyty/pack-sources.sh). Its emulator is built on the board with our changes (kyty/*.patch).
# HELIX_FOLDER: the archive of a HelixSR release named in helix.sha256 (https://github.com/lonewolf0622/HelixSR/releases). It is closed, so it
# stays out of the package: the plugin fetches it from there, on the player's button, and checks its sum. HELIX_INSIDE=1 puts it in, whole and unchanged.
# DRIVER_FOLDER: the two files named in driver/driver.sha256: Mesa's release (https://archive.mesa3d.org) and DirectMesh's patch
# for it (patches/mesa/0002-bc250-directmesh.patch of https://github.com/MastaG/linux-cachyos-bc250). Built on the board.
# A new release: put its lines in kyty.sha256 (GitHub shows the sums), carry the patches over, set kyty/VERSION, build again.
# Without PS4_RUNTIME the PS4 layer is built on the board (BOARD, default deck@steamdeck) out of ~/Projects/BCPS.
set -euo pipefail
VERSION=${1:?version, like 1.0.0} KYTY=$(cd "${2:?folder with the KytyPS5-Native release}" && pwd) HELIX=$(cd "${3:?folder with the HelixSR release}" && pwd)
DRIVER=$(cd "${4:?folder with the sources of the graphics driver}" && pwd) RUNTIME=${5:-}
HERE=$(cd "$(dirname "$0")" && pwd)
BOARD=${BOARD:-deck@steamdeck}
OUT=$HERE/release
mkdir -p "$OUT"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT

(cd "$KYTY" && shasum -a 256 -c "$HERE/kyty.sha256")
(cd "$HELIX" && shasum -a 256 -c "$HERE/helix.sha256")
HELIXZIP=$(awk '{print $2}' "$HERE/helix.sha256")
PLUGIN=$(awk '/-Decky\.zip$/ {print $2}' "$HERE/kyty.sha256")
LINUX=$(cat "$HERE/kyty/VERSION")-Linux-x86_64.tar.gz
unzip -q "$KYTY/$PLUGIN" -d "$T/kyty"
rsync -a "$HERE/kyty" "$HERE/steam" "$HERE/kyty.sha256" "$BOARD:Projects/BCCS/"
rsync -a "$KYTY/" "$BOARD:Projects/BCCS/kyty-pub/"
ssh -n "$BOARD" "cd ~/Projects/BCCS && distrobox enter ps4-native-dev -- bash ~/Projects/BCCS/kyty/make-kyty.sh ~/Projects/BCCS/kyty-pub ~/Projects/BCCS/kyty-work ~/Projects/BCCS/out-kyty"
scp -q "$BOARD:Projects/BCCS/out-kyty/$LINUX" "$T/"

if [ -z "$RUNTIME" ]; then
	rsync -a "$HERE/ps4" "$HERE/steam" "$BOARD:Projects/BCCS/"
	ssh "$BOARD" "set -e; cd ~/Projects/BCCS; rm -rf out-ps4 bccs-ps4.tar.gz
		distrobox enter ps4-native-dev -- bash ~/Projects/BCCS/ps4/make-runtime.sh ~/Projects/BCCS/out-ps4 '$VERSION'
		tar -C out-ps4 --owner=0 --group=0 --sort=name -czf bccs-ps4.tar.gz ."
	RUNTIME=$T/bccs-ps4.tar.gz
	scp -q "$BOARD:Projects/BCCS/bccs-ps4.tar.gz" "$RUNTIME"
fi

(cd "$DRIVER" && shasum -a 256 -c "$HERE/driver/driver.sha256")
rsync -a "$HERE/driver" "$BOARD:Projects/BCCS/"
rsync -a "$DRIVER/" "$BOARD:Projects/BCCS/driver-src/"
ssh -n "$BOARD" "set -e; cd ~/Projects/BCCS; rm -f bccs-driver.tar.gz
	distrobox enter ps4-native-dev -- bash ~/Projects/BCCS/driver/make-driver.sh ~/Projects/BCCS/driver-src ~/Projects/BCCS/driver-work ~/Projects/BCCS/out-driver
	tar -C out-driver --owner=0 --group=0 --sort=name -czf bccs-driver.tar.gz ."
scp -q "$BOARD:Projects/BCCS/bccs-driver.tar.gz" "$T/"

python3 -I "$HERE/plugin/make-plugin.py" "$T/kyty/KytyPS5-Native" "$T/BCCS" "$VERSION"
python3 "$HERE/tests/steam_lean_test.py"
python3 "$HERE/tests/helix_fg_test.py" "$HELIX/$HELIXZIP"
python3 "$HERE/tests/backend_test.py" "$T/BCCS" "$T/answers.json"
if command -v node >/dev/null; then node "$HERE/tests/frontend_test.mjs" "$T/BCCS" "$T/answers.json"; fi
find "$T/BCCS" -name __pycache__ -prune -exec rm -rf {} +

mkdir "$T/BCCS/payload"
cp "$T/$LINUX" "$T/BCCS/payload/"
cp "$RUNTIME" "$T/BCCS/payload/bccs-ps4.tar.gz"
cp "$T/bccs-driver.tar.gz" "$T/BCCS/payload/"
[ -z "${HELIX_INSIDE:-}" ] || cp "$HELIX/$HELIXZIP" "$T/BCCS/payload/"
python3 -I - "$T/BCCS/payload" "$LINUX" "$VERSION" "$HELIXZIP" "$(cat "$HERE/driver/VERSION")" "$(awk '{print $1}' "$HERE/helix.sha256")" <<'PY'
import hashlib, json, os, sys
folder, linux, version, helix, driver, helix_sum = sys.argv[1:]
entry = lambda v, f: {"version": v, "file": f, "sha256": hashlib.sha256(open(f"{folder}/{f}", "rb").read()).hexdigest()}
h = helix.removeprefix("HelixSR-").removesuffix(".zip")
fetched = {"version": h, "file": helix, "sha256": helix_sum, "url": f"https://github.com/lonewolf0622/HelixSR/releases/download/v{h}/{helix}"}
json.dump({"kyty": entry(linux.removesuffix("-Linux-x86_64.tar.gz"), linux), "ps4": entry(version, "bccs-ps4.tar.gz"),
           "helix": entry(h, helix) if os.path.exists(f"{folder}/{helix}") else fetched,
           "driver": entry(driver, "bccs-driver.tar.gz")},
          open(f"{folder}/manifest.json", "w"), indent=1)
PY
ZIP=BCCS-$VERSION.zip
rm -f "$OUT/$ZIP"
(cd "$T" && zip -qrX -1 "$OUT/$ZIP" BCCS)
(cd "$OUT" && shasum -a 256 "$ZIP" | tee "$HERE/SHA256SUMS")
ls -lh "$OUT/$ZIP"
