#!/bin/bash
# Before every start of Steam in Game Mode (steam-launcher.service.d/bccs-driver.conf, written by the BCCS plugin): shall the
# games get this driver? Writes the variables Steam starts with, or an empty file: then everything is as SteamOS has it.
# Steam has to start whatever happens here, so nothing is waited for longer than a few seconds and every doubt means "no".
#   ~/.config/BCCS/driver: 1 or 0, the plugin's switch       $XDG_RUNTIME_DIR/bccs-driver.state: what came out, for the plugin
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
RUN=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
ENV=$RUN/bccs-driver.env STATE=$RUN/bccs-driver.state
SYS=${BCCS_TEST_SYS:-/sys} ICD32=${BCCS_TEST_ICD:-/usr/share/vulkan/icd.d}
SHORT=${BCCS_TEST_SHORT:-/tmp/steamos-short-session-tracker}
VERSION=$(cat "$HERE/VERSION" 2>/dev/null)
: > "$ENV"
off() { echo "$1" > "$STATE"; exit 0; }
no() { off "error $VERSION $1"; }

[ "$(cat "${XDG_CONFIG_HOME:-$HOME/.config}/BCCS/driver" 2>/dev/null)" = 1 ] || off off
found=
for d in "$SYS"/class/drm/card*/device; do
	[ "$(cat "$d/vendor" 2>/dev/null)" = 0x1002 ] && [ "$(cat "$d/device" 2>/dev/null)" = 0x13fe ] && found=1
done
[ -n "$found" ] || no "this console has another GPU"
# SteamOS counts starts of Steam that ended within a minute and repairs Steam after three: before that, try without us.
[ "$(cat "$SHORT" 2>/dev/null | wc -l)" -lt 2 ] || no "Steam ended twice right after its start"
ICD=$HERE/radeon_icd.x86_64.json
SEEN=$(env VK_DRIVER_FILES="$ICD" timeout -k 1 8 vulkaninfo --summary 2>&1) || no "it does not load in this SteamOS"
grep -q "deviceName.*GFX1013" <<< "$SEEN" || no "it does not find the GPU"

# 32-bit games keep the system's driver.
for f in "$ICD32"/radeon_icd.i?86.json; do [ -f "$f" ] && ICD=$ICD:$f; done
{ echo "VK_DRIVER_FILES=$ICD"; grep -E '^[A-Za-z_][A-Za-z0-9_]*=' "$HERE/driver.env"; } > "$ENV"
echo "on $VERSION" > "$STATE"
exit 0
