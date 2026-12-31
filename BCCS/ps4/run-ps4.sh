#!/bin/bash
# Plays a PS4 game from a Steam shortcut (the BCCS plugin adds them): run-ps4.sh "<game folder>"
# Settings per game: ~/.config/BCCS/ps4/<title id>, lines
#   fps=own|30|35|...|60     own: the game's own rate; above it the limit it asks the system for is lifted
#   upscale=off|on|helix     on: FSR 1, helix: HelixSR; out=auto|2160|1800|1440: how many rows they make
#   lang=steam|english|russian|...    the console's language: Steam's own, or one by Steam's name for it
#   hdr=off|keep, steam=lean|full|unload (lean: Steam is kept small while the game runs, steam_lean.py; unload: it is stopped for
#   that time, steam_away.sh, and the pad's middle button opens a menu of the layer's own)
# The player's own changes to a game lie beside it, in "<game folder>-mods": files are laid over the game's, a patch file in
# shadPS4's format (*.xml, its patches with isEnabled="true") is handed over.
# BCPS draws every game itself, straight on the GPU, and shows the frames itself too: no Vulkan anywhere. shadPS4 brings
# the console's system around it.
# Saves are the normal shadPS4's (~/.local/share/shadPS4/home); a copy goes to ~/.local/share/BCCS/ps4-saves first.
# Log: ~/.local/share/BCCS/logs/<title id>.log, the start before it .log.1
set -u
# Steam has its overlay loaded into every program (LD_PRELOAD), and each one, a sleep too, then leaves 0.4 MB of shared memory
# behind until the game ends: 250 MB in the first 100 seconds. Only the game gets it.
export BCCS_PRELOAD=${BCCS_PRELOAD-${LD_PRELOAD:-}}
unset LD_PRELOAD
HERE=$(cd "$(dirname "$0")" && pwd)
GAME=${1:?game folder}; GAME=${GAME%/}
SHARE=${XDG_DATA_HOME:-$HOME/.local/share}/BCCS
CONFIG=${XDG_CONFIG_HOME:-$HOME/.config}/BCCS
mkdir -p "$SHARE/logs" "$SHARE/ps4-cache"

# The game gets a scope of its own, out of Steam's cgroup, so that Steam's memory can be given back without the game's
# (steam_lean.py). It keeps its place in Steam's process tree.
if [ -z "${BCCS_SCOPE:-}" ] && grep -q steam-launcher.service /proc/self/cgroup; then
	export BCCS_SCOPE=1
	systemctl --user show -p Version >/dev/null 2>&1 && exec systemd-run --user --scope --quiet --collect "$0" "$@"
fi

# One game at a time on the GPU's own queues: neither a second PS4 game nor one beside a PS5 game.
exec 9>"$SHARE/.running"
if ! flock -n 9 || pgrep -x kyty_emulator >/dev/null; then
	echo "== $(date) $GAME: another game is running" >> "$SHARE/logs/refused.log"
	exit 1
fi

if ! READY=$(python3 "$HERE/bccs_ps4game.py" prepare "$GAME" "$SHARE" "$CONFIG" "$HERE" 2>&1); then
	echo "== $(date) $GAME: $READY" >> "$SHARE/logs/refused.log"
	exit 1
fi
value() { printf '%s\n' "$READY" | sed -n "s/^$1=//p"; }
TITLE=$(value TITLE) PATCH=$(value PATCH)
LOG=$SHARE/logs/$TITLE.log
# Without Steam: a unit of its own, outside Steam's process tree. This call returns at once, so for Steam the game is over. Everything is read anew there.
steam_runs() { [ "$(systemctl --user is-active steam-launcher.service 2>/dev/null)" = active ]; }
if [ "$(value STEAM)" = unload ] && [ -z "${BCCS_ALONE:-}" ] && steam_runs; then
	exec 9>&-
	more=()
	for v in XDG_DATA_HOME XDG_CONFIG_HOME BCCS_TEST_ENV BCCS_ROOT_DISPLAY; do [ -z "${!v:-}" ] || more+=(-E "$v=${!v}"); done
	systemctl --user reset-failed "bccs-ps4-$TITLE" 2>/dev/null
	exec systemd-run --user --collect --quiet --unit="bccs-ps4-$TITLE" -p "ExecStopPost=\"$HERE/steam_away.sh\" back \"$LOG\"" -p TimeoutStopSec=150 \
		-E BCCS_ALONE=424244 -E DISPLAY="${DISPLAY:-:1}" "${more[@]}" "$0" "$@"
fi
[ -f "$LOG" ] && mv -f "$LOG" "$LOG.1"

set -a
. "$HERE/fast.env"
BCPS_SHADOW=/dev/stderr BCPS_SHADOW_LIB=$HERE/lib/libbcps_shadow.so BCPS_PS4ACO=$HERE/lib/libps4aco.so
BCPS_ACO_SERVER=$HERE/bin/bcps_aco_server BCPS_PS4DSURF=$HERE/bin/ps4_dsurf
BCPS_SHADER_CACHE=$SHARE/ps4-cache BCPS_NATIVE=1 BCPS_NATIVE_OUT=$SHARE/ps4-data/native
BCPS_SHADOW_EVERY=1 BCPS_SHADOW_BUDGET_MS=0 BCPS_SHADOW_ACO_ASYNC=0 BCPS_SHADOW_SUMMARY=600
PS4_DRAW_RADV_ANISO=1
# Test runs add their own (the plugin never does).
[ -n "${BCCS_TEST_ENV:-}" ] && . "$BCCS_TEST_ENV"
set +a
rm -rf "$SHARE/ps4-data/native"

ARGS=(--fullscreen true)
[ -n "$(value CAP)" ] && export BCCS_FPS_CAP=$(value CAP)
[ "$(value LIFT)" = 1 ] && export BCCS_UNLOCK_FPS=1
export BCCS_RATE_FILE=$(value RATE)
WAY=$(value UPSCALE) OUT=$(value OUT)
[ "$WAY" = helix ] && [ ! -f "$SHARE/helix/upscaler_vk.dll" ] && WAY=on
case $WAY in
off) export BCPS_UPSCALE=0 ;;
on) export BCPS_UPSCALE=1; [ "$OUT" = auto ] || export BCPS_SCREEN_ROWS=$OUT ;;
helix)
	export BCPS_UPSCALE=helix BCPS_HELIX_DLL=$SHARE/helix/upscaler_vk.dll
	[ "$OUT" = auto ] || export BCPS_HELIX_ROWS=$OUT BCPS_HELIX_LEAST=0
	export BCPS_HELIX_ROWS=${BCPS_HELIX_ROWS:-1800} ;;
esac
# Frame generation: AMD's own, out of HelixSR's package.
FRAMES=$(value FRAMES) FRAMES_DLL=$SHARE/helix/release/helixsr-scaler/OptiScaler/amd_fidelityfx_vk.dll
[ "$FRAMES" = off ] || [ -f "$FRAMES_DLL" ] || { FRAMES=off; unset BCCS_FPS_CAP; } # no made pictures: nothing to hold the game back for
[ "$FRAMES" = off ] || export BCPS_FRAMES=1 BCPS_FRAMES_DLL=$FRAMES_DLL
[ -n "$PATCH" ] && ARGS+=(--patch "$PATCH")
{
	echo "== $(date) $GAME"
	echo "BCCS PS4 layer $(cat "$HERE/VERSION"), frames per second: $(value LIMIT), upscaler: $WAY $OUT, made frames: $FRAMES, language: $(value LANG)"
} > "$LOG"

# The log: the renderer's line per frame only now and then, 64 MB at most. The filter reads on after that, so that the
# game never waits for the disk.
keep() {
	awk '/^frame [0-9]+:/ { show = (++n % 600 == 1) } !/^(frame [0-9]|   )/ { show = 1 }
		show && size < '"${BCCS_LOG_MAX:-67108864}"' { print; size += length($0); if (++lines % 50 == 0) fflush() }' >> "$LOG"
}
cd "$SHARE/ps4-data" || exit 1
if [ -n "${BCCS_ALONE:-}" ]; then
	SCREEN=$(for c in /sys/class/drm/card*-*/status; do [ "$(cat "$c")" = connected ] && head -1 "${c%/*}/modes" && break; done)
	"$HERE/steam_away.sh" away "$LOG" "${SCREEN:-1920x1080}" 9>&-
	# What gamescope's session gives the programs that Steam starts.
	[ -n "${GAMESCOPE_WAYLAND_DISPLAY:-}" ] ||
		export GAMESCOPE_WAYLAND_DISPLAY=$(sed -n 's/^GAMESCOPE_WAYLAND_DISPLAY=//p' "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/gamescope-environment" 2>/dev/null)
	export SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS=1 BCPS_MOTION_HELPER= # the pad itself is the game's, its motion sensor too
fi
# A game that crashes ends at once: without this the system first writes its 9 GB of memory out, a black screen for a
# minute. The log has what is needed ("[crash]").
echo 0 > /proc/self/coredump_filter 2>/dev/null

# While the TV is in HDR, gamescope puts every frame together anew on the GPU (the board's display part cannot turn a
# normal picture into an HDR one): 2 to 3 ms of every frame. These games have no HDR picture, so for as long as one runs
# the TV gets the normal mode and the game's frame as it is. The Steam menu's own setting is left alone.
screen() {
	[ "$(value HDR)" = keep ] || [ -z "${GAMESCOPE_WAYLAND_DISPLAY:-}" ] || ! command -v gamescopectl >/dev/null ||
		timeout 5 gamescopectl hdr_content_driven "$1" >/dev/null 2>&1 9>&-
}
# The board's governor of the GPU's clock: the layer asks it for a higher one while pictures come late (../../proto/screen). Its own aim
# comes back with the game's end, also when the game crashes.
governor() { timeout 3 busctl --system "$1" com.cyanskillfish.Governor /com/cyanskillfish/Governor com.cyanskillfish.Governor.PerformanceMode "${@:2}" 2>/dev/null 9>&-; }
aim() { governor get-property "LoadTarget$1" | sed -n 's/^d //p'; }
if [ -z "${BCPS_CLOCK:-}" ]; then
	BCPS_CLOCK="$(aim Min) $(aim Max)"
	if [[ $BCPS_CLOCK =~ ^0\.[0-9]+\ [01](\.[0-9]+)?$ ]]; then export BCPS_CLOCK; else unset BCPS_CLOCK; fi
fi
# The layer asks gamescope to put every frame together itself (../../proto/screen/bcps_screen.c). That is taken back here, when its window is gone.
composed() { DISPLAY=${BCCS_ROOT_DISPLAY:-:0} xprop -root GAMESCOPE_COMPOSITE_FORCE 2>/dev/null | sed -n 's/.*= \([0-9]*\)$/\1/p'; }
COMPOSED=$(composed)
composed_back() {
	[ "$(composed)" = "$COMPOSED" ] || DISPLAY=${BCCS_ROOT_DISPLAY:-:0} xprop -root -f GAMESCOPE_COMPOSITE_FORCE 32c -set GAMESCOPE_COMPOSITE_FORCE "${COMPOSED:-0}" 2>/dev/null
}
lean() { python3 "$HERE/steam_lean.py" "$@" 9>&-; }
LEAN=
[ "$(value STEAM)" = lean ] && steam_runs && LEAN=1
HDR=1; [ "$(value HDR)" = keep ] && HDR=
# Once more from outside, for a starter that is killed.
systemd-run --user --collect --quiet --setenv=COMPOSED="$COMPOSED" --setenv=LEAN="$LEAN" --setenv=HDR=$HDR --setenv=BCPS_CLOCK="${BCPS_CLOCK:-}" \
	--setenv=BCCS_ROOT_DISPLAY="${BCCS_ROOT_DISPLAY:-:0}" --setenv=GAMESCOPE_WAYLAND_DISPLAY="${GAMESCOPE_WAYLAND_DISPLAY:-}" "$HERE/after_game.sh" $$ "$SHARE/.running" 2>/dev/null 9>&-
# shellcheck disable=SC2086
trap 'composed_back; [ -z "$LEAN" ] || lean --restore; screen 0; [ -z "${BCPS_CLOCK:-}" ] || [ "$BCPS_CLOCK" = 0 ] || governor call SetLoadTarget dd $BCPS_CLOCK' EXIT
screen 1
export BCPS_MOTION_HELPER=${BCPS_MOTION_HELPER-$HERE/bin/bccs-motion}
[ -z "$LEAN" ] || lean --before "$LOG" &
LD_PRELOAD=$BCCS_PRELOAD "$HERE/lib/ld-linux-x86-64.so.2" --library-path "$HERE/lib:/usr/lib:/usr/lib64:$HERE/lib-fallback" "$HERE/bin/shadps4" \
	"${ARGS[@]}" "$GAME/eboot.bin" 9>&- > >(keep) 2>&1 &
PID=$!
trap 'kill -TERM $PID 2>/dev/null' TERM INT HUP
[ -z "$LEAN" ] || lean $PID "$LOG" &
# Without Steam nobody else tells gamescope what to show.
[ -z "${BCCS_ALONE:-}" ] || while kill -0 $PID 2>/dev/null; do
	DISPLAY=${BCCS_ROOT_DISPLAY:-:0} xprop -root -f GAMESCOPECTRL_BASELAYER_APPID 32co -set GAMESCOPECTRL_BASELAYER_APPID "$BCCS_ALONE" 2>/dev/null
	sleep 2
done 9>&- &
wait $PID; CODE=$?
kill -0 $PID 2>/dev/null && { wait $PID; CODE=$?; } # a signal ends the first wait
echo "== exit=$CODE $(date)" >> "$LOG"
exit $CODE
