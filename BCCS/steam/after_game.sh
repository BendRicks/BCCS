#!/bin/bash
# after_game.sh PID LOCK: gives back what a game changed for its time once PID, its starter, is over. The starters do that themselves too, but
# Steam's "Exit game" kills them outright. So this runs as a unit of its own, outside Steam's process tree (after_game in the starters).
# From the starter: COMPOSED (gamescope's setting before), LEAN=1 (Steam was made small), HDR=1, BCPS_CLOCK (the governor's own aim).
HERE=$(cd "$(dirname "$0")" && pwd)
tail --pid="$1" -f /dev/null
exec 9>>"$2"
flock -n 9 || exit 0 # the next game runs already, and gives back at its own end
root=${BCCS_ROOT_DISPLAY:-:0}
now=$(DISPLAY=$root xprop -root GAMESCOPE_COMPOSITE_FORCE 2>/dev/null | sed -n 's/.*= \([0-9]*\)$/\1/p')
[ "$now" = "${COMPOSED:-}" ] || DISPLAY=$root xprop -root -f GAMESCOPE_COMPOSITE_FORCE 32c -set GAMESCOPE_COMPOSITE_FORCE "${COMPOSED:-0}" 2>/dev/null
[ "${LEAN:-}" = 1 ] && python3 "$HERE/steam_lean.py" --restore
[ "${HDR:-}" = 1 ] && [ -n "${GAMESCOPE_WAYLAND_DISPLAY:-}" ] && timeout 5 gamescopectl hdr_content_driven 0 >/dev/null 2>&1
# shellcheck disable=SC2086
[[ ${BCPS_CLOCK:-} =~ ^0\.[0-9]+\ [01](\.[0-9]+)?$ ]] && timeout 3 busctl --system call com.cyanskillfish.Governor /com/cyanskillfish/Governor \
	com.cyanskillfish.Governor.PerformanceMode SetLoadTarget dd $BCPS_CLOCK >/dev/null 2>&1
exit 0
