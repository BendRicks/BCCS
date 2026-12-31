#!/bin/bash
# On the board: starts any PS4 game through run-ps4.sh as the Steam shortcut does, in a profile of its own (the owner's
# saves and settings are never touched), and watches it. Keys are pressed from outside (tests/keys.sh).
#   play-title.sh RUNTIME LABEL GAME [SECONDS]     RUNTIME: ~/.local/share/BCCS/ps4 or a fresh build
# Ends after SECONDS, when the game ends, when memory runs out or when /tmp/title.stop appears. Everything stays in
# ~/Projects/BCCS/title-LABEL; KEEP=1 goes on with the profile that is there (its shader cache and saves).
# FPS, UPSCALE, OUT, LNG (language): the game's settings (run-ps4.sh). EXTRA: lines for the native renderer's environment. SOUND=1: with sound.
set -u
RT=$(readlink -f "$1") L=$2 GAME=$(readlink -f "$3") SECS=${4:-120}
T=$HOME/Projects/BCCS/title-$L
pgrep -x "shadPS4:Main|kyty_emulator" >/dev/null && { echo "a game is running"; exit 1; }
[ -e "$T" ] && [ "${KEEP:-0}" != 1 ] && { echo "$T is there already"; exit 1; }
ID=$(python3 -I -c 'import sys; sys.path.insert(0, sys.argv[1]); import bccs_ps4game as g; print((g.info(sys.argv[2]) or {}).get("title_id", ""))' "$RT" "$GAME")
[ -n "$ID" ] || { echo "$GAME: no PS4 game"; exit 1; }
mkdir -p "$T"/{share/shadPS4/home,config/BCCS/ps4}
[ -e "$T/share/shadPS4/config.json" ] || cp ~/.local/share/shadPS4/{config,users}.json "$T/share/shadPS4/"
C=true; [ -e /tmp/no-counter ] && C=false # pictures without the counter
sed -i -E "s/(\"show_fps_counter\": )(true|false)/\1$C/" "$T/share/shadPS4/config.json"
printf 'fps=%s\nupscale=%s\nout=%s\n' "${FPS:-own}" "${UPSCALE:-off}" "${OUT:-auto}" > "$T/config/BCCS/ps4/$ID"
[ -n "${LNG:-}" ] && echo "lang=$LNG" >> "$T/config/BCCS/ps4/$ID"
printf 'BCPS_SHADOW=%s/shadow.log\n%s\n' "$T" "${EXTRA:-}" > "$T/env"
rm -f /tmp/title.stop
D0=$(journalctl -k -b --no-pager | grep -c amdgpu)
export DISPLAY=:0 XDG_RUNTIME_DIR=/run/user/$(id -u); unset WAYLAND_DISPLAY
[ "${SOUND:-0}" = 1 ] || export SDL_AUDIODRIVER=dummy ALSOFT_DRIVERS=null
XDG_DATA_HOME=$T/share XDG_CONFIG_HOME=$T/config BCCS_TEST_ENV=$T/env bash "$RT/run-ps4.sh" "$GAME" & RUN=$!
T0=$SECONDS; WHY="time is up"
while [ $((SECONDS - T0)) -lt "$SECS" ]; do
	kill -0 $RUN 2>/dev/null || { WHY="the game ended"; break; }
	[ -e /tmp/title.stop ] && { WHY="stopped"; break; }
	# GPUReclaim: freed GPU pages the kernel keeps for the next buffer and gives back under pressure; not in MemAvailable
	free=$(awk '/MemAvailable|GPUReclaim/ {s += $2} END {print int(s / 1024)}' /proc/meminfo)
	[ "$free" -lt ${MINFREE:-500} ] && { WHY="memory: $free MB left"; break; }
	w=$(xdotool search --onlyvisible --name "shadPS4" 2>/dev/null | tail -1) # gamescope shows it only as a Steam game
	[ -n "$w" ] && timeout 2 xprop -id "$w" -f STEAM_GAME 32c -set STEAM_GAME 413091
	p=$(pgrep -x "shadPS4:Main" | head -1)
	[ -n "$p" ] && echo "$((SECONDS - T0)) s, free $free MB, game $(awk '/VmRSS/ {print int($2 / 1024)}' /proc/$p/status) MB, gpu $(cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null | head -1) %, vram+gtt $(cat /sys/class/drm/card*/device/mem_info_{vram,gtt}_used | awk '{s += $1} END {print int(s / 1048576)}') MB, $(timeout 2 xdotool getwindowname "$w" 2>/dev/null)"
	sleep 3
done > "$T/watch.log" 2>&1
echo "$WHY after $((SECONDS - T0)) s"
# this one only: the owner may have started a game of their own in the meantime
M="$RT/bin/[s]hadps4 "
pkill -TERM -f "$M"
for _ in $(seq 20); do pgrep -f "$M" >/dev/null || break; sleep 0.5; done
pkill -KILL -f "$M"; wait $RUN; echo "exit $?"
LOG=$T/share/BCCS/logs/$ID.log
echo "log: $LOG, $(stat -c %s "$LOG") bytes"; tail -3 "$T/watch.log"
grep -a -iE "critical|error|assert|unreachable|not found|fail" "$LOG" | sed -E 's/^\[[^]]*[0-9:.]+\] ?//' | sort | uniq -c | sort -rn | cut -c1-220 | head -20
echo "end of the log:"; tail -6 "$LOG" | cut -c1-300
echo "kernel lines $D0 -> $(journalctl -k -b --no-pager | grep -c amdgpu)"
