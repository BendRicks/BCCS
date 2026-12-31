#!/bin/bash
# On the board: starts Bloodborne through run-ps4.sh as the Steam shortcut does, but with a copy of test saves in a
# profile of its own (the owner's saves are never touched), presses its way into the scene and measures.
# STEAM=full: Steam's memory is left alone (steam_lean.py does not run). AFTER="COMMAND": runs in the scene, before the end.
# OVERLAY=1: with Steam's overlay loaded, as in a start from the library.
#   play-test.sh RUNTIME LABEL SAVES.tgz [SECONDS]      RUNTIME: the folder make-runtime.sh made
# Prints frame times, errors and the kernel log's count; a screenshot goes to /tmp/bccs-LABEL.png.
set -u
RT=$(readlink -f "$1") L=$2 SAVES=$(readlink -f "$3") SECS=${4:-30}
BCPS=${BCPS:-$HOME/Projects/BCPS} GAME=${GAME:-$HOME/Games/PS4/Bloodborne}
T=$HOME/Projects/BCCS/test-$L
pgrep -x "shadPS4:Main" >/dev/null && { echo "a game is running"; exit 1; }
[ -e "$T" ] && { echo "$T is there already"; exit 1; }
mkdir -p "$T"/{share/shadPS4/home,config/BCCS/ps4,cap}
[ "${EMPTY:-0}" = 1 ] || tar xzf "$SAVES" -C "$T/share/shadPS4/home" --strip-components=1
[ "${EMPTY:-0}" = 1 ] || cp ~/.local/share/shadPS4/{config,users}.json "$T/share/shadPS4/"
[ -n "${CACHE:-}" ] && { mkdir -p "$T/share/BCCS"; cp -a "$CACHE" "$T/share/BCCS/ps4-cache"; }
printf 'fps=%s\nsteam=%s\n' "${FPS:-0}" "${STEAM:-lean}" > "$T/config/BCCS/ps4/CUSA03173"
printf 'BCPS_SHADOW=%s/cap/shadow.log\n%s\n' "$T" "${EXTRA:-}" > "$T/env"
D0=$(journalctl -k -b --no-pager | grep -c amdgpu)
export DISPLAY=:0 XDG_RUNTIME_DIR=/run/user/$(id -u); unset WAYLAND_DISPLAY
XDG_DATA_HOME=$T/share XDG_CONFIG_HOME=$T/config BCCS_TEST_ENV=$T/env SDL_AUDIODRIVER=${SDL_AUDIODRIVER-dummy} ALSOFT_DRIVERS=${ALSOFT_DRIVERS-null} \
	LD_PRELOAD=${OVERLAY:+$HOME/.local/share/Steam/ubuntu12_32/gameoverlayrenderer.so:$HOME/.local/share/Steam/ubuntu12_64/gameoverlayrenderer.so} \
	bash "$RT/run-ps4.sh" "$GAME" & RUN=$!
LOG=$T/share/BCCS/logs/CUSA03173.log
( while kill -0 $RUN 2>/dev/null; do # gamescope shows it only with the mark of a Steam game
	w=$(xdotool search --onlyvisible --name "shadPS4" 2>/dev/null | tail -1)
	[ -n "$w" ] && timeout 2 xprop -id "$w" -f STEAM_GAME 32c -set STEAM_GAME 413091
	sleep 3
done ) &
for _ in $(seq 100); do [ -s "$T/cap/shadow.log" ] && break; kill -0 $RUN 2>/dev/null || break; sleep 0.3; done
sed 's#/build-capture/shadps4#/ld-linux-x86-64.so.2#' "$BCPS/capture/drive-loading.py" > "$T/drive.py"
timeout 120 python3 "$T/drive.py" "$T/cap" > "$T/drive.log" 2>&1
tail -2 "$T/drive.log"
for _ in $(seq 100); do
	tail -c 60000 "$T/cap/shadow.log" | awk '/^frame/ && $3 > 600 {n++} END {exit n < 60}' && break
	kill -0 $RUN 2>/dev/null || break; sleep 0.5
done
sleep "$SECS"
[ -n "${AFTER:-}" ] && bash -c "$AFTER"
rm -f "/tmp/bccs-$L.png"; GAMESCOPE_WAYLAND_DISPLAY=gamescope-0 gamescopectl screenshot "/tmp/bccs-$L.png" >/dev/null 2>&1
for _ in $(seq 20); do sleep 0.3; [ -s "/tmp/bccs-$L.png" ] && break; done; sleep 0.5
pkill -TERM -x "shadPS4:Main"; kill -TERM $RUN 2>/dev/null; wait $RUN; echo "exit $?"
grep -a '^frame' "$T/cap/shadow.log" | awk '{for(i=1;i<=NF;i++)if($i=="wall")w=$(i+1); if($3+0>600)print w}' | tail -n +120 |
	sort -n | awk '{v[NR]=$1; s+=$1} END {if (NR) printf "SCENE %d frames, mean %.1f ms = %.0f fps, median %.1f, p99 %.1f, max %.0f\n", NR, s/NR, 1000*NR/s, v[int(NR/2)], v[int(NR*.99)], v[NR]}'
echo "log $(stat -c %s "$LOG") bytes; native errors: $(cat "$T/share/BCCS/ps4-data/native/native-errors.log" 2>/dev/null | wc -l)"
head -12 "$LOG"; grep -a -iE "error|cannot|not found|fail" "$LOG" | sort | uniq -c | sort -rn | cut -c1-200 | head -12; tail -2 "$LOG"
echo "dmesg $D0 -> $(journalctl -k -b --no-pager | grep -c amdgpu)"
