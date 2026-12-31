#!/bin/bash
# On the board: the speed in the same place, counted by MangoHud (frames shown), to compare two builds. Copy of test saves in a profile of its own; no frame limit.
#   speed-compare.sh RUNTIME LABEL SAVES.tgz     prints standing (18 s) and in motion (20 s); about 2.3 minutes
# Look at /tmp/bccs-LABEL-{stand,end}.png: the numbers count only if both are in the game.
set -u
RT=$(readlink -f "$1") L=$2 SAVES=$(readlink -f "$3")
T=$HOME/Projects/BCCS/test-$L
pgrep -x "shadPS4:Main" >/dev/null && { echo "a game is running"; exit 1; }
[ -e "$T" ] && { echo "$T is there already"; exit 1; }
mkdir -p "$T"/{share/shadPS4/home,share/BCCS,config/BCCS/ps4,mh}
tar xzf "$SAVES" -C "$T/share/shadPS4/home" --strip-components=1
cp ~/.local/share/shadPS4/{config,users}.json "$T/share/shadPS4/"
cp -a ~/Projects/BCPS/shader-cache "$T/share/BCCS/ps4-cache"
printf 'fps=0\n' > "$T/config/BCCS/ps4/CUSA03173"
D0=$(journalctl -k -b --no-pager | grep -c amdgpu)
export DISPLAY=:0 XDG_RUNTIME_DIR=/run/user/$(id -u) GAMESCOPE_WAYLAND_DISPLAY=gamescope-0; unset WAYLAND_DISPLAY
XDG_DATA_HOME=$T/share XDG_CONFIG_HOME=$T/config SDL_AUDIODRIVER=dummy ALSOFT_DRIVERS=null MANGOHUD=1 \
	MANGOHUD_CONFIG="fps_only,output_folder=$T/mh,autostart_log=75,log_duration=50,log_interval=0,gpu_stats,cpu_stats" \
	timeout 200 bash "$RT/run-ps4.sh" "${GAME:-$HOME/Games/PS4/Bloodborne}" & RUN=$!
S=$(date +%s)
at() { local d=$(($1 - $(date +%s) + S)); [ $d -gt 0 ] && sleep $d; }
win() { xdotool search --onlyvisible --name CUSA03173 2>/dev/null | tail -1; }
press() { local w; w=$(win); [ -n "$w" ] && { xdotool windowfocus "$w"; for k in ${1//+/ }; do xdotool keydown $k; done; sleep "$2"; for k in ${1//+/ }; do xdotool keyup $k; done; }; sleep 0.12; }
shot() { gamescopectl screenshot "/tmp/bccs-$L-$1.png" >/dev/null 2>&1; }
at 12; w=$(win); [ -n "$w" ] && timeout 2 xprop -id "$w" -f STEAM_GAME 32c -set STEAM_GAME 413091
at 30; press Down 0.25; sleep 0.5; press n 0.25
while [ $(($(date +%s) - S)) -lt 52 ]; do sleep 2; press n 0.25; done
at 70; shot stand
at 101
while [ $(($(date +%s) - S)) -lt 128 ]; do for m in l:1.5 w:1.2 j:0.8 w+l:1.5 s:0.6 w+j:1.2; do press "${m%:*}" "${m#*:}"; done; done
shot end; sleep 2
pkill -TERM -x "shadPS4:Main"; wait $RUN; echo "$L exit $?"
python3 - "$T/mh" <<'P'
import csv, glob, sys
rows = []
for f in glob.glob(sys.argv[1] + "/*.csv"):
    if "summary" in f: continue
    lines = open(f, errors="replace").read().splitlines()
    h = next(i for i, l in enumerate(lines) if l.startswith("fps,"))
    rows += list(csv.DictReader(lines[h:]))
for what, a, b in (("standing", 2, 20), ("motion", 28, 48)):
    r = [x for x in rows if a <= float(x["elapsed"]) / 1e9 < b]
    t = sorted(float(x["frametime"]) for x in r)
    if not t: print(what, "no frames"); continue
    mean = lambda k: sum(float(x[k]) for x in r) / len(r)
    print(f"  {what}: {len(t)} frames, {1000 * len(t) / sum(t):.0f} fps, median {t[len(t)//2]:.1f} ms, p99 {t[int(len(t)*.99)]:.1f}, max {t[-1]:.0f}, over 50 ms: {sum(x > 50 for x in t)}; GPU {mean('gpu_load'):.0f} %, {mean('gpu_core_clock'):.0f} MHz, CPU {mean('cpu_load'):.0f} %")
P
echo "  dmesg $D0 -> $(journalctl -k -b --no-pager | grep -c amdgpu)"
