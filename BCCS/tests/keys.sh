#!/bin/bash
# On the board: presses keys in the running game's window, only while that window is there: keys.sh KEY|SECONDS...
# shadPS4's keys: n cross, b circle, c triangle, v square, Return options, space touchpad, arrows d-pad, w a s d stick.
# A number waits that many seconds; KEY:SECONDS holds the key.
export DISPLAY=:0
for k in "$@"; do
	[[ $k =~ ^[0-9.]+$ ]] && { sleep "$k"; continue; }
	w=$(xdotool search --onlyvisible --name "shadPS4" 2>/dev/null | tail -1)
	[ -n "$w" ] || { echo "no game window"; exit 1; }
	hold=0.15; [[ $k == *:* ]] && hold=${k#*:} k=${k%%:*}
	xdotool windowfocus "$w"; xdotool keydown "$k"; sleep "$hold"; xdotool keyup "$k"; sleep 0.3
done
