#!/bin/bash
# For a PS4 game whose player chose "Unload it" (kytyps5-run.sh does the same for PS5 games by itself). Runs in the game's own unit (../ps4/run-ps4.sh).
#   steam_away.sh away LOG WxH    stops Steam and Decky's other plugins: all the memory is the game's
#   steam_away.sh back LOG        brings both back. The unit's ExecStopPost: systemd runs it however the game ended
LOG=${2:?log file}
# Decky's plugins are turned off and on through Decky's own call. The program for that comes with the PS5 half; without it they stay.
decky() { local d=$HOME/.local/share/KytyPS5-Native/kyty/kytyps5-decky.py; [ ! -f "$d" ] || timeout "$1" python3 "$d" "$2" >> "$LOG" 2>&1; }
case $1 in
away)
	# Steam stopped while it is still starting hangs in its stop: let it have been up for 20 s first.
	started=$(systemctl --user show steam-launcher.service -p ActiveEnterTimestampMonotonic --value)
	up=$(awk -v s="${started:-0}" '{printf "%d", $1 - s / 1000000}' /proc/uptime)
	[ "$up" -ge 20 ] || sleep $((21 - up))
	systemctl --user mask --runtime --quiet steam-launcher.service # or its watchers start it again; a restart of the console forgets this
	systemctl --user stop steam-launcher.service
	systemctl --user stop gamescope-mangoapp.service 2>/dev/null
	decky 60 disable
	# Without Steam gamescope keeps the games' X server at 1280x800: set as Steam does it for a game.
	DISPLAY=${BCCS_ROOT_DISPLAY:-:0} xprop -root -f GAMESCOPE_XWAYLAND_MODE_CONTROL 32c -set GAMESCOPE_XWAYLAND_MODE_CONTROL "1,${3%x*},${3#*x},1" 2>/dev/null ;;
back)
	# The plugins first: Steam's interface asks for them once, as it starts.
	decky 60 enable
	systemctl --user unmask --runtime --quiet steam-launcher.service
	systemctl --user start steam-launcher.service
	systemctl --user start gamescope-mangoapp.service 2>/dev/null ;;
esac
exit 0
