#!/usr/bin/env python3
"""Keeps Steam small while a game runs: steam_lean.py GAME_PID LOG

Steam stays alive (its menu, Steam Input), but the memory it does not touch goes out: files are dropped, the rest
goes to zram through the cgroup's memory.reclaim. No file of Steam is changed, nothing is stopped, and no root is
needed. What Steam needs comes back by itself, a page at a time, when its menu is opened. So:
  * the first squeeze waits until the game has been in front for START seconds;
  * while Steam's menu is open nothing is taken from it (a squeeze under way stops);
  * SETTLE seconds after it is closed, or when Steam grew by GROWN, it is squeezed again.
The game must not live in Steam's cgroup: the starter puts it in a scope of its own (the starters do)."""
import atexit, errno, os, re, select, signal, subprocess, sys, time

MB = 1 << 20
FLOOR, GROWN, CHUNK = 150 * MB, 150 * MB, 32 * MB
START, SETTLE, LOOK = 25, 5, 30
STEAM_APP = "769"


def steam_cgroup(root="/sys/fs/cgroup", uid=None):
    uid = os.getuid() if uid is None else uid
    return f"{root}/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/steam-launcher.service"


def number(path):
    try:
        with open(path) as f:
            return int(f.read())
    except (OSError, ValueError):
        return 0


def members(cgroup):
    try:
        with open(f"{cgroup}/cgroup.procs") as f:
            return set(map(int, f.read().split()))
    except (OSError, ValueError):
        return set()


def squeeze(cgroup, stop=lambda: False, floor=FLOOR):
    """Takes memory from the cgroup until FLOOR; -> (before, after, why it ended)."""
    before = last = number(f"{cgroup}/memory.current")
    stuck, why = 0, "small enough"
    while last > floor:
        if stop():
            why = "the menu"
            break
        try:
            fd = os.open(f"{cgroup}/memory.reclaim", os.O_WRONLY)
            try:
                os.write(fd, str(min(CHUNK, last - floor)).encode())
            finally:
                os.close(fd)
        except OSError as e:
            if e.errno != errno.EAGAIN:     # EAGAIN: less than asked for was found
                why = e.strerror
                break
        now = number(f"{cgroup}/memory.current")
        # What is taken comes back as fast: Steam is using the rest.
        stuck = stuck + 1 if last - now < CHUNK // 8 else 0
        last = now
        if stuck >= 3:
            why = "the rest is in use"
            break
    return before, last, why


class Front:
    """Which app has the keys, as gamescope says it (769: Steam, so its menu is open)."""

    def __init__(self, display):
        self.app, self.p, self.rest = "", None, b""
        try:
            self.p = subprocess.Popen(["xprop", "-display", display, "-root", "-spy", "GAMESCOPE_FOCUSED_APP"],
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
            atexit.register(self.p.terminate)
            os.set_blocking(self.p.stdout.fileno(), False)
        except OSError:
            pass

    def wait(self, seconds):
        """Waits for a change, SECONDS at most; False: gamescope cannot be asked."""
        if not self.p:
            time.sleep(seconds)
            return False
        if select.select([self.p.stdout], [], [], seconds)[0]:
            data = self.p.stdout.read()
            if not data:
                self.p.wait()
                self.p = None
                return False
            lines = (self.rest + data).split(b"\n")
            self.rest = lines.pop()
            for line in lines:
                found = re.search(rb"= (\d+)", line)
                self.app = found[1].decode() if found else ""
        return True

    def steam(self):
        self.wait(0)
        return self.app == STEAM_APP


def alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] not in "ZX"
    except (OSError, IndexError):
        return False


def main(pid, log):
    cgroup = steam_cgroup()
    front = Front(os.environ.get("BCCS_ROOT_DISPLAY", ":0"))

    def say(text):
        with open(log, "a") as f:
            f.write(f"steam: {text}\n")
    if not os.access(f"{cgroup}/memory.reclaim", os.W_OK):
        say("its memory cannot be given back here (no memory.reclaim)")
        return
    os.nice(10)
    due, small, was_open, count = time.monotonic() + START, None, False, 0
    while alive(pid):
        if not front.wait(1 if front.steam() or small is None else 3) and front.p is None and small is None and count == 0:
            say("gamescope does not say which window is in front: Steam is left as it is")
            return
        now, is_open = time.monotonic(), front.steam()
        if is_open:
            was_open, due = True, now + SETTLE
            continue
        if was_open:
            was_open, due = False, now + SETTLE
            small = None
        if now < due:
            continue
        due = now + LOOK
        if small is not None and number(f"{cgroup}/memory.current") < small + GROWN:
            continue
        if pid in members(cgroup):
            say("the game is in Steam's own group: nothing is taken")
            return
        before, after, why = squeeze(cgroup, front.steam)
        count += 1
        small = after
        if count <= 50:
            say(f"{before // MB} -> {after // MB} MB in {time.monotonic() - now:.1f} s ({why}), "
                f"{number(f'{cgroup}/memory.swap.current') // MB} MB of it in zram")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    main(int(sys.argv[1]), sys.argv[2])
