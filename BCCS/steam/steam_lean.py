#!/usr/bin/env python3
"""Keeps Steam small while a game runs: steam_lean.py GAME_PID LOG
steam_lean.py --before LOG: the same once, before a game that needs the room as it starts; --restore: Steam's picture as it was

Steam stays alive (its menu, Steam Input), but the memory it does not touch goes out: files are dropped, the rest
goes to zram through the cgroup's memory.reclaim. No file of Steam is changed, nothing is stopped, and no root is
needed. What Steam needs comes back by itself, a page at a time, when its menu is opened. So:
  * the first squeeze waits until the game has been in front for START seconds;
  * while Steam's menu is open nothing is taken from it (a squeeze under way stops);
  * SETTLE seconds after it is closed, or when Steam grew by GROWN, it is squeezed again.
Steam's own picture is drawn small meanwhile, 1080 rows, and gamescope enlarges it for the TV: behind a game Steam keeps
some 600 MB of a 4K one in the GPU's memory and gives none of it back when asked. It goes back to its size with the game's end.
The game must not live in Steam's cgroup: the starter puts it in a scope of its own (the starters do)."""
import atexit, errno, os, re, select, signal, subprocess, sys, time

MB = 1 << 20
FLOOR, GROWN, CHUNK = 150 * MB, 150 * MB, 32 * MB
START, SETTLE, LOOK = 25, 5, 30
STEAM_APP = "769"
ROWS, PASSING = 1080, 720       # Steam lets go of its old picture's memory only on the way through a smaller size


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


class Screen:
    """The size of the screen Steam draws for (gamescope's first X server), and the way back to it."""

    def __init__(self, display, note=None):
        self.display = display
        self.note = note or os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "bccs-steam-screen")

    def run(self, *command):
        try:
            return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                                  timeout=5).stdout.decode(errors="replace")
        except (OSError, subprocess.TimeoutExpired):
            return ""

    def size(self):
        found = re.search(r"Width: (\d+)\s+Height: (\d+)", self.run("xwininfo", "-display", self.display, "-root"))
        return (int(found[1]), int(found[2])) if found else None

    def set(self, size):
        self.run("xprop", "-display", self.display, "-root", "-f", "GAMESCOPE_XWAYLAND_MODE_CONTROL", "32c",
                 "-set", "GAMESCOPE_XWAYLAND_MODE_CONTROL", f"0,{size[0]},{size[1]},1")
        for _ in range(20):
            if self.size() == size:
                return True
            time.sleep(0.05)
        return False

    def noted(self):
        """(its own size, the small ones it was given), as long as a game runs."""
        try:
            with open(self.note) as f:
                w, h, *small = map(int, f.read().split())
            return (w, h), list(zip(small[::2], small[1::2]))
        except (OSError, ValueError):
            return None, []

    @staticmethod
    def rows(size, rows):
        return size if size[1] <= rows else (size[0] * rows // size[1] + 1 & ~1, rows)

    def shrink(self, stop=lambda: False):
        """-> what was done, as words, or None: nothing (no gamescope, or a picture that is small anyway)."""
        now, (own, small) = self.size(), self.noted()
        if not now or now[1] <= PASSING and now not in small:
            return None
        if own is None or now not in small:     # the first time, or another size was chosen meanwhile
            own = now
        passing, last = self.rows(own, PASSING), self.rows(own, ROWS)
        with open(self.note, "w") as f:
            print(*own, *passing, *last, file=f)
        ok = self.set(passing)
        for _ in range(15):                     # Steam draws anew
            if stop() or not ok:
                break
            time.sleep(0.1)
        if not os.path.exists(self.note):       # the game ended and the starter put it back already
            self.set(own)
            return None
        if not self.set(last):
            self.restore()
            return "its picture could not be made smaller"
        return f"its picture is {last[0]}x{last[1]} instead of {own[0]}x{own[1]}" if last != own else "its picture was drawn anew"

    def restore(self):
        own, small = self.noted()
        if own and self.size() in small and not self.set(own):
            self.set(own)
        try:
            os.unlink(self.note)
        except OSError:
            pass


def alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] not in "ZX"
    except (OSError, IndexError):
        return False


def words(before, after, why, start, cgroup):
    return (f"{before // MB} -> {after // MB} MB in {time.monotonic() - start:.1f} s ({why}), "
            f"{number(f'{cgroup}/memory.swap.current') // MB} MB of it in zram")


def main(pid, log):
    cgroup = steam_cgroup()
    display = os.environ.get("BCCS_ROOT_DISPLAY", ":0")

    def say(text):
        with open(log, "a") as f:
            f.write(f"steam: {text}\n")
    screen = Screen(display)
    if pid is None:
        start = time.monotonic()
        did = screen.shrink()
        say(f"{did or 'its picture stays as it is'}; {words(*squeeze(cgroup), start, cgroup)}")
        return
    front = Front(display)
    if not os.access(f"{cgroup}/memory.reclaim", os.W_OK):
        say("its memory cannot be given back here (no memory.reclaim)")
        return
    os.nice(10)
    due, small, was_open, count = time.monotonic() + START, None, False, 0
    drawn = False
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
            small, drawn = None, False
        if now < due:
            continue
        due = now + LOOK
        if small is not None and number(f"{cgroup}/memory.current") < small + GROWN:
            continue
        if pid in members(cgroup):
            say("the game is in Steam's own group: nothing is taken")
            return
        if not drawn:
            drawn, did = True, screen.shrink(lambda: front.steam() or not alive(pid))
            if did and count < 50:
                say(did)
        before, after, why = squeeze(cgroup, lambda: front.steam() or not alive(pid))
        count += 1
        small = after
        if count <= 50:
            say(words(before, after, why, now, cgroup))


if __name__ == "__main__":
    if sys.argv[1:] == ["--restore"]:
        sys.exit(Screen(os.environ.get("BCCS_ROOT_DISPLAY", ":0")).restore())
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    if sys.argv[1] == "--before":
        main(None, sys.argv[2])
    else:
        try:
            main(int(sys.argv[1]), sys.argv[2])
        finally:
            Screen(os.environ.get("BCCS_ROOT_DISPLAY", ":0")).restore()
