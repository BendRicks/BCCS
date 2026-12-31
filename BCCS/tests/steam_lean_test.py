#!/usr/bin/env python3
"""steam_lean.py without a board: a group that gives memory back until what is left is in use, and a menu that opens."""
import errno, importlib.util, os, sys, tempfile

spec = importlib.util.spec_from_file_location("lean", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../steam/steam_lean.py"))
lean = importlib.util.module_from_spec(spec); spec.loader.exec_module(lean)
MB = lean.MB


class Group:
    def __init__(self, size, used):
        self.size, self.used, self.asked = size, used, 0
        self.dir = tempfile.mkdtemp(); open(f"{self.dir}/memory.reclaim", "w").close()
        lean.number = lambda path: self.size
        lean.os.write = self.write

    def write(self, fd, data):
        self.asked += 1
        want = int(data)
        assert 0 < want <= lean.CHUNK
        got = min(want, max(0, self.size - self.used))
        self.size -= got
        if got < want:
            raise OSError(errno.EAGAIN, "again")
        return len(data)


real = os.write
g = Group(900 * MB, 60 * MB); r = lean.squeeze(g.dir)
assert r == (900 * MB, lean.FLOOR, "small enough"), r
g = Group(900 * MB, 400 * MB); r = lean.squeeze(g.dir)
assert r[1] == 400 * MB and r[2] == "the rest is in use" and g.asked < 25, (r, g.asked)
g = Group(900 * MB, 60 * MB); r = lean.squeeze(g.dir, stop=lambda: g.asked == 3)
assert r[1] == 900 * MB - 3 * lean.CHUNK and r[2] == "the menu", r
g = Group(100 * MB, 0); r = lean.squeeze(g.dir)
assert g.asked == 0 and r[0] == r[1]
lean.os.write = real


class Xserver(lean.Screen):
    """gamescope's first X server: takes a size, unless the display is gone."""
    def __init__(self, size):
        super().__init__(":0", os.path.join(tempfile.mkdtemp(), "note"))
        self.now, self.sizes, self.takes = size, [], True

    def size(self):
        return self.now

    def set(self, size):
        self.sizes.append(size)
        if self.takes:
            self.now = size
        return self.takes


lean.time.sleep = lambda seconds: None
s = Xserver((3840, 2160)); s.shrink()
assert s.sizes == [(1280, 720), (1920, 1080)] and s.noted()[0] == (3840, 2160), s.sizes
s.shrink(); assert s.noted()[0] == (3840, 2160)     # again after the menu: its own size is not forgotten
s.restore(); assert s.now == (3840, 2160) and not os.path.exists(s.note)
s.restore(); assert s.now == (3840, 2160)           # the starter and steam_lean.py both do it
s = Xserver((1280, 800)); s.shrink()
assert s.now == (1280, 800), s.sizes                # a small screen keeps its size
s = Xserver((1280, 720)); assert s.shrink() is None and not s.sizes
s = Xserver((3440, 1440)); s.shrink(); assert s.now == (2580, 1080), s.now
s = Xserver((3840, 2160)); s.shrink(); s.now = (2560, 1440); s.shrink(); s.restore()
assert s.now == (2560, 1440), s.now                 # another size chosen in Steam's menu meanwhile
s = Xserver((3840, 2160)); s.shrink(stop=lambda: os.path.exists(s.note) and os.unlink(s.note))
assert s.now == (3840, 2160), s.now                 # the game ended while its picture was being changed
s = Xserver((3840, 2160)); s.shrink(); s2 = Xserver((1920, 1080)); s2.note = s.note; s2.restore()
assert s2.now == (3840, 2160)                       # steam_lean.py was killed: --restore finds the note
sys.stdout.write("steam_lean: 14 checks passed\n")
