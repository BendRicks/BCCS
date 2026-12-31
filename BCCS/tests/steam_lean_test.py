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
sys.stdout.write("steam_lean: 4 checks passed\n")
