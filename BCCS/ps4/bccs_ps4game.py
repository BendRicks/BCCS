#!/usr/bin/env python3
"""PS4 games for BCCS: finding them, their settings, and what a start needs. Used by the Decky plugin (as the module
bccs_ps4game) and by run-ps4.sh (as a program). Only the standard library: Decky's Python has nothing else.

  bccs_ps4game.py prepare GAME SHARE CONFIG RUNTIME    makes ready one start; prints NAME=value lines for run-ps4.sh
"""
import glob
import json
import os
import re
import shutil
import struct
import sys
import tarfile
import time

FPS = ("own", *map(str, range(30, 65, 5)))  # own: as the game has it. The layer moves the game's limit there if it can
STEAM = ("lean", "full", "unload")  # lean: Steam's memory is squeezed while the game runs (steam_lean.py); unload: it is stopped (steam_away.sh)
UPSCALE = ("off", "on", "helix")  # the finished picture brought to a 4K screen: stretched, FSR 1 (../proto/screen), or HelixSR where
# it is installed and the game lets the layer see how its picture moves (../proto/helix; FSR 1 until then)
OUT = ("auto", "2160", "1800", "1440")  # rows the upscaler makes. auto: FSR 1 the screen's, HelixSR 1800 and less where the GPU cannot keep up
FRAMES = {"off": "", "25": "45", "33": "40", "50": "30"}  # so much of 60 pictures a second is made between the game's own (../proto/helix/fg.c): what the game then draws
# The console's language: Steam's name for it -> the console's number (what sceSystemServiceParamGetInt answers). steam: as Steam's own.
# A game that does not have it takes another one by itself, as on the console.
LANG = {"english": 1, "russian": 8, "ukrainian": 30, "polish": 16, "german": 4, "french": 2, "italian": 5, "spanish": 3, "latam": 20,
        "portuguese": 7, "brazilian": 17, "dutch": 6, "czech": 23, "hungarian": 24, "romanian": 26, "greek": 25, "turkish": 19,
        "swedish": 13, "danish": 14, "norwegian": 15, "finnish": 12, "arabic": 21, "japanese": 0, "koreana": 9, "schinese": 11,
        "tchinese": 10, "thai": 27, "vietnamese": 28, "indonesian": 29}
HDR = ("off", "keep")  # off: the TV leaves HDR while the game runs (run-ps4.sh says why)
# shadPS4 lays these folders over the game next to them; they are no games.
OVERLAYS = ("-UPDATE", "-patch", "-mods")
TITLE_ID = re.compile(r"\A[A-Z]{4}[0-9]{5}\Z")
KEEP_SAVES = 10


def read_sfo(path):
    """param.sfo as a dict; {} for anything that is not one."""
    try:
        with open(path, "rb") as f:
            data = f.read(1 << 20)
        magic, _, keys, values, count = struct.unpack_from("<4sIIII", data)
        if magic != b"\0PSF" or count > 1000:
            return {}
        out = {}
        for i in range(count):
            key_at, kind, length, _, value_at = struct.unpack_from("<HHIII", data, 20 + 16 * i)
            key_at += keys
            key = data[key_at:data.index(b"\0", key_at)].decode()
            value = data[values + value_at:values + value_at + length]
            out[key] = struct.unpack("<I", value)[0] if kind == 0x0404 else value.split(b"\0")[0].decode("utf-8", "replace")
        return out
    except (OSError, ValueError, struct.error):
        return {}


def info(folder):
    """{title_id, name, version} of a PS4 game's folder, or None when it is none."""
    folder = folder.rstrip("/")
    if folder.endswith(OVERLAYS) or not os.path.isfile(os.path.join(folder, "eboot.bin")):
        return None
    sfo = read_sfo(os.path.join(folder, "sce_sys", "param.sfo"))
    tid = str(sfo.get("TITLE_ID", ""))
    if not TITLE_ID.match(tid):
        return None
    for overlay in OVERLAYS[:2]:  # an update next to the game has the newer version
        newer = read_sfo(os.path.join(folder + overlay, "sce_sys", "param.sfo"))
        if newer.get("TITLE_ID") == tid:
            sfo["APP_VER"] = newer.get("APP_VER", sfo.get("APP_VER"))
            break
    name = re.sub(r"\s+", " ", re.sub(r"[®™©]", "", str(sfo.get("TITLE", "")))).strip()
    return {"title_id": tid, "name": name or tid, "version": str(sfo.get("APP_VER", ""))}


def scan(folder):
    """The PS4 games right inside the folder."""
    out, seen = [], set()
    try:
        entries = sorted(os.listdir(folder))
    except OSError:
        return out
    for e in entries:
        path = os.path.join(folder, e)
        g = None if e.startswith(".") else info(path)
        if g and g["title_id"] not in seen:
            seen.add(g["title_id"])
            out.append({**g, "path": path})
    return out


def settings(config, tid):
    """The game's settings, from CONFIG/ps4/<title id> (NAME=value lines); what is missing or wrong is the default."""
    got = {}
    try:
        with open(os.path.join(config, "ps4", tid)) as f:
            got = dict(line.strip().split("=", 1) for line in f if "=" in line)
    except OSError:
        pass
    fps = got.get("fps")
    if "own" in got and fps not in FPS[1:-1]:  # up to BCCS 1.12 the game's own limit had a setting of its own
        fps = "60" if got["own"] == "lift" else "own"
    out = {"fps": fps if fps in FPS else "own"}
    for name, known in (("hdr", HDR), ("steam", STEAM), ("upscale", UPSCALE), ("out", OUT), ("frames", tuple(FRAMES)),
                        ("lang", ("steam", *LANG))):
        out[name] = got.get(name) if got.get(name) in known else known[0]
    return out


def settings_text(values):
    return "".join(f"{k}={values[k]}\n" for k in ("fps", "hdr", "steam", "upscale", "out", "frames", "lang"))


def mods(game):
    """The folder of the player's changes beside the game (its files are laid over the game's), or None."""
    folder = game.rstrip("/") + "-mods"
    try:
        return folder if os.listdir(folder) else None
    except OSError:
        return None


def patch_file(game):
    """A patch in shadPS4's format among the player's changes: the first *.xml with a <Patch>. Those with isEnabled="true" work."""
    folder = mods(game)
    for name in sorted(os.listdir(folder)) if folder else ():
        path = os.path.join(folder, name)
        if name.lower().endswith(".xml") and os.path.isfile(path):
            with open(path, "rb") as f:
                if re.search(rb"<Patch\b", f.read(16 << 20)):
                    return path
    return ""


def rate_file(share, game, tid):
    """Where the layer writes down at what rate the game runs by itself (bcps_rate.h); a changed game is another one."""
    return os.path.join(share, "ps4-games", tid + ("+mods" if mods(game) else ""))


def rate(share, game, tid):
    """{own, held, mods}: the game's own frames per second (0: not known yet), whether nothing but a mod can raise that."""
    try:
        with open(rate_file(share, game, tid)) as f:
            got = {k: int(v) for k, v in re.findall(r"^(asks|holds)=(\d{1,3})$", f.read(4096), re.M)}
    except OSError:
        got = {}
    changed = mods(game) is not None
    return {"own": min(got.get("asks", 60), got.get("holds", 60)) if got else 0, "held": got.get("holds") == 30 and not changed, "mods": changed}


def screen_rows():
    """The height of the largest picture the connected screen takes; 0 when nobody says."""
    most = 0
    for status in glob.glob("/sys/class/drm/card*-*/status"):
        try:
            if open(status).read().strip() == "connected":
                modes = open(os.path.join(os.path.dirname(status), "modes")).read()
                most = max([most, *(int(h) for h in re.findall(r"^\d+x(\d+)", modes, re.M))])
        except OSError:
            pass
    return most


# --- one start --------------------------------------------------------------------------------------


def _copy_newer(src, dst):
    for root, dirs, files in os.walk(src):
        rel = os.path.relpath(root, src)
        if rel == ".":
            dirs[:] = [d for d in dirs if d not in ("shader", "log", "screenshots", "captures", "home", "cache", "temp")]
        here = os.path.normpath(os.path.join(dst, rel))
        os.makedirs(here, exist_ok=True)
        for name in files:
            a, b = os.path.join(root, name), os.path.join(here, name)
            if not os.path.exists(b) or os.stat(a).st_mtime > os.stat(b).st_mtime:
                shutil.copy2(a, b)


def _user_folder(share, normal):
    """shadPS4's own folder for BCCS: its settings follow the normal shadPS4's, its saves are the same ones."""
    user = os.path.join(share, "ps4-data", "user")
    os.makedirs(user, exist_ok=True)
    # Without its users' folders shadPS4 first asks, in a window of its own, whether to move old saves here.
    if not os.path.isdir(os.path.join(normal, "home", "1000")):
        for uid in range(1000, 1004):
            for d in ("savedata", "trophy", "inputs"):
                os.makedirs(os.path.join(normal, "home", str(uid), d), exist_ok=True)
    _copy_newer(normal, user)
    home = os.path.join(user, "home")
    if not os.path.lexists(home):
        os.symlink(os.path.join(normal, "home"), home)
    return user


def steam_language(home=None):
    """The language of Steam's own interface, by Steam's name for it (HKCU/Software/Valve/Steam/language in its registry)."""
    path = []
    last = ""
    try:
        with open(os.path.join(home or os.path.expanduser("~"), ".steam", "registry.vdf"), errors="replace") as f:
            for line in f:
                words = re.findall(r'"([^"]*)"', line)
                if line.strip() == "{":
                    path.append(last)
                elif line.strip() == "}":
                    path = path[:-1]
                elif len(words) == 1:
                    last = words[0]
                elif len(words) == 2 and words[0] == "language" and path[-2:] == ["Valve", "Steam"]:
                    return words[1] if words[1] in LANG else "english"
    except OSError:
        pass
    return "english"


def _write_config(user, normal, lang):
    c = {}
    for path in (os.path.join(normal, "config.json"), os.path.join(user, "config.json")):
        try:
            with open(path) as f:
                c = json.load(f)
            break
        except (OSError, ValueError):
            continue
    general = c.setdefault("General", {})
    general["console_language"] = LANG[lang]
    general["show_fps_counter"] = bool(os.environ.get("BCCS_COUNTER"))  # SteamOS has one, a switch in its own menu
    gpu = c.setdefault("GPU", {})
    gpu["dump_shaders"] = False
    # BCPS writes what the GPU made back to the game itself.
    gpu["readbacks_mode"] = 1
    gpu["copy_gpu_buffers"] = True   # the game reuses its command buffers while they are read
    gpu["vblank_frequency"] = 60
    # Only what went wrong: a game that asks for something every frame otherwise has its own thread write a line each time,
    # and the 64 MB of the log are full in ten minutes. A filter of the user's own stays.
    log = c.setdefault("Log", {})
    if not log.get("filter"):
        log["filter"] = "*:warning"
    tmp = os.path.join(user, "config.json.tmp")
    with open(tmp, "w") as f:
        json.dump(c, f, indent=4)
    os.replace(tmp, os.path.join(user, "config.json"))


def _saves_state(home):
    """Name, size and time of every file, as a copy's own listing has them."""
    state = set()
    for folder, _, files in os.walk(home):
        for f in files:
            path = os.path.join(folder, f)
            st = os.lstat(path)
            state.add((os.path.join("home", os.path.relpath(path, home)), st.st_size, int(st.st_mtime)))
    return state


def _keep_saves(share, normal):
    """A copy of the saves before every start; the last KEEP_SAVES different ones stay."""
    folder = os.path.join(share, "ps4-saves")
    os.makedirs(folder, exist_ok=True)
    home = os.path.join(normal, "home")
    if not os.listdir(home):
        return
    mine = sorted(f for f in os.listdir(folder) if re.fullmatch(r"saves-\d{8}-\d{6}\.tgz", f))
    if mine: # nothing saved since the last copy: another one would only push an older one out
        try:
            with tarfile.open(os.path.join(folder, mine[-1])) as t:
                if {(m.name, m.size, int(m.mtime)) for m in t if not m.isdir()} == _saves_state(home):
                    return
        except (OSError, tarfile.TarError, EOFError):
            pass # a damaged copy is not one
    path = os.path.join(folder, time.strftime("saves-%Y%m%d-%H%M%S.tgz"))
    with tarfile.open(path + ".part", "w:gz", compresslevel=1) as t:
        t.add(home, "home")
    os.replace(path + ".part", path)
    for old in (mine + [os.path.basename(path)])[:-KEEP_SAVES]:
        if old != os.path.basename(path):
            os.remove(os.path.join(folder, old))


def prepare(game, share, config, runtime):
    g = info(game)
    if g is None:
        sys.exit(f"{game}: not a PS4 game (no eboot.bin or sce_sys/param.sfo)")
    normal = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "shadPS4")
    s = settings(config, g["title_id"])
    user = _user_folder(share, normal)
    fps = FRAMES[s["frames"]] or s["fps"]
    cap = fps if fps not in ("own", "60") else ""  # by the emulated display, which shows a frame later: works with every game
    lang = steam_language() if s["lang"] == "steam" else s["lang"]
    _write_config(user, normal, lang)
    seen = rate_file(share, game, g["title_id"])
    os.makedirs(os.path.dirname(seen), exist_ok=True)
    _keep_saves(share, normal)
    lift = int(fps not in ("own", "30"))
    print(f"TITLE={g['title_id']}\nLIMIT={fps}\nPATCH={patch_file(game)}\nCAP={cap}\nHDR={s['hdr']}\nSTEAM={s['steam']}\nLIFT={lift}\n"
          f"UPSCALE={s['upscale']}\nOUT={s['out']}\nFRAMES={s['frames']}\nLANG={lang}\nRATE={seen}")


if __name__ == "__main__":
    if len(sys.argv) != 6 or sys.argv[1] != "prepare":
        sys.exit(__doc__)
    prepare(*sys.argv[2:])
