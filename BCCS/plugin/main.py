# BCCS (BC-250 Console Station): PS5 and PS4 games from Steam's Game Mode. The PS5 half is KytyPS5-Native's own Decky
# plugin, taken from its release without a change (py_modules/kyty_plugin.py); this file adds the PS4 half: our layer
# (shadPS4 with BCPS' native renderer), the PS4 games folder and the settings of PS4 games; HelixSR for PS4 and Steam
# games; and a graphics driver with mesh shaders for Steam games. All come with the plugin (payload/): nothing is fetched
# from the network. The driver goes in when the user asks for it, the others by themselves.
import asyncio
import copy
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import zipfile

import decky

sys.path.insert(0, os.path.join(decky.DECKY_PLUGIN_DIR, "py_modules"))
import bccs_ps4game as ps4  # noqa: E402
import pad_layout  # noqa: E402
import kyty_plugin as kyty  # noqa: E402

NAME = "BCCS"
SHARE = os.path.join(kyty.HOME, ".local/share/BCCS")
PS4_DIR = os.path.join(SHARE, "ps4")
CONFIG = os.path.join(kyty.HOME, ".config/BCCS")
PAYLOAD = os.path.join(decky.DECKY_PLUGIN_DIR, "payload")
HELIX_DIR = os.path.join(SHARE, "helix")
HELIX_RELEASE = os.path.join(HELIX_DIR, "release")  # all of it, for Steam games (helix_steam.py)
HELIX_FILES = {"upscaler_vk.dll": "helixsr-scaler/OptiScaler/custom/HLX FSR 4/ffx_vk/amd_fidelityfx_upscaler_vk.dll",
               "LICENSE": "LICENSE", "README.md": "README.md"}
# The graphics driver (../driver): Steam starts with it, and so does every game; the console's own picture stays with SteamOS'.
DRIVER_DIR = os.path.join(SHARE, "driver")
DRIVER_SWITCH = os.path.join(CONFIG, "driver")  # "1" or "0"; guard.sh reads it before every start of Steam
DRIVER_UNIT = os.path.join(kyty.HOME, ".config/systemd/user/steam-launcher.service.d/bccs-driver.conf")
DRIVER_UNIT_TEXT = """# Written by the BCCS plugin: Steam's games get the graphics driver with mesh shaders. guard.sh decides at every start.
[Service]
ExecStartPre=-%h/.local/share/BCCS/driver/guard.sh
EnvironmentFile=-%t/bccs-driver.env
"""
STEAM_DIR = os.path.join(kyty.HOME, ".local/share/Steam")
BUNDLED = "bundled"  # stands for a download address: the archive that came with the plugin


def _payload(what):
    """{version, file, sha256} of an archive that came with the plugin, or with "url" of one to fetch when the player asks; {} without it."""
    try:
        with open(os.path.join(PAYLOAD, "manifest.json")) as f:
            entry = json.load(f)[what]
        return entry if entry.get("url") or os.path.exists(os.path.join(PAYLOAD, entry["file"])) else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _payload_file(what):
    entry = _payload(what)
    if not entry:
        raise RuntimeError(f"the plugin has no {what} archive")
    return _checked(os.path.join(PAYLOAD, entry["file"]), entry, "is damaged: install the plugin again")


def _checked(path, entry, wrong):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    if h.hexdigest() != entry["sha256"]:
        raise RuntimeError(f"{entry['file']} {wrong}")
    return path


# --- what the PS5 half asks of the outside, with our answers ------------------------------------------

_kyty_fetch_release, _kyty_get = kyty._fetch_release, kyty._get
_kyty_plugin_names, _kyty_game_running = kyty._plugin_names, kyty._game_running


def _fetch_release(channel):
    """The stable KytyPS5-Native is the one that came with BCCS: it has fixes the release does not have yet, and any other
    release would be offered as an update, an older one too. Nightly ones come from KytyPS5-Native. Never its plugin: BCCS is one."""
    entry = _payload("kyty")
    if entry and channel == "stable":
        return {"tag": entry["version"], "kyty_url": BUNDLED, "plugin_url": ""}
    return {**_kyty_fetch_release(channel), "plugin_url": ""}


def _get(url, path=None):
    entry = _payload("kyty")
    if path and entry and (url == BUNDLED or url.rsplit("/", 1)[-1] == entry["file"]):
        shutil.copyfile(_payload_file("kyty"), path)
        return None
    return _kyty_get(url, path)


def _plugin_names():
    return [n for n in _kyty_plugin_names() if n != NAME]


def _ps4_running():
    return subprocess.run(["pgrep", "-x", "shadPS4:Main"], capture_output=True).returncode == 0


kyty._fetch_release, kyty._get, kyty._plugin_names = _fetch_release, _get, _plugin_names
kyty._game_running = lambda: _kyty_game_running() or _ps4_running()


# --- where games are -----------------------------------------------------------------------------------


def _drives():
    """The external drives that are in: SteamOS puts them under /run/media."""
    try:
        with open("/proc/mounts") as f:
            points = [line.split()[1] for line in f]
    except OSError:
        return []
    points = [re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), p) for p in points]
    return sorted(p for p in points if p.startswith("/run/media/"))


def _loose_drives():
    """Partitions of external drives that nobody opened, as Game Mode leaves exFAT and NTFS ones."""
    code, out = kyty._run("lsblk", "-J", "-o", "PATH,FSTYPE,LABEL,UUID,TRAN,MOUNTPOINTS")
    try:
        disks = json.loads(out)["blockdevices"] if code == 0 else []
    except (ValueError, KeyError):
        disks = []
    out = []
    for disk in disks:
        if disk.get("tran") != "usb":
            continue
        for part in disk.get("children") or [disk]:
            if part.get("fstype") in ("exfat", "ntfs", "ext4", "btrfs") and part.get("uuid") and not any(part.get("mountpoints") or []):
                out.append({"path": part["path"], "fs": part["fstype"], "uuid": part["uuid"], "label": part.get("label") or part["uuid"]})
    return out


def _open_drive(drive):
    """Opens it for reading only: games need no more, and pulling the cable then costs nothing. "" or what went wrong."""
    base = os.path.join("/run/media", decky.DECKY_USER)
    name = re.sub(r"[/\x00-\x1f]", "_", drive["label"]).lstrip(".") or drive["uuid"]
    point = os.path.join(base, name)
    if os.path.lexists(point) and (os.path.islink(point) or os.path.ismount(point) or os.listdir(point)):
        point = os.path.join(base, re.sub(r"[^0-9A-Za-z-]", "_", drive["uuid"]))
    os.makedirs(point, exist_ok=True)
    uid, gid = kyty._ids()
    options = "ro,nosuid,nodev"
    if drive["fs"] in ("exfat", "ntfs"):
        options += f",uid={uid},gid={gid},fmask=0022,dmask=0022"
    code, out = kyty._run("mount", "-t", "ntfs3" if drive["fs"] == "ntfs" else drive["fs"], "-o", options, drive["path"], point)
    if code:
        os.rmdir(point)
    return "" if code == 0 else out or "mount failed"


def _open_known_drives():
    """A drive the user connected once opens by itself from then on."""
    known = [u for u in kyty._load().get("drives", []) if os.path.exists(f"/dev/disk/by-uuid/{u}")]
    if known:
        for drive in _loose_drives():
            if drive["uuid"] in known:
                _open_drive(drive)


def _places(kind):
    """The folders with games of a kind ("PS5", "PS4"): the user's, then Games, Games/PS5 or Games/PS4 of every external
    drive. A folder may hold both kinds: each half takes its own."""
    mine = _folders()[0 if kind == "PS5" else 1]
    out = [mine] + [os.path.join(d, *sub) for d in _drives() for sub in (("Games",), ("Games", kind))]
    seen, places = set(), []
    for p in out:
        real = os.path.realpath(p)
        if real not in seen and (p == mine or os.path.isdir(p)):
            seen.add(real)
            places.append(p)
    return places


LINKED = os.path.join(SHARE, "ps5-games")


def _linked(folder):
    """A PS5 dump in two halves: app0 as it was on the disc, and app0/decrypted with the files that can be run in place of
    the same ones above. Kyty wants one folder: it gets one of links, nothing is copied. The path, or None for others."""
    base = os.path.join(folder, "app0")
    top = os.path.join(base, "decrypted")
    try:
        with open(os.path.join(base, "sce_sys", "param.json"), "rb") as f:
            tid = json.load(f).get("titleId") or ""
        if not re.fullmatch(r"[A-Z]{4}[0-9]{5}", tid):
            return None
        if not os.path.isfile(os.path.join(top, "eboot.bin")):
            return base if os.path.isfile(os.path.join(base, "eboot.bin")) else None
        want = {}

        def lay(over, under, rel):
            """Links to whole folders as far as only one half has them."""
            names = {e.name for e in os.scandir(under)} if under else set()
            for e in os.scandir(over):
                there = os.path.join(under, e.name) if e.name in names else None
                if there and e.is_dir() and os.path.isdir(there):
                    lay(e.path, there, os.path.join(rel, e.name))
                else:
                    want[os.path.join(rel, e.name)] = e.path
                names.discard(e.name)
            for n in names:
                if os.path.join(under, n) != top:
                    want[os.path.join(rel, n)] = os.path.join(under, n)

        lay(top, base, "")
        out = os.path.join(LINKED, tid)
        have = {}
        for d, dirs, files in os.walk(out):
            for n in dirs + files:
                p = os.path.join(d, n)
                if os.path.islink(p):
                    have[os.path.relpath(p, out)] = os.readlink(p)
        if have != want:
            kyty._mkdir_user(LINKED)
            with tempfile.TemporaryDirectory(dir=LINKED) as tmp:
                new = os.path.join(tmp, tid)
                os.mkdir(new)
                for rel, target in want.items():
                    os.makedirs(os.path.dirname(os.path.join(new, rel)), exist_ok=True)
                    os.symlink(target, os.path.join(new, rel))
                kyty._chown(new)
                if os.path.lexists(out):
                    os.rename(out, os.path.join(tmp, "old"))
                os.rename(new, out)
        return out
    except (OSError, ValueError, AttributeError):
        return None


_kyty_scan, _kyty_size = kyty._scan, kyty._size


def _size(path):
    """A folder of links is as big as what they lead to."""
    if path.startswith(LINKED + "/"):
        param = os.path.realpath(os.path.join(path, "sce_sys", "param.json"))
        return _kyty_size(os.path.dirname(os.path.dirname(param)))
    return _kyty_size(path)


def _scan(folder):
    """Kyty asks for the games of one folder, the user's; it gets those of all."""
    if folder != _folders()[0]:
        return _kyty_scan(folder)
    games = []
    for place in _places("PS5"):
        games += _kyty_scan(place)
        try:
            names = sorted(os.listdir(place))
        except OSError:
            continue
        for name in names:
            whole = _linked(os.path.join(place, name))
            if whole:
                games += [g for g in _kyty_scan(os.path.dirname(whole)) if g["path"] == whole]
    return list({g["title_id"]: g for g in reversed(games)}.values())[::-1]


kyty._scan, kyty._size = _scan, _size


def _ps5_games():
    return bool(_scan(_folders()[0]))


# Kyty's root helper opens the GPU's registers and runs from every start of the console on. It is of use to PS5 games
# only, so it goes in with the first one.
_kyty_install_helper, _kyty_helper_missing = kyty._install_helper, kyty._helper_missing
kyty._install_helper = lambda: _kyty_install_helper() if _ps5_games() else (0, "")
kyty._helper_missing = lambda: _ps5_games() and _kyty_helper_missing()


# Kyty's settings file is read, changed and written by several threads at once (a shortcut is saved while add-ons are being
# looked for): one of the changes was lost, or the writing failed. A save now puts only its own changes into the file.
_settings_lock = threading.Lock()
_kyty_load, _kyty_save = kyty._load, kyty._save
_GONE = object()


class _Settings(dict):
    base = None  # as it was read


def _merge(base, mine, now):
    for k in base.keys() | mine.keys():
        was, new, there = base.get(k, _GONE), mine.get(k, _GONE), now.get(k, _GONE)
        if new is _GONE:
            now.pop(k, None)
        elif isinstance(new, dict) and isinstance(there, dict):
            _merge(was if isinstance(was, dict) else {}, new, there)
        elif new != was:
            now[k] = new


def _load():
    with _settings_lock:
        s = _Settings(_kyty_load())
    s.base = copy.deepcopy(dict(s))
    return s


def _save(s):
    with _settings_lock:
        if getattr(s, "base", None) is None:
            return _kyty_save(s)
        now = _kyty_load()
        _merge(s.base, s, now)
        _kyty_save(now)
    s.base = copy.deepcopy(dict(s))


kyty._load, kyty._save = _load, _save


def _keep_bccs():
    """Kyty's launcher turns Decky's plugins off while a PS5 game runs: not this one."""
    names = kyty._keep_read()
    if NAME not in names and "*" not in names:
        kyty._keep_write(names | {NAME})


# --- PS4 --------------------------------------------------------------------------------------------


def _ps4_installed():
    return os.access(os.path.join(PS4_DIR, "bin", "shadps4"), os.X_OK)


def _install_ps4():
    """Our layer from the plugin's archive; the folder is swapped at the end, so a break leaves the old one."""
    archive, version = _payload_file("ps4"), _payload("ps4")["version"]
    kyty._mkdir_user(SHARE)
    with tempfile.TemporaryDirectory(dir=SHARE) as tmp:
        new = os.path.join(tmp, "ps4")
        with tarfile.open(archive) as t:
            try:
                t.extractall(new, filter="data")
            except TypeError:
                t.extractall(new)
        with open(os.path.join(new, "VERSION"), "w") as f:
            f.write(version + "\n")
        kyty._chown(new)
        old = os.path.join(tmp, "old")
        if os.path.lexists(PS4_DIR):
            os.rename(PS4_DIR, old)
        os.rename(new, PS4_DIR)


def _folders():
    """The two games folders; unset ones are ~/Games/PS5 and ~/Games/PS4."""
    s = kyty._load()
    games = os.path.join(kyty.HOME, "Games")
    return s.get("games_dir") or os.path.join(games, "PS5"), s.get("ps4_dir") or os.path.join(games, "PS4")


def _folder_state(path):
    try:
        return "ok" if os.listdir(path) else "empty"
    except OSError:
        return "missing"


def _ps4_games():
    known = kyty._load().get("games", {})
    out = []
    seen = set()
    for g in (g for place in _places("PS4") for g in ps4.scan(place)):
        if g["title_id"] in seen:
            continue
        seen.add(g["title_id"])
        out.append({"appid": 0, "keep_steam": False, **known.get(g["title_id"], {}), **g, "platform": "PS4",
                    "size": kyty._size(g["path"]), "icon": os.path.join(g["path"], "sce_sys", "icon0.png"),
                    "runner": os.path.join(PS4_DIR, "run-ps4.sh"), "start_dir": PS4_DIR,
                    "addons": 0, "addons_on": 0, "patches_on": 0, **ps4.settings(CONFIG, g["title_id"])})
    return out


def _write_setting(tid, name, value):
    _write_user(os.path.join(CONFIG, "ps4", tid), ps4.settings_text({**ps4.settings(CONFIG, tid), name: value}))


STEAM_MODES = ("auto", "unload", "keep")
UPSCALE_PS5 = ("off", "fsr1")
FPS_PS5 = ("0", *map(str, range(30, 125, 5)))  # 0: no limit of ours


def _steam_mode(tid):
    try:
        with open(os.path.join(kyty.CONFIG_DIR, "steam", tid)) as f:
            value = f.read(16).strip()
    except OSError:
        return "auto"
    return value if value in STEAM_MODES else "auto"


def _fps_cap(tid):
    try:
        with open(os.path.join(kyty.CONFIG_DIR, "fps-cap", tid)) as f:
            value = f.read(16).strip()
    except OSError:
        return "0"
    return value if value in ps4.FPS else "0"


def _ps5_upscale(tid):
    try:
        with open(os.path.join(kyty.CONFIG_DIR, "upscale", tid)) as f:
            value = f.read(16).strip()
    except OSError:
        return "off"
    return value if value in UPSCALE_PS5 else "off"


def _write_user(path, text):
    kyty._mkdir_user(os.path.dirname(path))
    tmp = path + ".tmp"
    if os.path.lexists(tmp):
        os.remove(tmp)
    # Root writes in the user's folder: never through a link put there.
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644), "wb") as f:
        f.write(text if isinstance(text, bytes) else text.encode())
    os.replace(tmp, path)
    os.lchown(path, *kyty._ids())


def _install_helix():
    """HelixSR's release, whole and as it is, from its author's page or the plugin's archive; the PS4 layer's upscaler is a second name of its file."""
    entry = _payload("helix")
    archive, version = None if entry.get("url") else _payload_file("helix"), entry["version"]
    kyty._mkdir_user(SHARE)
    with tempfile.TemporaryDirectory(dir=SHARE) as tmp:
        if not archive:
            archive = os.path.join(tmp, "fetched.zip")
            kyty._get(entry["url"], archive)
            _checked(archive, entry, "did not arrive as its author published it: try again")
        new = os.path.join(tmp, "helix")
        with zipfile.ZipFile(archive) as z:
            z.extractall(os.path.join(tmp, "zip"))
        os.mkdir(new)
        release = os.path.join(new, "release")
        os.rename(os.path.join(tmp, "zip", f"HelixSR-{version}"), release)
        for name, member in HELIX_FILES.items():
            os.link(os.path.join(release, member), os.path.join(new, name))
        with open(os.path.join(new, "VERSION"), "w") as f:
            f.write(version + "\n")
        kyty._chown(new)
        if os.path.lexists(HELIX_DIR):
            os.rename(HELIX_DIR, os.path.join(tmp, "old"))
        os.rename(new, HELIX_DIR)


def _helix_steam(*args):
    """helix_steam.py as the user: it writes in the games' folders and runs HelixSR's own scripts."""
    if not os.path.isdir(HELIX_RELEASE):
        return {"ok": False, "log": "HelixSR is not installed yet"}
    cmd = ["env", "-i", f"HOME={kyty.HOME}", "PATH=/usr/bin:/bin", "LANG=C.UTF-8", SYSTEM_PYTHON, "-I",
           os.path.join(decky.DECKY_PLUGIN_DIR, "helix_steam.py"), HELIX_RELEASE, *args]
    if os.geteuid() == 0:
        cmd = ["runuser", "-u", kyty.USER, "--", *cmd]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    try:
        return json.loads(p.stdout.splitlines()[-1])
    except (ValueError, IndexError):
        decky.logger.error("helix_steam.py %s: %d %s", args, p.returncode, p.stderr[-500:])
        return {"ok": False, "log": p.stderr.strip()[-200:] or "failed"}


def _helix_steam_set(folder, on, fg=None):
    r = _helix_steam("on" if on else "off", folder) if fg is None else _helix_steam("fg", folder, str(fg))
    if r["ok"]:
        s = kyty._load()
        s["helix_steam"] = sorted({*s.get("helix_steam", []), folder} if on else {*s.get("helix_steam", [])} - {folder})
        kyty._save(s)
    return r


def _helix_steam_again():
    """A game's update puts its own file back, a new HelixSR wants to be in the games too."""
    want = kyty._load().get("helix_steam", [])
    r = _helix_steam("games") if want else {"ok": False}
    for g in r["games"] if r["ok"] else ():
        if g["folder"] in want and not g["current"]:
            decky.logger.info("HelixSR again in %s: %s", g["name"], _helix_steam("on", g["folder"]).get("log", "ok"))


def _install_driver():
    """The graphics driver from the plugin's archive, swapped in whole. A running game keeps the files it has open."""
    archive, version = _payload_file("driver"), _payload("driver")["version"]
    kyty._mkdir_user(SHARE)
    with tempfile.TemporaryDirectory(dir=SHARE) as tmp:
        new = os.path.join(tmp, "driver")
        with tarfile.open(archive) as t:
            try:
                t.extractall(new, filter="data")
            except TypeError:
                t.extractall(new)
        if kyty._read(os.path.join(new, "VERSION")) != version:
            raise RuntimeError("the driver's archive is not what it says")
        kyty._chown(new)
        if os.path.lexists(DRIVER_DIR):
            os.rename(DRIVER_DIR, os.path.join(tmp, "old"))
        os.rename(new, DRIVER_DIR)


def _pad_layouts():
    """The kinds of pads that have our layout; None: switched off. Put in again each time: Steam's updates clean that folder."""
    return pad_layout.install(STEAM_DIR, _write_user) if kyty._load().get("pad_layout") else None


def _run_dir():
    return f"/run/user/{kyty._ids()[0]}"


def _user_systemctl(*args):
    cmd = ["env", f"XDG_RUNTIME_DIR={_run_dir()}", "systemctl", "--user", *args]
    if os.geteuid() == 0:
        cmd = ["runuser", "-u", kyty.USER, "--", *cmd]
    return kyty._run(*cmd)


def _driver_unit(there=True):
    """The addition to Steam's unit: there or not."""
    try:
        with open(DRIVER_UNIT) as f:
            now = f.read()
    except OSError:
        now = None
    if now == (DRIVER_UNIT_TEXT if there else None):
        return
    if there:
        _write_user(DRIVER_UNIT, DRIVER_UNIT_TEXT)
    else:
        os.remove(DRIVER_UNIT)
    _user_systemctl("daemon-reload")


def _steam_game_running():
    return kyty._game_running() or kyty._run("pgrep", "-f", "SteamLaunch AppId=")[0] == 0


def _driver():
    installed = kyty._read(os.path.join(DRIVER_DIR, "VERSION"))
    on = bool(installed) and kyty._read(DRIVER_SWITCH) == "1"
    state = kyty._read(os.path.join(_run_dir(), "bccs-driver.state"))  # of Steam's last start, by guard.sh
    failed = f"error {installed} "
    return {"offered": _payload("driver").get("version", "") if kyty._ps5_apu() else "", "version": installed, "on": on,
            "active": state.startswith("on "), "error": state[len(failed):] if on and state.startswith(failed) else "",
            # what Steam runs with is not what is asked for
            "restart": state != f"on {installed}" if on else state.startswith("on ")}


def _helix():
    return {"installed": os.path.exists(os.path.join(HELIX_DIR, "upscaler_vk.dll")),
            "version": kyty._read(os.path.join(HELIX_DIR, "VERSION")), "offered": _payload("helix").get("version", ""),
            "fetch": bool(_payload("helix").get("url")), "running": _ps4_running()}


class Plugin(kyty.Plugin):
    _helper_asked = False

    async def _main(self):
        def first():
            s = kyty._load()
            for key, folder in zip(("games_dir", "ps4_dir"), _folders()):
                if not s.get(key):
                    if not os.path.isdir(folder):
                        kyty._mkdir_user(folder)
                    s[key] = folder
            kyty._save(s)
            if os.path.exists(kyty.KYTY_DIR):
                _keep_bccs()
        try:
            await asyncio.to_thread(first)
        except Exception:
            decky.logger.exception("folders")
        await super()._main()
        asyncio.get_event_loop().create_task(self._update_ps4())
        asyncio.get_event_loop().create_task(self._update_helix())
        asyncio.get_event_loop().create_task(self._update_kyty())
        asyncio.get_event_loop().create_task(self._update_driver())

    async def _uninstall(self):
        """Without the plugin nobody could switch the driver off. An update passes here too: _main puts it back."""
        try:
            await asyncio.to_thread(_driver_unit, False)
        except Exception:
            decky.logger.exception("graphics driver")
        try:
            await asyncio.to_thread(pad_layout.remove, STEAM_DIR)  # Steam takes its own layout where it finds none of ours
        except OSError:
            decky.logger.exception("the pad's layouts")

    async def _default_videos(self):
        """KytyPS5-Native fetches Sony's boot and exit videos by itself; here only when switched on in Display."""

    async def _update_ps4(self):
        """The layer that came with this plugin replaces another one, as soon as no game runs."""
        while True:
            want = _payload("ps4").get("version")
            if not want or (_ps4_installed() and kyty._read(os.path.join(PS4_DIR, "VERSION")) == want):
                return
            if not await asyncio.to_thread(kyty._game_running):
                r = await self.install_ps4()
                decky.logger.info("PS4 layer %s: %s", want, r)
                return
            await asyncio.sleep(60)

    async def _update_helix(self):
        """A HelixSR that came with this plugin goes in by itself: for Steam games, and as a choice for PS4 games. One to fetch waits for the player."""
        want = "" if _payload("helix").get("url") else _payload("helix").get("version")
        if want and not (kyty._read(os.path.join(HELIX_DIR, "VERSION")) == want and os.path.isdir(HELIX_RELEASE)):
            while await asyncio.to_thread(kyty._game_running):
                await asyncio.sleep(60)
            r = await self.install_helix()
            decky.logger.info("HelixSR %s: %s", want, r)
        try:
            await asyncio.to_thread(_helix_steam_again)
        except Exception:
            decky.logger.exception("HelixSR in Steam games")

    async def _update_driver(self):
        """Once the user has it, the driver that came with this plugin replaces another one."""
        have, want = kyty._read(os.path.join(DRIVER_DIR, "VERSION")), _payload("driver").get("version")
        if not have:
            return
        try:
            if want and want != have:
                while await asyncio.to_thread(_steam_game_running):
                    await asyncio.sleep(60)
                await asyncio.to_thread(_install_driver)
                decky.logger.info("graphics driver %s", want)
            await asyncio.to_thread(_driver_unit)
        except Exception:
            decky.logger.exception("graphics driver")

    async def _update_kyty(self):
        """The Kyty that came with this plugin, once: not over a newer one, a nightly, or one the user went back to."""
        want = _payload("kyty").get("version", "")
        have = kyty._read(os.path.join(kyty.KYTY_DIR, "VERSION"))
        def age(v):  # the date, and which of BCCS' own builds of that day; another build of the same day stays
            m = re.fullmatch(r"KytyPS5-Native-(\d{4}-\d\d-\d\d)(?:-bccs(\d+))?.*", v)
            return (m[1], int(m[2] or 10**6)) if m else ("", 0)
        if not want or (have and (kyty._load().get("kyty_bundled") == want or not have.startswith("KytyPS5-Native-")
                                  or age(have) >= age(want))):
            return
        while await asyncio.to_thread(kyty._game_running):
            await asyncio.sleep(60)
        r = await self.install_kyty(BUNDLED, want)
        decky.logger.info("Kyty %s: %s", want, r)
        if r["ok"]:
            s = kyty._load()
            s["kyty_bundled"] = want
            kyty._save(s)

    async def get_driver(self):
        return await asyncio.to_thread(_driver)

    async def install_driver(self):
        def work():
            if not kyty._ps5_apu():
                raise RuntimeError("this driver is for the BC-250 only")
            if _steam_game_running():
                raise RuntimeError("close the game first")
            _install_driver()
            _write_user(DRIVER_SWITCH, "1\n")
            _driver_unit()
        try:
            await asyncio.to_thread(work)
            return {"ok": True, "log": ""}
        except Exception as e:
            decky.logger.exception("graphics driver")
            return {"ok": False, "log": str(e)}

    async def set_driver(self, on):
        try:
            await asyncio.to_thread(_write_user, DRIVER_SWITCH, f"{int(bool(on))}\n")
            return {"ok": True}
        except OSError as e:
            decky.logger.exception("the graphics driver's switch")
            return {"ok": False, "log": str(e)}

    async def restart_steam(self):
        """Steam's own restart keeps its variables: the whole unit has to start anew."""
        if await asyncio.to_thread(_steam_game_running):
            return {"ok": False, "log": "close the game first"}
        code, out = await asyncio.to_thread(_user_systemctl, "--no-block", "restart", "steam-launcher.service")
        return {"ok": code == 0, "log": out}

    async def get_steam_games(self):
        return await asyncio.to_thread(_helix_steam, "games")

    async def set_steam_fg(self, folder, frames):
        """HelixSR's frame generation in a Steam game: 0 (off), 2, 3, 4 frames out of one."""
        try:
            return await asyncio.to_thread(_helix_steam_set, folder, True, int(frames))
        except Exception as e:
            decky.logger.exception("frame generation in a Steam game")
            return {"ok": False, "log": str(e)}

    async def set_steam_helix(self, folder, on):
        try:
            return await asyncio.to_thread(_helix_steam_set, folder, bool(on))
        except Exception as e:
            decky.logger.exception("HelixSR in a Steam game")
            return {"ok": False, "log": str(e)}

    async def install_ps4(self):
        if await asyncio.to_thread(kyty._game_running):
            return {"ok": False, "log": "a game is running"}
        try:
            await asyncio.to_thread(_install_ps4)
            return {"ok": True, "log": ""}
        except Exception as e:
            decky.logger.exception("PS4 layer")
            return {"ok": False, "log": str(e)}

    async def get_helix(self):
        return await asyncio.to_thread(_helix)

    async def install_helix(self):
        try:
            await asyncio.to_thread(_install_helix)
            return {"ok": True, "log": ""}
        except Exception as e:
            decky.logger.exception("HelixSR")
            return {"ok": False, "log": str(e)}

    async def install_kyty(self, url, tag):
        r = await super().install_kyty(url, tag)
        try:
            await asyncio.to_thread(_keep_bccs)
        except OSError:
            decky.logger.exception("keep-plugins file")
        return r

    async def set_plugin_keep(self, name, keep):
        r = await super().set_plugin_keep(name, keep)
        await asyncio.to_thread(_keep_bccs)
        return r

    async def install_plugin(self, url, tag):
        return {"ok": False, "log": "BCCS is updated from its own zip"}

    async def get_state(self):
        try:
            await asyncio.to_thread(_open_known_drives)
        except OSError:
            decky.logger.exception("drives")
        state = await super().get_state()
        games = await asyncio.to_thread(_ps4_games)
        folder = _folders()[1]
        mine = {g["title_id"] for g in games}
        for g in state["games"]:
            g["platform"] = "PS5"
        if state["games"] and not Plugin._helper_asked:
            Plugin._helper_asked = True
            asyncio.get_event_loop().create_task(self._repair_helper())
        state["games"] += games
        state["gone"] = {k: v for k, v in state["gone"].items() if k not in mine}
        state.update({
            "pad_layout": await asyncio.to_thread(_pad_layouts),
            "ps4_dir": folder,
            "ps4_dir_state": _folder_state(folder),
            "ps4_installed": _ps4_installed(),
            "ps4_version": kyty._read(os.path.join(PS4_DIR, "VERSION")),
            "ps4_payload": _payload("ps4").get("version", ""),
            "kyty_plugin": "KytyPS5-Native" in _kyty_plugin_names() or os.path.isdir(
                os.path.join(os.path.dirname(decky.DECKY_PLUGIN_DIR), "KytyPS5-Native")),
        })
        return state

    async def get_drives(self):
        """The external drives, for the row with the button."""
        def look():
            open_ = [{"label": os.path.basename(d), "games": os.path.isdir(os.path.join(d, "Games"))} for d in _drives()]
            return {"open": open_, "loose": [d["label"] for d in _loose_drives()]}
        return await asyncio.to_thread(look)

    async def connect_drives(self):
        def work():
            errors, s = [], kyty._load()
            for drive in _loose_drives():
                wrong = _open_drive(drive)
                if wrong:
                    errors.append(f"{drive['label']}: {wrong}")
                elif drive["uuid"] not in s.setdefault("drives", []):
                    s["drives"].append(drive["uuid"])
            kyty._save(s)
            return {"ok": not errors, "log": "; ".join(errors)}
        try:
            return await asyncio.to_thread(work)
        except OSError as e:
            decky.logger.exception("drives")
            return {"ok": False, "log": str(e)}

    async def set_ps4_dir(self, path):
        s = kyty._load()
        s["ps4_dir"] = path
        kyty._save(s)

    async def _ps4_game(self, title_id):
        games = await asyncio.to_thread(_ps4_games)
        return next((g for g in games if g["title_id"] == title_id), None)

    async def get_game(self, title_id):
        g = await self._ps4_game(title_id)
        if g is None:
            g = await super().get_game(title_id)
            return g and {**g, "platform": "PS5", "fps_cap": await asyncio.to_thread(_fps_cap, title_id),
                         "upscale": await asyncio.to_thread(_ps5_upscale, title_id),
                         "steam": await asyncio.to_thread(_steam_mode, title_id)}
        return {**g, "patches": 0, "addons": [], "addons_known": True, "game_running": kyty._game_running(),
                "helix": os.path.exists(os.path.join(HELIX_DIR, "upscaler_vk.dll")),
                "makes_frames": os.path.exists(os.path.join(HELIX_DIR, "release", "helixsr-scaler/OptiScaler/amd_fidelityfx_vk.dll")),
                "rate": await asyncio.to_thread(ps4.rate, SHARE, g["path"], title_id),
                "rows": await asyncio.to_thread(ps4.screen_rows)}

    async def get_patches(self, title_id, again=False):
        if await self._ps4_game(title_id):
            return {"state": "none", "version": "", "file": "", "credits": [], "mods": [], "others": [], "error": ""}
        return await super().get_patches(title_id, again)

    async def set_fps_cap(self, title_id, value):
        """A PS5 game's limit of frames per second; kytyps5-run.sh hands it to Kyty (kyty/0011)."""
        if not re.fullmatch(r"[A-Z]{4}[0-9]{5}", title_id) or value not in FPS_PS5:
            return {"ok": False, "log": "unknown setting"}
        try:
            await asyncio.to_thread(_write_user, os.path.join(kyty.CONFIG_DIR, "fps-cap", title_id), value + "\n")
        except OSError as e:
            decky.logger.exception("frame limit of a PS5 game")
            return {"ok": False, "log": str(e)}
        return {"ok": True}

    async def set_ps5_upscale(self, title_id, value):
        """How a PS5 game's picture is enlarged to the screen (kytyps5-run.sh reads it)."""
        if not re.fullmatch(r"[A-Z]{4}[0-9]{5}", title_id) or value not in UPSCALE_PS5:
            return {"ok": False, "log": "unknown setting"}
        try:
            await asyncio.to_thread(_write_user, os.path.join(kyty.CONFIG_DIR, "upscale", title_id), value + "\n")
        except OSError as e:
            decky.logger.exception("upscaler of a PS5 game")
            return {"ok": False, "log": str(e)}
        return {"ok": True}

    async def set_steam_mode(self, title_id, value):
        """What becomes of Steam while a PS5 game runs (kytyps5-run.sh reads it)."""
        if not re.fullmatch(r"[A-Z]{4}[0-9]{5}", title_id) or value not in STEAM_MODES:
            return {"ok": False, "log": "unknown setting"}
        try:
            await asyncio.to_thread(_write_user, os.path.join(kyty.CONFIG_DIR, "steam", title_id), value + "\n")
        except OSError as e:
            decky.logger.exception("Steam during a PS5 game")
            return {"ok": False, "log": str(e)}
        return {"ok": True}

    async def set_ps4_setting(self, title_id, name, value):
        allowed = {"fps": ps4.FPS, "hdr": ps4.HDR, "steam": ps4.STEAM, "upscale": ps4.UPSCALE, "out": ps4.OUT, "frames": ps4.FRAMES,
                   "lang": ("steam", *ps4.LANG)}
        if not ps4.TITLE_ID.match(title_id) or value not in allowed.get(name, ()):
            return {"ok": False, "log": "unknown setting"}
        try:
            await asyncio.to_thread(_write_setting, title_id, name, value)
        except OSError as e:
            decky.logger.exception("settings of a PS4 game")
            return {"ok": False, "log": str(e)}
        return {"ok": True}

    async def get_pad(self, title_id):
        """Which button of the pad in hand is which of the console's, in the layout Steam has for this game."""
        g = await self._ps4_game(title_id)
        return await asyncio.to_thread(pad_layout.in_use, STEAM_DIR, f"{g['name']} (PS4)") if g else {}

    async def set_pad_layout(self, on):
        """The layout with the console's names of the buttons, for all PS4 games."""
        def work():
            s = kyty._load()
            s["pad_layout"] = bool(on)
            kyty._save(s)
            if on:
                kinds = _pad_layouts()
                if not kinds:
                    s["pad_layout"] = False
                    kyty._save(s)
                    return {"ok": False, "log": "Steam's own layouts were not found", "kinds": None}
                return {"ok": True, "kinds": kinds}
            pad_layout.remove(STEAM_DIR)
            return {"ok": True, "kinds": None}
        try:
            return await asyncio.to_thread(work)
        except OSError as e:
            decky.logger.exception("the pad's layouts")
            return {"ok": False, "log": str(e), "kinds": None}

    async def get_art(self, path):
        if not await asyncio.to_thread(ps4.info, path):
            return await super().get_art(path)

        def work():
            def b64(*names):
                data = next(filter(None, (kyty._sce_sys(path, n) for n in names)), b"")
                return base64.b64encode(data).decode()
            return {"icon": b64("icon0.png"), "pic": b64("pic1.png", "pic0.png")}
        return await asyncio.to_thread(work)
