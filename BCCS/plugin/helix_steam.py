#!/usr/bin/env python3
"""HelixSR in Steam games: helix_steam.py RELEASE games | on FOLDER | off FOLDER | fg FOLDER 0|2|3|4   (one JSON object on stdout)

RELEASE: an unpacked HelixSR release, as its author published it. Its own tools (setup/helixsr_bridge.py) find the games
and take HelixSR out again; nothing of the release is changed. Runs as the user, never as root: it writes in game folders.

HelixSR never forces itself on a game. It stands behind an upscaler the game already offers, and the player picks that
one in the game's own graphics settings:
  fsr     the game brings AMD's FSR 3.1 file: HelixSR's FSR 4 takes the place of that file. In the game: "AMD FSR".
  scaler  the game knows DLSS, XeSS or FSR 2 only: HelixSR Scaler goes next to the game's .exe and lets it offer DLSS,
          with HelixSR's FSR 4 behind it. In the game: "DLSS".
A game with none of them gives an upscaler nothing to work with (motion, depth, camera jitter): there is no way in.

fg: HelixSR's own frame generation (since 3.4.0), 2 to 4 frames out of one. It stands behind the game's DLSS Frame Generation, so
the game must have that (Streamline's sl.dlss_g.dll) and gets HelixSR Scaler whatever else it offers. The release's own tool cannot
do it: it names a file (HelixFG.dll) that 3.4.1 does not have, so OptiScaler.ini is set as the release's README says.
"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PICK = {"fsr": "AMD FSR", "scaler": "DLSS"}


def bridge(release, *args):
    p = subprocess.run([sys.executable, "-I", str(release / "setup/helixsr_bridge.py"), str(release), *args],
                       capture_output=True, text=True, timeout=600)
    try:
        r = json.loads(p.stdout.splitlines()[-1])
    except (ValueError, IndexError):
        raise RuntimeError(f"HelixSR's tool said nothing: {p.stderr.strip()[-200:]}")
    if not r.get("ok"):
        raise RuntimeError(r.get("error") or "HelixSR's tool failed")
    return r


def module(release):
    spec = importlib.util.spec_from_file_location("helixsr_bridge", release / "setup/helixsr_bridge.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FG = (0, 2, 3, 4)
FG_PROVIDER = "HelixSR-FG"


def has_dlssg(g):
    """The game brings DLSS Frame Generation (its own file, not the one in HelixSR Scaler's folder)."""
    folder = Path(g["folder"])
    return any(f.name.lower() == "sl.dlss_g.dll" and not {"optiscaler", "helixsr-scaler-backup"} & {p.lower() for p in f.relative_to(folder).parts}
               for f in folder.rglob("*.dll"))


def fg_state(b, g):
    """How many frames come out of one: 0 (off), 2, 3, 4."""
    try:
        text = (Path(g["exe_folder"]) / "OptiScaler.ini").read_text(errors="replace")
    except (OSError, TypeError):
        return 0
    if (b.ini_get_opti(text, "FrameGen", "FGInput") or "").lower() != "nvngxfg":
        return 0
    try:
        return int(b.ini_get_opti(text, "DLSSG", "OverrideInterpolationCount") or 1) + 1
    except ValueError:
        return 2


def fg_write(b, g, n):
    ini = Path(g["exe_folder"]) / "OptiScaler.ini"
    text = ini.read_bytes().decode("utf-8", errors="replace")
    for section, key, value in (("FrameGen", "FGInput", "nvngxfg" if n else "auto"), ("FrameGen", "FGNvngxReplacement", FG_PROVIDER),
                                ("DLSSG", "OverrideInterpolationCount", str(n - 1) if n else "auto")):
        text = b.opti_set(text, section, key, value)
    ini.write_bytes(text.encode("utf-8"))


def way(g):
    """The FSR file where there is one: nothing else in the game changes."""
    if "fsr" in g["ways"]:
        return "fsr"
    return "scaler" if g["inputs"] and g["exe_folder"] else None


def running(folder):
    """A process that was started out of the game's folder (Proton shows the Windows path: Z:\\home\\...)."""
    marks = (os.fsencode(folder) + b"/", os.fsencode(folder).replace(b"/", b"\\") + b"\\")
    for pid in filter(str.isdigit, os.listdir("/proc") if os.path.isdir("/proc") else ()):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                line = f.read()
        except OSError:
            continue
        if int(pid) != os.getpid() and b"helix_steam.py" not in line and any(m in line for m in marks):
            return True
    return False


def title(folder):
    """Steam's name of the game; HelixSR's tool knows its folder's only."""
    folder = Path(folder)
    for acf in folder.parent.parent.glob("appmanifest_*.acf"):
        try:
            values = dict(re.findall(r'"(name|installdir)"\s+"(.*)"', acf.read_text(errors="replace")))
        except OSError:
            continue
        if values.get("installdir") == folder.name and values.get("name"):
            return values["name"]
    return folder.name.replace("_", " ")


def games(release):
    b = module(release)
    new = {"fsr": bridge(release, "status")["version"], "scaler": scaler_version(b, release)}
    out = []
    for g in bridge(release, "games")["games"]:
        how = g["installed"] if g["installed"] in PICK else way(g)
        there = g["scaler_version"] if g["installed"] == "scaler" else g["version"]
        out.append({"folder": g["folder"], "name": title(g["folder"]), "has": g["inputs"], "way": how, "pick": PICK.get(how, ""),
                    "fg": fg_state(b, g) if g["installed"] == "scaler" else 0, "fg_can": bool(g["exe_folder"]) and "scaler" in g["ways"] and has_dlssg(g),
                    "on": bool(g["installed"]), "current": bool(g["installed"]) and there == new.get(how), "anticheat": g["anticheat"]})
    return sorted(out, key=lambda g: g["name"].lower())


def scaler_version(b, release):
    return ".".join(map(str, b.scaler_pkg_version(release / "helixsr-scaler") or ()))


def put_scaler(release, folder):
    """HelixSR Scaler as its README says to do by hand, with HelixSR's record of the files, so that its own tool can take
    it out. Without HLX DLSS: that network is made from NVIDIA's file, which nobody may pass on."""
    b = module(release)
    pkg, t = release / "helixsr-scaler", Path(folder)
    settings = None
    if b.scaler_record(t) is not None:   # an update: what the player set in its menu stays
        settings = (t / "OptiScaler.ini").read_bytes() if (t / "OptiScaler.ini").is_file() else None
        b.scaler_uninstall(t, quiet=True)
    if (t / "dxgi.dll").exists():
        raise RuntimeError("the game (or another mod) has its own dxgi.dll: this one has to be done by hand")
    files = b.scaler_package_files(pkg)
    record = ["# HelixSR Scaler, installed by BCCS", f"# version={scaler_version(b, release)}",
              "name=dxgi.dll"]
    try:
        for rel in files:
            to = "dxgi.dll" if rel == "OptiScaler.dll" else rel
            dst = t / to
            if dst.exists() or dst.is_symlink():   # the game's own: it comes back with the removal
                keep = t / b.SCALER_BACKUP / to
                keep.parent.mkdir(parents=True, exist_ok=True)
                os.replace(dst, keep)
            dst.parent.mkdir(parents=True, exist_ok=True)
            record.append(to)
            shutil.copyfile(pkg / rel, dst)
        ini = t / "OptiScaler.ini"
        text = ini.read_bytes().decode("utf-8", errors="replace")
        for section, key, value in (("Upscalers", "Dx12Upscaler", "ffx"), ("Upscalers", "Dx11Upscaler", "ffx_12"),
                                    ("Upscalers", "VulkanUpscaler", "HLX FSR 4"), ("Plugins", "LoadAsiPlugins", "true")):
            text = b.opti_set(text, section, key, value)
        ini.write_bytes(settings or text.encode("utf-8"))
    finally:   # also after a break: what is there can be taken out
        (t / b.SCALER_FILES).write_text("\n".join(record) + "\n")


def inodes(folder):
    return {str(f): f.stat().st_ino for f in Path(folder).rglob("*.dll") if f.is_file() and not f.is_symlink()}


def switch(release, folder, on, fg=None):
    """fg: None leaves frame generation as it is."""
    g = next((g for g in bridge(release, "games")["games"] if g["folder"] == folder), None)
    if g is None:
        raise RuntimeError("the game is not there any more")
    if running(folder):
        raise RuntimeError("close the game first")
    if not on:
        if g["installed"]:
            before = inodes(folder)
            bridge(release, "remove", "--game", folder)
            exe = next(Path(g["exe_folder"] or folder).glob("*.exe"), None)
            for f, inode in inodes(folder).items() if exe else ():   # the game's own files are back, without their mode
                if before.get(f) != inode:
                    os.chmod(f, exe.stat().st_mode & 0o777)
        return
    if g["anticheat"]:
        raise RuntimeError(f"the game has an anti-cheat ({', '.join(g['anticheat'])}): changed files can cost the account")
    b = module(release)
    was = fg_state(b, g) if g["installed"] == "scaler" else 0
    if fg and not (g["exe_folder"] and "scaler" in g["ways"] and has_dlssg(g)):
        raise RuntimeError("the game has no DLSS Frame Generation that HelixSR's could stand behind")
    how = "scaler" if (was if fg is None else fg) else way(g)
    if how is None:
        raise RuntimeError("the game has no DLSS, FSR or XeSS")
    if g["installed"] and g["installed"] != how:
        switch(release, folder, False)
    if how == "fsr":
        bridge(release, "install", "--game", folder, "--way", "fsr")
    else:
        try:
            if fg is None or g["installed"] != "scaler":
                put_scaler(release, g["exe_folder"])
            if fg is not None:
                fg_write(b, g, fg)
        except OSError:
            bridge(release, "remove", "--game", folder)
            raise


def main(argv):
    try:
        release, what = Path(argv[0]).resolve(), argv[1]
        if what in ("on", "off"):
            switch(release, argv[2], what == "on")
        elif what == "fg" and int(argv[3]) in FG:
            switch(release, argv[2], True, int(argv[3]))
        elif what != "games":
            raise RuntimeError(__doc__)
        print(json.dumps({"ok": True, "games": games(release)}))
    except Exception as e:
        print(json.dumps({"ok": False, "log": str(e) or type(e).__name__}))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
