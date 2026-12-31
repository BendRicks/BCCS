#!/usr/bin/env python3
"""HelixSR and its frame generation in Steam games, with the real release and made-up games: helix_fg_test.py HelixSR-3.4.1.zip"""
import json, os, subprocess, sys, tempfile, zipfile
from pathlib import Path

here, checks = Path(__file__).resolve().parent, 0


def ok(what, cond):
    global checks
    checks += 1
    if not cond:
        sys.exit(f"FAIL {what}")


with tempfile.TemporaryDirectory() as tmp:
    zipfile.ZipFile(sys.argv[1]).extractall(tmp)
    release, home = next(Path(tmp).glob("HelixSR-*")), Path(tmp) / "home"
    lib = home / ".local/share/Steam/steamapps"
    (lib / "common").mkdir(parents=True)
    (home / ".steam").mkdir(); (home / ".steam/steam").symlink_to(home / ".local/share/Steam"); (home / ".steam/root").symlink_to(home / ".local/share/Steam")
    (lib / "libraryfolders.vdf").write_text(f'"libraryfolders"\n{{\n "0"\n {{\n  "path" "{home}/.local/share/Steam"\n }}\n}}\n')
    for n, (name, files) in enumerate({"Both": ("amd_fidelityfx_dx12.dll", "amd_fidelityfx_upscaler_dx12.dll", "nvngx_dlss.dll", "sl.interposer.dll", "sl.dlss_g.dll"), "Dlss": ("nvngx_dlss.dll", "sl.dlss_g.dll"), "Plain": ("nvngx_dlss.dll",)}.items()):
        (lib / f"appmanifest_{n + 10}.acf").write_text(f'"AppState"\n{{\n "appid" "{n + 10}"\n "name" "{name}"\n "installdir" "{name}"\n}}\n')
        (lib / "common" / name).mkdir()
        (lib / "common" / name / "game.exe").write_bytes(b"MZ" + bytes(3 << 20))
        for f in files:
            (lib / "common" / name / f).write_bytes(b"MZ" + f.encode())

    def run(*args):
        p = subprocess.run([sys.executable, "-I", str(here / "../plugin/helix_steam.py"), str(release), *map(str, args)],
                           env={"HOME": str(home), "PATH": os.environ["PATH"]}, capture_output=True, text=True)
        r = json.loads(p.stdout.splitlines()[-1])
        return r, {g["name"]: g for g in r.get("games", ())}

    def files(name):
        return {str(f.relative_to(lib / "common" / name)): f.read_bytes() for f in (lib / "common" / name).rglob("*") if f.is_file()}

    def ini(name, key, section="FrameGen"):
        text = (lib / "common" / name / "OptiScaler.ini").read_text()
        return [line for line in text.split(f"\n[{section}]\n")[1].split("\n[")[0].splitlines() if line.startswith(key + "=")]

    r, g = run("games")
    ok(f"the games are found {r}", set(g) == {"Both", "Dlss", "Plain"})
    ok("offered only with DLSS Frame Generation", [g[n]["fg_can"] for n in ("Both", "Dlss", "Plain")] == [True, True, False] and not any(x["fg"] or x["on"] for x in g.values()))
    before = {n: files(n) for n in g}
    r, g = run("fg", g["Dlss"]["folder"], 2)
    ok(f"2x {r.get('log')}", r["ok"] and g["Dlss"]["on"] and g["Dlss"]["fg"] == 2 and g["Dlss"]["way"] == "scaler")
    ok("as the release's README says", ini("Dlss", "FGInput") == ["FGInput=nvngxfg"] and ini("Dlss", "FGNvngxReplacement") == ["FGNvngxReplacement=HelixSR-FG"] and ini("Dlss", "OverrideInterpolationCount", "DLSSG") == ["OverrideInterpolationCount=1"])
    ok("the file it names is there", (lib / "common/Dlss/OptiScaler/custom/HelixSR-FG/dlssg/nvngx_dlssg.dll").is_file())
    r, g = run("fg", g["Dlss"]["folder"], 4)
    ok("4x", r["ok"] and g["Dlss"]["fg"] == 4)
    r, g = run("on", g["Dlss"]["folder"])
    ok("put in again after an update: frame generation stays", r["ok"] and g["Dlss"]["fg"] == 4 and g["Dlss"]["current"])
    r, g = run("fg", g["Dlss"]["folder"], 0)
    ok("off, HelixSR stays", r["ok"] and g["Dlss"]["on"] and g["Dlss"]["fg"] == 0 and ini("Dlss", "FGInput") == ["FGInput=auto"])
    r, g = run("off", g["Dlss"]["folder"])
    ok("out: the game's own files, nothing else", r["ok"] and not g["Dlss"]["on"] and files("Dlss") == before["Dlss"])
    how = g["Both"]["way"]
    r, g = run("on", g["Both"]["folder"])
    ok(f"a game with both, first way {how}: {r.get('log')}", r["ok"] and g["Both"]["on"] and g["Both"]["way"] == how)
    r, g = run("fg", g["Both"]["folder"], 2)
    ok(f"frame generation brings the scaler {r.get('log')}", r["ok"] and g["Both"]["fg"] == 2 and g["Both"]["way"] == "scaler")
    r, g = run("fg", g["Both"]["folder"], 0)
    ok("and without it the first way is back", r["ok"] and g["Both"]["on"] and g["Both"]["way"] == how and g["Both"]["fg"] == 0)
    r, g = run("off", g["Both"]["folder"])
    ok("all out again", r["ok"] and files("Both") == before["Both"])
    r, _ = run("fg", g["Plain"]["folder"], 2)
    ok("refused without it", not r["ok"] and "Frame Generation" in r["log"] and files("Plain") == before["Plain"])
    ok("refused: a number it does not know", not run("fg", g["Dlss"]["folder"], 7)[0]["ok"])
print(f"HelixSR's frame generation: {checks} checks passed")
