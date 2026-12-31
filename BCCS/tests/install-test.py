#!/usr/bin/env python3
"""On the board: the finished zip put in as Decky would, but in a home of its own and without root.
The network is cut off: everything has to come out of the zip by itself.
  install-test.py BCCS-1.0.0.zip FOLDER     FOLDER: new; the plugin goes to FOLDER/plugins, everything it installs to FOLDER/home
Then both halves, HelixSR and the graphics driver are there to be started. The root helper of KytyPS5-Native, the kernel and Steam are not touched."""
import asyncio, json, os, pwd, subprocess, sys, time, types, zipfile

archive, root = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.makedirs(f"{root}/home")
with zipfile.ZipFile(archive) as z:
    z.extractall(f"{root}/plugins")
plug = f"{root}/plugins/BCCS"
real = os.path.expanduser("~/Games")
say = lambda f, *a: print("  log:", str(f) % a if a else f)
sys.modules["decky"] = types.SimpleNamespace(
    DECKY_USER=pwd.getpwuid(os.getuid()).pw_name, DECKY_USER_HOME=f"{root}/home", DECKY_PLUGIN_DIR=plug,
    DECKY_PLUGIN_VERSION=json.load(open(f"{plug}/package.json"))["version"], DECKY_PLUGIN_SETTINGS_DIR=f"{root}/settings",
    DECKY_PLUGIN_RUNTIME_DIR=f"{root}/runtime", logger=types.SimpleNamespace(info=say, error=say, exception=say))
sys.path.insert(0, plug)
import main  # noqa: E402

k = main.kyty
run = k._run
k._run = lambda *c: run(*c) if c[0] == "du" else (1, "not in a test")
k._ps5_apu = k._helper_missing = lambda: False


def offline(*a, **kw):
    raise OSError("this test has no network")


k.urllib.request.urlopen = offline


async def go():
    p = main.Plugin()
    t = time.time()
    await p._main()
    parts = {"PS4 layer": main._ps4_installed, "Kyty": lambda: k._load().get("kyty_bundled"),
             "HelixSR": lambda: os.path.isdir(main.HELIX_RELEASE)}
    while parts:
        for name in [n for n, there in parts.items() if there()]:
            del parts[name]
            print(f"{name} in after {time.time() - t:.1f} s")
        await asyncio.sleep(0.2)
        if time.time() - t > 120:
            sys.exit(f"FAIL: did not go in: {list(parts)}")
    main._user_systemctl, main._run_dir = lambda *a: (0, ""), lambda: root
    main.kyty._ps5_apu = lambda: True
    main._steam_game_running = lambda: False
    print("graphics driver:", await p.install_driver(), "Steam's unit:", open(main.DRIVER_UNIT).read().splitlines()[1:])
    guard = await asyncio.to_thread(subprocess.run, [f"{main.DRIVER_DIR}/guard.sh"], env={"HOME": f"{root}/home", "XDG_RUNTIME_DIR": root, "PATH": "/usr/bin:/bin"})
    d = await p.get_driver()
    main.kyty._ps5_apu = lambda: False
    if guard.returncode or not d["active"]:
        sys.exit(f"FAIL: driver {d}")
    print("graphics driver:", d, open(f"{root}/bccs-driver.env").read())
    h = await p.get_helix()
    if not (h["installed"] and h["version"] == h["offered"]):
        sys.exit(f"FAIL: HelixSR {h}")
    print("HelixSR:", h)
    r = await p.latest_release()
    print("release offered:", {x: r.get(x) for x in ("tag", "kyty_url", "plugin_url", "error")})
    await p.set_games_dir(f"{real}/PS5"); await p.set_ps4_dir(f"{real}/PS4")
    s = await p.get_state()
    for g in s["games"]:
        print("game:", {x: g[x] for x in ("platform", "title_id", "name", "version", "size", "fps", "runner") if x in g})
        full = await p.get_game(g["title_id"])
        print("      rate:", full.get("rate"), "screen:", full.get("rows"))
        art = await p.get_art(g["path"])
        print("      artwork:", {x: len(v) for x, v in art.items()})
    print("folders:", s["games_dir_state"], s["ps4_dir_state"], "installed:", s["kyty_installed"], s["kyty_version"], s["ps4_installed"], s["ps4_version"])
    for n in sorted(os.listdir(main.HELIX_DIR)):
        print("   ", n, os.path.getsize(os.path.join(main.HELIX_DIR, n)))
    main.kyty.HOME = os.path.expanduser("~")   # the real Steam library, only looked at
    r = await p.get_steam_games()
    if not r["ok"]:
        sys.exit(f"FAIL: Steam games: {r}")
    for g in r["games"]:
        print("Steam game:", g)

asyncio.run(go())
