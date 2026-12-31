#!/usr/bin/env python3
"""The plugin's backend without Decky, Steam or root: backend_test.py PLUGIN_FOLDER [ANSWERS.json]  (made by make-plugin.py)
A home of its own with made-up games; checks what the interface would get and what is written where."""
import importlib.util
import asyncio, hashlib, io, json, os, pwd, shutil, struct, subprocess, sys, tarfile, tempfile, types, zipfile

plugin = os.path.abspath(sys.argv[1])
tmp = os.path.realpath(tempfile.mkdtemp(prefix="bccs-test-"))
home = f"{tmp}/home"
plug = f"{tmp}/plugins/BCCS"
shutil.copytree(plugin, plug)
os.makedirs(home)


def archive(path, files):
    with tarfile.open(path, "w:gz") as t:
        for name, data in files.items():
            i = tarfile.TarInfo(name); i.size, i.mode = len(data), 0o755
            t.addfile(i, io.BytesIO(data))
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def sfo(**values):
    keys, table, data = b"", b"", b""
    for k, v in sorted(values.items()):
        v = v.encode() + b"\0"
        table += struct.pack("<HHIII", len(keys), 0x0204, len(v), len(v), len(data))
        keys += k.encode() + b"\0"; data += v
    at = 20 + len(table)
    return struct.pack("<4sIIII", b"\0PSF", 0x101, at, at + len(keys), len(values)) + table + keys + data


def put(path, data=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").write(data)


shutil.rmtree(f"{plug}/payload", ignore_errors=True)
os.makedirs(f"{plug}/payload")
manifest = {
    "kyty": {"version": "KytyPS5-Native-2026-12-18-bccs2", "file": "KytyPS5-Native-2026-12-18-aab8ba4-Linux-x86_64.tar.gz"},
    "ps4": {"version": "1.0.0", "file": "bccs-ps4.tar.gz"}, "helix": {"version": "3.4.1", "file": "HelixSR-3.4.1.zip"},
    "driver": {"version": "26.3.3-dm1.4-1", "file": "bccs-driver.tar.gz"}}
RUNNER = (b'#!/bin/bash\nTITLE=$2 PRESENT_ARGS=(--p) VBLANK_ARGS=()\n# Games run on the gamescope Xwayland Steam gives them, the base\n'
          b'"$1" --game \\\n\t"${PRESENT_ARGS[@]}" "${VBLANK_ARGS[@]}"\n')
manifest["kyty"]["sha256"] = archive(f"{plug}/payload/{manifest['kyty']['file']}", {"kyty_emulator": b"#!/bin/sh\n", "kytyps5-run.sh": RUNNER})
manifest["ps4"]["sha256"] = archive(f"{plug}/payload/bccs-ps4.tar.gz", {"bin/shadps4": b"elf", "run-ps4.sh": b"#!/bin/sh\n", "lib/kyty_helix.so": b"ours"})
GUARD = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../driver/guard.sh"), "rb").read()
manifest["driver"]["sha256"] = archive(f"{plug}/payload/bccs-driver.tar.gz", {"libvulkan_radeon.so": b"elf", "radeon_icd.x86_64.json": b"{}", "guard.sh": GUARD,
    "driver.env": b"# why\nA_SETTING=1\n", "VERSION": b"26.3.3-dm1.4-1\n"})
BRIDGE = """import json, os, sys
state = os.path.join(sys.argv[1], "..", "..", "game-on")
if sys.argv[2] == "install": open(state, "w").write("3.4.1")
if sys.argv[2] == "remove": os.remove(state)
A = os.environ["HOME"] + "/g/common/A_Game"
if sys.argv[2] == "remove":   # as the real one: the game's file is back, without its mode
    os.rename(A + "/fsr.dll", A + "/old"); open(A + "/fsr.dll", "w").close(); os.chmod(A + "/fsr.dll", 0o644)
on = open(state).read() if os.path.exists(state) else None
game = dict(folder=A, inputs=["DLSS", "FSR 3.1"], ways=["scaler", "fsr"], exe_folder=A, anticheat=[], installed="fsr" if on else None, version=on, scaler_version=None)
print(json.dumps({"ok": True, "version": "3.4.1", "games": [game, {**game, "folder": "/g/common/B", "anticheat": ["EasyAntiCheat"], "installed": None}, {**game, "folder": "/g/common/C", "ways": ["scaler"], "inputs": [], "installed": None}]}))
"""
HELIX_MEMBERS = {**{m: n.encode() for n, m in (("upscaler_vk.dll", "helixsr-scaler/OptiScaler/custom/HLX FSR 4/ffx_vk/amd_fidelityfx_upscaler_vk.dll"), ("LICENSE", "LICENSE"), ("README.md", "README.md"))},
                 "other.dll": b"all of it", "helixsr-scaler/OptiScaler/amd_fidelityfx_vk.dll": b"frames", "setup/helixsr_bridge.py": (BRIDGE + "def scaler_pkg_version(p): return (2, 3, 1)\n").encode()}
with zipfile.ZipFile(f"{plug}/payload/HelixSR-3.4.1.zip", "w") as z:
    for name, data in HELIX_MEMBERS.items():
        z.writestr("HelixSR-3.4.1/" + name, data)
manifest["helix"]["sha256"] = hashlib.sha256(open(f"{plug}/payload/HelixSR-3.4.1.zip", "rb").read()).hexdigest()
json.dump(manifest, open(f"{plug}/payload/manifest.json", "w"))

log = types.SimpleNamespace(info=lambda *a: None, error=lambda *a: None, exception=lambda *a: errors.append((a, sys.exc_info()[1])))
errors = []
sys.modules["decky"] = types.SimpleNamespace(
    DECKY_USER=pwd.getpwuid(os.getuid()).pw_name, DECKY_USER_HOME=home, DECKY_PLUGIN_DIR=plug, DECKY_PLUGIN_VERSION="1.0.0",
    DECKY_PLUGIN_SETTINGS_DIR=f"{tmp}/settings", DECKY_PLUGIN_RUNTIME_DIR=f"{tmp}/runtime", logger=log)
# As Decky loads it: by its file. The plugin's folder is not among the places modules are looked for in (1.14.3's first build started only here).
sys.path[:] = [d for d in sys.path if os.path.realpath(d or ".") != os.path.realpath(plug)]
spec = importlib.util.spec_from_file_location("main", os.path.join(plug, "main.py"))
main = importlib.util.module_from_spec(spec)
sys.modules["main"] = main
spec.loader.exec_module(main)

k = main.kyty
k._run = lambda *c: (0, "4096\t" + c[-1]) if c[0] == "du" else (1, "")   # no systemctl, pgrep
k._ps5_apu = lambda: False                                              # no root helper, no kernel
main.SYSTEM_PYTHON = sys.executable
helper = []
main._kyty_install_helper, main._kyty_helper_missing = lambda: (helper.append(1), (0, ""))[1], lambda: True
network = {"on": True}


def release(channel):
    if not network["on"]:
        raise OSError("no network")
    return {"tag": "KytyPS5-Native-2027-01-01-0000000", "kyty_url": "https://example.invalid/new.tar.gz", "plugin_url": "https://example.invalid/plugin.zip"}


main._kyty_fetch_release = release
main._ps4_running = lambda: False
k._game_running = lambda: False
run_dir, systemctl = f"{tmp}/run", []
os.makedirs(run_dir)
main._run_dir = lambda: run_dir
main._user_systemctl = lambda *a: (systemctl.append(a), (0, ""))[1]
main._steam_game_running = lambda: False
checks = 0


def steam_starts(vulkaninfo="echo deviceName = AMD BC-250 RADV GFX1013", gpu="0x13fe", short=0):
    """What guard.sh gives Steam on this console."""
    for name, text in (("vulkaninfo", vulkaninfo), ("timeout", 'shift 3; exec "$@"')):
        put(f"{tmp}/bin/{name}", f"#!/bin/sh\n{text}\n".encode()); os.chmod(f"{tmp}/bin/{name}", 0o755)
    put(f"{tmp}/sys/class/drm/card1/device/vendor", b"0x1002\n"); put(f"{tmp}/sys/class/drm/card1/device/device", gpu.encode() + b"\n")
    put(f"{tmp}/icd/radeon_icd.i686.json"); put(f"{tmp}/short", b"frog\n" * short)
    r = subprocess.run([f"{main.DRIVER_DIR}/guard.sh"], env={"HOME": home, "XDG_RUNTIME_DIR": run_dir, "PATH": f"{tmp}/bin:/usr/bin:/bin",
        "BCCS_TEST_SYS": f"{tmp}/sys", "BCCS_TEST_ICD": f"{tmp}/icd", "BCCS_TEST_SHORT": f"{tmp}/short"}, capture_output=True, text=True)
    ok(f"guard.sh ends well: {r}", r.returncode == 0 and r.stderr == "")
    return open(f"{run_dir}/bccs-driver.env").read()


def ok(what, cond):
    global checks
    checks += 1
    if not cond:
        sys.exit(f"FAIL {what}")


async def test():
    ps4_dir, ps5_dir = f"{home}/Games/PS4", f"{home}/Games/PS5"
    p = main.Plugin()
    p._watch_updates = lambda: asyncio.sleep(0)
    network["on"] = False   # everything comes with the plugin
    await p._main()
    for _ in range(50):
        if main._ps4_installed() and os.path.exists(f"{k.KYTY_DIR}/VERSION") and os.path.isdir(main.HELIX_RELEASE) and k._load().get("kyty_bundled"): break
        await asyncio.sleep(0.05)
    ok("the PS4 layer goes in by itself", main._ps4_installed() and k._read(f"{main.PS4_DIR}/VERSION") == "1.0.0")
    dll = f"{home}/.local/share/BCCS/helix/upscaler_vk.dll"
    ok("so does Kyty", k._read(f"{k.KYTY_DIR}/VERSION") == manifest["kyty"]["version"] and "BCCS" in k._keep_read())
    ok("and HelixSR", k._read(dll) == "upscaler_vk.dll")
    ok("its release is whole", all(open(f"{main.HELIX_RELEASE}/{n}", "rb").read() == d for n, d in HELIX_MEMBERS.items()))
    ok("nothing left over", not [n for n in os.listdir(f"{home}/.local/share/BCCS") if n.startswith("tmp")])
    ok("no root helper without a PS5 game", not helper and not k._helper_missing())
    shutil.rmtree(k.KYTY_DIR)   # the tests below start without it
    network["on"] = True
    ok("games folders are made", os.path.isdir(ps4_dir) and os.path.isdir(ps5_dir))
    ok("Sony's videos are not fetched", not os.path.exists(f"{k.CONFIG_DIR}/boot.webm"))

    put(f"{ps4_dir}/Bloodborne/eboot.bin"); put(f"{ps4_dir}/Bloodborne/sce_sys/icon0.png", b"ICON"); put(f"{ps4_dir}/Bloodborne/sce_sys/pic1.png", b"PIC")
    put(f"{ps4_dir}/Bloodborne/sce_sys/param.sfo", sfo(TITLE="Blood\u00adborne™".replace("\u00ad", ""), TITLE_ID="CUSA03173", APP_VER="01.09", CATEGORY="gp"))
    put(f"{ps4_dir}/Other/eboot.bin"); put(f"{ps4_dir}/Other/sce_sys/param.sfo", sfo(TITLE="Other  Game", TITLE_ID="CUSA00001", APP_VER="01.00"))
    put(f"{ps4_dir}/Other-patch/eboot.bin"); put(f"{ps4_dir}/Other-patch/sce_sys/param.sfo", sfo(TITLE="Other Game", TITLE_ID="CUSA00001", APP_VER="01.05"))
    put(f"{ps4_dir}/.half/eboot.bin"); put(f"{ps4_dir}/broken/eboot.bin"); put(f"{ps4_dir}/broken/sce_sys/param.sfo", b"\0PSF garbage")
    put(f"{ps5_dir}/PPSA00001/sce_sys/param.json", json.dumps({"titleId": "PPSA00001", "contentVersion": "01.000.000", "localizedParameters": {"defaultLanguage": "en-US", "en-US": {"titleName": "Five"}}}).encode())
    put(f"{ps5_dir}/PPSA00001/eboot.bin")
    s = await p.get_state()
    ok("three games", {(g["platform"], g["title_id"], g["name"]) for g in s["games"]} == {("PS5", "PPSA00001", "Five"), ("PS4", "CUSA03173", "Bloodborne"), ("PS4", "CUSA00001", "Other Game")})
    await asyncio.sleep(0.05)
    ok("the first PS5 game brings the root helper", helper == [1] and k._helper_missing())
    ok("both halves told apart", s["ps4_installed"] and not s["kyty_installed"])
    by = {g["title_id"]: g for g in s["games"]}
    ok("every game at its own rate at first", by["CUSA03173"]["fps"] == by["CUSA00001"]["fps"] == "own")
    ok("the update's version", by["CUSA00001"]["version"] == "01.05")

    await p.set_game("CUSA03173", 77, False, by["CUSA03173"]["path"]); await p.set_game("PPSA00001", 78, False, "x"); await p.set_game("CUSA00001", 79, False, "x")
    s = await p.get_state()
    ok("a PS4 shortcut is not taken for a removed game", s["gone"] == {} and {g["appid"] for g in s["games"]} == {77, 78, 79})
    shutil.rmtree(f"{ps4_dir}/Other")
    s = await p.get_state()
    ok("a removed game's shortcut goes", list(s["gone"]) == ["CUSA00001"])

    g = await p.get_game("CUSA03173")
    ok("no upscaler at first, HelixSR to choose; the game's own rate", g["helix"] and g["upscale"] == "off" and g["out"] == "auto" and g["frames"] == "off" and g["makes_frames"] and g["fps"] == "own" and g["rate"] == {"own": 0, "held": False, "mods": False})
    h = await p.get_helix()
    ok("HelixSR's state", h["installed"] and h["offered"] == h["version"] == "3.4.1" and not h["running"])
    if len(sys.argv) > 2:   # real answers for frontend_test.mjs
        json.dump({"state": s, "ps4": g, "ps5": await p.get_game("PPSA00001"), "helix": h}, open(sys.argv[2], "w"))
    ok("a PS4 game's page", g["platform"] == "PS4" and g["addons"] == [] and g["version"] == "01.09")
    ok("a PS5 game's page", (await p.get_game("PPSA00001"))["platform"] == "PS5" and await p.get_game("CUSA99999") is None)
    ok("no patches asked for PS4", (await p.get_patches("CUSA03173"))["state"] == "none")
    ok("settings", (await p.set_ps4_setting("CUSA03173", "fps", "50"))["ok"] and not (await p.set_ps4_setting("CUSA03173", "renderer", "vulkan"))["ok"])
    ok("the starter reads them", open(f"{home}/.config/BCCS/ps4/CUSA03173").read() == "fps=50\nhdr=off\nsteam=lean\nupscale=off\nout=auto\nframes=off\nlang=steam\n" and (await p.get_game("CUSA03173"))["fps"] == "50")
    ok("a limit in steps of 5", (await p.set_ps4_setting("CUSA03173", "fps", "45"))["ok"] and (await p.get_game("CUSA03173"))["fps"] == "45")
    ok("a PS5 game's limit: none at first", (await p.get_game("PPSA00001"))["fps_cap"] == "0")
    ok("a PS5 game's limit", (await p.set_fps_cap("PPSA00001", "55"))["ok"] and (await p.get_game("PPSA00001"))["fps_cap"] == "55"
       and open(f"{k.CONFIG_DIR}/fps-cap/PPSA00001").read() == "55\n")
    ok("a PS5 game's upscaler: none at first", (await p.get_game("PPSA00001"))["upscale"] == "off")
    ok("a PS5 game's upscaler", (await p.set_ps5_upscale("PPSA00001", "fsr1"))["ok"] and (await p.get_game("PPSA00001"))["upscale"] == "fsr1"
       and open(f"{k.CONFIG_DIR}/upscale/PPSA00001").read() == "fsr1\n" and not (await p.set_ps5_upscale("PPSA00001", "helix"))["ok"])
    ok("Steam beside a PS5 game: by memory at first", (await p.get_game("PPSA00001"))["steam"] == "auto")
    ok("Steam beside a PS5 game", (await p.set_steam_mode("PPSA00001", "keep"))["ok"] and (await p.get_game("PPSA00001"))["steam"] == "keep"
       and not (await p.set_steam_mode("PPSA00001", "x"))["ok"] and not (await p.set_steam_mode("../x", "keep"))["ok"])
    short, program = os.path.join(k.SHARE, "memory", "PPSA00001.short"), os.path.join(k.KYTY_DIR, "kyty_emulator")
    ok("no word of short memory at first", not (await p.get_game("PPSA00001"))["steam_short"])
    put(short, b""), put(program, b""); now = os.stat(program).st_mtime
    os.utime(short, (now + 5, now + 5))
    ok("a game that ran out of memory beside Steam", (await p.get_game("PPSA00001"))["steam_short"])
    os.utime(short, (now - 5, now - 5))
    ok("a newer Kyty is tried anew", not (await p.get_game("PPSA00001"))["steam_short"])
    ok("chosen anew, tried anew", (await p.set_steam_mode("PPSA00001", "auto"))["ok"] and not os.path.exists(short))
    card, blood = f"{home}/.config/BCCS/ps4/CUSA03173", f"{ps4_dir}/Bloodborne"
    old = open(card).read()
    for was, now in (("fps=0\nown=lift", "60"), ("fps=90\nown=keep", "own"), ("fps=45\nown=lift", "45"), ("fps=30\nown=keep", "30"), ("fps=60\nown=keep", "own"), ("fps=30", "30"),
                     ("fps=0", "own"), ("fps=60", "60"), ("own=lift", "60"), ("", "own")):
        put(card, was.encode())
        ok(f"an older file: {was!r}", (await p.get_game("CUSA03173"))["fps"] == now)
    put(card, b"upscale=on\nown=keep\n")
    ok("a chosen upscaler stays", (await p.get_game("CUSA03173"))["upscale"] == "on")
    put(card, old.encode())
    notes = f"{home}/.local/share/BCCS/ps4-games/CUSA03173"
    for text, own, held in (("asks=30\n", 30, False), ("holds=30\n", 30, True), ("asks=30\nholds=60\n", 30, False), ("holds=60\n", 60, False), ("asks=30\nholds=30\n", 30, True), ("x\nasks=\n", 0, False)):
        put(notes, text.encode())
        ok(f"the game's own rate: {text!r}", (await p.get_game("CUSA03173"))["rate"] == {"own": own, "held": held, "mods": False})
    put(notes, b"holds=30\n")
    put(f"{blood}-mods/eboot.bin")
    ok("with a mod all rates again, and nothing known of it", (await p.get_game("CUSA03173"))["rate"] == {"own": 0, "held": False, "mods": True} and main.ps4.patch_file(blood) == "")
    put(f"{blood}-mods/a.xml", b"<x/>"); put(f"{blood}-mods/b.xml", b'<?xml version="1.0"?><Patch><Metadata isEnabled="true"/></Patch>')
    ok("a patch file beside the game", main.ps4.patch_file(blood) == f"{blood}-mods/b.xml")
    shutil.rmtree(f"{blood}-mods"); os.remove(notes)
    ok("how high the upscaler goes", (await p.set_ps4_setting("CUSA03173", "out", "1440"))["ok"] and (await p.get_game("CUSA03173"))["out"] == "1440"
       and not (await p.set_ps4_setting("CUSA03173", "out", "1080"))["ok"] and (await p.set_ps4_setting("CUSA03173", "out", "auto"))["ok"])
    ok("frame generation", (await p.set_ps4_setting("CUSA03173", "frames", "33"))["ok"] and (await p.get_game("CUSA03173"))["frames"] == "33"
       and not (await p.set_ps4_setting("CUSA03173", "frames", "67"))["ok"] and (await p.set_ps4_setting("CUSA03173", "frames", "off"))["ok"])
    ok("the upscaler for every game", (await p.set_ps4_setting("CUSA03173", "upscale", "off"))["ok"]
       and (await p.get_game("CUSA03173"))["upscale"] == "off" and not (await p.set_ps4_setting("CUSA03173", "upscale", "2"))["ok"] and (await p.set_ps4_setting("CUSA03173", "upscale", "helix"))["ok"]
       and (await p.get_game("CUSA03173"))["upscale"] == "helix" and (await p.set_ps4_setting("CUSA03173", "upscale", "on"))["ok"])
    ok("the language: Steam's at first", (await p.get_game("CUSA03173"))["lang"] == "steam" and (await p.set_ps4_setting("CUSA03173", "lang", "polish"))["ok"]
       and (await p.get_game("CUSA03173"))["lang"] == "polish" and not (await p.set_ps4_setting("CUSA03173", "lang", "klingon"))["ok"])
    pads = f"{home}/.local/share/Steam/controller_base/templates"
    part = lambda n, name, b, way="Full_Press": f'"group"\n{{\n"id" "{n}"\n"inputs"\n{{\n"{name}"\n{{\n"activators"\n{{\n"{way}"\n{{\n"bindings"\n{{\n"binding" "xinput_button {b}, , "\n}}\n}}\n}}\n}}\n}}\n}}\n'
    layout = lambda kind, a="A": (f'"controller_mappings"\n{{\n"version" "3"\n"title" "#Title"\n"controller_type" "{kind}"\n' + part(0, "button_a", a) + part(1, "click", "START") + part(2, "button_menu", "SELECT") + part(3, "click", "JOYSTICK_RIGHT")
        + '"preset"\n{\n"id" "0"\n"group_source_bindings"\n{\n"0" "button_diamond active"\n"1" "left_trackpad active"\n"2" "switch active"\n"3" "right_joystick active"\n}\n}\n}\n').encode()
    ok("no layout where Steam has none", (await p.get_state())["pad_layout"] == [])
    for kind in ("controller_ps4", "controller_xboxone", "controller_mobile_touch"):
        put(f"{pads}/{kind}_gamepad_joystick.vdf", layout(kind))
    put(f"{pads}/controller_ps5_gamepad_joystick.vdf", b'"controller_mappings"\n{\n"cut')
    plain = await p.get_pad("CUSA03173")
    ok("the pad: Steam's own layout when nobody chose one", plain["from"] == "steam" and plain["buttons"]["Cross"] == ["A"] and plain["buttons"]["Touch pad"] == ["View"])
    ok("no pad's list for a game that is not there", await p.get_pad("CUSA99999") == {})
    put(f"{pads}/controller_generic_gamepad_joystick.vdf", layout("controller_generic").replace(b'"button_menu"', b'"button_escape"'))
    both = (await p.get_state())["pad_layout"]
    alone = open(f"{pads}/controller_generic_no_view_bccs_ps4.vdf").read()
    ok(f"a pad without a View: Options held is the touch pad's press: {both}", "controller_generic_no_view" in both and "Long_Press" in alone and "mode_shift" not in alone
       and main.pad_layout.buttons(main.pad_layout.get(main.pad_layout.parse(alone), "controller_mappings"))["Touch pad"] == ["Menu, held"])
    for f in ("gamepad_joystick", "bccs_ps4", "no_view_bccs_ps4"):
        os.remove(f"{pads}/controller_generic_{f}.vdf")
    kinds = (await p.get_state())["pad_layout"]
    ok(f"our layout for the pads that Steam has a readable one for: {kinds}", kinds == ["controller_ps4", "controller_xboxone"])
    sony, xbox = (open(f"{pads}/controller_{n}_bccs_ps4.vdf").read() for n in ("ps4", "xboxone"))
    ok("with the console's names", "xinput_button A, Cross, , " in sony and "xinput_button START, Options, , " in sony and "PS4 or PS5 game (BCCS)" in xbox)
    tree = {n: main.pad_layout.get(main.pad_layout.parse(t), "controller_mappings") for n, t in (("sony", sony), ("xbox", xbox))}
    use = {n: dict(main.pad_layout.get(main.pad_layout.get(t, "preset"), "group_source_bindings")) for n, t in tree.items()}
    ok(f"a Sony pad's touch pad is the console's, as a whole: {use['sony']}", use["sony"] == {"0": "button_diamond active", "1": "left_trackpad inactive", "2": "switch active", "3": "right_joystick active", "4": "center_trackpad active"}
       and "mode_shift" not in sony and "mouse_button LEFT, Finger on the touch pad, , " in sony)
    group = {main.pad_layout.get(v, "id"): v for k, v in tree["xbox"] if k == "group"}
    view = dict(main.pad_layout.get(main.pad_layout.get(main.pad_layout.get(group["2"], "inputs"), "button_menu"), "activators"))
    ok(f"another pad: View is the press, held it makes the right stick the finger: {view}", use["xbox"]["4"] == "right_joystick active modeshift" and main.pad_layout.get(group["4"], "mode") == "joystick_mouse"
       and view["Full_Press"] == [("bindings", [("binding", "xinput_button select, Touch pad, , ")])]
       and view["Long_Press"] == [("bindings", [("binding", "mouse_button LEFT, Finger on the touch pad, , "), ("binding", "mode_shift right_joystick 4")]), ("settings", [("long_press_time", "200")])])
    os.remove(f"{pads}/controller_ps4_bccs_ps4.vdf")
    ok("Steam's update took it: it is back", (await p.get_state())["pad_layout"] == kinds and os.path.exists(f"{pads}/controller_ps4_bccs_ps4.vdf"))
    configs = f"{home}/.local/share/Steam/steamapps/common/Steam Controller Configs/1/config"
    name = f'{(await p.get_game("CUSA03173"))["name"]} (PS4)'
    put(f"{configs}/configset_controller_xboxone.vdf", f'"controller_config"\n{{\n"{name.lower()}"\n{{\n"template" "controller_xboxone_bccs_ps4.vdf"\n}}\n}}\n'.encode())
    ok("the pad: ours in use", (await p.get_pad("CUSA03173")) == {"from": "ours", "buttons": {"Cross": ["A"], "R3": ["Right stick pressed"], "Options": ["Left half of the touch pad"], "Touch pad": ["View"], "Finger on the touch pad": ["View, held"]}})
    put(f"{configs}/configset_controller_xboxone.vdf", f'"controller_config"\n{{\n"{name.lower()}"\n{{\n"autosave" "1"\n}}\n}}\n'.encode())
    put(f"{configs}/{name.lower()}/controller_xboxone.vdf", layout("controller_xboxone", "B"))
    r = await p.get_pad("CUSA03173")
    ok(f"the pad: the player's own, changed: {r}", r["from"] == "own" and r["buttons"]["Circle"] == ["A"] and "Cross" not in r["buttons"])
    put(f"{configs}/{name.lower()}/controller_xboxone.vdf", layout("controller_switch_pro"))
    names = [(await p.get_pad("CUSA03173", k))["buttons"]["Cross"] for k in (38, 50)]
    ok(f"the Switch Pro's layout on an 8BitDo pad: its own letters: {names}", names == [["B"], ["A"]])
    main.pad_layout.remove(main.STEAM_DIR)
    ok("taken away with the plugin: Steam's files as they were", not [f for f in os.listdir(pads) if "bccs" in f] and len(os.listdir(pads)) == 4)
    if len(sys.argv) > 2:
        a = json.load(open(sys.argv[2])); a["pad"] = plain; json.dump(a, open(sys.argv[2], "w"))
    put(f"{home}/.steam/registry.vdf", b'"Registry"\n{\n"HKCU"\n{\n"Software"\n{\n"Valve"\n{\n"Steam"\n{\n"steamglobal"\n{\n"language"\t"german"\n}\n"language"\t"russian"\n}\n}\n}\n}\n}\n')
    ok("Steam's own language", main.ps4.steam_language(home) == "russian" and main.ps4.steam_language(home + "/none") == "english")
    ok("Steam beside a PS4 game", (await p.set_ps4_setting("CUSA03173", "steam", "full"))["ok"] and (await p.get_game("CUSA03173"))["steam"] == "full"
       and (await p.set_ps4_setting("CUSA03173", "steam", "unload"))["ok"] and main.ps4.settings(f"{home}/.config/BCCS", "CUSA03173")["steam"] == "unload"
       and not (await p.set_ps4_setting("CUSA03173", "steam", "keep"))["ok"])
    ok("refused: a PS5 limit", not (await p.set_fps_cap("PPSA00001", "52"))["ok"] and not (await p.set_fps_cap("../x", "55"))["ok"])
    ok("HDR stays when asked to", (await p.set_ps4_setting("CUSA03173", "hdr", "keep"))["ok"] and (await p.get_game("CUSA03173"))["hdr"] == "keep")
    for bad in (("../x", "fps", "60"), ("CUSA03173", "hdr", "1"), ("CUSA03173", "fps", "61"), ("CUSA03173", "fps", "65"), ("CUSA03173", "fps", "0"), ("CUSA03173", "own", "lift"), ("CUSA03173", "x", "60")):
        ok(f"refused: {bad}", not (await p.set_ps4_setting(*bad))["ok"])
    art = await p.get_art(f"{ps4_dir}/Bloodborne")
    ok("artwork", art == {"icon": "SUNPTg==", "pic": "UElD"})

    for f in ("game.exe", "fsr.dll"):
        put(f"{home}/g/common/A_Game/{f}"); os.chmod(f"{home}/g/common/A_Game/{f}", 0o755)
    steam = await p.get_steam_games()
    if len(sys.argv) > 2:
        d = json.load(open(sys.argv[2])); d["steam"] = steam; json.dump(d, open(sys.argv[2], "w"))
    a, b, c = steam["games"]
    ok("Steam games: the FSR file where there is one", (a["name"], a["way"], a["pick"], a["on"]) == ("A Game", "fsr", "AMD FSR", False) and b["anticheat"] and c["way"] is None)
    r = await p.set_steam_helix(a["folder"], True)
    ok(f"switched on {r}", r["ok"] and r["games"][0]["on"] and r["games"][0]["current"] and k._load()["helix_steam"] == [a["folder"]])
    for g in (b, c, {"folder": "/etc"}):
        ok(f"refused: {g['folder']}", not (await p.set_steam_helix(g["folder"], True))["ok"])
    on = f"{home}/.local/share/BCCS/game-on"
    os.remove(on); await p._update_helix()
    ok("the game was updated: it is put in again", os.path.exists(on))
    open(on, "w").write("3.3.0"); await p._update_helix()
    ok("a newer HelixSR goes in the games too", open(on).read() == "3.4.1")
    ok("switched off", (await p.set_steam_helix(a["folder"], False))["ok"] and not os.path.exists(on) and k._load()["helix_steam"] == [])
    ok("the game's file has its mode back", os.stat(f"{home}/g/common/A_Game/fsr.dll").st_mode & 0o777 == 0o755)
    await p._update_helix()
    ok("and it stays off", not os.path.exists(on))

    unit = f"{home}/.config/systemd/user/steam-launcher.service.d/bccs-driver.conf"
    ok("no graphics driver before it is asked for", not os.path.exists(main.DRIVER_DIR) and not os.path.exists(unit))
    ok("nor on another GPU", (await p.get_driver())["offered"] == "" and not (await p.install_driver())["ok"])
    k._ps5_apu = lambda: True
    d = await p.get_driver()
    ok(f"offered {d}", d == {"offered": "26.3.3-dm1.4-1", "version": "", "on": False, "active": False, "error": "", "restart": False})
    ok("the driver goes in", (await p.install_driver())["ok"] and open(unit).read() == main.DRIVER_UNIT_TEXT and systemctl == [("daemon-reload",)])
    d = await p.get_driver()
    ok(f"on from Steam's next start {d}", d["on"] and d["restart"] and not d["active"] and d["version"] == d["offered"])
    if len(sys.argv) > 2:
        a = json.load(open(sys.argv[2])); a["driver"] = d; json.dump(a, open(sys.argv[2], "w"))
    want = f"VK_DRIVER_FILES={main.DRIVER_DIR}/radeon_icd.x86_64.json:{tmp}/icd/radeon_icd.i686.json\nA_SETTING=1\n"
    ok("Steam gets it, 32-bit games the system's", steam_starts() == want)
    d = await p.get_driver()
    ok(f"in use {d}", d["active"] and not d["restart"] and not d["error"])
    for why, how in (("does not load", {"vulkaninfo": "exit 1"}), ("find the GPU", {"vulkaninfo": "echo deviceName = llvmpipe"}), ("another GPU", {"gpu": "0x163f"}), ("ended twice", {"short": 2})):
        ok(f"SteamOS' driver when: {why}", steam_starts(**how) == "" and why in (await p.get_driver())["error"] and not (await p.get_driver())["active"])
    ok("one short start is no reason", steam_starts(short=1) == want)
    ok("switched off: from the next start on", (await p.set_driver(False))["ok"] and (await p.get_driver())["restart"] and steam_starts() == "" and not (await p.get_driver())["restart"])
    await p._update_driver()
    ok("the same driver: nothing to do", len(systemctl) == 1)
    open(f"{main.DRIVER_DIR}/VERSION", "w").write("26.3.0-dm1.3-1\n"); await p._uninstall()
    ok("without the plugin Steam's unit is as it was", not os.path.exists(unit) and len(systemctl) == 2)
    await p._update_driver()
    ok("a newer plugin: a newer driver, off stays off", (await p.get_driver())["version"] == "26.3.3-dm1.4-1" and os.path.exists(unit) and not (await p.get_driver())["on"])
    ok("Steam's restart", (await p.restart_steam())["ok"] and systemctl[-1][1:] == ("restart", "steam-launcher.service"))
    main._steam_game_running = lambda: True
    ok("not under a running game", not (await p.restart_steam())["ok"] and not (await p.install_driver())["ok"])
    main._steam_game_running = lambda: False
    k._ps5_apu = lambda: False
    errors[:] = [e for e in errors if e[0][0] != "graphics driver"]   # the two refused above

    open(f"{main.HELIX_DIR}/VERSION", "w").write("3.3.0\n"); shutil.rmtree(main.HELIX_RELEASE)
    await p._update_helix()
    ok("an older HelixSR is replaced", (await p.get_helix())["version"] == "3.4.1" and os.path.isdir(main.HELIX_RELEASE))
    with open(f"{plug}/payload/HelixSR-3.4.1.zip", "ab") as f: f.write(b"x")
    r = await p.install_helix()
    ok("a damaged archive is refused, the old one stays", not r["ok"] and "damaged" in r["log"] and os.path.exists(dll))
    # The open package: HelixSR is not inside, the player's button fetches it.
    kept, asked, get = f"{plug}/helix-kept.zip", [], k._get
    os.rename(f"{plug}/payload/HelixSR-3.4.1.zip", kept)
    with open(kept, "r+b") as f: f.truncate(os.path.getsize(kept) - 1)
    ok("no archive and no address: not offered", (await p.get_helix())["offered"] == "")
    json.dump({**manifest, "helix": {**manifest["helix"], "url": "https://example.test/h.zip"}}, open(f"{plug}/payload/manifest.json", "w"))
    k._get = lambda url, path=None: (asked.append(url), shutil.copy(kept, path))
    shutil.rmtree(main.HELIX_DIR); await p._update_helix(); h = await p.get_helix()
    ok("one to fetch waits for the player", not asked and h["fetch"] and not h["installed"] and h["offered"] == "3.4.1")
    r = await p.install_helix(); h = await p.get_helix()
    ok(f"fetched, whole {r}", r["ok"] and asked == ["https://example.test/h.zip"] and h["installed"] and h["version"] == "3.4.1" and os.path.isdir(main.HELIX_RELEASE))
    with open(kept, "ab") as f: f.write(b"x")
    r = await p.install_helix()
    ok("another file than its author's is refused", not r["ok"] and "as its author" in r["log"] and os.path.exists(dll))
    errors[:] = [e for e in errors if "as its author" not in str(e[1])]   # the one refused above
    k._get = get; json.dump(manifest, open(f"{plug}/payload/manifest.json", "w")); shutil.copy(kept, f"{plug}/payload/HelixSR-3.4.1.zip")

    os.rename(ps4_dir, ps4_dir + "-away")
    s = await p.get_state()
    ok("a drive taken out: its shortcuts go until it is back, PS5 stays", s["ps4_dir_state"] == "missing" and "CUSA03173" in s["gone"] and "PPSA00001" not in s["gone"])
    os.rename(ps4_dir + "-away", ps4_dir)
    ok("and back", "CUSA03173" not in (await p.get_state())["gone"])
    ok("another folder", await p.set_ps4_dir(f"{home}/Games/none") is None and (await p.get_state())["ps4_dir_state"] == "missing")
    await p.set_ps4_dir(ps4_dir)

    # External drives: both kinds of games in Games, Games/PS4, Games/PS5; a PS5 dump in two halves.
    drive = f"{tmp}/media/My Drive"
    main._drives = lambda: [drive]
    put(f"{drive}/Games/Third/eboot.bin"); put(f"{drive}/Games/Third/sce_sys/param.sfo", sfo(TITLE="Third", TITLE_ID="CUSA00003", APP_VER="01.00"))
    put(f"{drive}/Games/PS4/Blood2/eboot.bin"); put(f"{drive}/Games/PS4/Blood2/sce_sys/param.sfo", sfo(TITLE="Copy", TITLE_ID="CUSA03173", APP_VER="01.00"))
    half = f"{drive}/Games/Two Halves/app0"
    param = json.dumps({"titleId": "PPSA00009", "localizedParameters": {"defaultLanguage": "en-US", "en-US": {"titleName": "Halves"}}}).encode()
    put(f"{half}/sce_sys/param.json", param); put(f"{half}/eboot.bin", b"locked"); put(f"{half}/data/a.bin", b"A"); put(f"{half}/sce_module/libc.prx", b"locked"); put(f"{half}/sce_module/b.prx", b"B")
    put(f"{half}/decrypted/eboot.bin", b"open"); put(f"{half}/decrypted/sce_module/libc.prx", b"open")
    s = await p.get_state()
    found = {g["title_id"]: g for g in s["games"]}
    ok(f"games on a drive are found: {sorted(found)}", {"CUSA00003", "CUSA03173", "PPSA00009"} <= set(found) and found["CUSA00003"]["platform"] == "PS4")
    ok("the user's folder comes first", found["CUSA03173"]["path"].startswith(ps4_dir))
    whole = found["PPSA00009"]["path"]
    ok("two halves are one folder of links", found["PPSA00009"]["platform"] == "PS5" and [open(f"{whole}/{n}", "rb").read() for n in ("eboot.bin", "sce_module/libc.prx", "sce_module/b.prx", "data/a.bin")] == [b"open", b"open", b"B", b"A"]
       and not os.path.exists(f"{whole}/decrypted") and os.path.islink(f"{whole}/data"))
    made = os.stat(whole).st_ino
    ok("it is made once", (await p.get_state()) and os.stat(whole).st_ino == made)
    put(f"{half}/new.bin", b"N"); await p.get_state()
    ok("a changed dump is linked anew", open(f"{whole}/new.bin", "rb").read() == b"N")
    os.rename(drive, drive + "-out")
    s = await p.get_state()
    ok("the drive is out", not {"CUSA00003", "PPSA00009"} & {g["title_id"] for g in s["games"]})
    main._drives = lambda: []
    calls, blocks = [], {"blockdevices": [{"path": "/dev/nvme0n1", "tran": "nvme", "children": [{"path": "/dev/nvme0n1p1", "fstype": "ext4", "uuid": "1", "mountpoints": [None]}]},
        {"path": "/dev/sda", "tran": "usb", "children": [{"path": "/dev/sda1", "fstype": "exfat", "label": "T7/x", "uuid": "AB-1", "mountpoints": [None]}, {"path": "/dev/sda2", "fstype": "exfat", "uuid": "AB-2", "mountpoints": ["/m"]}]}]}
    run_was = k._run
    k._run = lambda *c: (0, json.dumps(blocks)) if c[0] == "lsblk" else (calls.append(c), (0, ""))[1] if c[0] == "mount" else run_was(*c)
    made_dirs, os_makedirs = [], os.makedirs
    os.makedirs = lambda path, *a, **kw: made_dirs.append(path) if path.startswith("/run/media") else os_makedirs(path, *a, **kw)
    ok("a drive nobody opened is offered, the console's own is not", (await p.get_drives())["loose"] == ["T7/x"])
    r = await p.connect_drives()
    os.makedirs, k._run = os_makedirs, run_was
    ok(f"it is opened for reading only: {calls}", r["ok"] and len(calls) == 1 and calls[0][4].startswith("ro,nosuid,nodev,") and calls[0][-1].endswith("/T7_x") and k._load()["drives"] == ["AB-1"])

    r = await p.latest_release()
    ok("the stable Kyty is BCCS' own", r["plugin_url"] == "" and r["kyty_url"] == "bundled" and r["tag"] == manifest["kyty"]["version"])
    r = await p.latest_release("nightly")
    ok("Kyty's own plugin is never offered", r["plugin_url"] == "" and r["kyty_url"].endswith("new.tar.gz"))
    network["on"] = False
    r = await p.latest_release()
    ok("without a network: the bundled Kyty", r["kyty_url"] == "bundled" and r["tag"] == manifest["kyty"]["version"])
    r = await p.install_kyty(r["kyty_url"], r["tag"])
    ok(f"it installs: {r}", r["ok"] and (await p.get_state())["kyty_installed"] and k._read(f"{k.KYTY_DIR}/VERSION") == manifest["kyty"]["version"])
    ok("BCCS stays on during PS5 games", "BCCS" in k._keep_read())
    ok("no other Kyty offered later", (await p.latest_release())["tag"] == k._read(f"{k.KYTY_DIR}/VERSION"))
    version, was = f"{k.KYTY_DIR}/VERSION", manifest["kyty"]["version"]
    for have, done, then in (("KytyPS5-Native-2026-12-01-aaaaaaa", None, was), ("KytyPS5-Native-2026-12-01-aaaaaaa", was, "KytyPS5-Native-2026-12-01-aaaaaaa"),
                             ("KytyPS5-Native-2027-01-01-bbbbbbb", None, "KytyPS5-Native-2027-01-01-bbbbbbb"), ("nightly-2026-12-01-ccccccc", None, "nightly-2026-12-01-ccccccc"),
                             (f"{was[:25]}-bccs1", None, was), (f"{was[:25]}-bccs9", None, f"{was[:25]}-bccs9"), (f"{was[:25]}-ddddddd", None, f"{was[:25]}-ddddddd")):
        open(version, "w").write(have + "\n"); s = k._load(); s["kyty_bundled"] = done; k._save(s)
        await p._update_kyty()
        ok(f"Kyty {have}, bundled one put in before: {done}", k._read(version) == then)
    open(f"{plug}/payload/bccs-ps4.tar.gz", "ab").write(b"x")
    r = await p.install_ps4()
    ok("a damaged archive is refused, the old layer stays", not r["ok"] and "damaged" in r["log"] and main._ps4_installed())

    def many(name):
        for i in range(150):
            s = k._load(); s.setdefault("test", {})[f"{name}{i}"] = i; k._save(s)
    s = k._load(); s["test"] = {"old": 1}; k._save(s)
    s = k._load(); games = s["games"]; s["test"].pop("old"); k._save(s)
    await asyncio.gather(*(asyncio.to_thread(many, n) for n in "abcd"))
    s = k._load()
    ok("settings saved by four threads at once: nothing lost", len(s["test"]) == 600 and s["games"] == games)
    errors[:] = [e for e in errors if "damaged" not in str(e[1])]
    ok(f"no errors logged {errors}", not errors)

try:
    asyncio.run(test())
    print(f"backend: {checks} checks passed")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
