#!/usr/bin/env python3
"""BCCS' plugin folder out of KytyPS5-Native's plugin release and our files: make-plugin.py KYTY_PLUGIN OUT VERSION
KYTY_PLUGIN: the unpacked KytyPS5-Native-*-Decky.zip. Its main.py is taken as it is; its interface (dist/index.js, built
but readable) gets the changes below. Each must fit exactly: a new release that differs stops here instead of half working."""
import os, re, shutil, sys

up, out, version = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
js = open(f"{up}/dist/index.js", encoding="utf-8").read()


def change(old, new, count=1):
    global js
    if js.count(old) != count:
        sys.exit(f"the interface changed: {js.count(old)} times instead of {count}: {old[:100]!r}")
    js = js.replace(old, new)


change('const manifest = {"name":"KytyPS5-Native"};', 'const manifest = {"name":"BCCS"};')
change('const PAGE = "/kytyps5-native";', 'const PAGE = "/bccs";')
change('const KEY = "kytyps5-native-game";', 'const KEY = "bccs-game";')
change('children: "KytyPS5-Native..." }, KEY)', 'children: "BCCS..." }, KEY)')
change('const LANGUAGE_KEY = "kytyps5-native-language";', 'const LANGUAGE_KEY = "bccs-language";')
change('title = "KytyPS5-Native") => toaster', 'title = "BCCS") => toaster')
change('name: "KytyPS5-Native",\n', 'name: "BCCS",\n')
change('children: "KytyPS5-Native" }),\n        content:', 'children: "BCCS" }),\n        content:')
change('console.error("KytyPS5-Native', 'console.error("BCCS', 4)
change('//# sourceMappingURL=index.js.map', '')

# Shortcuts: a PS4 game has its own starter, and nothing but its folder to tell it.
change('`${g.name} (PS5)`', '`${g.name} (${g.platform})`')
change('async function syncGame(g, runner, kytyDir, redoArt = false) {\n',
       'async function syncGame(g, runner, kytyDir, redoArt = false) {\n    if (g.platform === "PS4")\n'
       '        [runner, kytyDir] = [g.runner, g.start_dir];\n')
change('SetShortcutLaunchOptions(appid, `', 'SetShortcutLaunchOptions(appid, g.platform === "PS4" ? `"${g.path}"` : `')
change('await syncAll(s.games, s.gone,', 'await syncAll(ready(s), s.gone,')
change('s.kyty_installed && (needsSync(s.games, s.gone)', '(s.kyty_installed || s.ps4_installed) && (needsSync(ready(s), s.gone)')

# A game's page.
change('function GamePage() {\n', open(f"{here}/ps4.js", encoding="utf-8").read() + 'function GamePage() {\n')
change('    const shown = tab ?? "patches";\n',
       '    const tabs = game.platform === "PS4" ? ["settings", "about"] : TABS;\n'
       '    const shown = tabs.includes(tab) ? tab : tabs[0];\n')
change('TABS[(TABS.indexOf(shown) + by + TABS.length) % TABS.length]', 'tabs[(tabs.indexOf(shown) + by + tabs.length) % tabs.length]')
change('children: TABS.map((id)', 'children: tabs.map((id)')
change('shown === "settings" && SP_JSX.jsx(SettingsTab,', 'shown === "settings" && SP_JSX.jsx(game.platform === "PS4" ? Ps4SettingsTab : Ps5SettingsTab,')
change('`~/.local/share/KytyPS5-Native/logs/${game.title_id}.log`',
       '`~/.local/share/${game.platform === "PS4" ? "BCCS" : "KytyPS5-Native"}/logs/${game.title_id}.log`')

# The pad of PS4 games.
change('function libraryMenu() {\n', open(f"{here}/pad.js", encoding="utf-8").read() + 'function libraryMenu() {\n')
change('    setMenuGames(s.games);\n    return s;\n', '    setMenuGames(s.games);\n    padSetUp(s);\n    return s;\n')
change('const unpatchMenu = patchLibraryMenu();\n', 'const unwatchPads = watchPads();\n    const unpatchMenu = patchLibraryMenu();\n')
change('            unpatchMenu();\n', '            unwatchPads();\n            unpatchMenu();\n')

# The game's page in Steam: a tab of ours, and our item in the menu of its gear.
change('function libraryMenu() {\n', open(f"{here}/gamepage.js", encoding="utf-8").read() + 'function libraryMenu() {\n')
change('''        const menu = libraryMenu();
        if (!menu?.prototype?.render)
            throw new Error("the library's menu was not found");
        const patch = DFL.afterPatch(''', '''        let patch;
        const add = (menu) => patch ??= DFL.afterPatch(''')
change('''        return () => patch.unpatch();
    }
    catch (e) {
        console.error("BCCS: no item''', '''        const known = libraryMenu();
        const stop = known?.prototype?.render ? void add(known) : onGameMenu(add);
        return () => {
            stop?.();
            patch?.unpatch();
        };
    }
    catch (e) {
        console.error("BCCS: no item''')
change('const unpatchMenu = patchLibraryMenu();\n', 'const unpatchMenu = patchLibraryMenu();\n    const unpatchPage = patchGamePage();\n')
change('            unpatchMenu();\n', '            unpatchMenu();\n            unpatchPage();\n')

# The page with all games.
change('!state.kyty_installed && SP_JSX.jsx(DFL.Field, { label: "Install KytyPS5-Native first", description: "In the plugin\'s side panel"',
       '!state.kyty_installed && SP_JSX.jsx(DFL.Field, { label: "For PS5 games install KytyPS5-Native", description: "In the plugin\'s side panel"')
change('description: `${g.title_id} · ${gigabytes(g.size)}` +', 'description: `${g.platform} · ${g.title_id} · ${gigabytes(g.size)}` +')
change('label: state.games_dir_state === "missing" ? "Games folder not found" : "No games in the folder", description: "A game is a folder with sce_sys/param.json in it, or a .zar archive of one"',
       'label: "No games in the folders", description: "A PS5 game is a folder with sce_sys/param.json in it, or a .zar archive of one; a PS4 game is a folder with eboot.bin and sce_sys/param.sfo"')
start = js.index('SP_JSX.jsx(DFL.DialogControlsSectionHeader, { children: "Games folder" }), ')
end = js.index('] })] }));\n}\n// The refresh rates offered for every game')
js = (js[:start] + 'SP_JSX.jsx(DFL.DialogControlsSectionHeader, { children: "Games folders" }), '
      'folderAction(view, "PS5 games", state.games_dir, state.games_dir_state, state.home, setGamesDir), '
      'folderAction(view, "PS4 games", state.ps4_dir, state.ps4_dir_state, state.home, setPs4Dir), SP_JSX.jsx(DriveRow, { view })' + js[end:])
# The picture of PS5 games goes to the screen without Vulkan: that way knows no HDR yet, and always shows the newest frame.
def drop(begin, end):
    """The part of the page from BEGIN up to END."""
    global js
    i = js.index(begin)
    j = js.index(end, i)
    if js.count(begin) != 1 or j - i > 1200:
        sys.exit(f"not where it was: {begin}")
    js = js[:i] + js[j:]
drop('SP_JSX.jsx(DFL.ToggleField, { label: "HDR"', 'SP_JSX.jsx(DFL.DropdownItem, { label: "Refresh rate"')
drop(', SP_JSX.jsx(DFL.DropdownItem, { label: "Present mode"', '] }));\n}\nfunction AboutTab')
change('children: "Display" }), SP_JSX.jsx(DFL.DropdownItem', 'children: "PS5 games" }), SP_JSX.jsx(DFL.DropdownItem')

# The side panel.
change('SP_JSX.jsxs(SP_JSX.Fragment, { children: [SP_JSX.jsxs(DFL.PanelSection, { children: [', 'SP_JSX.jsxs(SP_JSX.Fragment, { children: [SP_JSX.jsx(HelixRows, { busy, run }), SP_JSX.jsx(DriverRows, { busy, run }), SP_JSX.jsxs(DFL.PanelSection, { title: "PS5 (KytyPS5-Native)", children: [')
change('SP_JSX.jsxs(DFL.PanelSection, { title: "Games", children: [', 'SP_JSX.jsx(Ps4Rows, { state, busy, run }), SP_JSX.jsxs(DFL.PanelSection, { title: "Games", children: [')
change('description: !state.kyty_installed\n                                ? "Install KytyPS5-Native first"\n',
       'description: !state.kyty_installed && !state.ps4_installed\n                                ? "Install KytyPS5-Native or the PS4 layer first"\n')
change('description: "HDR, boot and exit animations"', 'description: "PS5 games: refresh rate, boot and exit animations"')
change('asked === "display" ? asked : "games"', '["display", "steam"].includes(asked) ? asked : "games"')
change('{ id: "display", title: "Display",', '{ id: "steam", title: "HelixSR", content: SP_JSX.jsx(SteamTab, {}) },\n                { id: "display", title: "Display",')
change('state.helper ? "Native mode, root helper running" : "Root helper not running"',
       'state.helper ? "Native mode, root helper running" : state.games.some((g) => g.platform === "PS5") ? "Root helper not running" : "Its root helper comes with the first PS5 game"')
left = [line.strip()[:120] for line in js.splitlines() if re.search(r"kytyps5-native(?!\.c)", line)]
if left:
    sys.exit(f"still KytyPS5-Native's own: {left}")

os.makedirs(f"{out}/dist")
os.makedirs(f"{out}/py_modules")
open(f"{out}/dist/index.js", "w", encoding="utf-8").write(js)
shutil.copy(f"{up}/main.py", f"{out}/py_modules/kyty_plugin.py")
shutil.copy(f"{here}/../ps4/bccs_ps4game.py", f"{out}/py_modules/")
shutil.copy(f"{up}/install-helper.sh", out)
shutil.copy(f"{up}/LICENSE", out)
shutil.copy(f"{here}/main.py", out)
shutil.copy(f"{here}/helix_steam.py", out)
shutil.copy(f"{here}/pad_layout.py", f"{out}/py_modules/")  # Decky does not look for modules beside main.py
shutil.copy(f"{here}/plugin.json", out)
open(f"{out}/package.json", "w").write(open(f"{here}/package.json").read().replace("@VERSION@", version))
open(f"{out}/RELEASE", "w").write(version + "\n")
