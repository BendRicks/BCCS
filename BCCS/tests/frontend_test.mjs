// The plugin's interface without Steam: node frontend_test.mjs PLUGIN_FOLDER ANSWERS.json
// ANSWERS.json: what the backend really answers, from backend_test.py.
// A small stand-in for React, Decky and SteamClient: which shortcuts are made, and that every page renders.
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";
import { copyFileSync, mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";

let checks = 0;
const ok = (what, cond) => { checks++; if (!cond) { console.error("FAIL", what); process.exit(1); } };
const same = (what, a, b) => ok(`${what}\n  is     ${JSON.stringify(a)}\n  wanted ${JSON.stringify(b)}`, JSON.stringify(a) === JSON.stringify(b));

// React: hooks kept per component's place in the tree.
let hooks = [], at = 0, effects = [];
const Fragment = Symbol("Fragment");
globalThis.SP_REACT = {
    createContext: undefined,
    createElement: (type, props, ...children) => ({ type, props: { ...props, children } }),
    useState(first) { const h = hooks, i = at++; if (!(i in h)) h[i] = typeof first === "function" ? first() : first; return [h[i], (v) => { h[i] = typeof v === "function" ? v(h[i]) : v; }]; },
    useRef(v) { const h = hooks, i = at++; return (h[i] ??= { current: v }); },
    useEffect(f) { const h = hooks, i = at++; if (!h[i]) { h[i] = true; effects.push(f); } },
};
const jsx = (type, props, key) => ({ $$typeof: Symbol.for("react.element"), type, props, key });
globalThis.SP_JSX = { Fragment, jsx, jsxs: jsx };
const stores = new Map();
function render(node, path = "0") {   // -> every element that is Decky's or HTML, flat
    if (node === null || node === undefined || typeof node !== "object") return node === undefined || typeof node === "boolean" || node === null ? [] : [String(node)];
    if (Array.isArray(node)) return node.flatMap((n, i) => render(n, `${path}.${n?.key ?? i}`));
    ok(`an element without a type at ${path}`, node.type !== undefined);
    if (typeof node.type === "function") {
        const id = `${path}:${node.type.name}`;
        if (!stores.has(id)) stores.set(id, []);
        hooks = stores.get(id); at = 0;
        return render(node.type(node.props ?? {}), id);
    }
    return [node, ...render(node.props?.children, `${path}/`), ...(node.type === "Tabs" ? node.props.tabs.flatMap((t) => render(t.content, `${path}/${t.id}`)) : [])];
}
const tick = () => new Promise((r) => setImmediate(r));
async function open(component, fresh = true) {
    if (fresh) stores.clear();
    let out;
    for (let i = 0; i < 6; i++) { effects = []; out = render(component); for (const f of effects) f(); for (let n = 0; n < 5; n++) await tick(); }
    return out;
}
const labels = (tree) => tree.flatMap((n) => (typeof n === "string" ? [n] : [n.props?.label, n.props?.title].filter((s) => typeof s === "string")));
const row = (tree, label) => tree.find((n) => n.props?.label === label);

// Decky's ways into Steam, and Steam's one manager of menus.
const patchOf = (before) => (of, name, f) => {
    const was = of[name];
    of[name] = function (...a) { if (before) { f.call(this, a); return was.apply(this, a); } return f.call(this, a, was.apply(this, a)); };
    return { unpatch: () => { of[name] = was; } };
};
const inTree = (n, f) => { if (!n || typeof n !== "object") return null; if (f(n)) return n; for (const c of [n.props?.children].flat()) { const r = inTree(c, f); if (r) return r; } return null; };
class Manager { CreateContextMenuInstance(menu) { return menu; } }
const manager = new Manager(), menus = { GetContextMenuManagerFromWindow: () => manager };
const pagePatches = new Map();

// Decky.
const params = {};
globalThis.DFL = new Proxy({ useParams: () => params, GamepadButton: {}, staticClasses: { Title: "t" }, findVar: (f) => [undefined, 1, manager, notices].find(f), findModuleByExport: (f) => (f(menus) ? menus : undefined), beforePatch: patchOf(true), afterPatch: patchOf(false), fakeRenderComponent: (c) => c({}), findInReactTree: inTree, Navigation: { Navigate() {}, CloseSideMenus() {} }, NavEntryPositionPreferences: {} }, { get: (o, k) => (k in o ? o[k] : k) });
const routes = {}, toasts = [], picked = [];
const calls = [];
let state, game, helix, driver;
const backend = {
    get_state: () => structuredClone(state), get_game: () => structuredClone(game), latest_release: () => ({ tag: "KytyPS5-Native-2026-12-18-aab8ba4", kyty_url: "bundled", plugin_url: "" }),
    get_helix: () => structuredClone(helix), install_helix: () => { helix.installed = true; helix.version = helix.offered; return { ok: true }; },
    get_driver: () => structuredClone(driver), set_driver: (on) => { Object.assign(driver, { on, restart: true }); return { ok: true }; }, install_driver: () => { driver = structuredClone(real.driver); return { ok: true }; },
    get_drives: () => structuredClone(drives), connect_drives: () => { drives.open.push({ label: drives.loose.pop(), games: true }); return { ok: true }; },
    get_steam_games: () => structuredClone(real.steam), set_steam_helix: (f, on) => { const g = real.steam.games.find((x) => x.folder === f); g.on = on; return structuredClone(real.steam); },
    set_steam_fg: (f, n) => { const g = real.steam.games.find((x) => x.folder === f); g.fg = n; return structuredClone(real.steam); },
    get_patches: () => ({ state: "none", mods: [], others: [], credits: [] }), get_art: () => ({ icon: "", pic: "" }), get_cached_art: () => ({ capsule: "C", hero: "H", wide: "W" }),
    get_pad: () => structuredClone(real.pad),
    set_game: (id, appid, keep, path) => { const g = state.games.find((x) => x.title_id === id); if (g) { g.appid = appid; g.shortcut_path = path; } else delete state.gone[id]; return { ok: true }; },
};
globalThis.window = globalThis;
window.__DECKY_SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED_deckyLoaderAPIInit = { connect: (v, name) => {
    ok("Decky knows it as BCCS", name === "BCCS");
    return { _version: 2, callable: (name) => async (...a) => { calls.push([name, ...a]); return (backend[name] ?? (() => ({ ok: true })))(...a); },
        routerHook: { addRoute: (p, c) => { routes[p] = c; }, removeRoute: (p) => { delete routes[p]; }, addPatch: (p, f) => { pagePatches.set(p, f); return f; }, removePatch: (p, f) => { if (pagePatches.get(p) === f) pagePatches.delete(p); } }, toaster: { toast: (t) => toasts.push(t) },
        openFilePicker: async (...a) => { picked.push(a); return { path: "/run/media/deck/SD/PS4" }; } };
} };

// Steam.
const shortcuts = new Map(); let next = 100;
const storage = new Map();
globalThis.localStorage = { getItem: (k) => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, v) };
globalThis.requestAnimationFrame = (f) => f();
const set = (field) => (id, v) => { shortcuts.get(id)[field] = v; };
window.SteamClient = { Settings: { GetCurrentLanguage: async () => "russian" }, Apps: {
    AddShortcut: async (display_name, exe) => { shortcuts.set(++next, { appid: next, app_type: 1073741824, display_name, exe, art: [] }); return next; },
    SetShortcutName: set("display_name"), SetShortcutExe: set("exe"), SetShortcutStartDir: set("dir"), SetShortcutLaunchOptions: set("options"), SetShortcutIcon: set("icon"),
    SetCustomArtworkForApp: async (id, data, type, kind) => { shortcuts.get(id).art.push(kind); }, RemoveShortcut: (id) => shortcuts.delete(id) } };
// Steam's notices before a start, as its own class has them: shown once, whatever the game.
class Notices { seen = new Set(); BHasUserSeenInterstitial(n, appid) { return this.seen.has(n); } MarkInterstitialSeen(n, appid) { this.seen.add(n); } }
const notices = new Notices();
window.ControllerStore = { GetController: () => (pads.type ? { eControllerType: pads.type } : undefined) };
// Steam's pads: the layout chosen for a game, or Steam's own for the pad in hand.
const pads = { gyro: [], type: undefined, kind: "", chosen: new Map(), known: true, asked: 0, changed: null };
const steamsOwn = () => pads.type ? "default://the game" : `template://${pads.kind}_gamepad_joystick.vdf`;
window.SteamClient.Input = { RequestGyroActive: async (pad, on) => { pads.gyro.push([pad, on]); }, RegisterForActiveControllerChanges: (f) => { pads.changed = f; return { unregister() { pads.changed = null; } }; },
    GetConfigForAppAndController: async (id) => (pads.kind ? { URL: pads.chosen.get(id) ?? steamsOwn(), nControllerType: pads.type, bConfigurationEnabled: true } : { unControllerIndex: 0, bConfigurationEnabled: false }),
    GetControllerMappingString: async () => pads.map,
    SetSelectedConfigForApp: async (id, pad, url) => { pads.asked++; if (pads.known) pads.chosen.set(id, url); }, ClearSelectedConfigForApp: async (id) => pads.chosen.delete(id) };
window.appStore = { get allApps() { return [...shortcuts.values()]; }, GetAppOverviewByAppID: (id) => shortcuts.get(id) ?? null, GetCustomHeroImageURLs: () => ["/hero.png"] };

const H = "/home/deck", KYTY = `${H}/.local/share/KytyPS5-Native`, PS4 = `${H}/.local/share/BCCS/ps4`;
const drives = { open: [], loose: ["T7 Shield"] };
const real = JSON.parse(readFileSync(process.argv[3]));
const has = (what, ours, theirs) => ok(`the backend's ${what} has ${Object.keys(ours).filter((k) => !(k in theirs))}`, Object.keys(ours).every((k) => k in theirs));
const realGame = (p) => real.state.games.find((g) => g.platform === p);
helix = structuredClone(real.helix);
driver = { ...real.driver, version: "", on: false, restart: false };
let five = { platform: "PS5", title_id: "PPSA00001", name: "Five", path: `${H}/Games/PS5/PPSA00001`, icon: "/i5", size: 5e9, appid: 0, keep_steam: false, shortcut_path: "" };
let blood = { platform: "PS4", title_id: "CUSA03173", name: "Bloodborne™", path: `${H}/Games/PS4/Bloodborne`, icon: "/i4", size: 3e10, appid: 0, keep_steam: false, shortcut_path: "", runner: `${PS4}/run-ps4.sh`, start_dir: PS4, fps: "0" };
state = { games: [five, blood], gone: {}, home: H, games_dir: `${H}/Games/PS5`, games_dir_state: "ok", ps4_dir: `${H}/Games/PS4`, ps4_dir_state: "ok", runner: `${KYTY}/kytyps5-run.sh`, kyty_dir: KYTY,
    kyty_installed: false, kyty_version: "", kyty_previous: "", ps4_installed: false, ps4_version: "", ps4_payload: "1.0.0", kyty_plugin: true, plugin_version: "1.0.0", plugin_release: "", channel: "release", game_running: false,
    ps5_apu: true, kernel: { method: "grub", items: [], all_ok: false, reboot: false, ours: false }, art_version: 2 };
has("PS5 game", five, realGame("PS5")); has("PS4 game", blood, realGame("PS4")); has("state", state, real.state);
five = { ...realGame("PS5"), ...five }; blood = { ...realGame("PS4"), ...blood };
state = { ...real.state, ...state, games: [five, blood] };

// Timers of the plugin itself are run by hand.
let auto; const realTimeout = globalThis.setTimeout;
globalThis.setTimeout = (f, ms, ...a) => { if (ms === 15000) { auto = f; return 0; } return realTimeout(f, ms === 500 ? 0 : ms, ...a); };
let motionBeat; globalThis.setInterval = (f, ms) => { if (ms === 3000) motionBeat = f; return 0; };
console.error = ((real) => (...a) => { real(...a); process.exitCode = 1; })(console.error);

const at2 = `${mkdtempSync(`${tmpdir()}/bccs-`)}/index.mjs`;
copyFileSync(resolve(process.argv[2], "dist/index.js"), at2);
const plugin = (await import(pathToFileURL(at2))).default();
const sync = async () => { await auto(); await new Promise((r) => realTimeout(r, 60)); };

await sync();
same("nothing installed: no shortcuts that start nothing", shortcuts.size, 0);
state.ps4_installed = true; state.ps4_version = "1.0.0";
shortcuts.set(7, { appid: 7, app_type: 1073741824, display_name: "Bloodborne D2 Display", exe: "x", art: [] });
await sync();
same("only PS4 installed: only the PS4 game", [...shortcuts.values()].map((s) => s.display_name), ["Bloodborne D2 Display", "Bloodborne™ (PS4)"]);
const b = shortcuts.get(101);
same("the PS4 shortcut", [b.exe, b.dir, b.options, b.icon, b.art], [`"${PS4}/run-ps4.sh"`, `"${PS4}/"`, `"${H}/Games/PS4/Bloodborne"`, "/i4", [0, 1, 3]]);
state.kyty_installed = true; state.kyty_version = "KytyPS5-Native-2026-12-18-aab8ba4";
await sync();
const f = shortcuts.get(102);
same("the PS5 shortcut, as Kyty's plugin makes it", [f.display_name, f.exe, f.dir, f.options], ["Five (PS5)", `"${KYTY}/kytyps5-run.sh"`, `"${KYTY}/"`, `"${H}/Games/PS5/PPSA00001" --console-language=8`]);
let before = calls.length;
await sync();
ok("nothing changed: nothing written again", !calls.slice(before).some(([n]) => n === "set_game") && shortcuts.size === 3);
state.games = [blood]; state.gone = { PPSA00001: { appid: 102 } };
await sync();
ok("a deleted game's shortcut goes, others stay", !shortcuts.has(102) && shortcuts.has(101) && shortcuts.has(7));
blood.appid = 0;
await sync();
ok("lost settings: the same shortcut is taken over", shortcuts.size === 2 && blood.appid === 101);
state.games = [five, blood];

helix.installed = false; helix.version = "";
let tree = await open(plugin.content);
ok("the panel shows both halves", ["PS5 (KytyPS5-Native)", "PS4", "Games", "1.0.0", "KytyPS5-Native's own plugin is installed too"].every((s) => labels(tree).includes(s)));
ok("HelixSR comes first, and is offered", labels(tree).indexOf("HelixSR") < labels(tree).indexOf("PS5 (KytyPS5-Native)") && !row(tree, "HelixSR"));
const get = tree.find((n) => n.type === "ButtonItem" && [n.props.children].flat().includes("Install HelixSR"));
await get.props.onClick();
tree = await open(plugin.content);
ok("installed: no more button, and no switch: PS4 games have it on their page", !row(tree, "HelixSR") && !tree.some((n) => n === "Install HelixSR") && tree.some((n) => n.type === "ButtonItem" && [n.props.children].flat().includes("Steam games")));
const button2 = (tree, text) => tree.find((n) => n.type === "ButtonItem" && [n.props.children].flat().includes(text));
tree = await open(plugin.content);
ok("the graphics driver is offered, not put in", button2(tree, "Install mesh shaders") && !row(tree, "Mesh shaders") && !button2(tree, "Restart Steam now"));
await button2(tree, "Install mesh shaders").props.onClick();
tree = await open(plugin.content);
ok("installed: on after Steam's restart", row(tree, "Mesh shaders").props.checked && row(tree, "Mesh shaders").props.description === "On from Steam's next start" && !button2(tree, "Install mesh shaders"));
await button2(tree, "Restart Steam now").props.onClick();
ok("the restart is asked for", calls.some(([n]) => n === "restart_steam"));
Object.assign(driver, { restart: false, active: true });
tree = await open(plugin.content);
ok("in use", row(tree, "Mesh shaders").props.description.startsWith("Working") && !button2(tree, "Restart Steam now"));
await row(tree, "Mesh shaders").props.onChange(false);
ok("switched off", !driver.on && row(await open(plugin.content), "Mesh shaders").props.description === "Off from Steam's next start");
Object.assign(driver, { on: true, error: "it does not load in this SteamOS" });
ok("the reason when it is not used", row(await open(plugin.content), "Mesh shaders").props.description.endsWith("it does not load in this SteamOS"));
driver = { ...driver, offered: "", version: "" };
ok("nothing of it on another GPU", !labels(await open(plugin.content)).includes("Graphics driver"));
state.kyty_installed = false;
tree = await open(plugin.content);
ok("the panel without Kyty offers it", labels(tree).includes("Install"));
state.kyty_installed = true;

const page = Object.keys(routes).find((r) => !r.includes("game")), gamePage = Object.keys(routes).find((r) => r.includes("game"));
tree = await open(SP_JSX.jsx(routes[page], {}));
ok("the page lists both games", ["Five", "Bloodborne™"].every((s) => labels(tree).some((l) => l.includes(s))));
const folder = row(tree, "PS4 games");
ok("the PS4 folder's row", folder?.props.description.startsWith(`${H}/Games/PS4.`));
const button = tree[tree.indexOf(folder) + 1];
await button.props.onClick();
ok("a chosen folder is saved", calls.some((c) => c[0] === "set_ps4_dir" && c[1] === "/run/media/deck/SD/PS4"));
const loose = row(tree, "External drives");
ok("a drive nobody opened is offered", loose?.props.description.includes("T7 Shield"));
await tree[tree.indexOf(loose) + 1].props.onClick();
tree = await open(SP_JSX.jsx(routes[page], {}));
ok("and is open then", !row(tree, "External drives").props.description.includes("Not connected") && drives.open.length === 1);

params.tab = "steam";
tree = await open(SP_JSX.jsx(routes[page], {}));
ok("Steam games open as asked", tree.find((n) => n.type === "Tabs").props.activeTab === "steam");
ok("one can be switched on, those with an anti-cheat or without an upscaler not", row(tree, "A Game").props.disabled === false && row(tree, "B").props.disabled && row(tree, "C").props.disabled);
await row(tree, "A Game").props.onChange(true);
tree = await open(SP_JSX.jsx(routes[page], {}));
ok("switched on: what to choose in the game", row(tree, "A Game").props.checked && row(tree, "A Game").props.description === "On. In the game's graphics settings choose AMD FSR");
ok("no frame generation where the game has none", !row(tree, "A Game: frame generation") && !row(tree, "B: frame generation"));
real.steam.games[0].fg_can = real.steam.games[1].fg_can = true;
tree = await open(SP_JSX.jsx(routes[page], {}));
ok("offered where it can work, never beside an anti-cheat", row(tree, "A Game: frame generation").props.selectedOption === 0 && !row(tree, "B: frame generation"));
await row(tree, "A Game: frame generation").props.onChange({ data: 2 });
ok("2x is asked for", calls.some((c) => c.join() === `set_steam_fg,${real.steam.games[0].folder},2`));
tree = await open(SP_JSX.jsx(routes[page], {}));
ok("and shown", row(tree, "A Game: frame generation").props.selectedOption === 2);
params.tab = undefined;
params.titleId = "CUSA03173";
game = { ...blood, ...real.ps4, name: blood.name, appid: 101 };
tree = await open(SP_JSX.jsx(routes[gamePage], {}));
ok("a PS4 game: its settings, no PS5 tabs", labels(tree).includes("HDR of the TV") && !labels(tree).includes("Renderer") && !labels(tree).includes("Patches") && !labels(tree).includes("Add-ons"));
const datas = (label) => row(tree, label).props.rgOptions.map((o) => o.data).join();
ok("the language: Steam's at first, thirty to choose", row(tree, "Language").props.selectedOption === "steam" && datas("Language").split(",").length === 30 && datas("Language").includes("polish"));
ok("no upscaler at first, HelixSR to choose", row(tree, "Upscaler").props.selectedOption === "off" && datas("Upscaler") === "off,on,helix" && !row(tree, "Upscaled to"));
ok("the game's own rate, 30 to 60 in steps of 5", row(tree, "Frames per second").props.selectedOption === "own" && datas("Frames per second") === "own,60,55,50,45,40,35,30");
await row(tree, "Frames per second").props.onChange({ data: "60" });
ok("the rate is saved", calls.some((c) => c.join() === "set_ps4_setting,CUSA03173,fps,60"));
await row(tree, "Upscaler").props.onChange({ data: "helix" });
ok("an upscaler can be chosen", calls.some((c) => c.join() === "set_ps4_setting,CUSA03173,upscale,helix"));
ok("no frame generation at first", row(tree, "Frame generation").props.selectedOption === "off" && datas("Frame generation") === "off,25,33,50");
await row(tree, "Frame generation").props.onChange({ data: "50" });
ok("frame generation can be chosen", calls.some((c) => c.join() === "set_ps4_setting,CUSA03173,frames,50"));
Object.assign(game, { frames: "50" });
tree = await open(SP_JSX.jsx(routes[gamePage], {}));
ok("it sets the frames per second itself", !row(tree, "Frames per second") && row(tree, "Frame generation").props.selectedOption === "50");
Object.assign(game, { frames: "off", makes_frames: false });
tree = await open(SP_JSX.jsx(routes[gamePage], {}));
ok("no frame generation without HelixSR's package", !row(tree, "Frame generation"));
Object.assign(game, { makes_frames: true, helix: false, fps: "own", upscale: "on", rows: 2160 });
tree = await open(SP_JSX.jsx(routes[gamePage], {}));
ok("HelixSR not where it is not installed", datas("Upscaler") === "off,on");
ok("its height", row(tree, "Upscaled to").props.selectedOption === "auto" && datas("Upscaled to") === "auto,2160,1800,1440");
await row(tree, "Upscaled to").props.onChange({ data: "1440" });
ok("the height is saved", calls.some((c) => c.join() === "set_ps4_setting,CUSA03173,out,1440"));
Object.assign(game, { rows: 1440, out: "auto", rate: { own: 30, held: false, mods: false } });
tree = await open(SP_JSX.jsx(routes[gamePage], {}));
ok("no height above the screen's", datas("Upscaled to") === "auto,1440");
ok("a limit the layer can lift", datas("Frames per second") === "own,60,55,50,45,40,35,30" && row(tree, "Frames per second").props.rgOptions[0].label === "The game's own (30)"
    && row(tree, "Frames per second").props.description.includes("Too fast? Go back to the game's own"));
game.rate = { own: 30, held: true, mods: false };
tree = await open(SP_JSX.jsx(routes[gamePage], {}));
ok("such a game: every second picture only", datas("Frame generation") === "off,50");
ok("a game that keeps its limit", datas("Frames per second") === "own,30" && row(tree, "Frames per second").props.description.startsWith("This game keeps its own limit: a mod is needed"));
game = { ...five, ...real.ps5, addons_known: true };
params.titleId = "PPSA00001";
tree = await open(SP_JSX.jsx(routes[gamePage], {}));
ok("a PS5 game: Kyty's own page", ["Patches", "Add-ons", "Settings", "About"].every((s) => labels(tree).includes(s))&& !labels(tree).includes("HDR of the TV"));
const settingsTab = tree.find((n) => n.props?.onActivate && render(n.props.children).includes("Settings"));
(settingsTab.props.onActivate ?? settingsTab.props.onClick)();
tree = await open(SP_JSX.jsx(routes[gamePage], {}), false);
await row(tree, "Frames per second, at most").props.onChange({ data: "55" });
await row(tree, "Steam while it runs").props.onChange({ data: "keep" });
ok("what becomes of Steam is saved", calls.some((c) => c.join() === "set_steam_mode,PPSA00001,keep"));
const beside = async (steam, steam_short) => { game = { ...game, steam, steam_short }; const t = (await open(SP_JSX.jsx(routes[gamePage], {}))).find((n) => n.props?.onActivate && render(n.props.children).includes("Settings"));
    (t.props.onActivate ?? t.props.onClick)(); return row(await open(SP_JSX.jsx(routes[gamePage], {}), false), "Steam while it runs").props.description; };
const SHORT = "The memory was short last time";
ok("Steam stays: nothing about short memory", !(await beside("auto", false)).includes(SHORT));
ok("short memory: the page says why Steam is unloaded", (await beside("auto", true)).includes(SHORT));
await row(tree, "Upscaler").props.onChange({ data: "fsr1" });
ok("a PS5 game's upscaler is saved", calls.some((c) => c.join() === "set_ps5_upscale,PPSA00001,fsr1"));
ok("a PS5 game's limit is saved", calls.some((c) => c.join() === "set_fps_cap,PPSA00001,55"));

// Steam's own page of a game: its parts have no names, one is a class that puts its own "render" over ours after the
// first time, and the part with the tabs comes as a context's value.
const LIBRARY = "/library/app/:appid";
let given;
const context = { $$typeof: Symbol.for("react.context") };
const STEAM_TABS = ["WhatsNew", "YourStuff", "Community", "GameInfo"];
const TabRow = { $$typeof: Symbol.for("react.memo"), type: () => null };
const Strip = (p) => jsx(TabRow, { tabs: STEAM_TABS.map((id) => ({ id, title: `#${id}`, content: null })), activeTab: "GameInfo", overview: undefined });
const Body = (p) => jsx("div", { children: [null, jsx(Strip, { ...p, setSections: 1 })] });
const Reader = (p) => jsx(given, p);
class Sections { constructor(p) { this.props = p; } render() { Object.defineProperty(this, "render", { value: () => jsx("div", { children: [jsx(Reader, this.props)] }) }); return this.render(); } }
const Inner = { $$typeof: Symbol.for("react.memo"), type: (p) => jsx("div", { children: jsx(Sections, p) }) };
const Outer = { $$typeof: Symbol.for("react.memo"), type: (p) => p.renderFunc() };
const steamPage = (appid) => ({ path: LIBRARY, children: jsx(Outer, { renderFunc: drawPage[appid] ??= () => jsx(context, { value: Body, children: jsx(Inner, { overview: { appid }, details: {} }) }) }) });
const drawPage = {};
function drawSteam(node, seen) {
    if (Array.isArray(node)) return node.forEach((n) => drawSteam(n, seen));
    if (!node || typeof node !== "object") return;
    const t = node.type;
    seen.types.push(t);
    if (node.props.tabs) seen.tabs = node.props.tabs;
    if (t === context) given = node.props.value;
    const f = typeof t === "function" ? t : t?.type;
    drawSteam(typeof t === "string" || t === context ? node.props.children : f.prototype?.render ? new f(node.props).render() : f(node.props), seen);
}
const steamTabs = (appid) => { const seen = { types: [] }; const route = steamPage(appid); drawSteam((pagePatches.get(LIBRARY)?.(route) ?? route).children, seen); return seen; };
for (const g of [five, blood]) {
    const id = state.games.find((x) => x.title_id === g.title_id).appid;
    const first = steamTabs(id), again = steamTabs(id);
    same(`${g.platform}: a tab of ours after Steam's`, first.tabs.map((t) => t.id), [...STEAM_TABS, "BCCS"]);
    ok(`${g.platform}: drawn again, the page keeps its parts`, first.types.length === again.types.length && first.types.every((t, i) => t === again.types[i]));
    game = g === five ? { ...five, ...real.ps5, addons_known: true } : { ...blood, ...realGame("PS4"), ...real.ps4, addons_known: true };
    tree = await open(first.tabs.at(-1).content);
    ok(`${g.platform}: its settings are in the tab`, labels(tree).includes(g === five ? "Frames per second, at most" : "Frames per second") && labels(tree).includes("Steam while it runs"));
}
game = null;
tree = await open(steamTabs(state.games[0].appid).tabs.at(-1).content);
ok("a game that is gone: said so", labels(tree).some((l) => l.includes("not in the games folder")));
same("another game's page is Steam's own", steamTabs(4).tabs.map((t) => t.id), STEAM_TABS);

// The menu of a game: known from the first time Steam opens one.
class GameMenu { constructor(p) { this.props = p; } GetTargetApps() { return [this.props.overview]; } render() { return jsx("Menu", { children: [jsx("MenuItem", { onSelected: () => 0 }), jsx(Fragment, { children: [jsx("MenuItem", { onSelected: () => this.props.navigator.AppProperties(1) })] })] }); } }
const openMenu = (appid) => { const m = manager.CreateContextMenuInstance(jsx((p) => jsx(GameMenu, { navigator: 1, ...p }), { overview: { appid } })); const { type, props } = m.type(m.props); return new type(props).render().props.children.map((i) => i.props.children).filter((c) => typeof c === "string"); };
for (const n of [1, 2]) same(`the game's menu, time ${n}`, openMenu(state.games[0].appid), ["BCCS..."]);
same("another game's menu", openMenu(4), []);
manager.CreateContextMenuInstance(jsx(() => null, {}));

// The pad: Steam's sign for games that know the DualShock 4, and the layout with the console's names.
class Overview { constructor(o) { Object.assign(this, o); } BHasStoreCategory(c) { return c === 28; } }
const ps4Id = state.games.find((g) => g.platform === "PS4").appid, ps5Id = state.games.find((g) => g.platform === "PS5").appid;
for (const [id, s] of shortcuts) shortcuts.set(id, new Overview(s));
await sync();
const sign = (id) => [28, 56, 58, 1].map((c) => shortcuts.get(id).BHasStoreCategory(c)).join();
same("the signs: DualShock on PS4 games, DualSense on PS5 games", [sign(ps4Id), sign(ps5Id), sign(7)], ["true,true,false,false", "true,false,true,false", "true,false,false,false"]);
const plug = async (kind) => { pads.kind = kind; pads.changed({ nActiveController: 0 }); await new Promise((r) => realTimeout(r, 20)); };
await plug("controller_xboxone");
const OURS = "template://controller_xboxone_bccs_ps4.vdf";
same("no layout of ours at hand: Steam's own", [pads.asked, pads.chosen.size], [0, 0]);
state.pad_layout = ["controller_xboxone"]; await sync();
same("PS4 and PS5 games start from the layout with a touch pad, others do not", [...pads.chosen].sort(), [[ps4Id, OURS], [ps5Id, OURS]].sort());
pads.chosen.delete(ps4Id); await plug("controller_xboxone"); await sync();
same("whoever goes back to Steam's keeps it", [...pads.chosen], [[ps5Id, OURS]]);
await plug("controller_mobile_touch"); pads.chosen.clear(); await sync(); same("a pad without a layout of ours: Steam's", pads.chosen.size, 0);
storage.delete("bccs-pad-layouts"); pads.kind = ""; pads.chosen.set(ps4Id, "autosave://mine"); await plug("controller_xboxone");
same("the player's own layout stays", pads.chosen.get(ps4Id), "autosave://mine");
storage.delete("bccs-pad-layouts"); pads.chosen.clear(); pads.known = false; pads.asked = 0; await sync(); await sync();
same("Steam does not take it: asked once for each, and its own stays", [pads.asked, pads.chosen.size], [2, 0]);
storage.delete("bccs-pad-layouts"); pads.known = true; pads.type = 50; state.pad_layout = ["controller_switch_pro"]; await sync(); await plug("8bitdo");
same("a real pad's untouched layout is default://: ours by the pad's number", [...new Set(pads.chosen.values())], ["template://controller_switch_pro_bccs_ps4.vdf"]);
pads.chosen.clear(); await plug("8bitdo"); same("and once only", pads.chosen.size, 0);
state.pad_layout = ["controller_generic", "controller_generic_no_view"]; pads.type = 30;
for (const [map, kind] of [["", "generic"], ["03,Pad,a:b0,back:b6,start:b7,", "generic"], ["03,Pad,a:b0,start:b7,", "generic_no_view"], [undefined, "generic"]]) {
    storage.delete("bccs-pad-layouts"); pads.chosen.clear(); pads.map = map; await sync(); await plug("generic");
    same(`a pad described by its owner, ${map}`, [...new Set(pads.chosen.values())], [`template://controller_${kind}_bccs_ps4.vdf`]);
}
notices.MarkInterstitialSeen(7, 7); const seen = (n, id) => notices.BHasUserSeenInterstitial(n, id);
same("Steam's notice about a translated pad: once per game of ours, the rest as Steam has it", [seen(7, ps4Id), seen(7, ps5Id), seen(7, 7), seen(1, ps4Id)], [false, false, true, false]);
notices.MarkInterstitialSeen(7, ps4Id); same("seen for one game", [seen(7, ps4Id), seen(7, ps5Id)], [true, false]);
pads.type = 50; same("another kind of pad: again", seen(7, ps4Id), false);
pads.type = 34; same("a DualShock: Steam's own rule", seen(7, ps4Id), true); pads.type = 50; pads.chosen.clear();
window.SteamUIStore = { RunningApps: [] }; motionBeat(); same("no game: the sensor is left alone", pads.gyro, []);
window.SteamUIStore.RunningApps = [{ appid: 7 }]; motionBeat(); same("another game: left alone too", pads.gyro, []);
window.SteamUIStore.RunningApps = [{ appid: ps4Id }]; motionBeat(); motionBeat(); window.SteamUIStore.RunningApps = []; motionBeat(); motionBeat();
same("a game of ours: Steam is asked for the motion sensor, and to stop once it is over", pads.gyro, [[0, true], [0, true], [0, false]]);
storage.delete("bccs-pad-layouts"); pads.type = 77; await plug("unknown"); same("an unknown number: Steam's", pads.chosen.size, 0); pads.type = undefined;
game = { ...blood, ...realGame("PS4"), ...real.ps4, addons_known: true };
tree = await open(steamTabs(ps4Id).tabs.at(-1).content);
const PAD = "Made for a DualShock 4, any gamepad works";
ok("the page lists the buttons", row(tree, PAD).props.description.startsWith("Cross = A · Circle = B · ") && row(tree, PAD).props.description.includes("Touch pad = View"));

const drawn = [GameMenu.prototype.render, Manager.prototype.CreateContextMenuInstance];
plugin.onDismount();
ok("it leaves nothing behind", Object.keys(routes).length === 0 && pagePatches.size === 0 && GameMenu.prototype.render !== drawn[0] && Manager.prototype.CreateContextMenuInstance !== drawn[1]);
same("and so are the games' signs", [sign(ps4Id), pads.changed], ["true,false,false,false", null]);
pads.type = 50; same("and Steam's notices", [notices.BHasUserSeenInterstitial(7, ps5Id), Object.keys(notices)], [true, ["seen"]]);
same("the menu is Steam's own again", openMenu(state.games[0].appid), []);
console.log(`interface: ${checks} checks passed`);
