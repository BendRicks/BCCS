// --- BCCS: PS4 games --------------------------------------------------------------------------------
const setPs4Dir = callable("set_ps4_dir");
const setPs4Setting = callable("set_ps4_setting");
const installPs4 = callable("install_ps4");
// Only games whose half of BCCS is installed get a shortcut: it would start nothing.
const ready = (s) => s.games.filter((g) => (g.platform === "PS4" ? s.ps4_installed : s.kyty_installed));
const setFpsCap = callable("set_fps_cap");
const setSteamMode = callable("set_steam_mode");
const setPs5Upscale = callable("set_ps5_upscale");
const UPSCALE_PS5 = [["off", "Off: the game's own picture"], ["fsr1", "FSR 1"]];
const UPSCALE_PS4 = [["off", "Off: the game's own picture"], ["on", "FSR 1"], ["helix", "HelixSR (FSR 4)"]];
const OUT_PS4 = [["auto", "By itself"], ["2160", "2160 rows (4K)"], ["1800", "1800 rows"], ["1440", "1440 rows"]];
const FRAMES_PS4 = [["off", "Off"], ["25", "1 in 4: 45 drawn, 15 made"], ["33", "1 in 3: 40 drawn, 20 made"], ["50", "1 in 2: 30 drawn, 30 made"]];
// By Steam's names, each in its own language: whoever looks for theirs can read it.
const LANG_PS4 = [["steam", "As Steam"], ["english", "English"], ["russian", "Русский"], ["ukrainian", "Українська"], ["polish", "Polski"], ["german", "Deutsch"],
    ["french", "Français"], ["italian", "Italiano"], ["spanish", "Español (España)"], ["latam", "Español (Latinoamérica)"], ["portuguese", "Português"],
    ["brazilian", "Português (Brasil)"], ["dutch", "Nederlands"], ["czech", "Čeština"], ["hungarian", "Magyar"], ["romanian", "Română"], ["greek", "Ελληνικά"],
    ["turkish", "Türkçe"], ["swedish", "Svenska"], ["danish", "Dansk"], ["norwegian", "Norsk"], ["finnish", "Suomi"], ["arabic", "العربية"], ["japanese", "日本語"],
    ["koreana", "한국어"], ["schinese", "简体中文"], ["tchinese", "繁體中文"], ["thai", "ไทย"], ["vietnamese", "Tiếng Việt"], ["indonesian", "Bahasa Indonesia"]];
const STEAM_PS4 = [["lean", "Keep it small"], ["full", "Leave it as it is"], ["unload", "Unload it"]];
const STEAM_PS5 = [["auto", "Keep it small"], ["keep", "Always keep it"], ["unload", "Unload it"]];
const steps = (from, to) => Array.from({ length: (from - to) / 5 + 1 }, (_, i) => String(from - 5 * i)).map((n) => [n, n]);
const FPS_PS5 = [["0", "As the game has it"], ...steps(120, 30)];
const HDR = [
    ["off", "Off while it runs"],
    ["keep", "As in the Steam menu"],
];
function Ps4SettingsTab({ game, setGame }) {
    const change = async (name, value) => {
        setGame((g) => g && { ...g, [name]: value });
        const r = await setPs4Setting(game.title_id, name, value);
        if (!r.ok) {
            toast(r.log || "failed", game.name);
            setGame(await getGame(game.title_id));
        }
    };
    const options = (rows) => rows.map(([data, label]) => ({ data, label }));
    const own = game.rate.own;
    // A game that waits by itself cannot be lifted from outside: no rate above its own is offered then.
    const rates = [["own", own ? `The game's own (${own})` : "The game's own"], ...steps(60, 30)].filter(([v]) => v === "own" || v === game.fps || !game.rate.held || Number(v) <= own);
    // Where the game keeps its own limit there are only so many frames to make others between.
    const shares = FRAMES_PS4.filter(([v]) => v === "off" || v === "50" || v === game.frames || !game.rate.held || own >= 60);
    const fits = (v) => v === "auto" || v === game.out || !game.rows || Number(v) <= game.rows;
    return (SP_JSX.jsxs(DFL.DialogControlsSection, { children: [game.frames === "off" && SP_JSX.jsx(DFL.DropdownItem, { label: "Frames per second", description: (game.rate.held
                    ? "This game keeps its own limit: a mod is needed for more. Less is quieter and cooler"
                    : "The most the game may draw. Less than its own is quieter and cooler; for more the layer lifts the game's limit, and it gets as many as the console manages. Too fast? Go back to the game's own") + ". Applies from the game's next start", rgOptions: options(rates), selectedOption: game.fps, onChange: (o) => change("fps", o.data) }), (game.makes_frames || game.frames !== "off") && SP_JSX.jsx(DFL.DropdownItem, { label: "Frame generation", description: "60 pictures a second on a 60 Hz screen, some of them made out of the two around them instead of drawn. Quieter and cooler, and 1 in 2 helps a game that does not reach 60. The game answers the controller a little later, and around fast figures single dots can flicker; menus and scene changes get none. Sets the frames per second by itself. Applies from the game's next start", rgOptions: options(shares), selectedOption: game.frames, onChange: (o) => change("frames", o.data) }), SP_JSX.jsx(DFL.DropdownItem, { label: "Upscaler", description: "PS4 games draw 1080p. FSR 1 makes a sharper picture for a 4K screen out of each frame, for about 1 ms of the GPU. HelixSR puts it together from many frames: finer and calmer, for about 4 ms; where it cannot tell how the picture moves (menus, some games) FSR 1 does it. Applies from the game's next start", rgOptions: options(UPSCALE_PS4.filter(([v]) => v !== "helix" || game.helix || game.upscale === v)), selectedOption: game.upscale, onChange: (o) => change("upscale", o.data) }), game.upscale !== "off" && SP_JSX.jsx(DFL.DropdownItem, { label: "Upscaled to", description: (game.upscale === "helix"
                    ? "By itself HelixSR makes 1800 rows, and down to 1440 where the GPU would be left without room"
                    : "By itself FSR 1 fills the screen") + "; a chosen height stays as it is. The rest of the way to the screen's size is plain enlarging. Applies from the game's next start", rgOptions: options(OUT_PS4.filter(([v]) => fits(v))), selectedOption: game.out, onChange: (o) => change("out", o.data) }), SP_JSX.jsx(DFL.DropdownItem, { label: "Steam while it runs", description: "Kept small, Steam draws its own screens at 1080p and gives back the memory it does not use; its menu and Steam Input work as always. Unload it if a game runs out of memory: Steam and Decky's plugins stop for as long as the game runs and come back after it. Then there is no Steam menu and no Steam Input, and the pad's middle button (or View and Menu together) opens a menu to leave the game by. Applies from the game's next start", rgOptions: options(STEAM_PS4), selectedOption: game.steam, onChange: (o) => change("steam", o.data) }), SP_JSX.jsx(DFL.DropdownItem, { label: "Language", description: "What the console tells the game. A game that does not have the language takes another one, mostly English. Many games ask only at their first start and keep it with the save: change it there in the game's own settings. Applies from the game's next start", rgOptions: options(LANG_PS4), selectedOption: game.lang, onChange: (o) => change("lang", o.data) }), SP_JSX.jsx(PadField, { game }), SP_JSX.jsx(DFL.DropdownItem, { label: "HDR of the TV", description: "The game has no HDR picture. With the TV in HDR the console turns every frame into one, which costs 2 to 3 ms of the GPU per frame: a hotter, louder console. Applies from the game's next start", rgOptions: options(HDR), selectedOption: game.hdr, onChange: (o) => change("hdr", o.data) })] }));
}
function Ps5SettingsTab({ game, setGame }) {
    const change = async (name, save, value) => {
        setGame((g) => g && { ...g, [name]: value });
        const r = await save(game.title_id, value);
        if (!r.ok) {
            toast(r.log || "failed", game.name);
            setGame(await getGame(game.title_id));
        }
    };
    return (SP_JSX.jsxs(SP_JSX.Fragment, { children: [SP_JSX.jsx(DFL.DropdownItem, { label: "Upscaler", description: "For a game that draws less than the screen has. Off is a plain enlargement and costs next to nothing; FSR 1 is sharper, for about 1 ms of the GPU per frame at 4K. HelixSR is not for PS5 games: they have a place for it only on a PS5 Pro, whose extra memory the BC-250 does not have. Applies from the game's next start", rgOptions: UPSCALE_PS5.map(([data, label]) => ({ data, label })), selectedOption: game.upscale, onChange: (o) => change("upscale", setPs5Upscale, o.data) }), SP_JSX.jsx(DFL.DropdownItem, { label: "Frames per second, at most", description: "Holds the game back. More than 60 needs a refresh rate above 60 below, and a game that uses it. On a 60 Hz screen only 60 and 30 are perfectly even. Applies from the game's next start", rgOptions: FPS_PS5.map(([data, label]) => ({ data, label })), selectedOption: game.fps_cap, onChange: (o) => change("fps_cap", setFpsCap, o.data) }), SP_JSX.jsx(DFL.DropdownItem, { label: "Steam while it runs", description: "Kept small, Steam draws its own screens at 1080p and gives back the memory it does not use; its menu and Steam Input work. Should the game run out of memory all the same, the next start is without Steam, unless it is always kept. Unloaded, it leaves the game the most memory, but there is no Steam menu and no Steam Input; the pad's middle button (or View and Menu together) then opens a menu to leave the game by. Applies from the game's next start" + (game.steam === "auto" && game.steam_short ? ". The memory was short last time: Steam is unloaded for this game" : "") + "", rgOptions: STEAM_PS5.map(([data, label]) => ({ data, label })), selectedOption: game.steam, onChange: (o) => change("steam", setSteamMode, o.data) }), SP_JSX.jsx(PadField, { game }), SP_JSX.jsx(SettingsTab, { game, setGame })] }));
}
function Ps4Rows({ state, busy, run }) {
    const row = (child) => SP_JSX.jsx(DFL.PanelSectionRow, { children: child });
    return (SP_JSX.jsxs(DFL.PanelSection, { title: "PS4", children: [row(SP_JSX.jsx(DFL.Field, { label: "Version", description: "BCPS and shadPS4, comes with the plugin", focusable: true, children: SP_JSX.jsx("span", { style: { whiteSpace: "nowrap" }, children: state.ps4_installed ? state.ps4_version : "not installed" }) })), state.ps4_payload && state.ps4_payload !== state.ps4_version && row(SP_JSX.jsx(DFL.ButtonItem, { layout: "below", disabled: !!busy || state.game_running, onClick: () => run("Installing the PS4 layer", async () => {
                    const r = await installPs4();
                    toast(r.ok ? "PS4 layer installed" : r.log || "failed");
                }), children: busy === "Installing the PS4 layer" ? "Installing..." : "Install" })), state.kyty_plugin && row(SP_JSX.jsx(DFL.Field, { label: "KytyPS5-Native's own plugin is installed too", description: "BCCS does its work. Remove that one in Decky's settings: two of them look after the same games", focusable: true }))] }));
}
// HelixSR: for Steam games by a switch here, for PS4 games as a choice on their page.
const getHelix = callable("get_helix");
const installHelix = callable("install_helix");
const getSteamGames = callable("get_steam_games");
const setSteamHelix = callable("set_steam_helix");
const setSteamFg = callable("set_steam_fg");
const FRAMES = [{ data: 0, label: "Off" }, { data: 2, label: "2x" }, { data: 3, label: "3x" }, { data: 4, label: "4x" }];
function HelixRows({ busy, run }) {
    const [helix, setState] = SP_REACT.useState(null);
    SP_REACT.useEffect(() => { getHelix().then(setState).catch(() => { }); }, []);
    if (!helix)
        return null;
    const row = (child) => SP_JSX.jsx(DFL.PanelSectionRow, { children: child });
    return (SP_JSX.jsxs(DFL.PanelSection, { title: "HelixSR", children: [helix.version !== helix.offered && row(SP_JSX.jsx(DFL.ButtonItem, { layout: "below", description: helix.fetch ? "FSR 4 for PS4 and Steam games. About 300 MB from its author's page on GitHub; closed, free of charge, under its own licence" : "Comes with BCCS, as its author published it", disabled: !!busy || helix.running, onClick: () => run("Installing HelixSR", async () => {
                    const r = await installHelix();
                    toast(r.ok ? "HelixSR installed" : r.log || "failed", "HelixSR");
                    setState(await getHelix());
                }), children: busy === "Installing HelixSR" ? "Installing..." : helix.installed ? `Update to ${helix.offered}` : "Install HelixSR" })), helix.installed && row(SP_JSX.jsx(DFL.ButtonItem, { layout: "below", description: "HelixSR behind the DLSS or FSR setting of a Steam game", onClick: () => openPage("steam"), children: "Steam games" }))] }));
}
// The graphics driver with mesh shaders: for all Steam games at once, from Steam's next start on.
const getDriver = callable("get_driver");
const installDriver = callable("install_driver");
const setDriver = callable("set_driver");
const restartSteam = callable("restart_steam");
function driverText(d) {
    if (d.error)
        return `SteamOS' driver is in use: ${d.error}`;
    if (d.restart)
        return d.on ? "On from Steam's next start" : "Off from Steam's next start";
    return d.on ? "Working, for all Steam games. If one runs worse with it, switch it off" : "Off: the games use SteamOS' own driver";
}
function DriverRows({ busy, run }) {
    const [driver, setState] = SP_REACT.useState(null);
    const read = () => getDriver().then(setState).catch(() => { });
    SP_REACT.useEffect(() => { read(); }, []);
    if (!driver || (!driver.offered && !driver.version))
        return null;
    const row = (child) => SP_JSX.jsx(DFL.PanelSectionRow, { children: child });
    const act = (what, work, done) => run(what, async () => {
        const r = await work();
        toast(r.ok ? done : r.log || "failed", "Graphics driver");
        await read();
    });
    return (SP_JSX.jsxs(DFL.PanelSection, { title: "Graphics driver", children: [driver.version && row(SP_JSX.jsx(DFL.ToggleField, { label: "Mesh shaders", description: driverText(driver), checked: driver.on, disabled: !!busy, onChange: async (on) => {
                    setState((d) => ({ ...d, on }));
                    const r = await setDriver(on);
                    if (!r.ok)
                        toast(r.log || "failed", "Graphics driver");
                    await read();
                } })), driver.offered && driver.offered !== driver.version && row(SP_JSX.jsx(DFL.ButtonItem, { layout: "below", description: driver.version
                    ? `Installed: ${driver.version}`
                    : "Newer DirectX 12 games ask for mesh shaders and do not start without them. This driver has them, for all Steam games", disabled: !!busy, onClick: () => act("Installing the graphics driver", installDriver, "Installed. It works from Steam's next start"), children: busy === "Installing the graphics driver" ? "Installing..." : driver.version ? `Update to ${driver.offered}` : "Install mesh shaders" })), driver.restart && row(SP_JSX.jsx(DFL.ButtonItem, { layout: "below", description: "Takes about half a minute", disabled: !!busy, onClick: () => act("Restarting Steam", restartSteam, "Steam restarts"), children: "Restart Steam now" }))] }));
}
// Steam games: HelixSR takes the place of an upscaler the game has; the player picks that one in the game's own settings.
function steamText(g) {
    if (g.anticheat.length && !g.on)
        return `Not for this game: it has an anti-cheat (${g.anticheat.join(", ")}), changed files can cost the account`;
    if (!g.way)
        return "Not for this game: it has no DLSS, FSR or XeSS setting that HelixSR could stand behind";
    return g.on ? `On. In the game's graphics settings choose ${g.pick}` : `It has ${g.has.join(", ")}. After switching on, choose ${g.pick} in the game's graphics settings`;
}
function SteamTab() {
    const [found, setFound] = SP_REACT.useState(null);
    const [busy, setBusy] = SP_REACT.useState("");
    SP_REACT.useEffect(() => {
        getSteamGames().then(setFound).catch((e) => setFound({ ok: false, log: String(e) }));
    }, []);
    const change = async (g, on) => {
        setBusy(g.folder);
        const r = await setSteamHelix(g.folder, on).catch((e) => ({ ok: false, log: String(e) }));
        toast(r.ok ? (on ? `On. Choose ${g.pick} in the game's graphics settings` : "Off, the game has its own files back") : r.log || "failed", g.name);
        if (r.ok)
            setFound(r);
        setBusy("");
    };
    const generate = async (g, frames) => {
        setBusy(g.folder);
        const r = await setSteamFg(g.folder, frames).catch((e) => ({ ok: false, log: String(e) }));
        toast(r.ok ? (frames ? "Now switch on DLSS Frame Generation in the game's graphics settings" : "Frame generation is off") : r.log || "failed", g.name);
        if (r.ok)
            setFound(r);
        setBusy("");
    };
    const games = found?.games ?? [];
    return (SP_JSX.jsx(Scroll, { children: SP_JSX.jsxs(DFL.DialogControlsSection, { children: [SP_JSX.jsx(DFL.DialogControlsSectionHeader, { children: "HelixSR in Steam games" }), SP_JSX.jsx(DFL.Field, { label: "The game stays in charge", description: "HelixSR stands behind the game's own DLSS or FSR setting: nothing is enlarged until you choose it there, with the quality you choose there. " +
                        "A game without such a setting cannot use it. Switching off puts the game's files back", focusable: true }), !found && SP_JSX.jsx(DFL.Field, { label: "Looking for games..." }), found && !found.ok && SP_JSX.jsx(DFL.Field, { label: "That did not work", description: found.log, focusable: true }), found?.ok && !games.length && SP_JSX.jsx(DFL.Field, { label: "No games found", focusable: true }), games.flatMap((g) => [SP_JSX.jsx(DFL.ToggleField, { label: g.name, description: busy === g.folder ? "Copying..." : steamText(g), checked: g.on, disabled: !!busy || (!g.on && (!g.way || g.anticheat.length > 0)), onChange: (on) => change(g, on) }, g.folder), g.fg_can && !g.anticheat.length && SP_JSX.jsx(DFL.DropdownItem, { label: `${g.name}: frame generation`, description: g.fg ? "Switch on DLSS Frame Generation in the game. It adds frames between the game's own: smoother, not quicker to react. More than the screen can show is lost" : "HelixSR's own, for a game that holds 30 or more frames by itself", rgOptions: FRAMES, selectedOption: g.fg, disabled: !!busy, onChange: (o) => generate(g, o.data) }, `${g.folder}-fg`)])] }) }));
}
// Games on an external drive: Game Mode does not open every kind of drive by itself.
const getDrives = callable("get_drives");
const connectDrives = callable("connect_drives");
function DriveRow({ view }) {
    const [drives, setDrives] = SP_REACT.useState(null);
    const [busy, setBusy] = SP_REACT.useState(false);
    const read = () => getDrives().then(setDrives).catch(() => { });
    SP_REACT.useEffect(() => { read(); }, []);
    if (!drives || (!drives.open.length && !drives.loose.length))
        return null;
    const names = drives.open.map((d) => (d.games ? d.label : `${d.label} (no Games folder)`)).join(", ");
    if (!drives.loose.length)
        return SP_JSX.jsx(DFL.Field, { label: "External drives", description: `${names}. Games are looked for in Games, Games/PS4 and Games/PS5 of a drive`, focusable: true });
    return SP_JSX.jsx(Action, { label: "External drives", description: `Not connected: ${drives.loose.join(", ")}. Opened for reading only, and by itself from then on`, button: busy ? "Connecting..." : "Connect", disabled: busy || !!view.busy, onClick: async () => {
            setBusy(true);
            const r = await connectDrives().catch((e) => ({ ok: false, log: String(e) }));
            toast(r.ok ? "Drive connected" : r.log || "failed");
            await read();
            await view.refresh();
            setBusy(false);
        } });
}
function folderAction(view, label, path, folderState, home, save) {
    return SP_JSX.jsx(Action, { label, description: `${path}${folderState === "missing" ? " (not found)" : ""}. Games in it get their Steam shortcuts on their own`, button: "Change", disabled: !!view.busy, onClick: async () => {
            try {
                const r = await openFilePicker(1, folderState === "missing" ? home : path, false, true);
                await save(r.realpath || r.path);
            }
            catch {
                return; // closed without a choice
            }
            await view.refresh();
        } });
}

