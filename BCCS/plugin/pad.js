// --- BCCS: the pad of PS4 and PS5 games in Steam ----------------------------------------------------
// BCCS maps no buttons itself: that is Steam Input's. Two things help it. The sign Steam's shop has for "supports the DualShock 4"
// (category 56) on PS4 games: the library's filter knows them by it. And a layout with the console's names of the buttons and a finger for
// the touch pad: it takes the place of Steam's own layout "Gamepad" once per game and kind of pad, never of one the player chose; whoever
// goes back to Steam's keeps it.
const getPad = callable("get_pad");
const PAD_SIGN = 56;
const PAD_DONE = "bccs-pad-layouts";
const STEAMS_LAYOUT = /^template:\/\/(controller_\w+)_gamepad_joystick\.vdf$/;
const OUR_LAYOUT = /^template:\/\/controller_\w+_bccs_ps4\.vdf$/;
let padGames = [];
let padKinds = []; // the kinds of pads there is a layout of ours for
const signed = new Set();
const padSetUp = (s) => {
    const games = ready(s).filter((g) => g.appid);
    padGames = games.map((g) => g.appid);
    padKinds = s.pad_layout ?? [];
    try {
        const now = new Set(games.filter((g) => g.platform === "PS4").map((g) => appStore()?.GetAppOverviewByAppID(g.appid)).filter(Boolean));
        for (const o of signed)
            if (!now.has(o))
                unsign(o);
        for (const o of now)
            if (!signed.has(o) && typeof o.BHasStoreCategory === "function") {
                const steams = o.BHasStoreCategory;
                o.BHasStoreCategory = function (c) { return c === PAD_SIGN || steams.call(this, c); };
                signed.add(o);
            }
    }
    catch (e) {
        console.error("BCCS: the pad's sign", e);
    }
    return padLayouts();
};
const unsign = (o) => {
    delete o.BHasStoreCategory;
    signed.delete(o);
};
const padDone = () => {
    try {
        return new Set(JSON.parse(localStorage.getItem(PAD_DONE)) ?? []);
    }
    catch {
        return new Set();
    }
};
let activePad = 0, padWork = Promise.resolve();
const padLayouts = () => padWork = padWork.then(lookAtLayouts).catch((e) => console.error("BCCS: the pad's layouts", e));
async function lookAtLayouts() {
    const input = SteamClient.Input;
    const done = padDone();
    if (!input?.GetConfigForAppAndController || !input.SetSelectedConfigForApp || !padKinds.length)
        return;
    const pad = activePad;
    const url = async (appid) => (await input.GetConfigForAppAndController(appid, pad))?.URL ?? ""; // empty without a pad
    for (const appid of padGames) {
        const kind = STEAMS_LAYOUT.exec(await url(appid))?.[1];
        const mark = `${appid}:${kind}`;
        if (!kind || done.has(mark) || !padKinds.includes(kind))
            continue;
        done.add(mark);
        localStorage.setItem(PAD_DONE, JSON.stringify([...done]));
        await input.SetSelectedConfigForApp(appid, pad, `template://${kind}_bccs_ps4.vdf`, false, 1);
        // Steam did not take it: its own again, rather than none.
        if (!OUR_LAYOUT.test(await url(appid)))
            await input.ClearSelectedConfigForApp(appid, pad, 1);
    }
}
function watchPads() {
    let steams;
    try {
        steams = SteamClient.Input?.RegisterForActiveControllerChanges?.((c) => {
            activePad = c?.nActiveController ?? 0;
            if (activePad >= 0)
                padLayouts();
        });
    }
    catch (e) {
        console.error("BCCS: the pads", e);
    }
    return () => {
        steams?.unregister?.();
        for (const o of [...signed])
            unsign(o);
    };
}
// On the game's page: which button is which, out of the layout in use.
const PAD_FROM = { steam: "Steam's own layout", ours: "The layout that comes with BCCS", own: "Your own layout" };
const PAD_MADE = { PS4: "Made for a DualShock 4", PS5: "Made for a DualSense" };
function PadField({ game }) {
    const [pad, setPad] = SP_REACT.useState(null);
    SP_REACT.useEffect(() => { getPad(game.title_id).then(setPad).catch(() => { }); }, [game.title_id]);
    if (!pad?.buttons)
        return null;
    const list = Object.entries(pad.buttons).map(([console, own]) => `${console} = ${own.join(" or ")}`).join(" · ");
    const without = game.platform !== "PS5" || game.steam === "keep" ? "" : game.steam === "unload" ? ". Not while Steam is unloaded, as chosen above: then the buttons are plain ones" : ". Not when Steam is unloaded for the game's memory: then the buttons are plain ones";
    return SP_JSX.jsx(DFL.Field, { label: `${PAD_MADE[game.platform]}, any gamepad works`, description: `${list}. ${PAD_FROM[pad.from]}. Change it in Steam Input: the controller button on the game's page in Steam${without}`, focusable: true });
}
