// --- BCCS: the pad of PS4 and PS5 games in Steam ----------------------------------------------------
// BCCS maps no buttons itself: that is Steam Input's. Three things help it. The signs Steam's shop has for "supports the DualShock 4"
// (category 56) on PS4 games and "supports the DualSense" (58) on PS5 games: the library's filters know them by it. Steam's own notice before
// a start (below). And a layout with the console's names of the buttons and a finger for
// the touch pad: it takes the place of Steam's own layout "Gamepad" once per game and kind of pad, never of one the player chose; whoever
// goes back to Steam's keeps it.
const getPad = callable("get_pad");
const PAD_SIGN = { PS4: 56, PS5: 58 };
const PAD_DONE = "bccs-pad-layouts";
const PAD_TOLD = "bccs-pad-told";
const STEAMS_LAYOUT = /^template:\/\/(controller_\w+)_gamepad_joystick\.vdf$/;
// Untouched, a real pad's layout is "default://game" and only its number tells the kind. Kinds without a layout "Gamepad" of their own get the
// one Steam's own list offers them (BControllerTypesEquivalent): an Elite pad the Xbox One's, HORI's and 8BitDo's the Switch Pro's.
const STEAMS_DEFAULT = /^default:\/\//;
const KIND = { 4: "neptune", 30: "generic", 31: "xbox360", 32: "xboxone", 33: "ps3", 34: "ps4", 38: "switch_pro", 45: "ps5", 46: "xboxone", 49: "switch_pro", 50: "switch_pro" };
// A pad Steam does not know was described button by button by its owner; without the left one in the middle (View, Share, Select, Minus) it gets
// the layout where Options does for both.
const GENERIC = 30, WITHOUT_VIEW = "controller_generic_no_view";
const OUR_LAYOUT = /^template:\/\/controller_\w+_bccs_ps4\.vdf$/;
let padGames = [];
let padKinds = []; // the kinds of pads there is a layout of ours for
const signed = new Set();
const padSetUp = (s) => {
    const games = ready(s).filter((g) => g.appid);
    padGames = games.map((g) => g.appid);
    padKinds = s.pad_layout ?? [];
    try {
        const now = new Map(games.map((g) => [appStore()?.GetAppOverviewByAppID(g.appid), PAD_SIGN[g.platform]]).filter(([o]) => o));
        for (const o of signed)
            if (!now.has(o))
                unsign(o);
        for (const [o, sign] of now)
            if (!signed.has(o) && typeof o.BHasStoreCategory === "function") {
                const steams = o.BHasStoreCategory;
                o.BHasStoreCategory = function (c) { return c === sign || steams.call(this, c); };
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
const listed = (list) => {
    try {
        return new Set(JSON.parse(localStorage.getItem(list)) ?? []);
    }
    catch {
        return new Set();
    }
};
const enlist = (list, what) => localStorage.setItem(list, JSON.stringify([...listed(list).add(what)]));
let activePad = 0, padWork = Promise.resolve();
const padLayouts = () => padWork = padWork.then(lookAtLayouts).catch((e) => console.error("BCCS: the pad's layouts", e));
async function lookAtLayouts() {
    const input = SteamClient.Input;
    const done = listed(PAD_DONE);
    if (!input?.GetConfigForAppAndController || !input.SetSelectedConfigForApp || !padKinds.length)
        return;
    const pad = activePad;
    const layout = async (appid) => (await input.GetConfigForAppAndController(appid, pad)) ?? {}; // no URL without a pad
    const url = async (appid) => (await layout(appid)).URL ?? "";
    for (const appid of padGames) {
        const now = await layout(appid), type = now.nControllerType;
        let kind = STEAMS_LAYOUT.exec(now.URL)?.[1] ?? (STEAMS_DEFAULT.test(now.URL) && KIND[type] ? `controller_${KIND[type]}` : null);
        const mark = `${appid}:${type ?? kind}`;
        if (!kind || done.has(mark) || !padKinds.includes(kind))
            continue;
        done.add(mark);
        enlist(PAD_DONE, mark);
        if (type === GENERIC && padKinds.includes(WITHOUT_VIEW) && withoutView(await input.GetControllerMappingString?.(pad)))
            kind = WITHOUT_VIEW;
        await input.SetSelectedConfigForApp(appid, pad, `template://${kind}_bccs_ps4.vdf`, false, 1);
        // Steam did not take it: its own again, rather than none.
        if (!OUR_LAYOUT.test(await url(appid)))
            await input.ClearSelectedConfigForApp(appid, pad, 1);
    }
}
// The description is SDL's: "id,name,a:b0,back:b6,...". Empty: Steam has none, nothing is known.
const withoutView = (s) => /(^|,)start:\w/.test(s ?? "") && !/(^|,)back:\w/.test(s);
// Steam has a notice of its own before a start with a pad it translates: the game shows another pad's buttons, and where to change the layout
// ("External Controller Translation"). It shows it once and never again, whatever the game. For the console's games, made for one pad,
// it is once per game and kind of pad; a pad of the console's maker needs none beyond Steam's. The window, its words and when it comes are Steam's.
const TRANSLATED = 7, CONSOLES_OWN = [34, 45, 48];
function noticePerGame() {
    const steam = DFL.findVar?.((v) => typeof v?.BHasUserSeenInterstitial === "function" && typeof v.MarkInterstitialSeen === "function");
    if (!steam)
        return () => { };
    const about = (notice, appid) => {
        const type = window.ControllerStore?.GetController?.(activePad)?.eControllerType;
        return notice === TRANSLATED && type && !CONSOLES_OWN.includes(type) && padGames.includes(Number(appid)) ? `${appid}:${type}` : null;
    };
    const { BHasUserSeenInterstitial: seen, MarkInterstitialSeen: mark } = steam;
    const own = Object.hasOwn(steam, "BHasUserSeenInterstitial");
    steam.BHasUserSeenInterstitial = function (notice, appid) {
        const which = about(notice, appid);
        return which ? listed(PAD_TOLD).has(which) : seen.call(this, notice, appid);
    };
    steam.MarkInterstitialSeen = function (notice, appid) {
        const which = about(notice, appid);
        if (which)
            enlist(PAD_TOLD, which);
        return mark.call(this, notice, appid);
    };
    return () => {
        if (own)
            Object.assign(steam, { BHasUserSeenInterstitial: seen, MarkInterstitialSeen: mark });
        else {
            delete steam.BHasUserSeenInterstitial;
            delete steam.MarkInterstitialSeen;
        }
    };
}
// Steam keeps a pad's motion sensor off until somebody asks for it. Asked while a game of ours runs, again and again: a pad may come later,
// or come back as another device (an 8BitDo switched to D-input in the middle of a game): that one's sensor is off again.
// What reads it then: proto/motion/steam_motion.c.
const MOTION_EVERY = 3000;
let motionOn = false;
function keepMotion() {
    const ours = (window.SteamUIStore?.RunningApps ?? []).some((a) => padGames.includes(a.appid));
    if (!ours && !motionOn)
        return;
    motionOn = ours;
    SteamClient.Input?.RequestGyroActive?.(activePad, ours)?.catch?.(() => { });
}
function watchPads() {
    let steams, notices = () => { };
    const motion = setInterval(keepMotion, MOTION_EVERY);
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
    try {
        notices = noticePerGame();
    }
    catch (e) {
        console.error("BCCS: Steam's notice", e);
    }
    return () => {
        notices();
        steams?.unregister?.();
        clearInterval(motion);
        for (const o of [...signed])
            unsign(o);
    };
}
// On the game's page: which button is which, out of the layout in use.
const PAD_FROM = { steam: "Steam's own layout", ours: "The layout that comes with BCCS", own: "Your own layout" };
const PAD_MADE = { PS4: "Made for a DualShock 4", PS5: "Made for a DualSense" };
function PadField({ game }) {
    const [pad, setPad] = SP_REACT.useState(null);
    SP_REACT.useEffect(() => { (async () => getPad(game.title_id, (await SteamClient.Input?.GetConfigForAppAndController?.(game.appid, activePad))?.nControllerType ?? 0))().then(setPad).catch(() => { }); }, [game.title_id]);
    if (!pad?.buttons)
        return null;
    const list = Object.entries(pad.buttons).map(([console, own]) => `${console} = ${own.join(" or ")}`).join(" · ");
    const without = game.platform !== "PS5" || !(game.steam === "unload" || game.steam === "auto" && game.steam_short) ? "" : ". Not while Steam is unloaded, as chosen above: then the buttons are plain ones";
    return SP_JSX.jsx(DFL.Field, { label: `${PAD_MADE[game.platform]}, any gamepad works`, description: `${list}. ${PAD_FROM[pad.from]}. Change it in Steam Input: the controller button on the game's page in Steam${without}`, focusable: true });
}
