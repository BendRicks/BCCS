// --- BCCS: the pad of PS4 games in Steam ------------------------------------------------------------
// Two things for the shortcuts of PS4 games. The sign Steam's shop has for "supports the DualShock 4" (category 56): the library's
// filter knows them by it. And, only when switched on, a layout with the console's names of the buttons: it takes the place of Steam's
// own layout "Gamepad" once per game and kind of pad, never of one the player chose; whoever goes back to Steam's keeps it.
const setPadLayout = callable("set_pad_layout");
const getPad = callable("get_pad");
const PAD_SIGN = 56;
const PAD_DONE = "bccs-pad-layouts";
const STEAMS_LAYOUT = /^template:\/\/(controller_\w+)_gamepad_joystick\.vdf$/;
const OUR_LAYOUT = /^template:\/\/controller_\w+_bccs_ps4\.vdf$/;
let padGames = [];
let padKinds = null; // the kinds of pads there is a layout of ours for; null: switched off
const signed = new Set();
const padSetUp = (s) => {
    padGames = ready(s).filter((g) => g.platform === "PS4" && g.appid).map((g) => g.appid);
    padKinds = s.pad_layout;
    try {
        const now = new Set(padGames.map((id) => appStore()?.GetAppOverviewByAppID(id)).filter(Boolean));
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
    if (!input?.GetConfigForAppAndController || !input.SetSelectedConfigForApp || (!padKinds && !done.size))
        return;
    const pad = activePad;
    const url = async (appid) => (await input.GetConfigForAppAndController(appid, pad))?.URL ?? ""; // empty without a pad
    for (const appid of padGames) {
        const now = await url(appid);
        if (!padKinds) {
            if (OUR_LAYOUT.test(now))
                await input.ClearSelectedConfigForApp(appid, pad, 1);
            continue;
        }
        const kind = STEAMS_LAYOUT.exec(now)?.[1];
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
// In the side panel, one for all PS4 games.
function PadRow({ state, busy }) {
    const [on, setOn] = SP_REACT.useState(!!state.pad_layout);
    return SP_JSX.jsx(DFL.ToggleField, { label: "Button names of the PS4 in Steam", description: "Steam's controller page of a PS4 game shows Cross, Circle, Touch pad... instead of A, B, View. The buttons do the same as before, and a layout you chose yourself stays", checked: on, disabled: !!busy, onChange: async (want) => {
            setOn(want);
            if (!want) { // the games first, while Steam still finds the layout; pads that come later are looked at when they do
                padKinds = null;
                await padLayouts();
            }
            const r = await setPadLayout(want);
            if (!r.ok) {
                setOn(!want);
                return toast(r.log || "failed", "Controller");
            }
            if (want)
                localStorage.setItem(PAD_DONE, "[]");
            padKinds = r.kinds;
            await padLayouts();
        } });
}
// On the game's page: which button is which, out of the layout in use.
const PAD_FROM = { steam: "Steam's own layout", ours: "The layout with the PS4's names", own: "Your own layout" };
function PadField({ titleId }) {
    const [pad, setPad] = SP_REACT.useState(null);
    SP_REACT.useEffect(() => { getPad(titleId).then(setPad).catch(() => { }); }, [titleId]);
    if (!pad?.buttons)
        return null;
    const list = Object.entries(pad.buttons).map(([console, own]) => `${console} = ${own.join(" or ")}`).join(" · ");
    return SP_JSX.jsx(DFL.Field, { label: "Buttons", description: `${list}. ${PAD_FROM[pad.from]}; change it with the controller button on the game's page in Steam. The touch pad's button held with the right stick is a finger on the touch pad`, focusable: true });
}
