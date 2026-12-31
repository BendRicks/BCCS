// The game's own page in Steam: a "BCCS" tab beside Activity, Your Stuff, Community and Game Info, and
// "BCCS..." in the menu of the gear there. Steam's components have no names to find them by (they change
// with every build), so both are found by the data Steam passes to them. Whatever does not fit is left as
// Steam made it.

const LIBRARY_ROUTE = "/library/app/:appid";
const TAB = "BCCS";
const isElement = (x) => !!x && typeof x === "object" && "$$typeof" in x && "props" in x;
// Steam's component or function -> ours round it. Always the same one, or React would build the page anew each time.
const rounds = new WeakMap();
const roundOf = (of, make) => {
    if (!rounds.has(of))
        rounds.set(of, make());
    return rounds.get(of);
};
const safely = (node, appid) => {
    try {
        return visit(node, appid);
    }
    catch (e) {
        console.error("BCCS: the game's page", e);
        return node;
    }
};
// The component with its picture looked through. One written as a class stays as it is: Steam's classes put a
// method of their own over "render" the first time they draw, so ours would be asked once and never again.
function around(type) {
    if (typeof type === "function")
        return type.prototype?.render ? type : roundOf(type, () => function (props, ...rest) {
            return safely(type.call(this, props, ...rest), props?.overview?.appid);
        });
    if (type && typeof type === "object") {
        const inner = ["type", "render"].find((k) => type[k] && k in type);
        if (inner && around(type[inner]) !== type[inner])
            return roundOf(type, () => ({ ...type, [inner]: around(type[inner]) }));
    }
    return type;
}
const withTab = (tabs, titleId) => roundOf(tabs, () => [...tabs, { id: TAB, title: TAB, content: SP_JSX.jsx(GameTab, { titleId }, titleId) }]);
// What Steam drew, with the tab added where its list of tabs is; the very same object when there is nothing to add.
function visit(node, appid) {
    if (Array.isArray(node)) {
        const next = node.map((n) => visit(n, appid));
        return next.some((n, i) => n !== node[i]) ? next : node;
    }
    if (!isElement(node))
        return node;
    const props = node.props;
    const next = {};
    if (Array.isArray(props.tabs) && props.tabs.some((t) => t?.id === "GameInfo")) {
        const titleId = titles.get(appid);
        if (titleId && !props.tabs.some((t) => t?.id === TAB))
            next.tabs = withTab(props.tabs, titleId);
    }
    for (const k of ["renderFunc", "renderChildrenFunc"])
        if (typeof props[k] === "function")
            next[k] = roundOf(props[k], () => (...args) => safely(props[k](...args), appid));
    // The part of the page with the tabs comes to it as a context's value.
    if (typeof node.type === "object" && typeof props.value === "function")
        next.value = around(props.value);
    if (props.children && typeof props.children === "object") {
        const children = visit(props.children, appid);
        if (children !== props.children)
            next.children = children;
    }
    const type = props.overview && props.details ? around(node.type) : node.type;
    if (type === node.type && Object.keys(next).every((k) => next[k] === props[k]))
        return node;
    return { ...node, type, props: { ...props, ...next } };
}
function patchGamePage() {
    try {
        const patch = routerHook.addPatch(LIBRARY_ROUTE, (route) => ({ ...route, children: safely(route.children) }));
        return () => routerHook.removePatch(LIBRARY_ROUTE, patch);
    }
    catch (e) {
        console.error("BCCS: no tab in the games' pages", e);
        return () => { };
    }
}

// The menu of a game (the library's and the gear's are one). Steam no longer hands it out, but every menu
// is opened by one manager: the first time a game's passes there, its class is known.
function onGameMenu(found) {
    let manager;
    DFL.findModuleByExport((e) => {
        if (!manager && typeof e?.GetContextMenuManagerFromWindow === "function")
            manager = Object.getPrototypeOf(e.GetContextMenuManagerFromWindow(window));
        return !!manager;
    });
    if (!manager?.CreateContextMenuInstance)
        throw new Error("Steam's menus were not found");
    const patch = DFL.beforePatch(manager, "CreateContextMenuInstance", ([menu]) => {
        try {
            if (!menu?.props?.overview?.appid || typeof menu.type !== "function")
                return;
            const type = menu.type.prototype?.render ? menu.type : DFL.fakeRenderComponent(menu.type)?.type;
            if (type?.prototype?.GetTargetApps && type.prototype.render)
                found(type);
        }
        catch (e) {
            console.error("BCCS: the game's menu", e);
        }
    });
    return () => patch.unpatch();
}

// A game's settings, the same as on its page in BCCS, inside Steam's own page of the game.
function GameTab({ titleId }) {
    const [game, setGame] = SP_REACT.useState(undefined);
    SP_REACT.useEffect(() => {
        let open = true;
        getGame(titleId).then((g) => open && setGame(g ?? null), () => open && setGame(null));
        return () => {
            open = false;
        };
    }, [titleId]);
    const more = game?.platform === "PS4" ? "About the game" : "Patches, add-ons and about the game";
    return (SP_JSX.jsx("div", { style: { padding: "1em 2.8vw 3em" }, children: !game
            ? SP_JSX.jsx(DFL.Field, { label: game === undefined ? "Loading..." : "This game is not in the games folder any more", description: titleId, focusable: true })
            : SP_JSX.jsxs(SP_JSX.Fragment, { children: [SP_JSX.jsx(game.platform === "PS4" ? Ps4SettingsTab : Ps5SettingsTab, { game, setGame }), SP_JSX.jsx(DFL.Field, { label: more, description: "BCCS' page of this game", focusable: true, highlightOnFocus: true, onActivate: () => openGame(titleId), onClick: () => openGame(titleId), children: SP_JSX.jsx(FaChevronRight, { style: { opacity: 0.5 } }) })] }) }));
}
