"""The pad of a PS4 or PS5 game in Steam. BCCS maps nothing by itself: all of it is Steam Input's, and this is a layout to start from there.
Steam's virtual pad is an Xbox one, and the game takes it one to one for the console's: A is the cross, Menu is Options, View is a press of the
touch pad. A finger on the touch pad is the mouse: its left button puts the finger down, moving moves it, the right button presses the pad.
The layout names every button as the console does and brings a way to swipe; each of them can be moved elsewhere or deleted in Steam Input."""
import glob, os, re

# What Steam gives the game -> the console's button.
CONSOLE = {"a": "Cross", "b": "Circle", "x": "Square", "y": "Triangle", "shoulder_left": "L1", "shoulder_right": "R1", "trigger_left": "L2",
           "trigger_right": "R2", "joystick_left": "L3", "joystick_right": "R3", "start": "Options", "select": "Touch pad",
           "dpad_up": "Up", "dpad_down": "Down", "dpad_left": "Left", "dpad_right": "Right"}
FINGER = "Finger on the touch pad"
MOUSE = {"left": FINGER, "right": CONSOLE["select"]}
HOLD = 200  # ms: shorter is a press of the touch pad, longer a finger on it
HOLD_OPTIONS = 400  # ms
OURS = "_bccs_ps4.vdf"
WITHOUT_VIEW = "controller_generic_no_view"  # for a pad without a second button in the middle: Options does for both
BASE = "_gamepad_joystick.vdf"  # Steam's own layout "Gamepad", which a shortcut gets when nobody has chosen one
XBOX = {"button_a": "A", "button_b": "B", "button_x": "X", "button_y": "Y", "left_bumper": "LB", "right_bumper": "RB", "button_menu": "View",
        "button_escape": "Menu", "left_trigger": "LT", "right_trigger": "RT", "joystick": "Left stick pressed", "right_joystick": "Right stick pressed",
        "button_back_left": "Left paddle", "button_back_right": "Right paddle", "button_back_left_upper": "Upper left paddle",
        "button_back_right_upper": "Upper right paddle", "left_trackpad": "Left half of the touch pad", "right_trackpad": "Right half of the touch pad",
        "center_trackpad": "Touch pad"}
SONY = {**XBOX, "button_a": "Cross", "button_b": "Circle", "button_x": "Square", "button_y": "Triangle", "left_bumper": "L1", "right_bumper": "R1",
        "button_menu": "Share or Create", "button_escape": "Options", "left_trigger": "L2", "right_trigger": "R2", "joystick": "L3", "right_joystick": "R3"}
SWITCH = {**XBOX, "button_a": "B", "button_b": "A", "button_x": "Y", "button_y": "X", "left_bumper": "L", "right_bumper": "R", "button_menu": "Minus",
          "button_escape": "Plus", "left_trigger": "ZL", "right_trigger": "ZR"}
LETTERED = (49, 50)  # HORI's and 8BitDo's: they take the Switch Pro's layout but carry the Xbox letters
TOKEN = re.compile(r'"((?:[^"\\]|\\.)*)"|([{}])|//[^\n]*')


def parse(text):
    """Valve's text format as a list of (key, value); a value is a string or such a list. Keys repeat, so no dict."""
    stack, key = [[]], None
    for m in TOKEN.finditer(text):
        if m[2] == "{":
            if key is None:
                raise ValueError("a block without a name")
            stack.append([])
            stack[-2].append((key, stack[-1]))
            key = None
        elif m[2] == "}":
            if key is not None or len(stack) < 2:
                raise ValueError("a brace too many")
            stack.pop()
        elif m[1] is not None:
            if key is None:
                key = m[1]
            else:
                stack[-1].append((key, m[1]))
                key = None
    if len(stack) != 1 or key is not None:
        raise ValueError("cut short")
    return stack[0]


def text(tree, depth=0):
    tab = "\t" * depth
    return "".join(f'{tab}"{k}"\t\t"{v}"\n' if isinstance(v, str) else f'{tab}"{k}"\n{tab}{{\n{text(v, depth + 1)}{tab}}}\n' for k, v in tree)


def get(tree, key, default=None):
    return next((v for k, v in tree if k.lower() == key), default) if isinstance(tree, list) else default


def _sources(root):
    """{group id: the pad's part it stands for} of the first set of a layout, only what is in use."""
    preset = get(root, "preset", [])
    out = {}
    for group, use in get(preset, "group_source_bindings", []):
        part, *state = str(use).split()
        if state and state[0] == "active" and "modeshift" not in state:
            out[group] = part
    return out


def _bindings(node):
    """Every "binding" below the node, with the way of pressing it."""
    for way, body in get(node, "activators", []):
        for k, v in get(body, "bindings", []) if isinstance(body, list) else []:
            if k.lower() == "binding" and isinstance(v, str):
                yield way, v


def buttons(root, names=None):
    """{the console's button: [the pad's own parts that press it]} of a layout."""
    names = names or NAMES(str(get(root, "controller_type", "")))
    sources, out = _sources(root), {}
    for k, group in root:
        if k.lower() != "group" or get(group, "id") not in sources:
            continue
        part = sources[get(group, "id")]
        for name, body in get(group, "inputs", []):
            for way, binding in _bindings(body):
                if way.lower() == "soft_press":
                    continue  # a touch on the way to the press
                m = re.match(r"(xinput|mouse)_button\s+(\w+)", binding, re.I)
                gives = (CONSOLE if m[1].lower() == "xinput" else MOUSE).get(m[2].lower()) if m else None
                if not gives or part == "dpad" or name.startswith("dpad_"):
                    continue
                own = names.get(name) or names.get(part) or name
                if name == "touch":
                    own += ", touched"
                if way.lower() != "full_press":
                    own += {"long_press": ", held", "double_press": ", twice"}.get(way.lower(), f" ({way.replace('_', ' ').lower()})")
                if own not in out.setdefault(gives, []):
                    out[gives].append(own)
    # An analog trigger gives its value without a press; that is no binding but a setting of its group.
    for k, group in root:
        if k.lower() == "group" and sources.get(get(group, "id")) in ("left_trigger", "right_trigger"):
            to = {"1": "L2", "2": "R2"}.get(get(get(group, "settings", []), "output_trigger"))
            own = names[sources[get(group, "id")]]
            if to and own not in out.setdefault(to, []):
                out[to].insert(0, own)
    return out


def NAMES(kind):
    return SONY if re.search(r"ps[345]", kind) else SWITCH if "switch" in kind else XBOX


def _press(binding, name, more=(), **settings):
    """One way of pressing: what it gives, by its name."""
    return [("bindings", [("binding", f"{binding}, {name}, , "), *(("binding", b) for b in more)])] + ([("settings", [*settings.items()])] if settings else [])


def ours(base, view=True):
    """Our layout out of Steam's own one for the same kind of pad: every button carries the console's name, and there is a finger for the touch
    pad. A pad that has one uses it; on others View held makes the right stick the finger; without a View (VIEW false) Options held is the press. The rest, sticks and back paddles, is as Steam has it."""
    tree = parse(base)
    root = get(tree, "controller_mappings")
    sources = _sources(root)
    sony = re.search(r"ps[45]", str(get(root, "controller_type", "")))  # with a touch pad of its own
    finger = str(1 + max((int(get(v, "id")) for k, v in root if k.lower() == "group"), default=0))

    def named(node):
        out = []
        for k, v in node:
            if isinstance(v, list):
                v = named(v)
            elif k.lower() == "binding":
                m = re.fullmatch(r"xinput_button\s+(\w+)[\s,]*", v, re.I)
                if m and m[1].lower() in CONSOLE:
                    v = f"xinput_button {m[1]}, {CONSOLE[m[1].lower()]}, , "
            out.append((k, v))
        return out

    def middle(node):
        """View: a tap is the press, held the right stick is a finger that is down. Without a View: Options held is the press."""
        ways = [("Full_Press", _press("xinput_button select", CONSOLE["select"])),
                ("Long_Press", _press("mouse_button LEFT", FINGER, [f"mode_shift right_joystick {finger}"], long_press_time=str(HOLD)))]
        if not view:
            ways = [("Full_Press", _press("xinput_button start", CONSOLE["start"])),
                    ("Long_Press", _press("xinput_button select", CONSOLE["select"], long_press_time=str(HOLD_OPTIONS)))]
        return [(k, [(a, ways if a.lower() == "activators" else b) for a, b in v] if k.lower() == ("button_menu" if view else "button_escape") else v) for k, v in node]

    def used(node):
        """What stands for which part of the pad: the touch pad as a whole in place of its halves, or the stick's other use."""
        if not view:
            return node
        if not sony:
            return node + [(finger, "right_joystick active modeshift")]
        return [(g, re.sub(r"\bactive\b", "inactive", v) if v.split()[0] in ("left_trackpad", "right_trackpad") else v) for g, v in node] + [(finger, "center_trackpad active")]

    if not sony and "right_joystick" not in sources.values():
        raise ValueError("no right stick")
    new, last = [], 0
    for k, v in root:
        if k.lower() == "group":
            v = named(v)
            if not sony and sources.get(get(v, "id")) == "switch":
                v = [(a, middle(b) if a.lower() == "inputs" else b) for a, b in v]
            last = len(new) + 1
        elif k.lower() == "preset":
            v = [(a, used(b) if a.lower() == "group_source_bindings" else b) for a, b in v]
        elif k.lower() == "title":
            v = "PS4 or PS5 game (BCCS)"
        elif k.lower() == "description":
            v = "The buttons by the names they have on the console. " + (
                "The touch pad is the console's: a finger on it, and its press" if sony else
                "Hold Options to press the touch pad. For a finger on it: left mouse button, a stick or trackpad as a mouse moves it" if not view else
                "Tap View to press the touch pad; hold View and move the right stick to swipe on it. For another button: right mouse button is the press, left mouse button the finger, a stick or trackpad as a mouse moves it")
        elif k.lower() in ("localization", "game"):
            continue
        new.append((k, v))
    if not view:
        return text([("controller_mappings", new)])
    new.insert(last, ("group", [("id", finger)] + (
        [("mode", "absolute_mouse"), ("inputs", [("click", [("activators", [("Full_Press", _press("xinput_button select", CONSOLE["select"]))])]),
                                                 ("touch", [("activators", [("Full_Press", _press("mouse_button LEFT", FINGER))])])])] if sony else
        [("mode", "joystick_mouse"), ("inputs", [])])))
    return text([("controller_mappings", new)])


def _write(path, data):
    with open(path + ".new", "w", encoding="utf-8") as f:
        f.write(data)
    os.replace(path + ".new", path)


def install(steam, write=_write):
    """Our layouts beside Steam's templates, one for each kind of pad that has a layout "Gamepad". Steam's updates may take them away, so
    this is asked at every start of the plugin. Returns the kinds there are."""
    folder, kinds = os.path.join(steam, "controller_base", "templates"), []
    for path in sorted(glob.glob(f"{glob.escape(folder)}/controller_*{BASE}")):
        kind = os.path.basename(path)[:-len(BASE)]
        if not re.fullmatch(r"controller_(generic|xbox\w+|ps[345]|switch_pro|neptune|triton)", kind):
            continue
        for kind, view in [(kind, True)] + [(WITHOUT_VIEW, False)] * (kind == "controller_generic"):
            try:
                with open(path, encoding="utf-8-sig") as f:
                    new = ours(f.read(), view)
                to = os.path.join(folder, kind + OURS)
                try:
                    with open(to, encoding="utf-8") as f:
                        if f.read() == new:
                            kinds.append(kind)
                            continue
                except OSError:
                    pass
                write(to, new)
                kinds.append(kind)
            except (OSError, ValueError, TypeError):
                continue  # another format: this kind goes without
    return kinds


def remove(steam):
    for path in glob.glob(f"{glob.escape(os.path.join(steam, 'controller_base', 'templates'))}/controller_*{OURS}"):
        os.unlink(path)


def chosen(steam, name):
    """What was chosen in Steam for the shortcut NAME, newest first: [(how, what, the kind or number of the pad, folder)]."""
    out = []
    for path in glob.glob(f"{glob.escape(steam)}/steamapps/common/Steam Controller Configs/*/config/configset_*.vdf"):
        try:
            with open(path, encoding="utf-8-sig", errors="replace") as f:
                games = get(parse(f.read()), "controller_config", [])
            for game, how in games:
                if game.lower() == name.lower() and isinstance(how, list) and how:
                    out.append((os.path.getmtime(path), (how[0][0], how[0][1], os.path.basename(path)[10:-4], os.path.dirname(path))))
        except (OSError, ValueError):
            continue
    return [x for _, x in sorted(out, key=lambda x: -x[0])]


def in_use(steam, name, kind=0):
    """KIND: Steam's number of the pad. The layout in use for the shortcut NAME, as far as Steam's files tell: {from, buttons}. The plain one when nothing was chosen or it
    cannot be read."""
    templates = os.path.join(steam, "controller_base", "templates")
    for how, what, pad, folder in chosen(steam, name):
        if how == "autosave":
            files = sorted(glob.glob(f"{glob.escape(os.path.join(folder, name.lower()))}/controller_*.vdf"), key=os.path.getmtime, reverse=True)
            exact = [f for f in files if os.path.basename(f) == f"{pad}.vdf"]
            files = exact or files
        elif how == "template" and "/" not in what:
            files = [os.path.join(templates, what)]
        elif how == "workshop" and what.isdigit():
            files = glob.glob(f"{glob.escape(steam)}/steamapps/workshop/content/241100/{what}/*")
        else:
            files = []
        for path in files:
            try:
                with open(path, encoding="utf-8-sig") as f:
                    got = buttons(get(parse(f.read()), "controller_mappings"), XBOX if kind in LETTERED else None)
                if got:
                    whose = "ours" if what.endswith(OURS) else "steam" if what.endswith(BASE) else "own"
                    if whose != "own":  # the back paddles repeat other buttons there: news only in the player's own layout
                        got = {k: [n for n in v if "paddle" not in n] or v for k, v in got.items()}
                    return {"from": whose, "buttons": {k: got[k] for k in (*CONSOLE.values(), FINGER) if k in got}}
            except (OSError, ValueError, TypeError):
                continue
    return {"from": "steam", "buttons": PLAIN}


PLAIN = {"Cross": ["A"], "Circle": ["B"], "Square": ["X"], "Triangle": ["Y"], "L1": ["LB"], "R1": ["RB"], "L2": ["LT"], "R2": ["RT"],
         "L3": ["Left stick pressed"], "R3": ["Right stick pressed"], "Options": ["Menu"], "Touch pad": ["View"]}
