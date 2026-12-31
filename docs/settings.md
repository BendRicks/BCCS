# Settings guide

Open a game in Steam and go to the **BCCS** tab. The same page opens from the game's gear menu, from its menu in the library, and from BCCS > Games. Changes apply the next time the game starts.

## PS4 games

| Setting | What it does |
|---|---|
| **Frames per second** | The most the game may draw. *The game's own* is the default. Choose 30 to 60 in steps of 5: below the game's own rate the console runs quieter, above it BCCS lifts the game's cap. If a game starts running too fast, go back to its own rate. On a 60 Hz screen only 60 and 30 look perfectly even |
| **Upscaler** | *Off* (default) scales the game's 1080p picture to the screen. *FSR 1* is sharper, costs about 1 ms and works everywhere. *HelixSR (FSR 4)* shows clearly more detail for 3-4 ms per frame; in games without a 3D camera FSR 1 takes over |
| **Upscaled to** | The height the upscaler produces: *By itself*, 2160, 1800 or 1440 lines. Fewer lines mean less load. *By itself* starts HelixSR at 1800 and goes down to 1440 while the GPU is short of time |
| **Frame generation** | *Off* (default), *1 in 4*, *1 in 3* or *1 in 2* of the frames are generated, up to 60 fps in total. It sets the frame rate itself. Needs HelixSR installed |
| **Steam while it runs** | *Keep it small* (default) makes Steam give back memory it isn't using, with its menu and gamepad layouts still there. *Leave it as it is* does nothing |
| **Language** | The language the console reports to the game, Steam's by default. Many games ask only on the first start and keep the answer in the save: change it in the game's own options then |
| **HDR of the TV** | *Off while it runs* (default) takes the TV out of HDR during the game and saves 2-3 ms per frame. The games themselves are SDR |

BCCS also asks the GPU governor ([cyan-skillfish-governor](https://github.com/filippor/cyan-skillfish-governor)), if you run one, for a higher clock when frames come late. It never goes beyond the ceiling you set there.

Some games wait inside their own code, and their 30 fps cap cannot be lifted from outside. The game's page says so when BCCS notices; such a game needs a mod.

## PS5 games

| Setting | What it does |
|---|---|
| **Frames per second, at most** | 30 to 120 in steps of 5. More than 60 needs a screen and a game that can do it |
| **Upscaler** | *Off* (default) or *FSR 1* |
| **Steam while it runs** | *By the game's memory* (default), *Keep it small* or *Unload it*. Without Steam the game gets the most memory, but there is no Steam menu |

**Kernel config** in the plugin sets the memory limit and driver options KytyPS5-Native needs. Without them some games close on their own.

## Gamepad

Every pad that works in Steam works here, together with its Steam Input layout, back buttons and gyro. The game's page lists the buttons as they are mapped right now.

| PS4 | Xbox | PS4 | Xbox |
|---|---|---|---|
| Cross | A | L1, R1 | LB, RB |
| Circle | B | L2, R2 | LT, RT |
| Square | X | L3, R3 | press the sticks |
| Triangle | Y | Options | Menu |

A pad without a touch pad gets one on the **View** button:

| Press | Touch pad |
|---|---|
| View, short | click |
| View, held | held down |
| View + right stick | swipe |
| View + press the right stick (PS4) | the stick stays a finger until you press again |

In PS5 games the Guide button, or View + Menu, opens KytyPS5-Native's menu.

**Button names of the PS4 in Steam** (BCCS > PS4) makes Steam's layout page say Cross, Circle and Touch pad instead of A, B and View.

## Mods

Put a folder with the game's name and `-mods` at the end next to the game:

```
~/Games/PS4/Some Game/
~/Games/PS4/Some Game-mods/
```

Its files are used in place of the game's, which are never changed. Patches in shadPS4's `.xml` format work too, for the entries with `isEnabled="true"`.

## External drives

BCCS > Games > **External drives** lists the drives that are plugged in. **Connect** opens one now and from then on by itself. Games are looked for in `Games`, `Games/PS4` and `Games/PS5` on the drive. It is opened read-only, and saves always stay on the console.

Use a USB 3 port (blue). Over USB 2 large games take minutes to load.

## Where things are

| What | Where |
|---|---|
| PS4 saves | `~/.local/share/shadPS4/home`, shared with shadPS4 |
| Copies of PS4 saves from the last 10 starts | `~/.local/share/BCCS/ps4-saves` |
| PS4 logs | `~/.local/share/BCCS/logs`; `refused.log` says why a game did not start |
| PS5 saves and logs | `~/.local/share/KytyPS5-Native` |
| HelixSR | `~/.local/share/BCCS/helix` |
| PS4 layer | `~/.local/share/BCCS/ps4` |

Removing a game from its folder removes its shortcut. Put it back and the shortcut returns.
