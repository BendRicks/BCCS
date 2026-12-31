# Settings guide

Open a game in Steam and go to the **BCCS** tab. The same page opens from the game's gear menu, from its menu in the library, and from BCCS > Games. Changes apply the next time the game starts.

## PS4 games

| Setting | What it does |
|---|---|
| **Frames per second** | The most the game may draw. *The game's own* is the default. Choose 30 to 60 in steps of 5: below the game's own rate the console runs quieter, above it BCCS lifts the game's cap. If a game starts running too fast, go back to its own rate. On a 60 Hz screen only 60 and 30 look perfectly even |
| **Upscaler** | *Off* (default) scales the game's 1080p picture to the screen. *FSR 1* is sharper, costs about 1 ms and works everywhere. *HelixSR (FSR 4)* shows clearly more detail for 3-4 ms per frame; in games without a 3D camera FSR 1 takes over |
| **Upscaled to** | The height the upscaler produces: *By itself*, 2160, 1800 or 1440 lines. Fewer lines mean less load. *By itself* starts HelixSR at 1800 and goes down to 1440 while the GPU is short of time |
| **Frame generation** | *Off* (default), *1 in 4*, *1 in 3* or *1 in 2* of the frames are generated, up to 60 fps in total. It sets the frame rate itself. Needs HelixSR installed |
| **Steam while it runs** | *Keep it small* (default): Steam draws its own screens at 1080p and gives back memory it isn't using. Its menu and Steam Input still work. *Leave it as it is* does nothing. *Unload it* gives the game the most memory: see [Without Steam](#without-steam) |
| **Language** | The language the console reports to the game, Steam's by default. Many games ask only on the first start and keep the answer in the save: change it in the game's own options then |
| **HDR of the TV** | *Off while it runs* (default) takes the TV out of HDR during the game and saves 2-3 ms per frame. The games themselves are SDR |

BCCS also asks the GPU governor ([cyan-skillfish-governor](https://github.com/filippor/cyan-skillfish-governor)), if you run one, for a higher clock when frames come late. It never goes beyond the ceiling you set there.

Some games wait inside their own code, and their 30 fps cap cannot be lifted from outside. The game's page says so when BCCS notices; such a game needs a mod.

## PS5 games

| Setting | What it does |
|---|---|
| **Frames per second, at most** | 30 to 120 in steps of 5. More than 60 needs a screen and a game that can do it |
| **Upscaler** | *Off* (default) or *FSR 1* |
| **Steam while it runs** | *Keep it small* (default): Steam stays, draws its own screens at 1080p and gives back memory it isn't using. If a game runs out of memory anyway, its next start is without Steam. *Always keep it* never unloads it. *Unload it* leaves the game the most memory: see [Without Steam](#without-steam) |

**Kernel config** in the plugin sets the memory limit and driver options KytyPS5-Native needs. Without them some games close on their own.

## Without Steam

Normally Steam stays beside the game and is kept small. If a game still runs out of memory, set **Steam while it runs** to *Unload it* for that game.

- Steam and Decky's plugins stop before the game starts and come back when it ends, also if it crashes. Steam needs a few seconds to show up again
- The **Guide** button (PS, Xbox, Home) opens the menu of shadPS4 or KytyPS5-Native: resume, show the frame rate, exit the game. A gamepad without that button opens it with View and Menu pressed together
- There is no Steam menu, no Steam Input, no Steam overlay and no performance counter of SteamOS. The game reads the gamepad itself, with plain buttons. View presses the touch pad

## Gamepad

BCCS has no button settings of its own. Everything is set in **Steam Input**: open the game's page in Steam and press the controller button. Any pad that works in Steam works here. The BCCS tab lists the buttons as they are mapped right now.

| Console | Xbox | Console | Xbox |
|---|---|---|---|
| Cross | A | L1, R1 | LB, RB |
| Circle | B | L2, R2 | LT, RT |
| Square | X | L3, R3 | press the sticks |
| Triangle | Y | Options | Menu |
| Press the touch pad | View | | |

### Touch pad

Steam Input can send a game Xbox buttons, keys and a mouse, but no touch pad. So the game takes the mouse for a finger:

| Steam Input sends | On the touch pad |
|---|---|
| Left mouse button | finger down |
| Mouse movement while it is held | finger moves |
| Right mouse button | press the pad where the finger is |
| View (Select) | press the pad in the middle |

BCCS adds a layout called **PS4 or PS5 game (BCCS)** to Steam's templates and picks it for a game that still has Steam's default one. It names the buttons as the console does. Tap View to press the touch pad, hold View and move the right stick to swipe. On a DualShock 4 or DualSense the pad's own touch pad does that.

Change or delete any of it in Steam Input. If you pick another layout, BCCS leaves it alone.

"View" is the left one of the two middle buttons, whatever it is called on your gamepad: Share, Select, Minus, Back. If you described an unknown gamepad to Steam and skipped that button, the layout uses Options instead: hold it to press the touch pad.

The first time you start a game with a gamepad that is not a DualShock 4 or DualSense, Steam shows its own notice that it translates the gamepad and that the button pictures in the game may not match. It comes once per game.

### Motion sensor

Games get the motion of the gamepad's own sensor, and there is nothing to switch on. BCCS asks Steam for the readings, so any gamepad whose motion sensor Steam can read should work. It is confirmed on one so far, the 8BitDo Ultimate 2 Wireless, in Until Dawn.

- The 8BitDo Ultimate 2 Wireless sends motion in D-input mode only.
- Xbox gamepads have no motion sensor.
- With Steam unloaded the game reads the gamepad itself. The sensor is untested that way.

Reports from other gamepads are welcome.

### Good to know

- With Steam Input turned off for a game, a DualShock 4 or DualSense talks to the game directly. This is untested
- With [Steam unloaded](#without-steam) there is no Steam Input: buttons are as in the first table, and there is no swipe
- F10 opens KytyPS5-Native's menu in PS5 games, with Steam running too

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
| Your own PS4's fonts (optional) | `~/.local/share/BCCS/ps4-data/user/fonts` |
| PS4 layer | `~/.local/share/BCCS/ps4` |

Some PS4 games write text with the console's own fonts. Those belong to Sony, so BCCS comes with free Noto fonts instead. If you have dumped the fonts of your own PS4, copy the files to the folder above and games use them.

For a frame rate counter use the performance overlay in the SteamOS quick access menu.

Removing a game from its folder removes its shortcut. Put it back and the shortcut returns.
