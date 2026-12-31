# BCCS: BC-250 Console Station

One plugin for SteamOS ([Decky Loader](https://decky.xyz)) that turns an AMD BC-250 board into a console for the PS4 and PS5 games you own.
Drop a game's folder into `~/Games/PS4` or `~/Games/PS5`: it appears in the Steam library by itself, with its cover, and starts like any other game.

[По-русски, подробно: установка, все настройки, что проверено](BCCS/README.md)

| Part | What it is |
|---|---|
| PS4 | **BCPS**, a layer of our own: translates the console's shaders and GPU commands straight to the BC-250's GPU, without Vulkan. The console's system comes from [shadPS4](https://github.com/shadps4-emu/shadPS4) |
| PS5 | [KytyPS5-Native](https://github.com/superkeka/KytyPS5-Native) with our patches ([BCCS/kyty](BCCS/kyty)), also without Vulkan |
| Upscaling | FSR 1 built in. HelixSR (FSR 4) on a button: closed freeware, fetched from its author's page, not part of this package |
| Graphics driver | optional: Mesa with DirectMesh, so that Steam games which need mesh shaders start on the BC-250 |

**No games, firmware, keys or any code of Sony's are here, and none will be.** You need your own games, already in a form that can be run; BCCS does not decrypt anything.

## What it runs on

Only the AMD BC-250 with SteamOS (tested: 3.9.10, kernel 7.2). Not a PC, not a Steam Deck. It has been tested on **one** board: treat it as an early release and keep copies of your saves.

## Install

1. SteamOS, gaming mode: Decky → settings → General → **Developer mode** on.
2. Developer → **Install Plugin from ZIP File** → the zip from Releases. Compare its sum with `BCCS/SHA256SUMS`.
3. Wait about a minute. Then, if you want it: panel BCCS → **Install HelixSR**.
4. For PS5 games: BCCS → **Kernel config** → Apply, and restart the board.

At first a game runs as its makers meant it: its own frame rate, its own picture, no upscaler. Everything else is on the game's page, tab **BCCS**.

## What was tested

About an hour of play each where it says so, HelixSR to 4K (Sons of Sparta: FSR 1), 60 frames per second wanted (16.67 ms), GPU at most 2000 MHz. Games with a limit of 30 had it lifted in the settings.

| PS4 game | Played | Mean, ms a frame | Late pictures | GPU's work, ms |
|---|---|---|---|---|
| The Last of Us Remastered | 65 min | 16.67-16.68 | up to 0.23 % | 7-11 |
| God of War | 60 min | 16.66-16.80 | up to 0.86 % | 9-14 |
| Bloodborne (with a player's mod) | 60 min | 16.67-16.72 | up to 0.82 % | 7-14 |
| The Order: 1886 | 60 min, one place | 16.67-16.86 | up to 0.80 % | 10-12 |
| Until Dawn | 60 min, prologue and first chapter | 16.67-16.73 | up to 0.69 % | 2-15 |
| God of War Sons of Sparta (FSR 1) | 18 min | 16.67 | up to 0.04 % | 2.5 |
| Horizon Zero Dawn | 65 min | 16.67-17.87 | up to 7.4 % | 9-13 |

No hang and no crash in these runs. Mostly versions 1.14.4 to 1.14.6. PS5: The Last of Us Part II Remastered, the first level at 60.

Any other PS4 game starts the same way, there is no list of allowed ones; but only these have been played, and only parts of them. Reports are welcome.

## Known limits

- Horizon Zero Dawn falls to 40-50 frames per second where very much is in view. The first minutes of any game stutter while its shaders are translated; they are kept afterwards.
- PS5: one game tried for long. No HDR, no HelixSR, no frame generation there.
- A real DualShock 4 or DualSense works through Steam Input as an Xbox pad; its own touch pad and gyro are untested.
- One restart of the whole board on 29 December has no explanation. Another cause of restarts was found and mended before.

## Build

[BUILD.md](BUILD.md). Licences: [LICENSES.md](LICENSES.md); the whole is GPL-2.0-only.

Much of the code and the text here was written with an AI assistant (Claude) and checked on the board.
