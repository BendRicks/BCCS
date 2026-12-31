<p align="center"><img src="docs/logo.svg" width="480" alt="BCCS, BC-250 Console Station"></p>

<p align="center">
  <b>PS4 and PS5 games on the AMD BC-250, right in your Steam library.</b>
</p>

<p align="center">
  <a href="https://github.com/BendRicks/BCCS/releases/latest"><img src="https://img.shields.io/badge/download-1.18.0-3b82f6" alt="Download 1.18.0"></a>
  <img src="https://img.shields.io/badge/SteamOS-Decky%20plugin-1a9fff?logo=steamdeck&logoColor=white" alt="SteamOS, Decky plugin">
  <img src="https://img.shields.io/badge/GPU-gfx1013-ed1c24?logo=amd&logoColor=white" alt="GPU gfx1013">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--2.0-7c3aed" alt="License: GPL-2.0"></a>
</p>

<p align="center"><img src="docs/screenshots/god-of-war.jpg" width="100%" alt="God of War on a BC-250 with HelixSR"></p>

BCCS is a [Decky](https://decky.xyz) plugin that makes PS4 and PS5 games feel at home in SteamOS. Put a game into `~/Games/PS4` or `~/Games/PS5` and it shows up in the Steam library with its cover. You start it, set it up and leave it with a gamepad, like any other Steam game. Playing takes no desktop mode and no separate launcher.

PS4 games run on **BCPS**, our own renderer. It translates the console's shaders and GPU commands directly for the BC-250 and submits them to the kernel driver, with no Vulkan in between. The rest of the console comes from [shadPS4](https://github.com/shadps4-emu/shadPS4). PS5 games run on [KytyPS5-Native](https://github.com/superkeka/KytyPS5-Native) with our patches.

> [!IMPORTANT]
> Not affiliated with Sony Interactive Entertainment or PlayStation. No games, firmware or keys are included, and BCCS does not decrypt anything. Use only game files you obtained legally.

## Features

- **60 fps on a 4K screen.** Six of the seven PS4 games we tested hold it. The seventh, Horizon Zero Dawn, holds it most of the time
- **Upscaling:** FSR 1 is built in, and [HelixSR](https://github.com/lonewolf0622/HelixSR) (FSR 4) installs with one button
- **Frame generation** for PS4 games: a quarter, a third or half of the frames are generated, up to 60 fps
- **Frame rate unlock:** games capped at 30 fps can run at up to 60, or at a lower limit for a quieter console
- **Any gamepad Steam knows.** All controls live in Steam Input, and a ready layout covers the console's touch pad
- **Working gyro:** motion controls in PS4 and PS5 games, with nothing to switch on. [How it works](#motion-controls)
- **Mods:** put them into `GAME-mods` next to the game and the game's own files stay untouched
- **For your Steam games too:** HelixSR per game, and a graphics driver with mesh shaders for titles that refuse to start without them

## PS4 games

<table>
  <tr>
    <td align="center" width="33%"><img src="docs/screenshots/bloodborne.jpg" alt="Bloodborne"><br><sub>Bloodborne</sub></td>
    <td align="center" width="33%"><img src="docs/screenshots/horizon.jpg" alt="Horizon Zero Dawn"><br><sub>Horizon Zero Dawn</sub></td>
    <td align="center" width="33%"><img src="docs/screenshots/the-order.jpg" alt="The Order: 1886"><br><sub>The Order: 1886</sub></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="docs/screenshots/the-last-of-us.jpg" alt="The Last of Us Remastered"><br><sub>The Last of Us Remastered</sub></td>
    <td align="center" width="33%"><img src="docs/screenshots/until-dawn.jpg" alt="Until Dawn"><br><sub>Until Dawn</sub></td>
    <td align="center" width="33%"><img src="docs/screenshots/sons-of-sparta.jpg" alt="God of War Sons of Sparta"><br><sub>God of War Sons of Sparta</sub></td>
  </tr>
</table>

<p align="center"><sub>Screenshots taken on a BC-250. The large one at the top is God of War.</sub></p>

| Game | 4K screen, HelixSR | Late frames | Tested |
|---|---|---|---|
| The Last of Us Remastered | 60 fps | up to 0.2 % | over an hour |
| God of War | 60 fps, unlocked from 30 | up to 0.9 % | 1 hour |
| Bloodborne | 60 fps with a 60 fps mod | up to 0.8 % | 1 hour |
| The Order: 1886 | 60 fps, unlocked from 30 | up to 0.8 % | 1 hour, one location |
| Until Dawn | 60 fps | up to 0.7 % | 1 hour, prologue and chapter 1 |
| God of War Sons of Sparta | 60 fps (FSR 1) | none to speak of | 20 minutes |
| Horizon Zero Dawn | 60 fps, unlocked from 30; 40-50 in the busiest views | up to 7.4 % | over an hour |

None of these runs crashed or hung. Until Dawn has crashed once since then, see [Known issues](#known-issues). There is no compatibility list to get on: any other game starts the same way, we just haven't tried it. If you do, [tell us how it went](https://github.com/BendRicks/BCCS/issues).

> [!NOTE]
> Measured on a board with **all 40 compute units enabled**, the GPU at up to 2000 MHz and 8 CPU cores at 3.5 GHz. A stock BC-250 has 24 compute units and 6 cores, so expect less from it: lower the upscaled resolution or turn on frame generation.

On PS5, The Last of Us Part II Remastered runs at 60 fps through its first level. For other titles see [KytyPS5-Native](https://github.com/superkeka/KytyPS5-Native#status).

## Install

You need a BC-250 with SteamOS and [Decky Loader](https://decky.xyz).

1. Download `BCCS-1.18.0.zip` from [Releases](https://github.com/BendRicks/BCCS/releases/latest)
2. Decky settings > General > turn on **Developer mode**
3. Decky settings > Developer > **Install Plugin from ZIP File**
4. Open BCCS and wait a minute while it unpacks. Press **Install HelixSR** if you want FSR 4 and frame generation
5. For PS5 games: **Kernel config** > Apply, then reboot

Copy your games:

| Console | Folder | A game is |
|---|---|---|
| PS4 | `~/Games/PS4` | a folder with `eboot.bin` and `sce_sys/param.sfo` |
| PS5 | `~/Games/PS5` | a folder with `sce_sys/param.json`, or a `.zar` archive |

They appear under Non-Steam within ten minutes, or at once if you open BCCS > Games. External drives work as well.

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/library.jpg" alt="PS4 and PS5 games in the Steam library"></td>
    <td width="50%"><img src="docs/screenshots/settings.jpg" alt="The BCCS tab of a game"></td>
  </tr>
</table>

Every game starts out the way it was made: its own frame rate, no upscaler, no generated frames. To change that, open the game in Steam and go to the **BCCS** tab. All the options are explained in the [settings guide](docs/settings.md).

## Part of SteamOS

The goal is the smoothest possible fit into the SteamOS interface, so BCCS uses what Steam already has and adds as little of its own as it can:

- **Library:** games add themselves, with covers, and start from their usual Steam page
- **Settings:** a **BCCS** tab on the game's own page, no separate configuration program
- **Controls:** everything is set in Steam Input. A ready layout names the buttons as the console does and gives any gamepad a touch pad
- **Steam menu:** it opens over PS4 and PS5 games, and **Exit game** works as usual
- **Or no Steam at all:** if a game runs out of memory, choose **Unload it** on its BCCS tab. Steam stops for as long as that game runs, the Guide (PS) button opens a small menu with **Exit game**, and Steam is back a few seconds after you leave
- **Notices:** when your gamepad is not a DualShock 4 or DualSense, Steam says so in its own window, once per game

## Motion controls

The gyro works in games that use the console's motion sensor. We played Until Dawn with an 8BitDo Ultimate 2 Wireless in D-input mode. Other gamepads and motion controls in PS5 games still need testing.

Steam gives a game a virtual gamepad without a motion sensor. It does read the real one, though, so BCCS takes the data from there:

1. The plugin asks Steam to keep the gamepad's gyro on while a PS4 or PS5 game runs
2. A small helper next to the game gets the raw gyro and accelerometer readings through Steam Input's own interface
3. BCCS converts them to the console's axes and units, and the game sees them as the sensor of its own controller. Gravity keeps the orientation from drifting

There is no list of supported gamepads in BCCS: if Steam can read the sensor, the game should get it. More in the [settings guide](docs/settings.md#motion-sensor).

## Upscaling and frame generation

A PS4 game draws 1080p. BCCS can enlarge that for a 4K screen in two ways:

| | FSR 1 | HelixSR (FSR 4) |
|---|---|---|
| Picture | sharper than plain scaling | clearly more detail, stable edges |
| GPU time per frame | about 1 ms | 3-4 ms |
| Output height | the screen's | 1800 lines by default, up to 2160 |
| Works in | every game | games with a 3D camera |
| Comes from | built in | downloaded from its author by a button |

HelixSR expects a game that was written for it, and a PS4 game knows nothing about upscalers. BCCS fills that gap: it finds the scene, its depth and the camera in the running game, shifts the picture by fractions of a pixel, works out the motion and hands all of it to HelixSR. HelixSR itself is used exactly as its author released it. By default it makes 1800 lines, fewer when the GPU runs short of time, and a plain resize does the rest. You can set 2160 per game.

Frame generation uses AMD's FSR 3.1 library that ships in the HelixSR package. We added a pass that keeps subtitles and the HUD intact.

| Mode | Drawn + generated | Good for |
|---|---|---|
| 1 in 4 | 45 + 15 | a slightly quieter console |
| 1 in 3 | 40 + 20 | a quieter console |
| 1 in 2 | 30 + 30 | games that don't reach 60 on their own; 25-40 % less GPU work than 60 drawn frames |

It adds a little input lag, needs HelixSR installed, and expects a 60 Hz screen. Menus, videos and 2D games are left alone.

## Known issues

- Shaders are translated the first time they appear, so the first minutes of a new game stutter. The result is cached
- Horizon Zero Dawn drops to 40-50 fps where thousands of objects are in view. The CPU is the limit there
- Until Dawn 1.00 can close by itself while a scene loads, for example at New Story. It is rare and comes from the game: two of its threads sometimes change the same list at once. Start the game again if it happens
- PS5 games: no HDR, HelixSR or frame generation yet
- Motion controls are checked with one gamepad so far, the 8BitDo Ultimate 2 Wireless in D-input mode; [more about them](docs/settings.md#motion-sensor). DualShock 4 and DualSense are untested
- Developed and tested on a single board. Back up saves you care about

## Documentation

- [Settings guide](docs/settings.md): every option, gamepad buttons, mods, external drives, where files are kept
- [Steam games](docs/steam-games.md): HelixSR and the mesh shader driver
- [How it works](docs/how-it-works.md): from a PS4 draw call to the BC-250
- [Building](docs/building.md)

## License

[GPL-2.0-only](LICENSE), because BCCS includes KytyPS5-Native. The components and their licenses are listed in [docs/licenses.md](docs/licenses.md).

## Thanks

- [shadPS4](https://github.com/shadps4-emu/shadPS4): the shader recompiler and the PS4 system our renderer stands on
- [KytyPS5-Native](https://github.com/superkeka/KytyPS5-Native), [KytyPS5](https://github.com/KytyPS5/KytyPS5) and [Kyty](https://github.com/InoriRus/Kyty): PS5 support and the plugin BCCS grew out of
- [Mesa](https://mesa3d.org): the ACO compiler, the register database and addrlib
- [HelixSR](https://github.com/lonewolf0622/HelixSR) and [AMD FidelityFX](https://gpuopen.com/fidelityfx-superresolution/)
- [DirectMesh](https://github.com/MastaG/linux-cachyos-bc250) and everyone in the BC-250 community who made this board usable
