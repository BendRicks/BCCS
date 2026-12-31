# Steam games

BCCS brings two things for ordinary Steam games on the BC-250. Both are off until you turn them on.

## HelixSR

BCCS > **Steam games** has a switch for every installed game. HelixSR takes the place of an upscaler the game already has, so the game stays in charge: pick the upscaler and its quality in the game's own graphics settings.

| The game has | The switch | Choose in the game |
|---|---|---|
| FSR 3.1 | replaces one file and keeps the original next to it | AMD FSR |
| only DLSS, XeSS or FSR 2 | adds HelixSR Scaler, and the game offers DLSS | DLSS (Insert opens the HelixSR menu) |
| no upscaler | not available | |

Turning it off restores the game's files. Games with anti-cheat are left alone, because changed files can get an account banned. If another mod already uses `dxgi.dll`, BCCS doesn't touch it.

For games with DLSS Frame Generation there is also a choice of 2x, 3x or 4x HelixSR frame generation. **It has not been tried in a real game yet.**

## Mesh shaders

Some recent DirectX 12 games, FINAL FANTASY VII REBIRTH for one, refuse to start without mesh shaders. The BC-250's GPU has them, but the SteamOS driver doesn't expose them on this board. BCCS includes Mesa 26.3.3 with the [DirectMesh](https://github.com/MastaG/linux-cachyos-bc250) patch.

| To | Do |
|---|---|
| Install | BCCS > Graphics driver > **Install mesh shaders**, then **Restart Steam now** |
| Turn off for all games | the **Mesh shaders** switch in the same place, then restart Steam |
| Turn off for one game | launch options: `env -u VK_DRIVER_FILES %command%` |

The driver lives in your home folder and survives SteamOS updates. It is checked before every start of Steam: if it doesn't load, or Steam crashes twice in a row, Steam starts with the SteamOS driver and the plugin shows why. PS4 and PS5 games don't use it.

Tested with FINAL FANTASY VII REBIRTH at 1080p, 60 fps with HelixSR.

> [!WARNING]
> At 1440p with HelixSR the whole board restarted once while that game was loading, and we haven't found the cause. Stay at 1080p there.
