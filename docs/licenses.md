# Licenses

BCCS as a whole is **GPL-2.0-only** ([LICENSE](../LICENSE)), because it contains KytyPS5-Native. Our own files are GPL-2.0-or-later where their header says so. Our changes to Mesa are MIT, like Mesa.

## In the package

| Component | License | Source |
|---|---|---|
| KytyPS5-Native and its Decky plugin | GPL-2.0-only (based on Kyty, MIT) | `KytyPS5-Native-*-sources.tar.xz` in the release, patches in [`BCCS/kyty`](../BCCS/kyty) |
| shadPS4 | GPL-2.0-or-later | commit in [`fetch-sources.sh`](../proto/fetch-sources.sh), changes in [`proto/capture`](../proto/capture) |
| Mesa, DirectMesh | MIT | [`fetch-sources.sh`](../proto/fetch-sources.sh), [`proto/mesa`](../proto/mesa), [`BCCS/driver`](../BCCS/driver) |
| AMD FidelityFX headers, FSR 1 | MIT | [`proto/helix/ffx`](../proto/helix/ffx), shadPS4 |
| SPIRV-Tools | Apache-2.0 | upstream |
| glibc, libstdc++, libgcc | LGPL-2.1-or-later; GPL-3.0 with the runtime exception | Arch Linux packages, versions in `licenses/SOURCES.txt` |
| Noto fonts | OFL-1.1 | shadPS4 |
| fmt, SDL3, Dear ImGui, zstd, xxHash and others | MIT, zlib, BSD | upstream |

## HelixSR

HelixSR is free but closed software by lonewolf0622, under its own license. It may be passed on only complete, unmodified and free of charge.

It is therefore not in this repository or in the zip. **Install HelixSR** downloads the complete official release from [its author's page](https://github.com/lonewolf0622/HelixSR/releases), checks its SHA-256 and unpacks it unchanged, license included. The code that makes it work with PS4 games is ours and is in [`proto/helix`](../proto/helix) and [`proto/shadow`](../proto/shadow).

## Trademarks

PlayStation, PS4 and PS5 are trademarks of Sony Interactive Entertainment. Game names and screenshots belong to their owners and only show what the software runs. This project is not affiliated with Sony, AMD or Valve.
