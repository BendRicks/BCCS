# Licences

BCCS as a whole: **GPL-2.0-only** ([LICENSE](LICENSE)), because it contains KytyPS5-Native, which is. Files of ours alone are GPL-2.0-or-later where their first line says so. Changes to Mesa: MIT, like Mesa.

| Part | Licence | Sources |
|---|---|---|
| KytyPS5-Native and its Decky plugin | GPL-2.0-only (from Kyty, MIT) | the release and archive named in `BCCS/kyty.sha256`, plus `BCCS/kyty/*.patch` |
| shadPS4 | GPL-2.0-or-later | the commit in `proto/fetch-sources.sh`, changed by `proto/capture/apply.sh` |
| Mesa, DirectMesh | MIT | `proto/fetch-sources.sh`, `proto/mesa`, `proto/aco`; for the driver `BCCS/driver` |
| SPIRV-Tools (inside both) | Apache-2.0 | upstream |
| glibc, libstdc++, libgcc | LGPL-2.1+, GPL-3.0 with the runtime exception | the versions are in `licenses/SOURCES.txt` of the package |
| fmt, SDL3, imgui, zstd, xxHash and others | MIT, zlib, BSD | upstream |
| AMD FidelityFX headers (`proto/helix/ffx`), FSR 1 | MIT | GPUOpen |

**HelixSR** is closed freeware by its author. It is not in this repository nor in the package: the plugin fetches the whole, unchanged release from its author's page when the player asks for it, and checks its sum.

PlayStation, PS4 and PS5 are trademarks of Sony Interactive Entertainment. This project has nothing to do with Sony, AMD or Valve.
