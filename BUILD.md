# Building BCCS

The code is compiled on the BC-250 itself, in a distrobox container; the zip is put together on another computer (macOS or Linux) that reaches the board by ssh.

On the board, with this repository's `proto/` copied to `~/Projects/BCPS`:

```bash
distrobox create -n ps4-native-dev -i archlinux:latest && distrobox enter ps4-native-dev
cd ~/Projects/BCPS
./setup-container.sh        # tools
./fetch-sources.sh          # shadPS4, Mesa and three libraries, pinned commits
mesa/build-mesa.sh          # Mesa with our patch
aco/install-into-mesa.sh    # the shader compiler (libps4aco.so)
python3 native/gen_regdb.py src/mesa/src/amd/registers native/regdb_tables.h
capture/build.sh            # shadPS4 with our renderer
shc/build.sh                # the layer (libbcps_shadow.so)
```

The compiler that ships is built once more with a profile, `aco/build_pgo.sh DIR`, from shaders dumped out of your own game (`BCPS_SHC_DUMP=DIR`). It makes the same code, about a quarter faster.
`ps4/make-runtime.sh` expects it in `build-pgo`; without a profile, take the library from `build-rel`.

On the other computer: put the files named in `BCCS/kyty.sha256`, `BCCS/helix.sha256` and `BCCS/driver/driver.sha256` into one folder each (where they come from: the head of `BCCS/build.sh`), then

```bash
BOARD=deck@ADDRESS BCCS/build.sh VERSION KYTY_FOLDER HELIX_FOLDER DRIVER_FOLDER
```

| Folder | What it holds |
|---|---|
| `proto/shc` | console shaders to SPIR-V, on shadPS4's recompiler |
| `proto/aco`, `proto/mesa` | SPIR-V to the BC-250's code, on Mesa's ACO |
| `proto/native`, `proto/run` | console GPU state to commands and descriptors of the BC-250 |
| `proto/shadow` | the running layer: caches, memory, submission |
| `proto/screen`, `proto/helix` | the finished picture to the screen, FSR 1, the HelixSR host, frame generation |
| `proto/capture` | the changes to shadPS4 |
| `BCCS` | the plugin, Kyty's patches, the driver, tests |

These steps are how we build; a build from an empty board has not been repeated since the last changes. Say so if one is missing.
