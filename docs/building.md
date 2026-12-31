# Building

The code is compiled on the BC-250 itself, inside a [Distrobox](https://distrobox.it) container. The plugin's zip is then put together on a second computer (macOS or Linux) that reaches the board over SSH.

## On the board

Copy the contents of `proto/` to `~/Projects/BCPS`, then:

```bash
distrobox create -n ps4-native-dev -i archlinux:latest
distrobox enter ps4-native-dev
cd ~/Projects/BCPS
./setup-container.sh        # packages
./fetch-sources.sh          # shadPS4, Mesa and libraries at pinned commits
mesa/build-mesa.sh
aco/install-into-mesa.sh    # the shader compiler, libps4aco.so
python3 native/gen_regdb.py src/mesa/src/amd/registers native/regdb_tables.h
capture/build.sh            # shadPS4 with our renderer
shc/build.sh                # the renderer, libbcps_shadow.so
```

Releases use a profile-guided build of the shader compiler. It generates the same code about a quarter faster. To make one, dump shaders from a game you own with `BCPS_SHC_DUMP=DIR` and run `aco/build_pgo.sh DIR`. `BCCS/ps4/make-runtime.sh` expects the result in `build-pgo`; without it, point the script at `build-rel`.

## The plugin

Download the files named in [`kyty.sha256`](../BCCS/kyty.sha256), [`helix.sha256`](../BCCS/helix.sha256) and [`driver/driver.sha256`](../BCCS/driver/driver.sha256), one folder for each list. The header of [`build.sh`](../BCCS/build.sh) says where they come from. Then:

```bash
BOARD=deck@ADDRESS BCCS/build.sh VERSION KYTY_FOLDER HELIX_FOLDER DRIVER_FOLDER
```

The script checks the sums, builds KytyPS5-Native, the driver and the PS4 layer on the board, runs the tests and writes `BCCS/release/BCCS-VERSION.zip`.

> [!NOTE]
> We build incrementally and have not repeated these steps from an empty board recently. If something is missing, please open an issue.
