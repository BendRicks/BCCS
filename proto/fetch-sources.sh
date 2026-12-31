#!/bin/bash
# Fetches pinned sources for the PS4 native prototype into ~/Projects/BCPS/src.
set -e
S=~/Projects/BCPS/src
mkdir -p $S && cd $S
fetch() { # dir url commit
  if [ ! -d "$1/.git" ]; then git init -q "$1"; git -C "$1" remote add origin "$2"; fi
  git -C "$1" fetch -q --depth 1 origin "$3" && git -C "$1" checkout -q FETCH_HEAD
  echo "$1 $(git -C "$1" rev-parse HEAD)"
}
fetch shadPS4   https://github.com/shadps4-emu/shadPS4.git 1527741410d382beb5391af2034d43f975bad1ac
fetch sirit     https://github.com/shadps4-emu/sirit.git fc2b42d5e57ee2f638676c0c02f7fd71934b596a
fetch magic_enum https://github.com/Neargye/magic_enum.git a413fcc9c46a020a746907136a384c227f3cd095
fetch xbyak     https://github.com/herumi/xbyak.git 44a72f369268f7d552650891b296693e91db86bb
fetch half      https://github.com/ROCm/half.git 1ddada225144cac0de8f6b5c0dd9acffd99a2e68
fetch mesa      https://gitlab.freedesktop.org/mesa/mesa.git 5f660c483c8028a99bb98dbd09fe3f0282d6feb3
