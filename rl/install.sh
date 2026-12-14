#!/bin/bash
# Copy the Dungeon env into a PufferLib-Transformer checkout and build it as its own
# binary (./dungeon_puffer), leaving the checkout's ./puffer untouched.
# Run inside WSL:  bash rl/install.sh /mnt/f/GitHub/PufferLib-Transformer
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PT="${1:?usage: install.sh PUFFERLIB_TRANSFORMER_DIR}"
mkdir -p "$PT/ocean/dungeon" "$PT/resources/dungeon/curricula"
cp "$HERE/dungeon/dungeon.h" "$HERE/dungeon/dungeon_core.h" "$HERE/dungeon/dungeon_curriculum.h" \
    "$PT/ocean/dungeon/"
cp "$HERE/dungeon/dungeon.ini" "$PT/config/dungeon.ini"
if compgen -G "$HERE/levels/*.bin" > /dev/null; then
    cp "$HERE"/levels/*.bin "$HERE"/levels/*.json "$PT/resources/dungeon/" 2>/dev/null || true
fi
cp "$HERE"/curricula/*.txt "$PT/resources/dungeon/curricula/" 2>/dev/null || true
cd "$PT"
# The Windows checkout of build.sh has CRLF line endings; run a stripped copy.
bash <(sed 's/\x0D$//' build.sh) dungeon dungeon_puffer
