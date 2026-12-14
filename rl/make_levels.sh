#!/bin/bash
# Rebuild the generated level files in rl/levels/ (gitignored). Run from the repo root
# with the project venv:  bash rl/make_levels.sh
# Seeds are disjoint per file; held-out sets also drop any layout found in a training file.
set -euo pipefail
X="uv run --no-sync python -m skillgym.rl.export"
S="M1 M2 M3 M4 M5 M6"
P="M1+M2 M1+M3 M1+M4 M1+M5 M1+M6 M2+M3 M2+M4 M2+M5 M2+M6 M3+M4 M3+M5 M3+M6 M4+M5 M4+M6 M5+M6"
T="M1+M2+M3 M1+M2+M4 M1+M2+M5 M1+M2+M6 M1+M3+M4 M1+M3+M5 M1+M3+M6 M1+M4+M5 M1+M4+M6 M1+M5+M6 M2+M3+M4 M2+M3+M5 M2+M3+M6 M2+M4+M5 M2+M4+M6 M2+M5+M6 M3+M4+M5 M3+M4+M6 M3+M5+M6 M4+M5+M6"
F="M1+M2+M3+M4 M1+M2+M3+M5 M1+M2+M3+M6 M1+M2+M4+M5 M1+M2+M4+M6 M1+M2+M5+M6 M1+M3+M4+M5 M1+M3+M4+M6 M1+M3+M5+M6 M1+M4+M5+M6 M2+M3+M4+M5 M2+M3+M4+M6 M2+M3+M5+M6 M2+M4+M5+M6 M3+M4+M5+M6"
L=rl/levels
step() { [ -f "$1" ] && echo "have $1" && return 1; echo "== $1"; return 0; }

# RL experiment 1
step $L/train.bin && $X --out $L/train.bin --mechanics $S --n 20000
step $L/train_mixed.bin && $X --out $L/train_mixed.bin --mechanics $S $P --n 4000 \
    --hard-mechanics $T $F --n-hard 3000
for s in train probe test_closed test_open_same test_open_new; do
    step $L/eval_$s.bin && $X --out $L/eval_$s.bin --from levels/dungeon/$s
done

# RL experiment 2 (curricula): held-out hard sets, then extra level types for the pool
step $L/heldout_dev.bin && $X --out $L/heldout_dev.bin --mechanics $T $F --hard --n 30 \
    --seed 5000000000 --keep 1024 --exclude-bin $L/train_mixed.bin
step $L/heldout_test.bin && $X --out $L/heldout_test.bin --mechanics $T $F --hard --n 30 \
    --seed 6000000000 --keep 1024 --exclude-bin $L/train_mixed.bin $L/heldout_dev.bin
step $L/extra_hard_low.bin && $X --out $L/extra_hard_low.bin --mechanics $S $P --hard --n 2000 \
    --seed 3000000000 --exclude-bin $L/heldout_dev.bin $L/heldout_test.bin
# The normal (small) level shape cannot hold M4 with three of M1/M2/M5/M6 (0 of 300
# seeds accepted for each), so those four combos exist only as hard levels.
FE="M1+M2+M3+M4 M1+M2+M3+M5 M1+M2+M3+M6 M1+M2+M5+M6 M1+M3+M4+M5 M1+M3+M4+M6 M1+M3+M5+M6 M2+M3+M4+M5 M2+M3+M4+M6 M2+M3+M5+M6 M3+M4+M5+M6"
step $L/extra_easy_high.bin && $X --out $L/extra_easy_high.bin --mechanics $T $FE --n 2000 \
    --seed 4000000000 --exclude-bin $L/heldout_dev.bin $L/heldout_test.bin
step $L/pool.bin && $X --out $L/pool.bin \
    --from-bin $L/train_mixed.bin $L/extra_hard_low.bin $L/extra_easy_high.bin

# Wraith drills: small M3+M5 levels whose monster is always a wraith (beaten only by the
# silver dagger, dagger + silver dust). Marked as drills, so only the `drill` selector
# samples them and every other curriculum behaves the same on pool_wraith as on pool.
step $L/drill_wraith.bin && $X --out $L/drill_wraith.bin --mechanics M3+M5 --monster wraith \
    --drill --n 4000 --seed 7000000000 --exclude-bin $L/heldout_dev.bin $L/heldout_test.bin
step $L/pool_wraith.bin && $X --out $L/pool_wraith.bin --from-bin $L/pool.bin $L/drill_wraith.bin
echo done
