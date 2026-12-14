#!/bin/bash
# Build clean V2 training pool (`pool_qwen35_v2.bin`) with 1-to-1 non-overloaded drill1..drill7 tags.
# Excludes all held-out eval sets including diag_8skills.bin, singles16x8.bin, ladder.bin.
set -euo pipefail

OUT_DIR="${1:-rl/levels/qwen35_v2}"
mkdir -p "$OUT_DIR"
X="uv run --no-sync python -m skillgym.rl.export"

S="M1 M2 M3 M4 M5 M6"
P="M1+M2 M1+M3 M1+M4 M1+M5 M1+M6 M2+M3 M2+M4 M2+M5 M2+M6 M3+M4 M3+M5 M3+M6 M4+M5 M4+M6 M5+M6"
T="M1+M2+M3 M1+M2+M4 M1+M2+M5 M1+M2+M6 M1+M3+M4 M1+M3+M5 M1+M3+M6 M1+M4+M5 M1+M4+M6 M1+M5+M6 M2+M3+M4 M2+M3+M5 M2+M3+M6 M2+M4+M5 M2+M4+M6 M2+M5+M6 M3+M4+M5 M3+M4+M6 M3+M5+M6 M4+M5+M6"
FE="M1+M2+M3+M4 M1+M2+M3+M5 M1+M2+M3+M6 M1+M2+M5+M6 M1+M3+M4+M5 M1+M3+M4+M6 M1+M3+M5+M6 M2+M3+M4+M5 M2+M3+M4+M6 M2+M3+M5+M6 M3+M4+M5+M6"
F="M1+M2+M3+M4 M1+M2+M3+M5 M1+M2+M3+M6 M1+M2+M4+M5 M1+M2+M4+M6 M1+M2+M5+M6 M1+M3+M4+M5 M1+M3+M4+M6 M1+M3+M5+M6 M1+M4+M5+M6 M2+M3+M4+M5 M2+M3+M4+M6 M2+M3+M5+M6 M2+M4+M5+M6 M3+M4+M5+M6"
D7="M1+M5 M1+M6 M3+M5 M1+M3+M5 M1+M5+M6 M2+M3+M5 M3+M5+M6 M1+M2+M6 M1+M3+M6 M2+M4+M6"

EXCL=()
for f in rl/levels/heldout_dev.bin rl/levels/heldout_test.bin rl/levels/eval_*.bin ${EXTRA_EXCLUDE_BIN:-}; do
    [ -f "$f" ] && EXCL+=("$f")
done
EX_ARGS=()
if [ ${#EXCL[@]} -gt 0 ]; then
    EX_ARGS=(--exclude-bin "${EXCL[@]}")
fi

step() { [ -f "$1" ] && echo "have $1" && return 1; echo "== $1"; return 0; }

# drill1: Pure navigation + hub-to-exit backtracking (M0 easy + hard)
step "$OUT_DIR/drill1_easy.bin" && $X --out "$OUT_DIR/drill1_easy.bin" --mechanics M0 --no-distractors --drill 1 --n 500 --seed 9510000000 "${EX_ARGS[@]}"
step "$OUT_DIR/drill1_hard.bin" && $X --out "$OUT_DIR/drill1_hard.bin" --mechanics M0 --hard --no-distractors --drill 1 --n 500 --seed 9515000000 "${EX_ARGS[@]}"

# drill2: Short distractor singles (M1, M4, M5, M6, max_solution=10, WITH distractors)
step "$OUT_DIR/drill2_easy.bin" && $X --out "$OUT_DIR/drill2_easy.bin" --mechanics M1 M4 M5 M6 --max-solution 10 --fair --drill 2 --n 300 --seed 9520000000 "${EX_ARGS[@]}"

# drill3: Strict route-trap M4 drills (all 3 traps on route, WITH distractors, easy + hard)
step "$OUT_DIR/drill3_easy.bin" && $X --out "$OUT_DIR/drill3_easy.bin" --mechanics M4 --fair --route-traps --drill 3 --n 500 --seed 9530000000 "${EX_ARGS[@]}"
step "$OUT_DIR/drill3_hard.bin" && $X --out "$OUT_DIR/drill3_hard.bin" --mechanics M4 --hard --fair --route-traps --drill 3 --n 500 --seed 9535000000 "${EX_ARGS[@]}"

# drill4: Wraith drills — easy=isolated wraith (--dark off), hard=dark+wraith (--dark on --hard)
step "$OUT_DIR/drill4_easy.bin" && $X --out "$OUT_DIR/drill4_easy.bin" --mechanics M3+M5 --monster wraith --dark off --no-distractors --max-solution 16 --fair --drill 4 --n 1000 --seed 9540000000 "${EX_ARGS[@]}"
step "$OUT_DIR/drill4_hard.bin" && $X --out "$OUT_DIR/drill4_hard.bin" --mechanics M3+M5 --monster wraith --dark on --hard --fair --drill 4 --n 600 --seed 9545000000 "${EX_ARGS[@]}"

# drill5: Isolated troll / lit_torch combat (--dark off, max_solution=16)
step "$OUT_DIR/drill5_easy.bin" && $X --out "$OUT_DIR/drill5_easy.bin" --mechanics M3+M5 --monster troll --dark off --no-distractors --max-solution 16 --fair --drill 5 --n 1000 --seed 9550000000 "${EX_ARGS[@]}"

# drill6: 2-push boulder chains M2 ONLY (easy + hard, WITH distractors)
step "$OUT_DIR/drill6_easy.bin" && $X --out "$OUT_DIR/drill6_easy.bin" --mechanics M2 --boulder-pushes 2 --fair --drill 6 --n 400 --seed 9560000000 "${EX_ARGS[@]}"
step "$OUT_DIR/drill6_hard.bin" && $X --out "$OUT_DIR/drill6_hard.bin" --mechanics M2 --hard --boulder-pushes 2 --fair --drill 6 --n 400 --seed 9565000000 "${EX_ARGS[@]}"

# drill7: Double-instance & distractor stress on hard layouts
step "$OUT_DIR/drill7_hard.bin" && $X --out "$OUT_DIR/drill7_hard.bin" --mechanics $D7 --hard --double --fair --drill 7 --n 150 --seed 9570000000 "${EX_ARGS[@]}"

# Standard easy & hard pools (WITH distractors, fair=True)
step "$OUT_DIR/std_easy_sp.bin" && $X --out "$OUT_DIR/std_easy_sp.bin" --mechanics $S --fair --n 250 --seed 9600000000 "${EX_ARGS[@]}"
step "$OUT_DIR/std_easy_p.bin"  && $X --out "$OUT_DIR/std_easy_p.bin"  --mechanics $P --fair --n 120 --seed 9620000000 "${EX_ARGS[@]}"
step "$OUT_DIR/std_easy_tf.bin" && $X --out "$OUT_DIR/std_easy_tf.bin" --mechanics $T $FE --fair --n 100 --seed 9640000000 "${EX_ARGS[@]}"

step "$OUT_DIR/std_hard_sp.bin" && $X --out "$OUT_DIR/std_hard_sp.bin" --mechanics $S $P --hard --fair --n 100 --seed 9700000000 "${EX_ARGS[@]}"
step "$OUT_DIR/std_hard_t.bin"  && $X --out "$OUT_DIR/std_hard_t.bin"  --mechanics $T    --hard --fair --n 150 --seed 9740000000 "${EX_ARGS[@]}"
step "$OUT_DIR/std_hard_f.bin"  && $X --out "$OUT_DIR/std_hard_f.bin"  --mechanics $F    --hard --fair --n 200 --seed 9780000000 "${EX_ARGS[@]}"

step "$OUT_DIR/pool_qwen35_v2.bin" && $X --out "$OUT_DIR/pool_qwen35_v2.bin" --from-bin \
    "$OUT_DIR/drill1_easy.bin" "$OUT_DIR/drill1_hard.bin" "$OUT_DIR/drill2_easy.bin" \
    "$OUT_DIR/drill3_easy.bin" "$OUT_DIR/drill3_hard.bin" "$OUT_DIR/drill4_easy.bin" \
    "$OUT_DIR/drill4_hard.bin" "$OUT_DIR/drill5_easy.bin" "$OUT_DIR/drill6_easy.bin" \
    "$OUT_DIR/drill6_hard.bin" "$OUT_DIR/drill7_hard.bin" \
    "$OUT_DIR/std_easy_sp.bin" "$OUT_DIR/std_easy_p.bin" "$OUT_DIR/std_easy_tf.bin" \
    "$OUT_DIR/std_hard_sp.bin" "$OUT_DIR/std_hard_t.bin" "$OUT_DIR/std_hard_f.bin"

echo "Done: $OUT_DIR/pool_qwen35_v2.bin"
