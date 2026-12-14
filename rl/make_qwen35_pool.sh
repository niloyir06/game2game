#!/bin/bash
# Build unified Qwen3.5-4B curriculum training pool (`pool_qwen35.bin`) and
# 256-level 8-skill diagnostic eval set (`diag_8skills.bin`).
# Run from the game2game repo root:
#   bash rl/make_qwen35_pool.sh [OUT_DIR]
# Optional env: EXTRA_EXCLUDE_BIN="path1.bin path2.bin" (e.g. ladder.bin)
set -euo pipefail

OUT_DIR="${1:-rl/levels/qwen35}"
mkdir -p "$OUT_DIR"
X="uv run --no-sync python -m skillgym.rl.export"

S="M1 M2 M3 M4 M5 M6"
P="M1+M2 M1+M3 M1+M4 M1+M5 M1+M6 M2+M3 M2+M4 M2+M5 M2+M6 M3+M4 M3+M5 M3+M6 M4+M5 M4+M6 M5+M6"
T="M1+M2+M3 M1+M2+M4 M1+M2+M5 M1+M2+M6 M1+M3+M4 M1+M3+M5 M1+M3+M6 M1+M4+M5 M1+M4+M6 M1+M5+M6 M2+M3+M4 M2+M3+M5 M2+M3+M6 M2+M4+M5 M2+M4+M6 M2+M5+M6 M3+M4+M5 M3+M4+M6 M3+M5+M6 M4+M5+M6"
FE="M1+M2+M3+M4 M1+M2+M3+M5 M1+M2+M3+M6 M1+M2+M5+M6 M1+M3+M4+M5 M1+M3+M4+M6 M1+M3+M5+M6 M2+M3+M4+M5 M2+M3+M4+M6 M2+M3+M5+M6 M3+M4+M5+M6"
F="M1+M2+M3+M4 M1+M2+M3+M5 M1+M2+M3+M6 M1+M2+M4+M5 M1+M2+M4+M6 M1+M2+M5+M6 M1+M3+M4+M5 M1+M3+M4+M6 M1+M3+M5+M6 M1+M4+M5+M6 M2+M3+M4+M5 M2+M3+M4+M6 M2+M3+M5+M6 M2+M4+M5+M6 M3+M4+M5+M6"
D7="M1+M5 M1+M6 M3+M5 M1+M3+M5 M1+M5+M6 M2+M3+M5 M3+M5+M6 M1+M2+M6 M1+M3+M6 M2+M4+M6"

# Collect all existing held-out .bin files to exclude from training
EXCL=()
for f in rl/levels/heldout_dev.bin rl/levels/heldout_test.bin rl/levels/eval_*.bin ${EXTRA_EXCLUDE_BIN:-}; do
    [ -f "$f" ] && EXCL+=("$f")
done
EX_ARGS=()
if [ ${#EXCL[@]} -gt 0 ]; then
    EX_ARGS=(--exclude-bin "${EXCL[@]}")
fi

step() { [ -f "$1" ] && echo "have $1" && return 1; echo "== $1"; return 0; }

# 1. Build 256-level 8-skill diagnostic eval set FIRST (32 levels x 8 slices)
#    Slices: 0=M0/hard, 1=M1/easy, 2=M2/2-push/hard, 3=M3/dark/easy,
#            4=M4/lethal/hard, 5=M5/slime/easy, 6=M3+M5/troll/easy, 7=M3+M5/wraith/easy
step "$OUT_DIR/diag_s0_m0.bin"     && $X --out "$OUT_DIR/diag_s0_m0.bin"     --mechanics M0    --hard --no-distractors --n 32 --seed 8100000000 "${EX_ARGS[@]}"
step "$OUT_DIR/diag_s1_m1.bin"     && $X --out "$OUT_DIR/diag_s1_m1.bin"     --mechanics M1    --fair                  --n 32 --seed 8110000000 "${EX_ARGS[@]}"
step "$OUT_DIR/diag_s2_m2p2.bin"   && $X --out "$OUT_DIR/diag_s2_m2p2.bin"   --mechanics M2    --hard --boulder-pushes 2 --fair --n 32 --seed 8120000000 "${EX_ARGS[@]}"
step "$OUT_DIR/diag_s3_m3dark.bin" && $X --out "$OUT_DIR/diag_s3_m3dark.bin" --mechanics M3    --dark on --fair        --n 32 --seed 8130000000 "${EX_ARGS[@]}"
step "$OUT_DIR/diag_s4_m4trap.bin" && $X --out "$OUT_DIR/diag_s4_m4trap.bin" --mechanics M4    --hard --route-traps --fair --n 32 --seed 8140000000 "${EX_ARGS[@]}"
step "$OUT_DIR/diag_s5_slime.bin"  && $X --out "$OUT_DIR/diag_s5_slime.bin"  --mechanics M5    --fair                  --n 32 --seed 8150000000 "${EX_ARGS[@]}"
step "$OUT_DIR/diag_s6_troll.bin"  && $X --out "$OUT_DIR/diag_s6_troll.bin"  --mechanics M3+M5 --monster troll  --dark off --fair --n 32 --seed 8160000000 "${EX_ARGS[@]}"
step "$OUT_DIR/diag_s7_wraith.bin" && $X --out "$OUT_DIR/diag_s7_wraith.bin" --mechanics M3+M5 --monster wraith --dark off --fair --n 32 --seed 8170000000 "${EX_ARGS[@]}"

step "$OUT_DIR/diag_8skills.bin" && $X --out "$OUT_DIR/diag_8skills.bin" --from-bin \
    "$OUT_DIR/diag_s0_m0.bin" "$OUT_DIR/diag_s1_m1.bin" "$OUT_DIR/diag_s2_m2p2.bin" "$OUT_DIR/diag_s3_m3dark.bin" \
    "$OUT_DIR/diag_s4_m4trap.bin" "$OUT_DIR/diag_s5_slime.bin" "$OUT_DIR/diag_s6_troll.bin" "$OUT_DIR/diag_s7_wraith.bin"

# Exclude diag_8skills.bin from all training levels as well
EXCL+=("$OUT_DIR/diag_8skills.bin")
EX_ARGS=(--exclude-bin "${EXCL[@]}")

# 2. Build the 7 targeted drill groups (drill1..drill7)
# drill1: Pure navigation + relic -> exit -> finish (M0 easy + hard)
step "$OUT_DIR/drill1_easy.bin" && $X --out "$OUT_DIR/drill1_easy.bin" --mechanics M0 --no-distractors --drill 1 --n 500 --seed 9010000000 "${EX_ARGS[@]}"
step "$OUT_DIR/drill1_hard.bin" && $X --out "$OUT_DIR/drill1_hard.bin" --mechanics M0 --hard --no-distractors --drill 1 --n 500 --seed 9015000000 "${EX_ARGS[@]}"

# drill2: Clean, short atomic singles (no distractors, max_solution=14, fair)
step "$OUT_DIR/drill2.bin" && $X --out "$OUT_DIR/drill2.bin" --mechanics $S --no-distractors --max-solution 14 --fair --drill 2 --n 300 --seed 9020000000 "${EX_ARGS[@]}"

# drill3: Strict route-trap M4 drills (all 3 traps on route -> blind walking is fatal)
step "$OUT_DIR/drill3_easy.bin" && $X --out "$OUT_DIR/drill3_easy.bin" --mechanics M4 --fair --route-traps --no-distractors --drill 3 --n 500 --seed 9030000000 "${EX_ARGS[@]}"
step "$OUT_DIR/drill3_hard.bin" && $X --out "$OUT_DIR/drill3_hard.bin" --mechanics M4 --hard --fair --route-traps --no-distractors --drill 3 --n 500 --seed 9035000000 "${EX_ARGS[@]}"

# drill4: Isolated wraith / silver_dagger craft (no darkness, no distractors, max_solution=16)
step "$OUT_DIR/drill4.bin" && $X --out "$OUT_DIR/drill4.bin" --mechanics M3+M5 --monster wraith --dark off --no-distractors --max-solution 16 --fair --drill 4 --n 1000 --seed 9040000000 "${EX_ARGS[@]}"

# drill5: Isolated troll / lit_torch combat (no darkness, no distractors, max_solution=16)
step "$OUT_DIR/drill5.bin" && $X --out "$OUT_DIR/drill5.bin" --mechanics M3+M5 --monster troll --dark off --no-distractors --max-solution 16 --fair --drill 5 --n 1000 --seed 9050000000 "${EX_ARGS[@]}"

# drill6: 2-push boulder chains (M2 easy + hard) & dark-room + wraith dual-craft (M3+M5)
step "$OUT_DIR/drill6_m2e.bin" && $X --out "$OUT_DIR/drill6_m2e.bin" --mechanics M2 --boulder-pushes 2 --no-distractors --fair --drill 6 --n 300 --seed 9060000000 "${EX_ARGS[@]}"
step "$OUT_DIR/drill6_m2h.bin" && $X --out "$OUT_DIR/drill6_m2h.bin" --mechanics M2 --hard --boulder-pushes 2 --no-distractors --fair --drill 6 --n 300 --seed 9062000000 "${EX_ARGS[@]}"
step "$OUT_DIR/drill6_dw.bin"  && $X --out "$OUT_DIR/drill6_dw.bin"  --mechanics M3+M5 --monster wraith --dark on --no-distractors --fair --drill 6 --n 600 --seed 9065000000 "${EX_ARGS[@]}"

# drill7: Double-instance & distractor stress (2 doors / 2 seals / 2 monsters on hard layouts)
step "$OUT_DIR/drill7.bin" && $X --out "$OUT_DIR/drill7.bin" --mechanics $D7 --hard --double --fair --drill 7 --n 150 --seed 9070000000 "${EX_ARGS[@]}"

# 3. Build standard easy & hard pools (distractors=True, fair=True)
step "$OUT_DIR/std_easy_sp.bin" && $X --out "$OUT_DIR/std_easy_sp.bin" --mechanics $S --fair --n 200 --seed 9100000000 "${EX_ARGS[@]}"
step "$OUT_DIR/std_easy_p.bin"  && $X --out "$OUT_DIR/std_easy_p.bin"  --mechanics $P --fair --n 120 --seed 9120000000 "${EX_ARGS[@]}"
step "$OUT_DIR/std_easy_tf.bin" && $X --out "$OUT_DIR/std_easy_tf.bin" --mechanics $T $FE --fair --n 100 --seed 9140000000 "${EX_ARGS[@]}"

step "$OUT_DIR/std_hard_sp.bin" && $X --out "$OUT_DIR/std_hard_sp.bin" --mechanics $S $P --hard --fair --n 100 --seed 9200000000 "${EX_ARGS[@]}"
step "$OUT_DIR/std_hard_t.bin"  && $X --out "$OUT_DIR/std_hard_t.bin"  --mechanics $T    --hard --fair --n 150 --seed 9240000000 "${EX_ARGS[@]}"
step "$OUT_DIR/std_hard_f.bin"  && $X --out "$OUT_DIR/std_hard_f.bin"  --mechanics $F    --hard --fair --n 200 --seed 9280000000 "${EX_ARGS[@]}"

# 4. Merge into unified pool_qwen35.bin
step "$OUT_DIR/pool_qwen35.bin" && $X --out "$OUT_DIR/pool_qwen35.bin" --from-bin \
    "$OUT_DIR/drill1_easy.bin" "$OUT_DIR/drill1_hard.bin" "$OUT_DIR/drill2.bin" \
    "$OUT_DIR/drill3_easy.bin" "$OUT_DIR/drill3_hard.bin" "$OUT_DIR/drill4.bin" \
    "$OUT_DIR/drill5.bin" "$OUT_DIR/drill6_m2e.bin" "$OUT_DIR/drill6_m2h.bin" \
    "$OUT_DIR/drill6_dw.bin" "$OUT_DIR/drill7.bin" \
    "$OUT_DIR/std_easy_sp.bin" "$OUT_DIR/std_easy_p.bin" "$OUT_DIR/std_easy_tf.bin" \
    "$OUT_DIR/std_hard_sp.bin" "$OUT_DIR/std_hard_t.bin" "$OUT_DIR/std_hard_f.bin"

echo "Done: $OUT_DIR/pool_qwen35.bin + $OUT_DIR/diag_8skills.bin"
