// Checks curriculum sampling without training: simulated episodes (25 steps each, a
// made-up solve rate that rises with practice on each bucket) are fed back to the
// curriculum, and the share of episodes per group is printed per stage.
//   gcc -O2 -o curriculum_test curriculum_test.c -lm -lpthread
//   ./curriculum_test LEVELS.bin CURRICULUM.txt TOTAL_STEPS
#include <stdio.h>
#include <stdlib.h>
#include "dungeon_core.h"
#include "dungeon_curriculum.h"

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s LEVELS.bin CURRICULUM.txt TOTAL_STEPS\n", argv[0]);
        return 1;
    }
    static DgLevels lv;
    if (dg_load_levels(argv[1], &lv)) return 1;
    static Curriculum cu;
    cu_init(&cu, &lv, argv[2]);
    double total = cu_number(argv[3]);
    unsigned int rng = 1;
    static CuPending pend[64];  // episodes arrive from 64 simulated envs in turn
    long ep = 0;
    static double practice[CU_BUCKETS];
    double cnt[CU_MAX_STAGES][6] = {{0}};  // k1..k4, hard, all
    double first_step[CU_MAX_STAGES];
    for (int s = 0; s < CU_MAX_STAGES; s++) first_step[s] = -1;
    while (cu.steps < total) {
        int s = cu.stage;
        if (first_step[s] < 0) first_step[s] = cu.steps;
        int li = cu_sample(&cu, &rng);
        const DgLevel* l = &lv.levels[li];
        int b = cu_bucket(l), k = cu_popcount(l->tags & 63);
        double skill = practice[b] / (practice[b] + 20000.0 * k * k * (l->hard ? 2 : 1));
        int solved = (double)rand_r(&rng) / RAND_MAX < skill;
        practice[b] += 1;
        cnt[s][k - 1] += 1;
        cnt[s][4] += l->hard ? 1 : 0;
        cnt[s][5] += 1;
        cu_episode(&cu, &pend[ep++ % 64], l, solved, 25);
    }
    printf("stage  from_steps  episodes   singles  pairs  triples  fours   hard\n");
    for (int s = 0; s <= cu.stage; s++) {
        double n = cnt[s][5] > 0 ? cnt[s][5] : 1;
        printf("%5d  %9.1fM  %8.0f   %6.3f  %6.3f  %6.3f  %6.3f  %6.3f\n", s + 1,
            first_step[s] / 1e6, cnt[s][5], cnt[s][0] / n, cnt[s][1] / n, cnt[s][2] / n,
            cnt[s][3] / n, cnt[s][4] / n);
    }
    return 0;
}
