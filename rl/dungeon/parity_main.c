// Parity driver: replays action sequences through the C port and prints, per step,
// the observation, mask, result code and outcome. rl/parity.py compares the output
// with the Python reference.
//
// Usage: parity LEVELS.bin EPISODES.txt
//   EPISODES.txt: one episode per line: "<level_index> <a0> <a1> ..."
// Output, one line per state: "<ep> <t> <done> <hidden> <visible> <ended_by> <obs> <mask>"
// where obs and mask are strings of 0/1 characters. t=0 is the reset state.
#include "dungeon_core.h"

static void emit(int ep, int t, const DgGame* g) {
    unsigned char obs[DG_OBS_SIZE], mask[DG_N_ACTIONS];
    dg_obs(g, obs);
    dg_mask(g, mask);
    printf("%d %d %d %d %d %d ", ep, t, g->done, dg_hidden_pass(g), dg_visible_pass(g), g->ended_by);
    for (int i = 0; i < DG_OBS_SIZE; i++) putchar('0' + obs[i]);
    putchar(' ');
    for (int i = 0; i < DG_N_ACTIONS; i++) putchar('0' + mask[i]);
    putchar('\n');
}

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s LEVELS.bin EPISODES.txt\n", argv[0]);
        return 2;
    }
    DgLevels L;
    if (dg_load_levels(argv[1], &L)) return 1;
    FILE* f = fopen(argv[2], "r");
    if (!f) return 1;
    static char line[1 << 16];
    int ep = 0;
    DgGame g;
    while (fgets(line, sizeof(line), f)) {
        char* p = line;
        char* end;
        long li = strtol(p, &end, 10);
        if (end == p) continue;
        p = end;
        if (li < 0 || li >= L.n) {
            fprintf(stderr, "bad level index %ld\n", li);
            return 1;
        }
        dg_reset(&g, &L.levels[li]);
        int t = 0;
        emit(ep, t, &g);
        for (;;) {
            long a = strtol(p, &end, 10);
            if (end == p) break;
            p = end;
            dg_step(&g, (int)a);
            emit(ep, ++t, &g);
        }
        ep++;
    }
    printf("OBS_SIZE %d N_ACTIONS %d\n", DG_OBS_SIZE, DG_N_ACTIONS);
    return 0;
}
