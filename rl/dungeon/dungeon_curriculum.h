// Curriculum sampling for the Dungeon env: which level each new episode gets.
//
// Levels fall into buckets by mechanics and difficulty: bucket = tags | hard << 9, where
// tags is the 6-bit mechanic mask plus, in bits 6-8, a drill group (1-7) for practice
// drills (levels built to teach one skill, such as a forced wraith; 0 = not a drill),
// and hard is the record's difficulty flag. A curriculum
// file is a list of stages; each stage gives sampling weights over buckets and says when
// it ends. One curriculum is shared by every env in the process.
//
// File format (one stage per line, '#' starts a comment):
//
//   stage <selector>=<weight> ... [steps=<n>] [solve=<rate>] [min=<n>] [max=<n>] [auto]
//
//   selector   all | singles | pairs | triples | fours | M1+M4 (that exact combo)
//              | has:M3 (any combo with M3) | drill (any practice drill) | drill1 ..
//              drill7 (one drill group); only drill selectors match drills. Each
//              selector may be followed by /hard or /easy
//              A selector's weight is split evenly over the non-empty buckets it matches;
//              weights from several selectors add up.
//   steps=n    the stage lasts n agent steps (accepts k, M, B suffixes: 30M)
//   solve=r    the stage ends once its true-solve rate (running average over its own
//              episodes) reaches r, after at least min= steps in the stage (default 5M);
//              max= caps the stage length
//   auto       sample the stage's buckets by learning progress (the gap between a fast
//              and a slow running average of each bucket's solve rate), mixing in 20% of
//              the stage weights so no bucket is starved
//   A stage with no steps= or solve= runs until training ends.
//
// curriculum = none (the default) samples uniformly over levels, as in RL experiment 1.
#ifndef DUNGEON_CURRICULUM_H
#define DUNGEON_CURRICULUM_H

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dungeon_core.h"

#define CU_BUCKETS 1024
#define CU_MAX_STAGES 32
#define CU_WINDOW 400        // episodes per bucket between learning-progress updates
#define CU_FAST 0.3f         // running-average rates for learning progress
#define CU_SLOW 0.05f
#define CU_AUTO_FLOOR 0.2f   // share of stage weights mixed into auto sampling
#define CU_STAGE_ALPHA 2e-5  // per-episode running average of the stage solve rate
#define CU_PENDING 16        // episodes an env batches before updating shared stats

typedef struct {
    double w[CU_BUCKETS];
    double steps, min_steps, max_steps;  // 0 = unset
    double solve;                        // 0 = unset
    int autop;
} CuStage;

typedef struct {
    int active;                  // 0: uniform over levels
    const DgLevels* levels;
    int* idx[CU_BUCKETS];
    int cnt[CU_BUCKETS];
    CuStage stages[CU_MAX_STAGES];
    int n_stages;
    // shared, guarded by mu
    pthread_mutex_t mu;
    int stage;
    double steps;                // agent steps so far (summed at episode end)
    double stage_start;
    double stage_rate;           // running solve rate of the current stage
    double stage_eps;            // episodes in the current stage
    int win_n[CU_BUCKETS], win_s[CU_BUCKETS], windows[CU_BUCKETS];
    float fast[CU_BUCKETS], slow[CU_BUCKETS];
    double cdf[2][CU_BUCKETS];   // double-buffered so sampling needs no lock
    int cdf_idx;
    int cdf_dirty;
} Curriculum;

// Finished episodes an env has not yet reported (keeps the shared lock off the hot path).
typedef struct {
    int n;
    int steps;
    unsigned short bucket[CU_PENDING];
    unsigned char solved[CU_PENDING];
} CuPending;

static int cu_bucket(const DgLevel* lv) { return (lv->tags & 511) | ((lv->hard ? 1 : 0) << 9); }

static int cu_popcount(int x) {
    int c = 0;
    for (; x; x &= x - 1) c++;
    return c;
}

static double cu_number(const char* s) {
    char* end;
    double v = strtod(s, &end);
    if (*end == 'k' || *end == 'K') v *= 1e3;
    else if (*end == 'M') v *= 1e6;
    else if (*end == 'B' || *end == 'G') v *= 1e9;
    return v;
}

// Mechanic mask from "M1+M4" (0 on a parse error).
static int cu_combo(const char* s, int len) {
    int mask = 0;
    for (int i = 0; i < len;) {
        if (s[i] != 'M' || i + 1 >= len || s[i + 1] < '1' || s[i + 1] > '6') return 0;
        mask |= 1 << (s[i + 1] - '1');
        i += 2;
        if (i < len) {
            if (s[i] != '+') return 0;
            i++;
        }
    }
    return mask;
}

// Does selector text (without "=weight") match bucket b? Returns -1 on a bad selector.
static int cu_match(const char* sel, int b) {
    char name[64];
    snprintf(name, sizeof(name), "%s", sel);
    int want_hard = -1;
    char* slash = strchr(name, '/');
    if (slash) {
        if (strcmp(slash + 1, "hard") == 0) want_hard = 1;
        else if (strcmp(slash + 1, "easy") == 0) want_hard = 0;
        else return -1;
        *slash = 0;
    }
    int tags = b & 63, drill = (b >> 6) & 7, hard = b >> 9;
    if (want_hard >= 0 && hard != want_hard) return 0;
    if (strcmp(name, "drill") == 0) return drill > 0;
    if (strncmp(name, "drill", 5) == 0) {
        if (name[5] < '1' || name[5] > '7' || name[6]) return -1;
        return drill == name[5] - '0';
    }
    if (drill) return 0;
    int k = cu_popcount(tags);
    if (strcmp(name, "all") == 0) return 1;
    if (strcmp(name, "singles") == 0) return k == 1;
    if (strcmp(name, "pairs") == 0) return k == 2;
    if (strcmp(name, "triples") == 0) return k == 3;
    if (strcmp(name, "fours") == 0) return k == 4;
    if (strncmp(name, "has:", 4) == 0) {
        int m = cu_combo(name + 4, (int)strlen(name + 4));
        if (!m || cu_popcount(m) != 1) return -1;
        return (tags & m) != 0;
    }
    int m = cu_combo(name, (int)strlen(name));
    if (!m) return -1;
    return tags == m;
}

static void cu_fail(const char* path, int line, const char* msg, const char* tok) {
    fprintf(stderr, "curriculum %s line %d: %s '%s'\n", path, line, msg, tok);
    exit(1);
}

static void cu_parse(Curriculum* cu, const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "curriculum: cannot open %s\n", path);
        exit(1);
    }
    char buf[4096];
    int line = 0;
    while (fgets(buf, sizeof(buf), f)) {
        line++;
        char* hash = strchr(buf, '#');
        if (hash) *hash = 0;
        char* save = NULL;
        char* tok = strtok_r(buf, " \t\r\n", &save);
        if (!tok) continue;
        if (strcmp(tok, "stage") != 0) cu_fail(path, line, "expected 'stage', got", tok);
        if (cu->n_stages == CU_MAX_STAGES) cu_fail(path, line, "too many stages", tok);
        CuStage* st = &cu->stages[cu->n_stages++];
        memset(st, 0, sizeof(*st));
        st->min_steps = 5e6;
        int any = 0;
        while ((tok = strtok_r(NULL, " \t\r\n", &save))) {
            if (strcmp(tok, "auto") == 0) {
                st->autop = 1;
                continue;
            }
            char* eq = strchr(tok, '=');
            if (!eq) cu_fail(path, line, "expected key=value, got", tok);
            *eq = 0;
            const char* val = eq + 1;
            if (strcmp(tok, "steps") == 0) st->steps = cu_number(val);
            else if (strcmp(tok, "solve") == 0) st->solve = atof(val);
            else if (strcmp(tok, "min") == 0) st->min_steps = cu_number(val);
            else if (strcmp(tok, "max") == 0) st->max_steps = cu_number(val);
            else {
                double w = atof(val);
                int matched[CU_BUCKETS], n = 0;
                for (int b = 0; b < CU_BUCKETS; b++) {
                    int m = cu_match(tok, b);
                    if (m < 0) cu_fail(path, line, "bad selector", tok);
                    if (m && cu->cnt[b] > 0) matched[n++] = b;
                }
                if (n == 0) cu_fail(path, line, "selector matches no levels", tok);
                for (int i = 0; i < n; i++) st->w[matched[i]] += w / n;
                any = 1;
            }
        }
        if (!any) cu_fail(path, line, "stage has no weights", "");
    }
    fclose(f);
    if (cu->n_stages == 0) {
        fprintf(stderr, "curriculum %s: no stages\n", path);
        exit(1);
    }
}

static void cu_rebuild_cdf(Curriculum* cu) {
    CuStage* st = &cu->stages[cu->stage];
    double p[CU_BUCKETS], tot_w = 0;
    for (int b = 0; b < CU_BUCKETS; b++) tot_w += st->w[b];
    for (int b = 0; b < CU_BUCKETS; b++) p[b] = st->w[b] / tot_w;
    if (st->autop) {
        double lp[CU_BUCKETS], tot_lp = 0;
        for (int b = 0; b < CU_BUCKETS; b++) {
            lp[b] = (st->w[b] > 0 && cu->windows[b] >= 2) ? fabsf(cu->fast[b] - cu->slow[b]) : 0;
            tot_lp += lp[b];
        }
        if (tot_lp > 0)
            for (int b = 0; b < CU_BUCKETS; b++)
                p[b] = CU_AUTO_FLOOR * p[b] + (1 - CU_AUTO_FLOOR) * lp[b] / tot_lp;
    }
    int next = 1 - cu->cdf_idx;
    double c = 0;
    for (int b = 0; b < CU_BUCKETS; b++) {
        c += p[b];
        cu->cdf[next][b] = c;
    }
    __atomic_store_n(&cu->cdf_idx, next, __ATOMIC_RELEASE);
    cu->cdf_dirty = 0;
}

static void cu_init(Curriculum* cu, const DgLevels* levels, const char* path) {
    memset(cu, 0, sizeof(*cu));
    cu->levels = levels;
    pthread_mutex_init(&cu->mu, NULL);
    if (!path || !path[0] || strcmp(path, "none") == 0) return;
    for (int i = 0; i < levels->n; i++) cu->cnt[cu_bucket(&levels->levels[i])]++;
    for (int b = 0; b < CU_BUCKETS; b++) {
        cu->idx[b] = (int*)malloc(sizeof(int) * (cu->cnt[b] ? cu->cnt[b] : 1));
        cu->cnt[b] = 0;
    }
    for (int i = 0; i < levels->n; i++) {
        int b = cu_bucket(&levels->levels[i]);
        cu->idx[b][cu->cnt[b]++] = i;
    }
    cu_parse(cu, path);
    cu->active = 1;
    cu_rebuild_cdf(cu);
    fprintf(stderr, "curriculum: %d stages from %s\n", cu->n_stages, path);
}

// Level index for a new episode.
static int cu_sample(Curriculum* cu, unsigned int* rng) {
    int n = cu->levels->n;
    if (!cu->active) return (int)(rand_r(rng) % (unsigned)n);
    double u = (double)rand_r(rng) / ((double)RAND_MAX + 1.0);
    const double* cdf = cu->cdf[__atomic_load_n(&cu->cdf_idx, __ATOMIC_ACQUIRE)];
    double total = cdf[CU_BUCKETS - 1];
    int b = 0;
    while (b < CU_BUCKETS - 1 && (cdf[b] <= u * total || cu->cnt[b] == 0)) b++;
    if (cu->cnt[b] == 0) return (int)(rand_r(rng) % (unsigned)n);
    return cu->idx[b][rand_r(rng) % (unsigned)cu->cnt[b]];
}

static int cu_stage_over(Curriculum* cu) {
    if (cu->stage >= cu->n_stages - 1) return 0;
    CuStage* st = &cu->stages[cu->stage];
    double in = cu->steps - cu->stage_start;
    if (st->steps > 0) return in >= st->steps;
    if (st->solve > 0) {
        if (st->max_steps > 0 && in >= st->max_steps) return 1;
        return in >= st->min_steps && cu->stage_rate >= st->solve;
    }
    return 0;
}

// Update shared stats with one episode (caller holds mu).
static void cu_record(Curriculum* cu, int b, int solved) {
    cu->stage_eps += 1;
    double a = cu->stage_eps < 1.0 / CU_STAGE_ALPHA ? 1.0 / cu->stage_eps : CU_STAGE_ALPHA;
    cu->stage_rate += a * (solved - cu->stage_rate);
    cu->win_n[b]++;
    cu->win_s[b] += solved;
    if (cu->win_n[b] >= CU_WINDOW) {
        float r = (float)cu->win_s[b] / cu->win_n[b];
        if (cu->windows[b] == 0) cu->fast[b] = cu->slow[b] = r;
        cu->fast[b] += CU_FAST * (r - cu->fast[b]);
        cu->slow[b] += CU_SLOW * (r - cu->slow[b]);
        cu->windows[b]++;
        cu->win_n[b] = cu->win_s[b] = 0;
        if (cu->stages[cu->stage].autop) cu->cdf_dirty = 1;
    }
}

// Record a finished episode: its level, outcome and length. Episodes are batched per env
// and folded into the shared stats every CU_PENDING episodes.
static void cu_episode(Curriculum* cu, CuPending* pend, const DgLevel* lv, int solved,
        int steps) {
    if (!cu->active) return;
    pend->bucket[pend->n] = (unsigned short)cu_bucket(lv);
    pend->solved[pend->n] = (unsigned char)(solved ? 1 : 0);
    pend->steps += steps;
    if (++pend->n < CU_PENDING) return;
    pthread_mutex_lock(&cu->mu);
    cu->steps += pend->steps;
    for (int i = 0; i < pend->n; i++) cu_record(cu, pend->bucket[i], pend->solved[i]);
    pend->n = 0;
    pend->steps = 0;
    while (cu_stage_over(cu)) {
        cu->stage++;
        cu->stage_start = cu->steps;
        cu->stage_eps = 0;
        cu->stage_rate = 0;
        cu->cdf_dirty = 1;
        fprintf(stderr, "curriculum: stage %d at %.0fM steps\n", cu->stage + 1, cu->steps / 1e6);
    }
    if (cu->cdf_dirty) cu_rebuild_cdf(cu);
    pthread_mutex_unlock(&cu->mu);
}

#endif
