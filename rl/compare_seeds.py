"""Compare curricula over many seeds: breakthrough counts and mean held-out test score.

    uv run --no-sync python rl/compare_seeds.py --tag rl2 claude_v2 auto easy_to_hard

A breakthrough is a run scoring at least --threshold (default 0.70) on the held-out
test; the threshold was fixed before the extra seeds were run. Pairs of curricula are
compared with a two-sided Fisher exact test on breakthrough counts and a two-sided
permutation test (100,000 shuffles) on the mean test score.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_curricula import ROOT, run_stats  # noqa: E402


def fisher_two_sided(a: int, n1: int, b: int, n2: int) -> float:
    """P-value for a/n1 vs b/n2 successes (sum of tables no more likely than observed)."""
    k, n = a + b, n1 + n2

    def p(x: int) -> float:
        return comb(n1, x) * comb(n2, k - x) / comb(n, k)

    obs = p(a)
    lo, hi = max(0, k - n2), min(k, n1)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= obs * (1 + 1e-9)))


def perm_test(x: list[float], y: list[float], n: int = 100_000, seed: int = 0) -> float:
    rng = random.Random(seed)
    obs = abs(statistics.mean(x) - statistics.mean(y))
    pool, k, hits = x + y, len(x), 0
    for _ in range(n):
        rng.shuffle(pool)
        hits += abs(statistics.mean(pool[:k]) - statistics.mean(pool[k:])) >= obs - 1e-12
    return (hits + 1) / (n + 1)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("curricula", nargs="+")
    ap.add_argument("--tag", default="rl2")
    ap.add_argument("--threshold", type=float, default=0.70)
    a = ap.parse_args(argv)
    runs: dict[str, list[tuple[int, dict]]] = {c: [] for c in a.curricula}
    for d in sorted((ROOT / "rl" / "runs" / a.tag).iterdir()):
        if (d / "done.json").exists():
            info = json.loads((d / "done.json").read_text())
            if info["curriculum"] in runs:
                runs[info["curriculum"]].append((info["seed"], run_stats(d)))
    print(f"Breakthrough = held-out test >= {100 * a.threshold:.0f}%\n")
    print("| Curriculum | Seeds | Mean test | Median | Min | Max | Breakthroughs | M3 | M5 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for c, rs in runs.items():
        t = [r["test"] for _, r in rs]
        bt = sum(x >= a.threshold for x in t)
        m3 = statistics.mean(r["test_m3"] for _, r in rs)
        m5 = statistics.mean(r["test_m5"] for _, r in rs)
        print(f"| {c} | {len(t)} | {100 * statistics.mean(t):.1f}% | {100 * statistics.median(t):.1f}% | "
              f"{100 * min(t):.1f}% | {100 * max(t):.1f}% | {bt}/{len(t)} | {100 * m3:.1f}% | {100 * m5:.1f}% |")
    print("\n| Pair | Breakthroughs (Fisher p) | Mean test difference (permutation p) |")
    print("|---|---|---|")
    for c1, c2 in itertools.combinations(runs, 2):
        t1 = [r["test"] for _, r in runs[c1]]
        t2 = [r["test"] for _, r in runs[c2]]
        b1 = sum(x >= a.threshold for x in t1)
        b2 = sum(x >= a.threshold for x in t2)
        diff = 100 * (statistics.mean(t1) - statistics.mean(t2))
        print(f"| {c1} vs {c2} | {b1}/{len(t1)} vs {b2}/{len(t2)} (p = {fisher_two_sided(b1, len(t1), b2, len(t2)):.2f}) | "
              f"{diff:+.1f} points (p = {perm_test(t1, t2):.3f}) |")
    print("\nPer seed (held-out test %):")
    for c, rs in runs.items():
        print(f"  {c}: " + " ".join(f"s{s}:{100 * r['test']:.1f}" for s, r in sorted(rs, key=lambda x: x[0])))


if __name__ == "__main__":
    main()
