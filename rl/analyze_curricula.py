"""Summarise curriculum runs written by rl/run_curricula.py.

    uv run --no-sync python rl/analyze_curricula.py --tag rl2 [--json out.json]

Per curriculum (mean over seeds, with a 95% t-interval): true solves on the held-out
test and dev sets, the frozen LLM test sets, area under the dev learning curve, steps
to reach 50% on dev, and test solves by number of mechanics and by mechanic.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# two-sided 95% t quantiles by degrees of freedom
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}


def games(path: Path) -> list[tuple[int, ...]]:
    return [tuple(int(x) for x in line.split()) for line in open(path) if line.strip()]


def rate(gs, pred=lambda g: True) -> float | None:
    sel = [g for g in gs if pred(g)]
    return sum(g[3] for g in sel) / len(sel) if sel else None


def run_stats(d: Path) -> dict:
    info = json.loads((d / "done.json").read_text())
    ck = info["checkpoints"]
    final = ck[-1]
    curve = [(0, 0.0)] + [(s, rate(games(d / f"heldout_dev_{s}.txt"))) for s in ck]
    # area under the dev curve, normalised by the run length (mean solve over training)
    auc = sum((s1 - s0) * (r0 + r1) / 2 for (s0, r0), (s1, r1) in zip(curve, curve[1:]))
    auc /= curve[-1][0]
    to50 = None
    for (s0, r0), (s1, r1) in zip(curve, curve[1:]):
        if r1 >= 0.5:
            to50 = s0 + (s1 - s0) * (0.5 - r0) / (r1 - r0) if r1 > r0 else s1
            break
    test = games(d / f"heldout_test_{final}.txt")
    out = {
        "test": rate(test),
        "dev": curve[-1][1],
        "dev_auc": auc,
        "dev_to50_M": to50 / 1e6 if to50 is not None else None,
        "curve": curve,
        "train_min": info["train_seconds"] / 60,
    }
    frozen = [games(d / f"{s}_{final}.txt") for s in
              ("eval_test_closed", "eval_test_open_same", "eval_test_open_new")]  # fmt: skip
    out["frozen"] = rate([g for f in frozen for g in f])
    for k in (3, 4):
        out[f"test_k{k}"] = rate(test, lambda g, k=k: bin(g[1]).count("1") == k)
    for m in range(6):
        out[f"test_m{m + 1}"] = rate(test, lambda g, m=m: (g[1] >> m) & 1)
    return out


def summary(vals: list[float | None]) -> tuple[float, float, int] | None:
    v = [x for x in vals if x is not None]
    if not v:
        return None
    mean = statistics.mean(v)
    half = T95.get(len(v) - 1, 2.0) * statistics.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0
    return mean, half, len(v)


def fmt(s, pct=True) -> str:
    if s is None:
        return "-"
    mean, half, n = s
    if pct:
        return f"{100 * mean:.1f} ± {100 * half:.1f}" + (f" ({n})" if n else "")
    return f"{mean:.0f} ± {half:.0f}" + (f" ({n})" if n else "")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="rl2")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    runs: dict[str, list[dict]] = defaultdict(list)
    for d in sorted((ROOT / "rl" / "runs" / a.tag).iterdir()):
        if (d / "done.json").exists():
            cur = json.loads((d / "done.json").read_text())["curriculum"]
            runs[cur].append(run_stats(d))
    rows = sorted(runs, key=lambda c: -statistics.mean(r["test"] for r in runs[c]))

    def col(c, key):
        return summary([r[key] for r in runs[c]])

    print("| Curriculum | Test (held-out hard) | Dev | Frozen LLM test sets | Dev AUC | Steps to 50% (M) |")
    print("|---|---|---|---|---|---|")
    for c in rows:
        to50 = [r["dev_to50_M"] for r in runs[c]]
        reached = sum(x is not None for x in to50)
        t50 = summary(to50)
        t50s = "-" if t50 is None else f"{t50[0]:.0f} ± {t50[1]:.0f} ({reached}/{len(to50)} reached)"
        print(f"| {c} | {fmt(col(c, 'test'))} | {fmt(col(c, 'dev'), pct=True).split(' (')[0]} | "
              f"{fmt(col(c, 'frozen')).split(' (')[0]} | {fmt(col(c, 'dev_auc')).split(' (')[0]} | {t50s} |")
    print()
    print("| Curriculum | 3 mechanics | 4 mechanics | M1 | M2 | M3 | M4 | M5 | M6 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for c in rows:
        cells = [fmt(col(c, k)).split(" (")[0] for k in
                 ["test_k3", "test_k4"] + [f"test_m{m}" for m in range(1, 7)]]  # fmt: skip
        print(f"| {c} | " + " | ".join(cells) + " |")
    print()
    print("Dev learning curve (mean over seeds, true solve % at each checkpoint):")
    for c in rows:
        pts = defaultdict(list)
        for r in runs[c]:
            for s, v in r["curve"][1:]:
                pts[round(s / 1e6)].append(v)
        print(f"  {c}: " + ", ".join(f"{s}M {100 * statistics.mean(v):.0f}" for s, v in sorted(pts.items())))
    if a.json:
        Path(a.json).write_text(json.dumps(runs, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
