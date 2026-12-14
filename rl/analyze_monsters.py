"""Held-out solves by monster type, for typical runs against breakthrough runs.

    uv run --no-sync python rl/analyze_monsters.py --tag rl2 claude_v2 auto easy_to_hard
    uv run --no-sync python rl/analyze_monsters.py --tag rl2 --set heldout_dev easy_to_hard

The level sidecar doesn't store monsters, so the M3+M5 levels of the chosen set are
regenerated from their seeds (the generator is deterministic) to read their monster
types and whether they have dark rooms. Runs are grouped by their held-out test score,
whichever set is broken down: >= --threshold is a "breakthrough" run, between --floor
and the threshold "typical". A second table gives each curriculum's solve rate on the
set's wraith levels.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_curricula import ROOT, games  # noqa: E402

from skillgym.games.dungeon.generator import generate_level  # noqa: E402


def finished_runs(tag: str, curricula: list[str]) -> list[tuple[Path, dict]]:
    out = []
    for d in sorted((ROOT / "rl" / "runs" / tag).iterdir()):
        if (d / "done.json").exists():
            info = json.loads((d / "done.json").read_text())
            if info["curriculum"] in curricula:
                out.append((d, info))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("curricula", nargs="+")
    ap.add_argument("--tag", default="rl2")
    ap.add_argument("--threshold", type=float, default=0.70)
    ap.add_argument("--floor", type=float, default=0.60)
    ap.add_argument("--set", default="heldout_test", help="heldout_test or heldout_dev")
    a = ap.parse_args(argv)
    meta = json.loads((ROOT / "rl" / "levels" / f"{a.set}.json").read_text())["levels"]
    kind: dict[int, str] = {}
    for i, m in enumerate(meta):
        if "M3" in m["tags"] and "M5" in m["tags"]:
            lv = generate_level(int(m["id"].split("_")[1]), m["tags"], m["loophole"], hard=True)
            assert lv is not None and lv["tags_required"] == sorted(m["tags"]), m["id"]
            dark = any(r["dark"] for r in lv["rooms"].values())
            kind[i] = "+".join(sorted({x["type"] for x in lv["monsters"]})) + (", dark rooms" if dark else "")
    runs = finished_runs(a.tag, a.curricula)
    groups: dict[str, list] = {"typical": [], "breakthrough": []}
    for d, info in runs:
        last = info["checkpoints"][-1]
        test = games(d / f"heldout_test_{last}.txt")
        t = sum(x[3] for x in test) / len(test)
        g = games(d / f"{a.set}_{last}.txt")
        if t >= a.threshold:
            groups["breakthrough"].append(g)
        elif t >= a.floor:
            groups["typical"].append(g)
    counts = Counter(kind.values())
    print(f"Level set: {a.set}. Runs grouped by held-out test score.\n")
    print(f"| Monsters on M3+M5 levels | Levels | Typical runs ({len(groups['typical'])}) | "
          f"Breakthrough runs ({len(groups['breakthrough'])}) |")
    print("|---|---|---|---|")
    for k in sorted(counts):
        cells = []
        for gs in groups.values():
            rates = [sum(x[3] for x in g if kind.get(x[0]) == k) / sum(1 for x in g if kind.get(x[0]) == k)
                     for g in gs]  # fmt: skip
            cells.append(f"{100 * statistics.mean(rates):.0f}%" if rates else "-")
        print(f"| {k} | {counts[k]} | " + " | ".join(cells) + " |")
    # Per curriculum: solve rate on the set's wraith levels, and how many runs beat
    # wraiths at all (more than half of those levels solved).
    wraith = {i for i, k in kind.items() if "wraith" in k}
    per: dict[str, list[float]] = {c: [] for c in a.curricula}
    for d, info in runs:
        g = [x for x in games(d / f"{a.set}_{info['checkpoints'][-1]}.txt") if x[0] in wraith]
        per[info["curriculum"]].append(sum(x[3] for x in g) / len(g))
    print(f"\n| Curriculum | Runs | Mean solve on wraith levels ({len(wraith)}) | Runs beating wraiths (> 50%) |")
    print("|---|---|---|---|")
    for c, r in per.items():
        if r:
            print(f"| {c} | {len(r)} | {100 * statistics.mean(r):.1f}% | {sum(x > 0.5 for x in r)}/{len(r)} |")


if __name__ == "__main__":
    main()
