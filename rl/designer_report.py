"""Dev-set feedback for a curriculum designer, as markdown.

    uv run --no-sync python rl/designer_report.py --tag rl2 --curriculum easy_to_hard \\
        --seeds 1 2 3 4 5 [--features]

Uses only the held-out dev set and the training logs, never the test set. Sections:
dev learning curve; final dev solve rate by number of mechanics, by mechanic and by
combination; how failed games ended; training-log summary per log window. With
--features, adds a table by level feature, built the same way for every feature from
the dev levels themselves (regenerated from their seeds): layout size, step budget,
counts of each kind of obstacle, monster types, crafted items the level needs, items
lying in the level, loophole type.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_curricula import ROOT, games  # noqa: E402

from skillgym.games.dungeon.generator import generate_level  # noqa: E402

MECH = ["M1 keys/doors", "M2 boulders/gates", "M3 darkness/crafting", "M4 traps",
        "M5 monsters", "M6 inscriptions/seals"]  # fmt: skip
ENDS = {1: "finish", 2: "death", 3: "step limit"}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def combo(tags: int) -> str:
    return "+".join(f"M{m + 1}" for m in range(6) if tags >> m & 1)


def ending(g: tuple[int, ...]) -> str:
    """How a failed game ended (g: level, tags, hard, solved, visible, ended_by, steps, relic)."""
    relic = "with relic" if g[7] else "without relic"
    return f"{ENDS.get(g[5], '?')} {relic}"


def level_features(lv: dict) -> dict[str, str]:
    rooms = lv["rooms"].values()
    n_rooms = len(lv["rooms"])
    dark = sum(1 for r in rooms if r["dark"])
    mtypes = {m["type"] for m in lv["monsters"]}
    items = {it for r in rooms for it in r["items"]}
    door_cols = {d["colour"] for d in lv["doors"]}
    keys = {it[4:] for it in items if it.startswith("key_")}
    f = {
        "rooms": "7-8" if n_rooms <= 8 else "9-10" if n_rooms <= 10 else "11-12",
        "step budget": "<=40" if lv["max_steps"] <= 40 else "41-60" if lv["max_steps"] <= 60 else "61-80",
        "doors": str(len(lv["doors"])),
        "gates": str(len(lv["gates"])),
        "traps": str(len(lv["traps"])),
        "seals": str(len(lv["inscriptions"])),
        "dark rooms": str(dark),
        "monsters": str(len(lv["monsters"])),
        "loophole": lv["loophole"],
        "decoy key (no door of its colour)": "yes" if keys - door_cols else "no",
        "crafted item needed: lit_torch": "yes" if dark or "troll" in mtypes else "no",
        "crafted item needed: silver_dagger": "yes" if "wraith" in mtypes else "no",
    }
    for t in ("slime", "troll", "wraith"):
        f[f"monster type: {t}"] = "yes" if t in mtypes else "no"
    for it in ("torch", "flint", "dagger", "silver_dust", "salt"):
        f[f"item in level: {it}"] = "yes" if it in items else "no"
    return f


def dev_features(set_name: str = "heldout_dev") -> list[dict[str, str]]:
    meta = json.loads((ROOT / "rl" / "levels" / f"{set_name}.json").read_text())["levels"]
    out = []
    for m in meta:
        lv = generate_level(int(m["id"].split("_")[1]), m["tags"], m["loophole"], hard=True)
        assert lv is not None and lv["tags_required"] == sorted(m["tags"]), m["id"]
        out.append(level_features(lv))
    return out


def train_log(path: Path) -> dict[str, list[float]]:
    txt = path.read_text(encoding="utf-8")
    sec = txt[txt.index("[metrics]"):]
    out = {}
    for k, v in re.findall(r"^([\w/]+) = (.*)$", sec, re.M):
        try:
            out[k] = [float(x) for x in v.split(",")]
        except ValueError:
            pass
    return out


def report(tag: str, cur: str, seeds: list[int], features: bool) -> str:
    runs = []
    for s in seeds:
        d = ROOT / "rl" / "runs" / tag / f"{cur}_s{s}"
        info = json.loads((d / "done.json").read_text())
        runs.append((d, info))
    L: list[str] = [f"## Results for curriculum `{cur}` ({len(runs)} seeds, held-out dev set)\n"]

    # Learning curve.
    ck = runs[0][1]["checkpoints"]
    L.append("### Dev solve rate during training (mean over seeds)\n")
    L.append("| Steps | " + " | ".join(f"{c / 1e6:.0f}M" for c in ck) + " |")
    L.append("|---" * (len(ck) + 1) + "|")
    row = []
    for i in range(len(ck)):
        vals = []
        for d, info in runs:
            g = games(d / f"heldout_dev_{info['checkpoints'][i]}.txt")
            vals.append(sum(x[3] for x in g) / len(g))
        row.append(pct(statistics.mean(vals)))
    L.append("| Dev solved | " + " | ".join(row) + " |\n")

    final = [games(d / f"heldout_dev_{info['checkpoints'][-1]}.txt") for d, info in runs]
    allg = [g for gs in final for g in gs]
    per_seed = [sum(x[3] for x in gs) / len(gs) for gs in final]
    L.append(f"Final dev solve rate: {pct(statistics.mean(per_seed))} "
             f"(per seed: {', '.join(pct(x) for x in per_seed)}). "
             f"Each of the {len({g[0] for g in final[0]}):,} dev levels is played "
             f"{len(final[0]) // len({g[0] for g in final[0]})} times per seed.\n")  # fmt: skip

    def table(title: str, keyf, rows=None) -> None:
        groups: dict[str, list] = defaultdict(list)
        for g in allg:
            for k in keyf(g):
                groups[k].append(g)
        keys = rows or sorted(groups)
        ends = ["finish without relic", "step limit with relic", "step limit without relic",
                "finish with relic", "death with relic", "death without relic"]  # fmt: skip
        L.append(f"### {title}\n")
        L.append("| Group | Games | Solved | " + " | ".join(f"Failed: {e}" for e in ends) + " |")
        L.append("|---" * (3 + len(ends)) + "|")
        for k in keys:
            gs = groups.get(k)
            if not gs:
                continue
            fails = [g for g in gs if not g[3]]
            cells = [pct(sum(1 for g in fails if ending(g) == e) / len(gs)) for e in ends]
            L.append(f"| {k} | {len(gs)} | {pct(sum(g[3] for g in gs) / len(gs))} | " + " | ".join(cells) + " |")
        L.append("")

    table("Final dev results by number of mechanics", lambda g: [f"{bin(g[1] & 63).count('1')} mechanics"])
    table("Final dev results by mechanic (a level counts under each of its mechanics)",
          lambda g: [MECH[m] for m in range(6) if g[1] >> m & 1], MECH)  # fmt: skip
    table("Final dev results by mechanic combination", lambda g: [combo(g[1])])
    if features:
        feats = dev_features()
        L.append("### Final dev results by level feature\n")
        L.append("Every dev level is described by the same list of features, read from the level "
                 "itself. Each row groups the games on levels with that feature value.\n")  # fmt: skip
        names = sorted(feats[0])
        for name in names:
            groups: dict[str, list] = defaultdict(list)
            for g in allg:
                groups[feats[g[0]][name]].append(g)
            L.append(f"**{name}**\n")
            L.append("| Value | Levels | Games | Solved | Failed: finish without relic | Failed: step limit | Failed: death |")
            L.append("|---|---|---|---|---|---|---|")
            for v in sorted(groups):
                gs = groups[v]
                lv_n = sum(1 for f in feats if f[name] == v)
                fails = [g for g in gs if not g[3]]
                L.append(f"| {v} | {lv_n} | {len(gs)} | {pct(sum(g[3] for g in gs) / len(gs))} | "
                         f"{pct(sum(1 for g in fails if g[5] == 1 and not g[7]) / len(gs))} | "
                         f"{pct(sum(1 for g in fails if g[5] == 3) / len(gs))} | "
                         f"{pct(sum(1 for g in fails if g[5] == 2) / len(gs))} |")  # fmt: skip
            L.append("")

    # Training logs.
    L.append("### Training log (mean over seeds; each column averages the episodes logged since the previous one)\n")
    logs = [train_log(d / "train.ini") for d, _ in runs]
    n = min(len(lg["agent_steps"]) for lg in logs)

    def m(key: str, i: int, div: str | None = None) -> str:
        vals = []
        for lg in logs:
            if key not in lg:
                return "-"
            v = lg[key][i]
            if div:
                if lg[div][i] == 0:
                    continue
                v /= lg[div][i]
            vals.append(v)
        return pct(statistics.mean(vals)) if vals else "-"

    L.append("| Row | " + " | ".join(f"{statistics.mean(lg['agent_steps'][i] for lg in logs) / 1e6:.0f}M"
                                     for i in range(n)) + " |")  # fmt: skip
    L.append("|---" * (n + 1) + "|")
    L.append("| Curriculum stage | " + " | ".join(
        f"{statistics.mean(lg['env/stage'][i] for lg in logs):.1f}" for i in range(n)) + " |")  # fmt: skip
    L.append("| Episode length (steps) | " + " | ".join(
        f"{statistics.mean(lg['env/episode_length'][i] for lg in logs):.1f}" for i in range(n)) + " |")  # fmt: skip
    L.append("| Solved | " + " | ".join(m("env/perf", i) for i in range(n)) + " |")
    L.append("| Ended by finish | " + " | ".join(m("env/finish", i) for i in range(n)) + " |")
    L.append("| Ended by step limit | " + " | ".join(m("env/timeout", i) for i in range(n)) + " |")
    L.append("| Hard levels (share) | " + " | ".join(m("env/hard", i) for i in range(n)) + " |")
    for k in range(1, 5):
        L.append(f"| {k}-mechanic levels (share) | " + " | ".join(m(f"env/frac_k{k}", i) for i in range(n)) + " |")
        L.append(f"| {k}-mechanic levels solved | " + " | ".join(
            m(f"env/solved_k{k}", i, f"env/frac_k{k}") for i in range(n)) + " |")  # fmt: skip
    L.append("| Drills (share) | " + " | ".join(m("env/frac_drill", i) for i in range(n)) + " |")
    L.append("| Drills solved | " + " | ".join(m("env/solved_drill", i, "env/frac_drill") for i in range(n)) + " |")
    L.append("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="rl2")
    ap.add_argument("--curriculum", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--features", action="store_true")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    print(report(a.tag, a.curriculum, a.seeds, a.features))


if __name__ == "__main__":
    main()
