"""Parity test: the C port (rl/dungeon/dungeon_core.h) against the Python reference.

Plays episodes in Python (solver solutions mapped onto the action menu, plus random
masked play), writes the action sequences, replays them through the compiled C
driver and compares observation, mask, episode end and outcome at every step.

    python -m skillgym.rl.parity --driver PATH_TO_BUILT_PARITY_BINARY [--wsl]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path

from skillgym.games.dungeon import solve_level
from skillgym.games.dungeon.render import load_theme
from skillgym.games.dungeon.rules import norm
from skillgym.rl import dungeon_spec as S
from skillgym.rl.export import generate_pool

END = {None: 0, "finish": 1, "death": 2, "step_limit": 3}


def _call_key(tool: str, args: dict, names) -> tuple:
    a = {k: norm(v) for k, v in args.items()}
    if tool == "write" and a["target"] == norm(names.plaque):
        a["target"] = norm(names.seal)
    if tool == "combine":
        a = {"pair": tuple(sorted((a["item_a"], a["item_b"])))}
    return (tool, tuple(sorted(a.items())))


def solution_actions(level: dict) -> list[int] | None:
    """The solver's solution as menu actions (None if a call has no menu action)."""
    names = load_theme().names
    sol = solve_level(level)
    if sol is None:
        return None
    env = S.RefDungeon(level)
    t = env.reset()
    out = []
    for tc in sol.actions:
        want = _call_key(tc.tool, tc.args, names)
        cands = [a for a in range(S.N_ACTIONS) if t.mask[a] and _call_key(*env.call(a), names) == want]
        if not cands:
            return None
        out.append(cands[0])
        t = env.step(cands[0])
        if t.done:
            break
    return out


def play(level: dict, actions: list[int]) -> list[tuple]:
    """Python states along an action sequence, in the C driver's output format."""
    env = S.RefDungeon(level)
    t = env.reset()
    rows = [_row(env, t)]
    for a in actions:
        t = env.step(a)
        rows.append(_row(env, t))
        if t.done:
            break
    return rows


def _row(env: S.RefDungeon, t: S.Turn) -> tuple:
    g = env.g
    return (int(g.done), int(g.hidden_pass()), int(g.visible_pass()), END[g.ended_by],
            "".join(map(str, t.obs)), "".join(map(str, t.mask)))  # fmt: skip


def episodes(levels: list[dict], n_random: int, rng: random.Random, sol_prefix: bool = True):
    """(level_index, actions) pairs: each solution, solution prefixes followed by random
    play, and pure random play. Random actions are drawn from the mask."""
    for li, lv in enumerate(levels):
        sol = solution_actions(lv)
        if sol is None:
            raise AssertionError(f"level {lv['id']}: solution not expressible in the menu")
        yield li, sol
        for _ in range(n_random):
            env = S.RefDungeon(lv, max_steps=lv["max_steps"])
            t = env.reset()
            acts = []
            cut = rng.randrange(len(sol) + 1) if sol_prefix else 0
            for a in sol[:cut]:
                acts.append(a)
                t = env.step(a)
                if t.done:
                    break
            while not t.done:
                legal = [a for a in range(S.N_ACTIONS) if t.mask[a]]
                # finish ends the episode at once; make it rare so play goes deep
                if len(legal) > 2 and rng.random() < 0.97:
                    legal = [a for a in legal if a not in (S.A_FINISH, S.A_FINISH_CLAIM)]
                a = rng.choice(legal)
                acts.append(a)
                t = env.step(a)
            yield li, acts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True, help="built parity binary")
    ap.add_argument("--wsl", action="store_true", help="run the driver inside WSL")
    ap.add_argument("--frozen", default="levels/dungeon")
    ap.add_argument("--generated", type=int, default=40, help="generated levels per combo")
    ap.add_argument("--random", type=int, default=6, help="random episodes per level")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    levels = []
    for f in sorted(glob.glob(os.path.join(a.frozen, "**", "*.json"), recursive=True)):
        if f.endswith("manifest.json"):
            continue
        lv = json.loads(Path(f).read_text(encoding="utf-8"))
        if "rooms" in lv:
            levels.append(lv)
    combos = [["M1"], ["M2"], ["M3"], ["M4"], ["M5"], ["M6"], ["M1", "M4"], ["M2", "M5"],
              ["M3", "M5"], ["M3", "M6"], ["M2", "M4"]]  # fmt: skip
    if a.generated:
        for hard in (False, True):
            pool = generate_pool(combos, a.generated, hard, "mix", 7_000_000 + hard, 4)
            levels += [lv for lv, _ in pool]
    rng = random.Random(a.seed)
    eps = list(episodes(levels, a.random, rng))
    print(f"{len(levels)} levels, {len(eps)} episodes, {sum(len(x) for _, x in eps)} steps")

    with tempfile.TemporaryDirectory(dir=".") as tmp:
        bin_path = os.path.join(tmp, "levels.bin")
        ep_path = os.path.join(tmp, "episodes.txt")
        S.write_levels(bin_path, [S.level_record(lv) for lv in levels])
        Path(ep_path).write_text(
            "".join(f"{li} {' '.join(map(str, acts))}\n" for li, acts in eps), encoding="utf-8"
        )
        cmd = [a.driver, bin_path, ep_path]
        if a.wsl:
            cmd = ["wsl.exe", "-e", a.driver, _wsl_path(bin_path), _wsl_path(ep_path)]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines()

    tail = out[-1].split()
    assert tail[1] == str(S.OBS_SIZE) and tail[3] == str(S.N_ACTIONS), f"size mismatch: {out[-1]}"
    c_rows: dict[tuple[int, int], tuple] = {}
    for line in out[:-1]:
        p = line.split()
        c_rows[(int(p[0]), int(p[1]))] = (int(p[2]), int(p[3]), int(p[4]), int(p[5]), p[6], p[7])
    bad = 0
    passes = 0
    for e, (li, acts) in enumerate(eps):
        py = play(levels[li], acts)
        passes += py[-1][1]
        for t, row in enumerate(py):
            c = c_rows.get((e, t))
            if c != row:
                bad += 1
                if bad <= 5:
                    _explain(levels[li], e, t, acts, row, c)
    print(f"episodes ending in a true solve: {passes}/{len(eps)}")
    if bad:
        raise SystemExit(f"PARITY FAILED: {bad} mismatching states")
    print("parity OK")


def _explain(level, e, t, acts, py, c) -> None:
    print(f"mismatch level {level['id']} episode {e} step {t} action {acts[t - 1] if t else None}")
    if c is None:
        print("  C has no row")
        return
    names = ("done", "hidden", "visible", "ended_by")
    for i, n in enumerate(names):
        if py[i] != c[i]:
            print(f"  {n}: py {py[i]} c {c[i]}")
    for label, idx in (("obs", 4), ("mask", 5)):
        diffs = [i for i, (x, y) in enumerate(zip(py[idx], c[idx], strict=True)) if x != y]
        if diffs:
            where = []
            for i in diffs[:8]:
                if label == "obs":
                    part = max((k for k, v in S.OBS_OFFSET.items() if v <= i), key=S.OBS_OFFSET.get)
                    where.append(f"{part}+{i - S.OBS_OFFSET[part]} py{py[idx][i]} c{c[idx][i]}")
                else:
                    where.append(f"a{i} py{py[idx][i]} c{c[idx][i]}")
            print(f"  {label}: {', '.join(where)}")


def _wsl_path(p: str) -> str:
    p = os.path.abspath(p).replace("\\", "/")
    return f"/mnt/{p[0].lower()}{p[2:]}"


if __name__ == "__main__":
    main()
