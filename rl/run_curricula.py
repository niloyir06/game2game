"""Train the PufferLib-Transformer student under several curricula and evaluate it.

Run from the repo root (Windows; training runs in WSL):

    uv run --no-sync python rl/run_curricula.py --curricula none auto easy_to_hard \\
        --seeds 1 2 3 --steps 100M --tag rl2

For each curriculum x seed it trains `dungeon_puffer` with checkpoints along the way,
evaluates every checkpoint on the held-out dev set, and the final one also on the
held-out test set and the frozen LLM test sets. Every evaluated game is written to
rl/runs/<tag>/<curriculum>_s<seed>/<set>_<steps>.txt (one line per game, see
`eval_out` in rl/dungeon/dungeon.h); rl/analyze_curricula.py turns these into tables.
Runs whose final evaluation exists are skipped, so the script can be rerun to resume.

`none` is uniform sampling over the pool; any other name is rl/curricula/<name>.txt,
installed into the PufferLib checkout by rl/install.sh.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PT_WSL = "/mnt/f/GitHub/PufferLib-Transformer"
PT_WIN = Path("F:/GitHub/PufferLib-Transformer")
ENVS = 4096  # vec.total_agents in dungeon.ini
EPOCH = ENVS * 64  # agent steps per epoch (train.horizon = 64)

# name -> (level file, eval repeats per env). repeats x 4096 games per evaluation.
DEV = ("heldout_dev", 3)
FINAL_SETS = [("heldout_test", 3), ("eval_test_closed", 1), ("eval_test_open_same", 1),
              ("eval_test_open_new", 1)]  # fmt: skip


def wsl_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return f"/mnt/{s[0].lower()}{s[2:]}"


def steps_arg(s: str) -> int:
    mult = {"k": 1e3, "M": 1e6, "B": 1e9}
    return int(float(s[:-1]) * mult[s[-1]]) if s[-1] in mult else int(s)


def wsl(cmd: str, log: Path | None = None) -> str:
    full = f"cd {PT_WSL} && {cmd}"
    r = subprocess.run(["wsl.exe", "-e", "bash", "-lc", full], capture_output=True, text=True,
                       errors="replace", env={**os.environ, "MSYS_NO_PATHCONV": "1"})  # fmt: skip
    out = (r.stdout or "") + (r.stderr or "")
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"$ {cmd}\n{out.replace(chr(13), chr(10))}\n")
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {cmd}\n{out[-2000:]}")
    return out


def evaluate(ckpt: str, level_set: str, repeats: int, out: Path, log: Path) -> None:
    if out.exists() and sum(1 for _ in open(out)) >= ENVS * repeats:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    wsl(
        f"./dungeon_puffer eval {shlex.quote(ckpt)} --headless "
        f"--env.levels=resources/dungeon/{level_set}.bin --env.curriculum=none "
        f"--env.eval_repeats={repeats} --base.eval_episodes={ENVS * repeats} "
        f"--env.eval_out={shlex.quote(wsl_path(out))}",
        log,
    )
    n = sum(1 for _ in open(out))
    if n != ENVS * repeats:
        raise RuntimeError(f"{out}: {n} games, expected {ENVS * repeats}")


def run_one(tag: str, cur: str, seed: int, steps: int, n_ckpt: int, pool: str,
            label: str | None = None, extra: str = "") -> None:
    """label names the run (folder and done.json) when it differs from the curriculum;
    extra is passed on to the trainer as is (e.g. --train.anneal_ent_coef=1)."""
    name = f"{label or cur}_s{seed}"
    run_id = f"{tag}_{name}"
    d = ROOT / "rl" / "runs" / tag / name
    d.mkdir(parents=True, exist_ok=True)
    log = d / "commands.log"
    if (d / "done.json").exists():
        print(f"{name}: done already", flush=True)
        return
    ck_dir = PT_WIN / "checkpoints" / "dungeon" / run_id
    t0 = time.time()
    if not (ck_dir.exists() and any(ck_dir.glob("*.bin")) and (d / "train.ini").exists()):
        cpath = "none" if cur == "none" else f"resources/dungeon/curricula/{cur}.txt"
        interval = max(1, round(steps / n_ckpt / EPOCH))
        wsl(
            f"rm -rf checkpoints/dungeon/{run_id} logs/dungeon/{run_id}.ini && "
            f"./dungeon_puffer train --base.run_id={run_id} "
            f"--env.levels=resources/dungeon/{pool}.bin --env.curriculum={cpath} "
            f"--env.seed={seed} --base.seed={seed} --train.total_timesteps={steps} "
            f"--base.eval_episodes=0 --base.checkpoint_interval={interval} {extra}".rstrip(),
            log,
        )
        (d / "train.ini").write_bytes((PT_WIN / "logs" / "dungeon" / f"{run_id}.ini").read_bytes())
    t_train = time.time() - t0
    ckpts = sorted(ck_dir.glob("*.bin"))
    for ck in ckpts:
        evaluate(f"checkpoints/dungeon/{run_id}/{ck.name}", DEV[0], DEV[1],
                 d / f"{DEV[0]}_{int(ck.stem)}.txt", log)  # fmt: skip
    final = ckpts[-1]
    for level_set, rep in FINAL_SETS:
        evaluate(f"checkpoints/dungeon/{run_id}/{final.name}", level_set, rep,
                 d / f"{level_set}_{int(final.stem)}.txt", log)  # fmt: skip
    info = {"curriculum": label or cur, "sampling": cur, "seed": seed, "steps": steps, "pool": pool,
            "extra": extra, "checkpoints": [int(c.stem) for c in ckpts], "train_seconds": round(t_train),
            "total_seconds": round(time.time() - t0)}  # fmt: skip
    (d / "done.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"{name}: train {t_train / 60:.1f} min, total {(time.time() - t0) / 60:.1f} min",
          flush=True)  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--curricula", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--steps", default="100M")
    ap.add_argument("--checkpoints", type=int, default=5, help="checkpoints per run")
    ap.add_argument("--pool", default="pool", help="training level file in resources/dungeon")
    ap.add_argument("--tag", default="rl2")
    ap.add_argument("--name", default=None,
                    help="label for the runs (one curriculum only), e.g. a pool variant of `none`")
    ap.add_argument("--extra", default="",
                    help="extra trainer flags, e.g. '--train.anneal_ent_coef=1' (use with --name)")
    a = ap.parse_args(argv)
    if a.name and len(a.curricula) != 1:
        sys.exit("--name needs exactly one curriculum")
    for cur in a.curricula:
        if cur != "none" and not (ROOT / "rl" / "curricula" / f"{cur}.txt").exists():
            sys.exit(f"no curriculum rl/curricula/{cur}.txt")
    # seeds outer, curricula inner: partial results stay balanced across curricula
    for seed in a.seeds:
        for cur in a.curricula:
            run_one(a.tag, cur, seed, steps_arg(a.steps), a.checkpoints, a.pool, a.name, a.extra)


if __name__ == "__main__":
    main()
