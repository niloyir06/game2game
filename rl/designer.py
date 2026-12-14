"""A blind curriculum designer: a fresh Claude designs curricula from dev-set feedback.

    uv run --no-sync python rl/designer.py --name d1 --condition features
    uv run --no-sync python rl/designer.py --name c1 --condition mechanics

The designer starts with no knowledge of earlier analyses. It gets rl/designer/brief.md
(game rules, generator, student, pool, curriculum format, drill options) and the dev
results of the baseline `easy_to_hard` (seeds 1-5) from rl/designer_report.py, with
the level-feature table only in the `features` condition. Steps, each resumable:

  1. design v1 (Claude Opus 5.5 through the API; JSON answer, checked and built: drill
     groups are generated, a pool = training pool + drills is written into the
     PufferLib checkout, and the curriculum is checked offline with curriculum_test.c;
     any error goes back to the designer, up to 4 tries)
  2. pilot: train v1 with seeds 1-5
  3. design v2 from v1's dev results (same conversation)
  4. final: train v2 with seeds 1-10 (run_curricula also scores the test set)

Everything the designer saw and answered is saved in rl/designer/<name>/. The API key
comes from .env and is never printed or logged.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from designer_report import report  # noqa: E402
from run_curricula import PT_WIN, run_one, wsl_path  # noqa: E402

from skillgym.envfile import load_env_file  # noqa: E402
from skillgym.rl.dungeon_spec import read_levels  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = "claude-opus-5-5"
EFFORT = "high"
TAG = "rl2"
STEPS = 200_000_000
CHECKPOINTS = 8
PILOT_SEEDS = [1, 2, 3, 4, 5]
FINAL_SEEDS = list(range(1, 11))
BASELINE, BASELINE_SEEDS = "easy_to_hard", [1, 2, 3, 4, 5]
MAX_TRIES = 4
EASY_IMPOSSIBLE = {"M1+M2+M4+M5", "M1+M2+M4+M6", "M1+M4+M5+M6", "M2+M4+M5+M6"}

DRILL = {
    "type": "object",
    "properties": {
        "group": {"type": "integer", "description": "1-7, used as drillN in the curriculum"},
        "purpose": {"type": "string"},
        "mechanics": {"type": "array", "items": {"type": "string"}},
        "size": {"type": "string", "enum": ["easy", "hard"]},
        "monster": {"type": "string", "enum": ["any", "troll", "wraith", "slime"]},
        "dark": {"type": "string", "enum": ["any", "on", "off"]},
        "double": {"type": "boolean"},
        "distractors": {"type": "boolean"},
        "max_solution": {"type": "integer"},
        "count": {"type": "integer"},
    },
    "required": ["group", "purpose", "mechanics", "size", "monster", "dark", "double",
                 "distractors", "max_solution", "count"],  # fmt: skip
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {
        "analysis": {"type": "string"},
        "drills": {"type": "array", "items": DRILL},
        "curriculum": {"type": "string"},
        "expected_effect": {"type": "string"},
    },
    "required": ["analysis", "drills", "curriculum", "expected_effect"],
    "additionalProperties": False,
}


class DesignError(Exception):
    pass


# ---- the designer's inputs ------------------------------------------------------------


def pool_table() -> str:
    recs = read_levels(str(ROOT / "rl" / "levels" / "pool.bin"))
    c = Counter((bin(r[6] & 63).count("1"), r[7]) for r in recs)
    rows = ["| Mechanics per level | Normal (3-6 rooms) | Hard (7-12 rooms) |", "|---|---|---|"]
    for k in range(1, 5):
        rows.append(f"| {k} | {c[(k, 0)]:,} | {c[(k, 1)]:,} |")
    rows.append(f"\nEvery combination of mechanics appears, about equally often within each row "
                f"({len(recs):,} levels in all). The four combinations {', '.join(sorted(EASY_IMPOSSIBLE))} "
                f"exist only as hard levels.")  # fmt: skip
    return "\n".join(rows)


def curriculum_format() -> str:
    head = (ROOT / "rl" / "dungeon" / "dungeon_curriculum.h").read_text(encoding="utf-8")
    lines = head.split("#ifndef")[0].splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("// File format"))
    body = [ln[3:] if ln.startswith("// ") else ln[2:] for ln in lines[start:] if ln.startswith("//")]
    body = [ln for ln in body if not ln.startswith("curriculum = none")]
    return ("A bucket is all levels of one mechanic combination at one size (normal or hard), or "
            "one drill group at one size.\n\n```\n" + "\n".join(body).strip() + "\n```")  # fmt: skip


def rules() -> str:
    txt = (ROOT / "src" / "skillgym" / "games" / "dungeon" / "rules.yaml").read_text(encoding="utf-8")
    out = []
    for rid, tag, st in re.findall(r'id: (\w+),\s+tag: "?([\w-]+)"?, statement: "([^"]+)"', txt):
        out.append(f"- {rid} ({tag}): {st}")
    return "\n".join(out)


def brief() -> str:
    b = (ROOT / "rl" / "designer" / "brief.md").read_text(encoding="utf-8")
    return b.replace("{RULES}", rules()).replace("{POOL}", pool_table()).replace("{FORMAT}", curriculum_format())


# ---- checking and building a design ---------------------------------------------------


def check(design: dict) -> None:
    groups = [d["group"] for d in design["drills"]]
    if len(groups) != len(set(groups)) or any(not 1 <= g <= 7 for g in groups):
        raise DesignError("drill groups must be distinct numbers from 1 to 7")
    for d in design["drills"]:
        name = f"drill group {d['group']}"
        if not d["mechanics"]:
            raise DesignError(f"{name}: no mechanics")
        for c in d["mechanics"]:
            parts = c.split("+")
            if (not 1 <= len(parts) <= 4 or len(set(parts)) != len(parts)
                    or any(p not in {f"M{i}" for i in range(1, 7)} for p in parts)):  # fmt: skip
                raise DesignError(f"{name}: bad mechanic combination {c!r} (use e.g. M3+M5)")
            if d["size"] == "easy" and "+".join(sorted(parts)) in EASY_IMPOSSIBLE:
                raise DesignError(f"{name}: {c} cannot be built as an easy level")
            if d["monster"] != "any" and "M5" not in parts:
                raise DesignError(f"{name}: monster needs M5 in every combination ({c})")
            if d["monster"] in ("troll", "wraith") and "M3" not in parts:
                raise DesignError(f"{name}: {d['monster']} needs M3 in every combination ({c})")
            if d["dark"] != "any" and "M3" not in parts:
                raise DesignError(f"{name}: dark needs M3 in every combination ({c})")
        if d["dark"] == "off" and d["monster"] not in ("troll", "wraith"):
            raise DesignError(f"{name}: dark=off needs monster troll or wraith")
        if d["max_solution"] != 0 and not 6 <= d["max_solution"] <= 40:
            raise DesignError(f"{name}: max_solution must be 0 or 6-40")
        if not 200 <= d["count"] <= 4000:
            raise DesignError(f"{name}: count must be 200-4000")
    if not design["curriculum"].strip():
        raise DesignError("empty curriculum")


def run(cmd: list[str], timeout: int = 3600) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout, cwd=ROOT)


def build(design: dict, cur: str, out: Path) -> str:
    """Generate drills, write the pool and curriculum into PufferLib, check the
    curriculum offline. Returns the sampling table."""
    lv_dir = ROOT / "rl" / "levels" / "designer"
    lv_dir.mkdir(parents=True, exist_ok=True)
    py = [sys.executable, "-m", "skillgym.rl.export"]
    bins = []
    for d in design["drills"]:
        g = d["group"]
        b = lv_dir / f"{cur}_g{g}.bin"
        cmd = py + ["--out", str(b), "--mechanics", *d["mechanics"],
                    "--n", str(max(1, d["count"] // len(d["mechanics"]))),
                    "--drill", str(g), "--seed", str(10**10 + (zlib.crc32(f"{cur}_g{g}".encode()) % 1000) * 10**9),
                    "--exclude-bin", "rl/levels/heldout_dev.bin", "rl/levels/heldout_test.bin"]  # fmt: skip
        if d["size"] == "hard":
            cmd.append("--hard")
        if d["monster"] != "any":
            cmd += ["--monster", d["monster"]]
        if d["dark"] != "any":
            cmd += ["--dark", d["dark"]]
        if d["double"]:
            cmd.append("--double")
        if not d["distractors"]:
            cmd.append("--no-distractors")
        if d["max_solution"]:
            cmd += ["--max-solution", str(d["max_solution"])]
        r = run(cmd)
        if r.returncode != 0:
            err = (r.stderr.strip().splitlines() or ["unknown error"])[-1]
            raise DesignError(f"drill group {g} could not be generated: {err}")
        bins.append(str(b))
    pool = PT_WIN / "resources" / "dungeon" / f"pool_{cur}.bin"
    r = run(py + ["--out", str(pool), "--from-bin", "rl/levels/pool.bin", *bins])
    if r.returncode != 0:
        raise RuntimeError(f"pool merge failed: {r.stderr[-2000:]}")
    for p in (ROOT / "rl" / "curricula" / f"{cur}.txt",
              PT_WIN / "resources" / "dungeon" / "curricula" / f"{cur}.txt"):  # fmt: skip
        p.write_text(design["curriculum"].strip() + "\n", encoding="utf-8")
    src = wsl_path(ROOT / "rl" / "dungeon")
    r = subprocess.run(
        ["wsl.exe", "-e", "bash", "-lc",
         f"cd {src} && gcc -O2 -o /tmp/cu_test curriculum_test.c -lm -lpthread 2>/dev/null && "
         f"/tmp/cu_test {wsl_path(pool)} "
         f"{wsl_path(PT_WIN / 'resources' / 'dungeon' / 'curricula' / f'{cur}.txt')} {STEPS}"],
        capture_output=True, text=True, errors="replace", env={"MSYS_NO_PATHCONV": "1", **__import__("os").environ},
    )  # fmt: skip
    if r.returncode != 0:
        msg = r.stderr.strip().splitlines()
        raise DesignError("curriculum file rejected: " + (msg[-1] if msg else "unknown error").replace(
            wsl_path(PT_WIN / "resources" / "dungeon" / "curricula") + "/", ""))  # fmt: skip
    (out / f"{cur}_sampling.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
    return r.stdout


# ---- the conversation -------------------------------------------------------------------


class Conversation:
    def __init__(self, path: Path):
        self.path = path
        self.turns: list[dict] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def save(self) -> None:
        self.path.write_text(json.dumps(self.turns, indent=1), encoding="utf-8")

    def ask(self, text: str) -> dict:
        import anthropic

        self.turns.append({"role": "user", "content": [{"type": "text", "text": text}]})
        client = anthropic.Anthropic(timeout=1800, max_retries=5)
        msgs = [{"role": t["role"], "content": t["content"]} for t in self.turns]
        with client.messages.stream(
            model=MODEL, max_tokens=64000, messages=msgs,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
        ) as stream:  # fmt: skip
            msg = stream.get_final_message()
        if msg.stop_reason != "end_turn":
            self.turns.pop()
            raise RuntimeError(f"designer reply stopped with {msg.stop_reason}")
        content = [b.model_dump(exclude_none=True) for b in msg.content]
        self.turns.append({"role": "assistant", "content": content,
                           "usage": msg.usage.model_dump(exclude_none=True)})  # fmt: skip
        self.save()
        text = next(b["text"] for b in content if b["type"] == "text")
        return json.loads(text)


def design_round(conv: Conversation, prompt: str, cur: str, out: Path) -> dict:
    design_path = out / f"{cur}.json"
    if design_path.exists():
        return json.loads(design_path.read_text(encoding="utf-8"))
    (out / f"{cur}_prompt.md").write_text(prompt, encoding="utf-8")
    text = prompt
    for attempt in range(1, MAX_TRIES + 1):
        design = conv.ask(text)
        try:
            check(design)
            table = build(design, cur, out)
        except DesignError as e:
            print(f"{cur}: attempt {attempt} rejected: {e}", flush=True)
            text = (f"Your design could not be used: {e}\n\nFix this and answer again with the "
                    f"complete JSON object.")  # fmt: skip
            continue
        design["sampling"] = table
        design_path.write_text(json.dumps(design, indent=1), encoding="utf-8")
        print(f"{cur}: design accepted on attempt {attempt}", flush=True)
        return design
    raise RuntimeError(f"{cur}: no usable design after {MAX_TRIES} tries")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="designer instance, e.g. d1")
    ap.add_argument("--condition", required=True, choices=["features", "mechanics"])
    ap.add_argument("--stop-after", choices=["design1", "pilot", "design2"], default=None)
    a = ap.parse_args(argv)
    load_env_file(ROOT / ".env")
    out = ROOT / "rl" / "designer" / a.name
    out.mkdir(parents=True, exist_ok=True)
    meta = out / "meta.json"
    if meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        if m["condition"] != a.condition:
            sys.exit(f"{a.name} was started with condition {m['condition']}")
    else:
        meta.write_text(json.dumps({"condition": a.condition, "model": MODEL, "effort": EFFORT}, indent=1),
                        encoding="utf-8")  # fmt: skip
    feats = a.condition == "features"
    conv = Conversation(out / "transcript.json")
    v1, v2 = f"des_{a.name}_v1", f"des_{a.name}_v2"

    base_cur = (ROOT / "rl" / "curricula" / f"{BASELINE}.txt").read_text(encoding="utf-8")
    p1 = (brief() + f"\n\n# Baseline: the curriculum `{BASELINE}`\n\n```\n{base_cur.strip()}\n```\n\n"
          + report(TAG, BASELINE, BASELINE_SEEDS, feats)
          + "\n\nWrite version 1 of your curriculum.")  # fmt: skip
    design_round(conv, p1, v1, out)
    if a.stop_after == "design1":
        return
    for s in PILOT_SEEDS:
        run_one(TAG, v1, s, STEPS, CHECKPOINTS, f"pool_{v1}")
    if a.stop_after == "pilot":
        return
    p2 = (f"# Results of your version 1\n\nVersion 1 was trained with {len(PILOT_SEEDS)} seeds.\n\n"
          + report(TAG, v1, PILOT_SEEDS, feats)
          + "\n\nWrite version 2. It is final: it will be trained with 10 new seeds and scored on the "
          "hidden test set. Drill groups are rebuilt from your new answer, so list every group you "
          "want to keep.")  # fmt: skip
    design_round(conv, p2, v2, out)
    if a.stop_after == "design2":
        return
    for s in FINAL_SEEDS:
        run_one(TAG, v2, s, STEPS, CHECKPOINTS, f"pool_{v2}")
    print(f"{a.name}: done", flush=True)


if __name__ == "__main__":
    main()
