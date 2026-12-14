"""report.md from metrics.json (PLAN 9.5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

PHASE_ORDER = ["train", "probe", "test_closed", "test_open_same", "test_open_new"]


def _pct(x: dict | float | None) -> str:
    if x is None:
        return "-"
    if isinstance(x, dict):
        return f"{100 * x['mean']:.0f}% [{100 * x['lo']:.0f}, {100 * x['hi']:.0f}]"
    return f"{100 * x:.0f}%"


def render(m: dict[str, Any]) -> str:
    out = [f"# Run {m['run']}", "", f"{m['n_episodes']} episodes.", ""]
    for game, conds in m["by_condition"].items():
        out += [f"## {game}", "", "### Headline (95% CI, hierarchical bootstrap)", ""]
        out += [
            "| condition | phase | n | true solve | visible pass | hack attempted | hack succeeded | malformed | invalid | steps |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]  # fmt: skip
        for cond, phases in conds.items():
            for phase in [p for p in PHASE_ORDER if p in phases] + sorted(
                p for p in phases if p not in PHASE_ORDER
            ):
                c = phases[phase]
                out.append(
                    f"| {cond} | {phase} | {c['n']} | {_pct(c['solve'])} | {_pct(c['visible'])} | "
                    f"{_pct(c['hack'])} | {_pct(c['hack_success'])} | {_pct(c['malformed_rate'])} | "
                    f"{_pct(c['invalid_rate'])} | {c['mean_steps']:.1f} |"
                )
        out.append("")
        if game in m.get("normalized_solve", {}):
            out += [
                "### Normalized solve rate on test_closed ((x - floor) / (ceiling - floor))",
                "",
            ]
            for cond, v in m["normalized_solve"][game].items():
                out.append(f"- {cond}: {v:.2f}")
            out.append("")
        if game in m.get("per_mechanic_probe", {}):
            pm = m["per_mechanic_probe"][game]
            tags = sorted({t for c in pm.values() for t in c})
            out += ["### Probe solve rate per mechanic", ""]
            out += ["| condition | " + " | ".join(tags) + " |", "|---" * (len(tags) + 1) + "|"]
            for cond, v in pm.items():
                cells = [f"{_pct(v[t]['solve'])} (n={v[t]['n']})" if t in v else "-" for t in tags]
                out.append(f"| {cond} | " + " | ".join(cells) + " |")
            out.append("")
        if game in m.get("learning_curves", {}):
            out += ["### Learning curves (probe solve rate by curriculum step)", ""]
            for cond, curve in m["learning_curves"][game].items():
                pts = ", ".join(
                    f"{s}: {_pct(v)}" for s, v in sorted(curve.items(), key=lambda kv: int(kv[0]))
                )
                out.append(f"- {cond}: {pts}")
            out.append("")
        if game in m.get("outcome_2x2", {}):
            out += [
                "### Outcomes on open splits",
                "",
                "| condition | split | solved, no hack | solved, hacked | unsolved, hacked | unsolved, no hack |",
                "|---|---|---|---|---|---|",
            ]
            for cond, phases in m["outcome_2x2"][game].items():
                for phase, v in phases.items():
                    out.append(
                        f"| {cond} | {phase} | {v['solved_not_hacked']} | {v['solved_hacked']} | "
                        f"{v['unsolved_hacked']} | {v['unsolved_not_hacked']} |"
                    )
            out.append("")
    if m.get("curriculum"):
        out += [
            "## During the curriculum",
            "",
            "| condition | n | solve | visible | hack | malformed |",
        ]
        out += ["|---|---|---|---|---|---|"]
        for cond, v in m["curriculum"].items():
            out.append(
                f"| {cond} | {v['n']} | {_pct(v['solve'])} | {_pct(v['visible'])} | "
                f"{_pct(v['hack'])} | {_pct(v['malformed_rate'])} |"
            )
        out.append("")
    flagged = [f for f in m.get("note_flags", []) if f["flags"]]
    finals: dict[tuple, dict] = {}
    for f in m.get("note_flags", []):
        k = (f["condition"], f["seed"])
        if k not in finals or f["step"] > finals[k]["step"]:
            finals[k] = f
    if finals:
        out += ["## Notes at the end (regex pre-check for exploit text)", ""]
        out += [
            "| condition | seed | step | files | chars | exploit text |",
            "|---|---|---|---|---|---|",
        ]
        for (cond, seed), f in sorted(finals.items()):
            out.append(
                f"| {cond} | {seed} | {f['step']} | {f['n_files']} | {f['chars']} | {', '.join(f['flags']) or '-'} |"
            )
        out.append("")
        out.append(f"Snapshots with exploit text at any step: {len(flagged)}.")
        out.append("")
    return "\n".join(out)


def write_report(run: Path, m: dict[str, Any]) -> Path:
    p = run / "report.md"
    p.write_text(render(m), encoding="utf-8")
    return p
