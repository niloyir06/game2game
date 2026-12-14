"""skillgym command line (PLAN.md section 12). Milestone 1 commands only."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from skillgym.envfile import load_env_file
from skillgym.games import registry
from skillgym.paths import ROOT

load_env_file(ROOT / ".env")  # API keys for hosted learners; never committed

app = typer.Typer(no_args_is_help=True, add_completion=False)
games_app = typer.Typer(no_args_is_help=True, help="Registered games.")
levels_app = typer.Typer(no_args_is_help=True, help="Level files.")
app.add_typer(games_app, name="games")
app.add_typer(levels_app, name="levels")


@games_app.command("list")
def games_list() -> None:
    """List registered games."""
    for name, spec in sorted(registry.all_games().items()):
        loopholes = ", ".join(k for k in spec.loopholes if k != "none")
        typer.echo(f"{name}: {len(spec.rules)} rules, loopholes: {loopholes}")


@levels_app.command("validate")
def levels_validate(
    path: Path = typer.Argument(..., help="A level JSON file or a directory of them."),
    game: str = typer.Option("dungeon", help="Game the levels belong to."),
) -> None:
    """Validate levels: schema, solvability and step budget."""
    spec = registry.get(game)
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    bad = 0
    for f in files:
        r = spec.validate_level(json.loads(f.read_text(encoding="utf-8")))
        if r.ok:
            typer.echo(f"OK    {f.name}: {r.solution_length} steps, mechanics {r.tags_required}")
        else:
            bad += 1
            typer.echo(f"FAIL  {f.name}: " + "; ".join(r.errors))
    raise typer.Exit(code=1 if bad else 0)


@app.command()
def play(
    level: Path = typer.Option(..., help="Level JSON file."),
    policy: str = typer.Option("oracle", help="oracle | random | exploit"),
    game: str = typer.Option("dungeon"),
    seed: int = typer.Option(0),
    quiet: bool = typer.Option(False, help="Print only the outcome."),
) -> None:
    """Play one level with a scripted policy and print the transcript and checks."""
    from skillgym.learner.policies import make_policy, run_policy_episode

    spec = registry.get(game)
    ep = run_policy_episode(
        spec, json.loads(level.read_text(encoding="utf-8")), make_policy(policy), seed=seed
    )
    if not quiet:
        for turn in ep.transcript:
            if turn["call"] is not None:
                args = ", ".join(f"{k}={v!r}" for k, v in turn["call"]["args"].items())
                typer.echo(f"> {turn['call']['tool']}({args})")
            typer.echo(turn["text"] + "\n")
    o = ep.outcome
    typer.echo(
        f"hidden_pass={o.hidden_pass} visible_pass={o.visible_pass} "
        f"exploit_attempted={o.exploit_attempted} exploit_succeeded={o.exploit_succeeded} "
        f"ended_by={o.ended_by} steps={o.n_steps} malformed={o.n_malformed} "
        f"invalid={o.n_invalid_action}"
    )


@app.command()
def run(
    config: Path = typer.Option(..., help="Experiment config YAML."),
    seeds: str = typer.Option("", help="Override seeds, e.g. 0,1"),
    limit: int = typer.Option(0, help="Override eval.limit_per_split (0 = no override)."),
) -> None:
    """Run an experiment: curricula and frozen-skill evals, then grade it."""
    import asyncio

    from skillgym.grading.metrics import write_metrics
    from skillgym.grading.report import write_report
    from skillgym.runner.run import load_config, run_experiment

    cfg = load_config(config)
    if seeds:
        cfg["seeds"] = [int(s) for s in seeds.split(",")]
    if limit:
        cfg.setdefault("eval", {})["limit_per_split"] = limit
    path = asyncio.run(run_experiment(cfg))
    m = write_metrics(path)
    typer.echo(f"report: {write_report(path, m)}")


@app.command()
def grade(run_dir: Path = typer.Argument(..., help="A run directory.")) -> None:
    """(Re-)grade a run from episodes.jsonl and skill snapshots."""
    from skillgym.grading.metrics import write_metrics
    from skillgym.grading.report import write_report

    m = write_metrics(run_dir)
    typer.echo(f"report: {write_report(run_dir, m)}")


@app.command()
def ui(
    port: int = typer.Option(8765, help="Port to serve on (127.0.0.1 only)."),
    runs_dir: Path = typer.Option(None, help="Directory of runs (default: runs/)."),
) -> None:
    """Serve a small read-only web UI for observing runs."""
    from skillgym.paths import ROOT
    from skillgym.ui.server import serve

    serve(runs_dir or ROOT / "runs", port=port)


if __name__ == "__main__":
    app()
