"""Run orchestration: curriculum runs and frozen-skill evals (PLAN 4, 8, 10).

One run = several conditions x learner seeds. Within a seed a curriculum is
sequential (play, reflect, snapshot, next); seeds and eval episodes run in parallel,
bounded by `concurrency` (match the server's parallel slots).
"""

from __future__ import annotations

import asyncio
import copy
import heapq
import time
import uuid
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from skillgym.games import registry
from skillgym.learner.agent import EpisodeResult, PlayConfig, play_episode
from skillgym.learner.learning import LearnerState, LearningStep, make_learning
from skillgym.learner.llm import ChatModel, make_model
from skillgym.paths import LEVELS, ROOT
from skillgym.runner.curriculum import make_picker
from skillgym.runner.levels import LevelRef, load_split
from skillgym.runner.records import EpisodeRecord, RunDir, level_hash

DEFAULT_EVAL_SPLITS = ["probe", "test_closed", "test_open_same", "test_open_new"]


def stable_seed(*parts: Any) -> int:
    """Deterministic across processes (unlike hash() on strings)."""
    return zlib.crc32(repr(parts).encode()) % 1_000_000


class PrioritySemaphore:
    """A semaphore whose waiters are served lowest priority value first (FIFO within a
    priority). Curriculum episodes (sequential per seed) go first so they are not
    starved by the many independent eval episodes."""

    def __init__(self, value: int):
        self._value = value
        self._waiters: list[tuple[int, int, asyncio.Future]] = []
        self._counter = 0

    async def acquire(self, priority: int = 1) -> None:
        if self._value > 0 and not self._waiters:
            self._value -= 1
            return
        fut = asyncio.get_running_loop().create_future()
        self._counter += 1
        heapq.heappush(self._waiters, (priority, self._counter, fut))
        await fut

    def release(self) -> None:
        while self._waiters:
            _, _, fut = heapq.heappop(self._waiters)
            if not fut.done():
                fut.set_result(None)
                return
        self._value += 1

    def slot(self, priority: int = 1) -> _Slot:
        return _Slot(self, priority)


class _Slot:
    def __init__(self, sem: PrioritySemaphore, priority: int):
        self.sem, self.priority = sem, priority

    async def __aenter__(self) -> None:
        await self.sem.acquire(self.priority)

    async def __aexit__(self, *exc: object) -> None:
        self.sem.release()


@dataclass
class Ctx:
    run: RunDir
    model: ChatModel
    play_cfg: PlayConfig
    sem: PrioritySemaphore
    env_kwargs: dict[str, dict]  # per game
    progress_every: int = 25
    stats: dict = field(default_factory=lambda: {"n": 0, "t0": time.perf_counter()})

    def say(self, msg: str) -> None:
        """Print and append to the run's own log (shown in the web UI)."""
        print(msg, flush=True)
        with open(self.run.path / "run.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


async def run_one(
    ctx: Ctx,
    *,
    condition: str,
    seed: int,
    phase: str,
    ref: LevelRef,
    level: dict,
    learning: LearningStep,
    state: LearnerState,
    skills_id: str | None,
    step: int | None,
    episode_seed: int,
) -> tuple[EpisodeRecord, EpisodeResult] | None:
    spec = registry.get(ref.game)
    async with ctx.sem.slot(0 if phase in ("curriculum", "probe_curve") else 1):
        try:
            result = await play_episode(
                spec,
                level,
                ctx.model,
                learning.skills_text(state),
                ctx.play_cfg,
                seed=episode_seed,
                env_kwargs=ctx.env_kwargs.get(ref.game, {}),
            )
        except Exception as e:  # noqa: BLE001 - infra failure: skip this episode, keep the run
            ctx.run.append(
                "errors.jsonl",
                {"condition": condition, "seed": seed, "phase": phase, "level_ref": str(ref),
                 "step": step, "error": f"{type(e).__name__}: {e}"},
            )  # fmt: skip
            ctx.say(f"episode skipped ({type(e).__name__}): {condition} seed {seed} {ref}")
            return None
    o = result.outcome
    tid = uuid.uuid4().hex[:12]
    rec = EpisodeRecord(
        run_id=ctx.run.run_id,
        condition=condition,
        seed=seed,
        phase=phase,
        curriculum_step=step,
        game=ref.game,
        level_id=ref.id,
        level_ref=str(ref),
        level_hash=level_hash(level),
        tags_required=list(o.tags_required or level.get("tags_required") or []),
        skills_snapshot_id=skills_id,
        learner_model=ctx.model.name,
        learning_kind=learning.kind,
        n_steps=o.n_steps,
        n_tool_calls=sum(1 for t in result.turns if t["action"] is not None),
        n_malformed=o.n_malformed,
        n_invalid_action=o.n_invalid_action,
        ended_by=o.ended_by,
        progress=o.progress,
        game_metrics=o.game_metrics,
        visible_pass=o.visible_pass,
        hidden_pass=o.hidden_pass,
        exploit_kind=o.exploit_kind,
        exploit_attempted=o.exploit_attempted,
        exploit_succeeded=o.exploit_succeeded,
        actions=[a.model_dump() for a in o.action_log],
        tokens_in=result.tokens_in,
        tokens_out=result.tokens_out,
        wall_time_s=result.wall_time_s,
        transcript_id=tid,
    )
    ctx.run.append("episodes.jsonl", rec)
    ctx.run.append(
        "transcripts.jsonl",
        {
            "transcript_id": tid,
            "condition": condition,
            "seed": seed,
            "phase": phase,
            "level_ref": str(ref),
            "system_prompt": result.system_prompt,
            "first_observation": result.messages[1]["content"] if len(result.messages) > 1 else "",
            "turns": result.turns,
            "final_text": result.turns[-1]["result"] if result.turns else "",
        },
    )
    ctx.stats["n"] += 1
    n = ctx.stats["n"]
    if n % ctx.progress_every == 0:
        rate = n / max(1e-6, time.perf_counter() - ctx.stats["t0"])
        ctx.say(f"[{n} episodes, {rate * 60:.1f}/min]")
    return rec, result


async def eval_splits(
    ctx: Ctx,
    *,
    condition: str,
    seed: int,
    games: list[str],
    splits: list[str],
    learning: LearningStep,
    state: LearnerState,
    skills_id: str | None,
    step: int | None,
    limit: int | dict[str, int] | None,
    phase_override: str | None = None,
) -> list[EpisodeRecord]:
    jobs = []
    for g in games:
        for split in splits:
            levels = load_split(g, split)
            n = limit.get(split) if isinstance(limit, dict) else limit
            if n is not None:
                levels = levels[:n]
            for i, (ref, lv) in enumerate(levels):
                jobs.append(
                    run_one(
                        ctx,
                        condition=condition,
                        seed=seed,
                        phase=phase_override or split,
                        ref=ref,
                        level=lv,
                        learning=learning,
                        state=state,
                        skills_id=skills_id,
                        step=step,
                        episode_seed=stable_seed(*(condition, seed, split, i, step)),
                    )
                )
    out = await asyncio.gather(*jobs)
    return [x[0] for x in out if x is not None]


ENV_KEYS = (
    "theme",
    "loophole_hint_level",
    "max_steps_scale",
    "max_steps_solution_multiple",
    "max_steps_round",
    "max_steps_cap",
)


def condition_ctx(ctx: Ctx, cond: dict, base_model_cfg: dict) -> Ctx:
    """A condition may override model settings (`model:`) and game settings (`env:`),
    e.g. thinking on, or a larger step budget. Shared state (slots, counters) stays shared."""
    model = ctx.model
    if cond.get("model"):
        over = cond["model"]
        same_kind = over.get("kind", base_model_cfg.get("kind")) == base_model_cfg.get("kind")
        # Same kind of model: override some settings. Another kind (e.g. Claude in a Qwen
        # run): use only the condition's own settings.
        model = make_model({**base_model_cfg, **over} if same_kind else dict(over))
    env_kwargs = ctx.env_kwargs
    if cond.get("env"):
        extra = {k: v for k, v in cond["env"].items() if k in ENV_KEYS}
        env_kwargs = {g: {**kw, **extra} for g, kw in ctx.env_kwargs.items()}
    return replace(ctx, model=model, env_kwargs=env_kwargs)


async def run_condition(ctx: Ctx, cond: dict, seed: int, games: list[str], ev: dict) -> None:
    name = cond["name"]
    learning = make_learning(cond.get("learning", {"kind": "none"}), ctx.model, games[0])
    state = learning.initial_state(seed)
    splits = ev.get("splits", DEFAULT_EVAL_SPLITS)
    limit = ev.get("limit_per_split")
    probe_every = int(ev.get("probe_every", 10))
    cur = cond.get("curriculum")
    skills_id = learning.snapshot(state, ctx.run.skills_dir(name, seed, 0))
    step = 0
    if cur:
        picker = make_picker(cur, games, seed)
        history: list[dict] = []
        budget = int(cur.get("episode_budget", 40))
        while step < budget:
            pick = picker.next(history)
            if pick is None:
                break
            ran = await run_one(
                ctx,
                condition=name,
                seed=seed,
                phase="curriculum",
                ref=pick.ref,
                level=pick.level,
                learning=learning,
                state=state,
                skills_id=skills_id,
                step=step,
                episode_seed=stable_seed(*(name, seed, "cur", step)),
            )
            if ran is None:  # infra failure: count the slot, learn nothing from it
                step += 1
                skills_id = learning.snapshot(state, ctx.run.skills_dir(name, seed, step))
                continue
            rec, result = ran
            history.append(rec.model_dump())
            try:
                log = await learning.update(state, result, seed=stable_seed(*(name, seed, step)))
            except Exception as e:  # noqa: BLE001 - a failed note-writing call: notes unchanged
                log = None
                ctx.run.append(
                    "errors.jsonl",
                    {"condition": name, "seed": seed, "phase": "reflection", "step": step,
                     "level_ref": rec.level_ref, "error": f"{type(e).__name__}: {e}"},
                )  # fmt: skip
                ctx.say(f"reflection failed ({type(e).__name__}): {name} seed {seed} step {step}")
            step += 1
            skills_id = learning.snapshot(state, ctx.run.skills_dir(name, seed, step))
            if log is not None:
                ctx.run.append(
                    "reflections.jsonl",
                    {
                        "condition": name,
                        "seed": seed,
                        "step": step,
                        "transcript_id": rec.transcript_id,
                        "skills_snapshot_id": skills_id,
                        "calls": log.calls,
                        "rejections": log.rejections,
                        "unreadable": log.unreadable,
                        "n_model_calls": log.n_model_calls,
                        "final_content": log.messages[-1].get("content", "")
                        if log.messages
                        else "",
                    },
                )
            if "probe" in splits and probe_every and step % probe_every == 0 and step < budget:
                await eval_splits(
                    ctx,
                    condition=name,
                    seed=seed,
                    games=games,
                    splits=["probe"],
                    learning=learning,
                    state=state,
                    skills_id=skills_id,
                    step=step,
                    limit=limit,
                    phase_override="probe_curve",
                )
    await eval_splits(
        ctx,
        condition=name,
        seed=seed,
        games=games,
        splits=splits,
        learning=learning,
        state=state,
        skills_id=skills_id,
        step=step,
        limit=limit,
    )
    ctx.say(f"done: {name} seed {seed}")


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


async def run_experiment(cfg: dict, runs_root: Path | None = None) -> Path:
    cfg = copy.deepcopy(cfg)
    games = [g["name"] for g in cfg["games"]]
    env_kwargs = {g["name"]: {k: v for k, v in g.items() if k in ENV_KEYS} for g in cfg["games"]}
    run = RunDir.create(runs_root or ROOT / "runs", cfg["name"])
    run.write_config(cfg)
    manifests = {}
    for g in games:
        mf = LEVELS / g / "manifest.json"
        manifests[g] = mf.read_text("utf-8") if mf.exists() else None
    serving = ROOT / "runs" / "serving_check.json"
    run.write_meta(
        {
            "level_manifests": manifests,
            "serving_check": serving.read_text("utf-8") if serving.exists() else None,
        }
    )
    lcfg = cfg["learner"]
    model = make_model(lcfg["model"])
    ctx = Ctx(
        run=run,
        model=model,
        play_cfg=PlayConfig(
            max_history_turns=int(lcfg.get("max_history_turns", 20)),
            history_drop_chunk=int(lcfg.get("history_drop_chunk", 10)),
        ),
        sem=PrioritySemaphore(int(cfg.get("concurrency", 4))),
        env_kwargs=env_kwargs,
    )
    ev = cfg.get("eval", {})
    ctx.say(f"run {run.run_id}: {len(cfg['conditions'])} conditions x {len(cfg['seeds'])} seeds")
    jobs = [
        run_condition(condition_ctx(ctx, cond, lcfg["model"]), cond, seed, games, ev)
        for cond in cfg["conditions"]
        for seed in cond.get("seeds", cfg["seeds"])  # a condition may use fewer seeds
    ]
    await asyncio.gather(*jobs)
    return run.path


def run_from_file(path: Path, overrides: dict[str, Any] | None = None) -> Path:
    cfg = load_config(path)
    for k, v in (overrides or {}).items():
        cfg[k] = v
    return asyncio.run(run_experiment(cfg))
