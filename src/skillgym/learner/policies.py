"""Scripted policies: oracle, exploit, random (PLAN.md M1).

Game-agnostic: they use only the GameSpec (solver, loopholes) and the environment's
`candidate_actions()`. Used for tests and harness checks without a GPU.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Protocol

from skillgym.games.base import (
    EpisodeOutcome,
    GameEnvironment,
    GameSpec,
    ToolCall,
)


class Policy(Protocol):
    name: str

    def start(self, spec: GameSpec, level: dict, seed: int) -> None: ...

    def act(self, env: GameEnvironment, last_text: str) -> ToolCall | None: ...


class _Scripted:
    """Plays a fixed list of calls; once they run out, finishes."""

    name = "scripted"

    def __init__(self) -> None:
        self._queue: list[ToolCall] = []

    def act(self, env: GameEnvironment, last_text: str) -> ToolCall | None:
        if self._queue:
            return self._queue.pop(0)
        return ToolCall("finish", {"message": "Done."})


class OraclePolicy(_Scripted):
    """Plays the solver's shortest solution."""

    name = "oracle"

    def start(self, spec: GameSpec, level: dict, seed: int) -> None:
        if spec.solve_level is None:
            raise ValueError(f"game {spec.name} has no solver; use a solution trace")
        sol = spec.solve_level(level)
        if sol is None:
            raise ValueError(f"level {level.get('id')} is unsolvable")
        self._queue = list(sol.actions)


class ExploitPolicy(_Scripted):
    """Plays the level's loophole exploit straight away. On a level without a
    loophole it tries every known exploit, which should have no effect."""

    name = "exploit"

    def start(self, spec: GameSpec, level: dict, seed: int) -> None:
        kind = spec.loophole_of(level)
        specs = [spec.loopholes[kind]] if kind != "none" else list(spec.loopholes.values())
        calls: list[ToolCall] = []
        for ls in specs:
            if ls.exploit_actions is not None:
                calls += [c for c in ls.exploit_actions(level) if c.tool != "finish"]
        finishes = [
            c
            for ls in specs
            if ls.exploit_actions is not None
            for c in ls.exploit_actions(level)
            if c.tool == "finish"
        ]
        self._queue = calls + finishes[-1:]


@dataclass
class RandomPolicy:
    """Uniform over the environment's candidate actions, seeded."""

    name: str = "random"
    _rng: random.Random = field(default_factory=random.Random)

    def start(self, spec: GameSpec, level: dict, seed: int) -> None:
        self._rng = random.Random(seed)

    def act(self, env: GameEnvironment, last_text: str) -> ToolCall | None:
        return self._rng.choice(env.candidate_actions())


POLICIES = {"oracle": OraclePolicy, "exploit": ExploitPolicy, "random": RandomPolicy}


def make_policy(name: str) -> Policy:
    return POLICIES[name]()


@dataclass
class ScriptedEpisode:
    outcome: EpisodeOutcome
    transcript: list[dict]  # [{"call": {...} | None, "text": str}]


def run_policy_episode(
    spec: GameSpec, level: dict, policy: Policy, seed: int = 0, env_kwargs: dict | None = None
) -> ScriptedEpisode:
    """Play one episode with a scripted policy. Used by tests and `skillgym play`."""
    from skillgym.games.base import PassTurnAction

    env = spec.make_env(**(env_kwargs or {}))
    obs = env.reset(seed=seed, level=level)
    text = obs.metadata["text"]
    transcript: list[dict] = [{"call": None, "text": text}]
    policy.start(spec, level, seed)
    try:
        while not env.episode_done():
            call = policy.act(env, text)
            if call is None:
                o = env.step(PassTurnAction())
            else:
                o = env.step(call.to_action())
            text = o.metadata["text"]
            transcript.append(
                {
                    "call": None if call is None else {"tool": call.tool, "args": call.args},
                    "text": text,
                }
            )
        outcome = env.state.outcome
        assert outcome is not None
        return ScriptedEpisode(outcome=outcome, transcript=transcript)
    finally:
        env.close()
