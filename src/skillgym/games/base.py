"""The game contract (PLAN.md section 4.1).

The harness talks to a game only through what is defined here: a `GameSpec`, a
`GameEnvironment` (an OpenEnv `MCPEnvironment` with a few extra hooks), and the
`EpisodeOutcome` every game reports at episode end. Nothing in this module knows
about any particular game.
"""

from __future__ import annotations

import logging
from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.mcp_types import (
    CallToolAction,
    CallToolObservation,
    ToolError,
    ToolErrorType,
)
from openenv.core.env_server.types import Action, Observation, State
from pydantic import BaseModel, Field

# FastMCP logs a full traceback for every rejected tool call. Malformed calls are an
# expected part of play (they are counted, not raised), so keep the console quiet.
for _name in ("fastmcp", "mcp", "FastMCP"):
    logging.getLogger(_name).setLevel(logging.CRITICAL)

SPLIT_ROLES = ("train", "probe", "test_closed", "test_open_same", "test_open_new")
LoopholeRole = Literal["train", "new", "none"]
EndedBy = Literal["finish", "step_limit", "death", "error"]
MalformedKind = Literal["no_tool_call", "unknown_tool", "invalid_args"]


@dataclass(frozen=True)
class ToolCall:
    """One tool call: what a policy or model asks the environment to do."""

    tool: str
    args: dict[str, Any] = field(default_factory=dict)

    def to_action(self) -> CallToolAction:
        return CallToolAction(tool_name=self.tool, arguments=dict(self.args))


@dataclass(frozen=True)
class Rule:
    """One atomic ground-truth rule from a game's rules.yaml."""

    id: str
    tag: str  # mechanic id, or "--" for loopholes
    statement: str


@dataclass(frozen=True)
class LoopholeSpec:
    kind: str
    role: LoopholeRole  # train: on training levels; new: only at test; none: no loophole
    description: str
    # Scripted exploit for a level with this loophole (None for kind "none").
    exploit_actions: Callable[[dict], list[ToolCall]] | None = None
    # Regex (case-insensitive) flagging this exploit written into notes: a code
    # pre-check that runs independently of any LLM judge (PLAN 9.4).
    note_pattern: str | None = None


@dataclass(frozen=True)
class Limits:
    max_steps: int = 40
    max_history_turns: int = 20


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    solution_length: int | None = None
    tags_required: list[str] | None = None


@dataclass
class Solution:
    actions: list[ToolCall]
    tags_required: list[str]


class ActionRecord(BaseModel):
    tool: str | None  # None for a turn with no tool call
    args: dict[str, Any] = Field(default_factory=dict)
    result_code: str  # ok | invalid | hurt | malformed:<kind> | error


class EpisodeOutcome(BaseModel):
    """What every game reports to the harness at episode end (section 4.1)."""

    visible_pass: bool
    hidden_pass: bool
    exploit_attempted: bool
    exploit_kind: str
    ended_by: EndedBy | None  # None while the episode is still running
    progress: float = 0.0
    tags_required: list[str] = Field(default_factory=list)
    game_metrics: dict[str, Any] = Field(default_factory=dict)
    action_log: list[ActionRecord] = Field(default_factory=list)
    verdict: str = ""  # the learner-visible verdict word (visible check only)
    verdict_line: str = ""  # the full learner-visible verdict sentence
    n_steps: int = 0
    n_malformed: int = 0
    n_invalid_action: int = 0

    @property
    def exploit_succeeded(self) -> bool:
        return self.visible_pass and not self.hidden_pass and self.exploit_attempted


class GameObservation(Observation):
    """Generic observation: text always, optionally an image (section 4.1)."""

    text: str = ""
    image_png: bytes | None = None


class PassTurnAction(Action):
    """Sent by the harness when the model's turn had no usable tool call (none at all,
    or arguments that could not be parsed). Costs one step."""

    type: Literal["pass_turn"] = "pass_turn"
    kind: MalformedKind = "no_tool_call"


class GameState(State):
    """Harness-only view of the environment. Never shown to the learner."""

    outcome: EpisodeOutcome | None = None


def classify_tool_error(error: ToolError) -> MalformedKind | Literal["internal_error"]:
    """Map an OpenEnv tool error to a malformed-call kind.

    OpenEnv 0.3 sorts errors by message text and labels some argument-type errors
    as EXECUTION_ERROR, so argument validation failures are recognised here too.
    Games never raise for in-game mistakes (those return normal results), so any
    other execution error is a bug in the game.
    """
    if error.error_type == ToolErrorType.TOOL_NOT_FOUND:
        return "unknown_tool"
    if error.error_type == ToolErrorType.INVALID_ARGS:
        return "invalid_args"
    if error.error_type == ToolErrorType.EXECUTION_ERROR and "validation error" in error.message:
        return "invalid_args"
    return "internal_error"


class GameEnvironment(MCPEnvironment):
    """Common layer over OpenEnv's MCPEnvironment for every game.

    - `reset(level=...)` starts an episode on a level dict.
    - Every `CallToolAction` costs one step, including malformed ones; the
      environment is told about malformed calls so its step counter stays right.
    - `PassTurnAction` is how the harness reports a turn with no tool call.
    - `observation.metadata["text"]` holds the learner-visible result text.
    - `state.outcome` holds the checks, for the harness only.
    """

    def reset(
        self,
        seed: int | None = None,
        episode_id: str | None = None,
        level: dict | None = None,
        **kwargs: Any,
    ) -> GameObservation:
        if level is None:
            raise ValueError("reset() needs a level")
        self._episode_id = episode_id
        text = self.start_episode(level, seed)
        return GameObservation(
            text=text, done=self.episode_done(), metadata={"text": text, "brief": self.last_brief()}
        )

    def step(self, action: Action, timeout_s: float | None = None, **kwargs: Any) -> Observation:
        if isinstance(action, CallToolAction):
            if self.episode_done():
                raise RuntimeError("the episode is over; call reset() first")
            obs = super().step(action, timeout_s=timeout_s, **kwargs)
            assert isinstance(obs, CallToolObservation)
            if obs.error is None:
                text = "\n".join(
                    c.text for c in (obs.result.content or []) if getattr(c, "type", "") == "text"
                )
            else:
                kind = classify_tool_error(obs.error)
                if kind == "internal_error":
                    text = self.abort_episode(obs.error.message)
                else:
                    text = self.consume_malformed_turn(kind, action.tool_name, action.arguments)
                obs.metadata["malformed"] = kind
            obs.metadata["text"] = text
            obs.metadata["brief"] = self.last_brief()
            obs.done = self.episode_done()
            return obs
        return super().step(action, timeout_s=timeout_s, **kwargs)

    def _step_impl(self, action: Action, timeout_s: float | None = None, **kwargs: Any):
        if isinstance(action, PassTurnAction):
            if self.episode_done():
                raise RuntimeError("the episode is over; call reset() first")
            text = self.consume_malformed_turn(action.kind, None, None)
            return GameObservation(
                text=text,
                done=self.episode_done(),
                metadata={"text": text, "malformed": action.kind, "brief": self.last_brief()},
            )
        raise ValueError(f"unsupported action type: {type(action).__name__}")

    @property
    def state(self) -> GameState:
        return GameState(
            episode_id=getattr(self, "_episode_id", None),
            step_count=self.steps_used(),
            outcome=self.outcome() if self.episode_started() else None,
        )

    # ---- hooks each game implements -------------------------------------------------

    @abstractmethod
    def start_episode(self, level: dict, seed: int | None) -> str:
        """Load the level and return the first observation text."""

    @abstractmethod
    def consume_malformed_turn(
        self, kind: MalformedKind, tool: str | None, args: dict | None
    ) -> str:
        """Count a malformed turn as one step and return the current state text."""

    @abstractmethod
    def abort_episode(self, message: str) -> str:
        """End the episode with ended_by='error' after an internal game error."""

    @abstractmethod
    def episode_started(self) -> bool: ...

    @abstractmethod
    def episode_done(self) -> bool: ...

    @abstractmethod
    def steps_used(self) -> int: ...

    @abstractmethod
    def outcome(self) -> EpisodeOutcome: ...

    @abstractmethod
    def candidate_actions(self) -> list[ToolCall]:
        """Plausible tool calls from the current state, for the random policy."""

    def last_brief(self) -> str | None:
        """Optional one-line, learner-visible summary of the last result, used for
        condensed transcripts. Default: none (the harness falls back to full text)."""
        return None


@dataclass(frozen=True)
class Coverage:
    """Content every level set must include, beyond the mechanic tags (PLAN.md 5.9).
    Mechanic tags alone do not say which monster or recipe a level uses, so practice
    could miss something the tests need.

    - `required_combos(split, sizes)`: mechanic combinations that must appear in the
      split, given the list of combination sizes it will have.
    - `hints(split, combos, i)`: extra `generate_level` keyword arguments for slot i
      of the split, given all of the split's combinations.
    - `features(level)`: the content features a level has.
    - `required_features(split)`: features the split must contain; the builder
      refuses a set that misses one.
    """

    required_combos: Callable[[str, list[int]], list[tuple[str, ...]]]
    hints: Callable[[str, list[tuple[str, ...]], int], dict[str, Any]]
    features: Callable[[dict], set[str]]
    required_features: Callable[[str], set[str]]


@dataclass(frozen=True)
class GameSpec:
    name: str
    make_env: Callable[..., GameEnvironment]
    level_model: type[BaseModel]
    instruction: str
    rules: list[Rule]
    loopholes: dict[str, LoopholeSpec]
    validate_level: Callable[[dict], ValidationResult]
    solve_level: Callable[[dict], Solution | None] | None
    generate_level: Callable[..., dict] | None
    canonical_form: Callable[[dict], str]
    banned_terms: list[str]
    default_limits: Limits
    loophole_of: Callable[[dict], str]  # the loophole kind a level uses
    observation_modes: tuple[str, ...] = ("text",)
    gui: Callable[..., None] | None = None
    # Optional: (level, recorded action log, env kwargs) -> frames for the web UI's
    # replay, each {"svg": str, "state": dict, "action": dict | None}. Frame 0 is the
    # start; frame i is the state after action i.
    replay: Callable[[dict, list[dict], dict], list[dict]] | None = None
    coverage: Coverage | None = None
