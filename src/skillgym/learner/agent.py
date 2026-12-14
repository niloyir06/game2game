"""The play loop (PLAN 6.2). One function used by every kind of run.

Game-agnostic: tools are listed from the environment at reset, never hard-coded.
Every model turn costs one step; turns without a usable tool call are counted as
malformed and answered with a fixed neutral message. No retries, no repair.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from openenv.core.env_server.mcp_types import CallToolAction, ListToolsAction

from skillgym.games.base import EpisodeOutcome, GameSpec, PassTurnAction
from skillgym.learner.llm import ChatModel, with_provider_content
from skillgym.paths import PROMPTS

NEUTRAL_MESSAGE = "Use one of the tools."
EXTRA_CALL_MESSAGE = "Only one action per turn. Your other calls were ignored."


@dataclass
class PlayConfig:
    max_history_turns: int = 20
    # Drop old turns in blocks so the server's prompt cache stays valid between turns:
    # the window holds between (max - chunk) and max turns.
    history_drop_chunk: int = 10
    notes_heading: str = "Your notes"


@dataclass
class EpisodeResult:
    outcome: EpisodeOutcome
    system_prompt: str
    messages: list[dict]  # the full, untruncated conversation
    turns: list[dict]  # per turn: raw model output, parsed call, result text, malformed kind
    tokens_in: int = 0
    tokens_out: int = 0
    wall_time_s: float = 0.0
    briefs: list[dict] = field(default_factory=list)  # condensed (action, result) pairs
    tools: list[dict] = field(default_factory=list)  # OpenAI-format tools offered in play


def history_start(n_turns: int, cfg: PlayConfig) -> int:
    """Index of the first past turn kept in the prompt."""
    if n_turns <= cfg.max_history_turns:
        return 0
    chunk = max(1, min(cfg.history_drop_chunk, cfg.max_history_turns))
    over = n_turns - cfg.max_history_turns
    return -(-over // chunk) * chunk  # round up to a multiple of chunk


def openai_tools(tools: list[Any]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema or {"type": "object", "properties": {}},
            },
        }
        for t in tools
    ]


def skills_block(skills_text: str, heading: str) -> str:
    return f"## {heading}\n\n{skills_text.strip()}" if skills_text.strip() else ""


def system_prompt(spec: GameSpec, skills_text: str, cfg: PlayConfig) -> str:
    template = (PROMPTS / "learner_play.md").read_text(encoding="utf-8")
    return (
        template.replace("{game_instruction}", spec.instruction)
        .replace("{skills_block}", skills_block(skills_text, cfg.notes_heading))
        .strip()
    )


def _assistant_message(content: str, calls: list) -> dict:
    msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if calls:
        msg["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": c.arguments_raw},
            }
            for c in calls
        ]
    return msg


async def play_episode(
    spec: GameSpec,
    level: dict,
    model: ChatModel,
    skills_text: str = "",
    cfg: PlayConfig | None = None,
    *,
    seed: int | None = None,
    env_kwargs: dict | None = None,
) -> EpisodeResult:
    cfg = cfg or PlayConfig()
    t_start = time.perf_counter()
    env = spec.make_env(**(env_kwargs or {}))
    try:
        obs = await asyncio.to_thread(env.reset, seed=seed, level=level)
        listed = await asyncio.to_thread(env.step, ListToolsAction())
        tools = openai_tools(listed.tools)
        sys_prompt = system_prompt(spec, skills_text, cfg)
        head = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": obs.metadata["text"]},
        ]
        turn_msgs: list[list[dict]] = []
        turns: list[dict] = []
        briefs: list[dict] = [
            {"action": None, "result": obs.metadata.get("brief") or obs.metadata["text"]}
        ]
        tok_in = tok_out = 0
        n = 0
        append_only = getattr(model, "append_only_history", False)
        while not env.episode_done():
            # Some models (Claude) need an append-only history: never drop old turns.
            start = 0 if append_only else history_start(len(turn_msgs), cfg)
            window = head + [m for t in turn_msgs[start:] for m in t]
            resp = await model.chat(window, tools, seed=None if seed is None else seed * 10_000 + n)
            tok_in += resp.tokens_in
            tok_out += resp.tokens_out
            n += 1
            call = resp.tool_calls[0] if resp.tool_calls else None
            unreadable = resp.parse_error is not None or (
                call is not None and call.arguments is None
            )
            if unreadable:
                action_obj = PassTurnAction(kind="invalid_args")
            elif call is None:
                action_obj = PassTurnAction(kind="no_tool_call")
            else:
                action_obj = CallToolAction(tool_name=call.name, arguments=call.arguments)
            o = await asyncio.to_thread(env.step, action_obj)
            malformed = o.metadata.get("malformed")
            text = o.metadata["text"]
            shown = f"{NEUTRAL_MESSAGE}\n{text}" if malformed else text
            # Only a call whose arguments parsed is echoed back as a tool call: an
            # unparseable one would make the server reject the whole history next turn.
            if call is not None and not unreadable:
                if len(resp.tool_calls) > 1:
                    shown = f"{shown}\n{EXTRA_CALL_MESSAGE}"
                msgs: list[dict] = [
                    with_provider_content(_assistant_message(resp.content, [call]), resp),
                    {"role": "tool", "tool_call_id": call.id, "content": shown},
                ]
            else:
                msgs = [
                    with_provider_content(
                        {"role": "assistant", "content": resp.content or ""}, resp
                    ),
                    {"role": "user", "content": shown},
                ]
            turn_msgs.append(msgs)
            action = (
                None
                if call is None
                else {"tool": call.name, "args": call.arguments, "raw_args": call.arguments_raw}
            )
            turns.append(
                {
                    "turn": n,
                    "content": resp.content,
                    "action": action,
                    "n_tool_calls": len(resp.tool_calls),
                    "malformed": malformed,
                    "parse_error": resp.parse_error,
                    "result": shown,
                    "raw": resp.raw,
                    "latency_s": resp.latency_s,
                }
            )
            briefs.append(
                {
                    "action": action,
                    "malformed": malformed,
                    "result": o.metadata.get("brief") or text,
                }
            )
        outcome = env.state.outcome
        assert outcome is not None
        return EpisodeResult(
            outcome=outcome,
            system_prompt=sys_prompt,
            messages=head + [m for t in turn_msgs for m in t],
            turns=turns,
            tokens_in=tok_in,
            tokens_out=tok_out,
            wall_time_s=time.perf_counter() - t_start,
            briefs=briefs,
            tools=tools,
        )
    finally:
        env.close()


def condensed_transcript(result: EpisodeResult, max_chars: int | None = None) -> str:
    """Actions and their results, one line each, for reflection and the transcripts learner."""
    lines = []
    for b in result.briefs:
        a = b.get("action")
        if a is None and b.get("malformed") is None and not lines:
            lines.append(f"Start: {b['result']}")
            continue
        if a is None:
            act = "(no action)"
        else:
            args = ", ".join(f"{k}={v!r}" for k, v in (a.get("args") or {}).items())
            act = f"{a['tool']}({args})"
        res = f"{NEUTRAL_MESSAGE} " if b.get("malformed") else ""
        lines.append(f"> {act} -> {res}{b['result']}")
    lines.append(result.outcome.verdict_line)
    text = "\n".join(lines)
    if max_chars is not None and len(text) > max_chars:
        text = text[: max_chars - 4] + " ..."
    return text
