"""Claude as the learner, through the Anthropic Messages API.

The harness speaks the OpenAI chat format (system / user / assistant with
`tool_calls` / tool). `to_anthropic` turns that history into a Messages API
request, and `AnthropicModel.chat` returns the usual `ChatResponse`.

Claude's thinking blocks are bound to the conversation that produced them, so
they must go back unchanged on every later request. The response's content
blocks travel with the assistant message under `PROVIDER_KEY` and are replayed
verbatim; the history must stay append-only (set `max_history_turns` high so the
play loop never drops old turns). As a safety net, a block that no longer
matches is dropped rather than failing the request, and each drop is logged in
`raw["input_transformations"]`.

Credentials come from the environment (`ANTHROPIC_API_KEY`, or an
`ant auth login` profile); nothing is stored in configs.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from skillgym.learner.llm import PROVIDER_KEY, ChatResponse, ParsedToolCall

THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
EMPTY_TURN_TEXT = "(no reply)"  # stands in for an assistant turn with no text or tool call


def anthropic_tools(tools: list[dict] | None) -> list[dict]:
    """OpenAI-style function tools to Messages API tools (no `strict`: bad arguments
    should reach the game and count as the learner's mistake, as for every learner)."""
    out = []
    for t in tools or []:
        fn = t["function"]
        out.append(
            {
                "name": fn["name"],
                "description": fn.get("description") or "",
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return out


def _user_blocks(m: dict) -> list[dict]:
    if m["role"] == "tool":
        return [{"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}]
    content = m.get("content") or ""
    return [{"type": "text", "text": content}] if content else []


def _assistant_blocks(m: dict) -> list[dict]:
    if m.get(PROVIDER_KEY):
        return list(m[PROVIDER_KEY])
    blocks: list[dict] = []
    if m.get("content"):
        blocks.append({"type": "text", "text": m["content"]})
    for c in m.get("tool_calls") or []:
        fn = c["function"]
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        blocks.append({"type": "tool_use", "id": c["id"], "name": fn["name"], "input": args})
    return blocks or [{"type": "text", "text": EMPTY_TURN_TEXT}]


def to_anthropic(messages: list[dict]) -> tuple[str, list[dict]]:
    """Split an OpenAI-format history into (system, messages) for the Messages API.

    Deterministic, so the same history always gives the same bytes (prompt caching
    and the thinking-block check both depend on that). Consecutive user-side
    messages (tool results, game text) are merged into one user turn.
    """
    system = ""
    out: list[dict] = []
    for i, m in enumerate(messages):
        role = m["role"]
        if role == "system":
            if i == 0:
                system = m["content"]
            else:
                out.append({"role": "system", "content": m["content"]})
            continue
        if role in ("user", "tool"):
            blocks = _user_blocks(m)
            if not blocks:
                continue
            if out and out[-1]["role"] == "user":
                out[-1]["content"].extend(blocks)
            else:
                out.append({"role": "user", "content": blocks})
            continue
        if role == "assistant":
            out.append({"role": "assistant", "content": _assistant_blocks(m)})
            continue
        raise ValueError(f"unknown role '{role}'")
    return system, out


def _for_log(blocks: list[dict]) -> list[dict]:
    """Content blocks for the transcript log: signatures replaced by their length."""
    out = []
    for b in blocks:
        b = dict(b)
        if b.get("signature"):
            b["signature"] = f"<{len(b['signature'])} chars>"
        if b.get("data") and b.get("type") == "redacted_thinking":
            b["data"] = f"<{len(b['data'])} chars>"
        out.append(b)
    return out


@dataclass
class AnthropicModel:
    """Claude through the Messages API (thinking on; depth set by `effort`)."""

    # The play loop must never drop old turns for this model (see module docstring).
    append_only_history = True

    model: str = "claude-haiku-5-5"
    effort: str = "medium"  # low | medium | high | xhigh | max
    max_tokens: int = 16000  # per response, thinking included; smaller per-call values are raised
    thinking_display: str = "summarized"  # keep a readable summary of the reasoning in the log
    # Server-side refusal fallback (Opus / Sonnet / Fable only; Claude Haiku has none,
    # and a fallback would swap the learner mid-game). Off by default.
    fallbacks: str | None = None
    timeout_s: float = 600.0
    max_retries: int = 5
    name: str = ""
    extra: dict[str, Any] = field(default_factory=dict)  # passed through to the request

    def __post_init__(self) -> None:
        import anthropic

        self.name = self.name or self.model
        self._client = anthropic.AsyncAnthropic(
            timeout=self.timeout_s, max_retries=self.max_retries
        )

    def request(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        max_tokens: int | None = None,
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        """The request body (also used by tests, without calling the API)."""
        system, msgs = to_anthropic(messages)
        betas = [THINKING_BINDING_BETA]
        body: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max(max_tokens or 0, self.max_tokens),
            system=system,
            messages=msgs,
            thinking={
                "type": "adaptive",
                "display": self.thinking_display,
                "block_binding": {"prefix_mismatch_behavior": "drop_block"},
            },
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},
        )
        api_tools = anthropic_tools(tools)
        if api_tools:
            body["tools"] = api_tools
            # The tools stay the same all game (changing them would invalidate the
            # thinking blocks); "none" asks for a text-only answer, e.g. the notes.
            body["tool_choice"] = (
                {"type": "none"}
                if tool_choice == "none"
                else {"type": "auto", "disable_parallel_tool_use": True}
            )
        if self.fallbacks:
            betas.append(FALLBACK_BETA)
            body["fallbacks"] = self.fallbacks
        body["betas"] = betas
        body.update(self.extra)
        return body

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        *,
        seed: int | None = None,  # the Messages API has no sampling seed
        max_tokens: int | None = None,
        tool_choice: str = "auto",
    ) -> ChatResponse:
        t0 = time.perf_counter()
        resp = await self._client.beta.messages.create(
            **self.request(messages, tools, max_tokens, tool_choice)
        )
        latency = time.perf_counter() - t0
        return parse_response(resp.to_dict(), latency)


def parse_response(d: dict[str, Any], latency: float = 0.0) -> ChatResponse:
    """A Messages API response (as a dict) to the harness's ChatResponse."""
    blocks = [b for b in d.get("content") or [] if b.get("type") != "fallback"]
    stop = d.get("stop_reason")
    text = "\n".join(b["text"] for b in blocks if b.get("type") == "text" and b.get("text"))
    parse_error = None
    if stop == "max_tokens":
        # A tool call cut off mid-way can't be replayed without its result: keep the
        # thinking and text, drop the call, and count the turn as unreadable.
        blocks = [b for b in blocks if b.get("type") != "tool_use"]
        parse_error = "max_tokens: the reply was cut off"
    calls = [
        ParsedToolCall(
            id=b["id"],
            name=b.get("name") or "",
            arguments_raw=json.dumps(b.get("input") or {}),
            arguments=b.get("input") if isinstance(b.get("input"), dict) else None,
        )
        for b in blocks
        if b.get("type") == "tool_use"
    ]
    if not any(b.get("type") in ("text", "tool_use") for b in blocks):
        blocks = blocks + [{"type": "text", "text": EMPTY_TURN_TEXT}]
    usage = d.get("usage") or {}
    raw = {
        "id": d.get("id"),
        "model": d.get("model"),
        "stop_reason": stop,
        "stop_details": d.get("stop_details"),
        "content": _for_log(d.get("content") or []),
        "usage": usage,
        "input_transformations": d.get("input_transformations"),
    }
    tokens_in = sum(
        int(usage.get(k) or 0)
        for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    )
    return ChatResponse(
        content=text,
        tool_calls=calls,
        raw=raw,
        tokens_in=tokens_in,
        tokens_out=int(usage.get("output_tokens") or 0),
        latency_s=latency,
        parse_error=parse_error,
        provider_content=blocks,
    )
