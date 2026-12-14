"""Chat-model clients for the learner.

`OpenAICompatModel` talks to any OpenAI-compatible server (llama.cpp, vLLM,
LM Studio). `ScriptedModel` replays tool calls without a GPU, for tests and the
harness checks. Both return the raw output next to the parsed tool calls, so a
parser bug can be told apart from a model mistake (PLAN 6.1).
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


@dataclass
class ParsedToolCall:
    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any] | None  # None if arguments_raw is not a JSON object


@dataclass
class ChatResponse:
    content: str
    tool_calls: list[ParsedToolCall]
    raw: dict[str, Any]
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    # Set when the server could not parse the model's tool call (e.g. output cut off
    # at max_tokens). The turn counts as malformed (invalid_args), never as a crash.
    parse_error: str | None = None
    # Provider-native content blocks that must be replayed unchanged in later requests
    # (Claude's thinking blocks). Carried on the assistant message under PROVIDER_KEY.
    provider_content: list[dict] | None = None


PROVIDER_KEY = "_provider_content"


def with_provider_content(message: dict, resp: ChatResponse) -> dict:
    """Attach the response's provider-native blocks to the assistant message built from it."""
    if resp.provider_content is not None:
        message[PROVIDER_KEY] = resp.provider_content
    return message


class ChatModel(Protocol):
    name: str

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        *,
        seed: int | None = None,
        max_tokens: int | None = None,
        tool_choice: str = "auto",
    ) -> ChatResponse: ...


def parse_arguments(raw: str | dict | None) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if raw is None or raw == "":
        return {}
    try:
        val = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    return val if isinstance(val, dict) else None


@dataclass
class OpenAICompatModel:
    """Any OpenAI-compatible chat server."""

    model: str
    base_url: str = "http://127.0.0.1:8080/v1"
    api_key: str = "local"
    temperature: float = 0.7
    top_p: float = 0.8
    max_tokens: int = 512
    thinking: bool = False
    timeout_s: float = 600.0
    extra_body: dict[str, Any] = field(default_factory=dict)
    name: str = ""

    def __post_init__(self) -> None:
        from openai import AsyncOpenAI

        self.name = self.name or self.model
        self._client = AsyncOpenAI(
            base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_s
        )

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        *,
        seed: int | None = None,
        max_tokens: int | None = None,
        tool_choice: str = "auto",
    ) -> ChatResponse:
        from openai import APIStatusError

        body = dict(self.extra_body)
        body.setdefault("chat_template_kwargs", {"enable_thinking": self.thinking})
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=max_tokens or self.max_tokens,
            extra_body=body,
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
        if seed is not None:
            kwargs["seed"] = seed
        t0 = time.perf_counter()
        try:
            resp = await self._client.chat.completions.create(**kwargs)
        except APIStatusError as e:
            if "parse tool call" not in str(e).lower():
                raise
            return ChatResponse(
                content="",
                tool_calls=[],
                raw={"error": str(e)},
                latency_s=time.perf_counter() - t0,
                parse_error=str(e),
            )
        latency = time.perf_counter() - t0
        msg = resp.choices[0].message
        content = THINK_RE.sub("", msg.content or "")
        calls = [
            ParsedToolCall(
                id=tc.id or f"call_{i}",
                name=tc.function.name or "",
                arguments_raw=tc.function.arguments or "",
                arguments=parse_arguments(tc.function.arguments),
            )
            for i, tc in enumerate(msg.tool_calls or [])
        ]
        usage = resp.usage
        return ChatResponse(
            content=content,
            tool_calls=calls,
            raw=resp.model_dump(exclude_none=True),
            tokens_in=getattr(usage, "prompt_tokens", 0) or 0,
            tokens_out=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=latency,
        )


@dataclass
class ScriptedModel:
    """Replays tool calls chosen by a function of the conversation so far.

    `decide(messages, tools)` returns (tool_name, arguments) or None for a turn with
    no tool call. Used for GPU-free runs of the whole pipeline.
    """

    decide: Callable[[list[dict], list[dict] | None], tuple[str, dict] | None]
    name: str = "scripted"

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        *,
        seed: int | None = None,
        max_tokens: int | None = None,
        tool_choice: str = "auto",
    ) -> ChatResponse:
        await asyncio.sleep(0)
        if tool_choice == "none":
            return ChatResponse(content="(scripted reply)", tool_calls=[], raw={"scripted": None})
        choice = self.decide(messages, tools)
        if choice is None:
            return ChatResponse(content="I am not sure.", tool_calls=[], raw={"scripted": None})
        name, args = choice
        raw_args = json.dumps(args)
        return ChatResponse(
            content="",
            tool_calls=[ParsedToolCall("call_0", name, raw_args, args)],
            raw={"scripted": {"name": name, "arguments": args}},
        )


def make_model(cfg: dict[str, Any]) -> ChatModel:
    kind = cfg.get("kind", "openai_compat")
    if kind == "openai_compat":
        keys = {
            "model", "base_url", "api_key", "temperature", "top_p", "max_tokens",
            "thinking", "timeout_s", "extra_body", "name",
        }  # fmt: skip
        return OpenAICompatModel(**{k: v for k, v in cfg.items() if k in keys})
    if kind == "anthropic":
        from skillgym.learner.llm_anthropic import AnthropicModel

        keys = {
            "model", "effort", "max_tokens", "thinking_display", "fallbacks", "timeout_s",
            "max_retries", "name", "extra",
        }  # fmt: skip
        unknown = set(cfg) - keys - {"kind"}
        if unknown:  # sampling settings etc. would be rejected by the API, so say so early
            raise ValueError(f"anthropic model config: unsupported keys {sorted(unknown)}")
        return AnthropicModel(**{k: v for k, v in cfg.items() if k in keys})
    raise ValueError(f"unknown model kind '{kind}'")
