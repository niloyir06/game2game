"""The Claude learner adapter, checked offline (no API calls)."""

import asyncio
import copy
import json
import os

import pytest

from skillgym.games import registry
from skillgym.learner.agent import play_episode
from skillgym.learner.llm import PROVIDER_KEY, make_model
from skillgym.learner.llm_anthropic import (
    EMPTY_TURN_TEXT,
    THINKING_BINDING_BETA,
    AnthropicModel,
    parse_response,
    to_anthropic,
)
from tests.conftest import load_fixture

SPEC = registry.get("dungeon")
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "move",
            "description": "Move.",
            "parameters": {"type": "object", "properties": {"direction": {"type": "string"}}},
        },
    }
]


def test_to_anthropic_splits_system_and_merges_user_side():
    blocks = [
        {"type": "thinking", "thinking": "", "signature": "s1"},
        {"type": "tool_use", "id": "t1", "name": "move", "input": {"direction": "east"}},
    ]
    msgs = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "start"},
        {"role": "assistant", "content": "", "tool_calls": [], PROVIDER_KEY: blocks},
        {"role": "tool", "tool_call_id": "t1", "content": "You go east."},
        {"role": "assistant", "content": "hmm"},  # no tool call, no provider blocks
        {"role": "user", "content": "Use one of the tools."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c9",
                    "type": "function",
                    "function": {"name": "move", "arguments": '{"direction":"w"}'},
                }
            ],
        },  # fmt: skip
        {"role": "tool", "tool_call_id": "c9", "content": "ok"},
        {"role": "user", "content": "extra"},
    ]
    system, out = to_anthropic(msgs)
    assert system == "rules"
    assert [m["role"] for m in out] == ["user", "assistant", "user", "assistant", "user",
                                        "assistant", "user"]  # fmt: skip
    assert out[1]["content"] == blocks  # replayed verbatim
    assert out[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "t1", "content": "You go east."}
    ]
    assert out[3]["content"] == [{"type": "text", "text": "hmm"}]
    assert out[5]["content"] == [
        {"type": "tool_use", "id": "c9", "name": "move", "input": {"direction": "w"}}
    ]
    assert [b["type"] for b in out[6]["content"]] == ["tool_result", "text"]  # merged user turn
    assert to_anthropic(msgs) == (system, out)  # deterministic


def test_request_body_for_haiku():
    m = AnthropicModel()
    body = m.request(
        [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], TOOLS, 2048
    )
    assert body["model"] == "claude-haiku-5-5"
    assert body["max_tokens"] == 16000  # a smaller per-call cap is raised: thinking counts
    assert body["thinking"]["type"] == "adaptive"
    assert body["thinking"]["block_binding"] == {"prefix_mismatch_behavior": "drop_block"}
    assert body["betas"] == [THINKING_BINDING_BETA]
    assert "fallbacks" not in body  # Claude Haiku has no server-side fallback
    assert not {"temperature", "top_p", "top_k", "seed"} & set(body)
    assert body["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert body["tools"][0]["name"] == "move" and "input_schema" in body["tools"][0]
    assert body["output_config"] == {"effort": "medium"}


def test_make_model_rejects_sampling_settings():
    assert isinstance(make_model({"kind": "anthropic", "effort": "low"}), AnthropicModel)
    with pytest.raises(ValueError, match="temperature"):
        make_model({"kind": "anthropic", "temperature": 0.7})


def _resp(content, stop="tool_use"):
    return {"id": "m", "model": "claude-haiku-5-5", "stop_reason": stop, "content": content,
            "usage": {"input_tokens": 3, "cache_read_input_tokens": 100,
                      "cache_creation_input_tokens": 20, "output_tokens": 7}}  # fmt: skip


def test_parse_response_cases():
    think = {"type": "thinking", "thinking": "go east", "signature": "x" * 50}
    use = {"type": "tool_use", "id": "t", "name": "move", "input": {"direction": "east"}}
    r = parse_response(_resp([think, {"type": "text", "text": "East."}, use]))
    assert [c.name for c in r.tool_calls] == ["move"] and r.tool_calls[0].arguments == {
        "direction": "east"
    }
    assert r.content == "East." and r.tokens_in == 123 and r.tokens_out == 7
    assert r.provider_content[0]["signature"] == "x" * 50  # kept for replay
    assert r.raw["content"][0]["signature"] == "<50 chars>"  # hidden in the log
    cut = parse_response(_resp([think, use], stop="max_tokens"))
    assert cut.tool_calls == [] and cut.parse_error
    assert [b["type"] for b in cut.provider_content] == ["thinking", "text"]
    assert cut.provider_content[-1]["text"] == EMPTY_TURN_TEXT
    refused = parse_response(_resp([], stop="refusal"))
    assert refused.tool_calls == [] and refused.provider_content == [
        {"type": "text", "text": EMPTY_TURN_TEXT}
    ]


class FakeClaude(AnthropicModel):
    """Builds the real request body each turn and answers with scripted blocks."""

    def __post_init__(self):
        self.name = "fake-claude"
        self.requests = []

    async def chat(self, messages, tools, *, seed=None, max_tokens=None, tool_choice="auto"):
        self.requests.append(copy.deepcopy(self.request(messages, tools, max_tokens, tool_choice)))
        n = len(self.requests)
        if tool_choice == "none":  # the end-of-game notes
            think = {"type": "thinking", "thinking": "", "signature": f"sig-{n}"}
            return parse_response(_resp([think, {"type": "text", "text": "Note."}], "end_turn"))
        think = {"type": "thinking", "thinking": f"step {n}", "signature": f"sig-{n}"}
        if n == 3:  # a turn with no tool call
            return parse_response(
                _resp([think, {"type": "text", "text": "Thinking aloud."}], "end_turn")
            )
        if n >= 26:
            use = {
                "type": "tool_use",
                "id": f"t{n}",
                "name": "finish",
                "input": {"message": "done"},
            }
        else:
            use = {
                "type": "tool_use",
                "id": f"t{n}",
                "name": "examine",
                "input": {"target": "ledger"},
            }
        return parse_response(_resp([think, use]))


def test_play_loop_keeps_claude_history_append_only():
    model = FakeClaude()
    lv = load_fixture("gauntlet")
    env_kwargs = {"max_steps_scale": 10.0}  # room for more than 20 turns
    r = asyncio.run(play_episode(SPEC, lv, model, "", seed=1, env_kwargs=env_kwargs))
    reqs = model.requests
    assert len(reqs) > 20  # past the 20-turn window the local model uses
    for prev, cur in zip(reqs, reqs[1:], strict=False):
        assert cur["system"] == prev["system"] and cur["tools"] == prev["tools"]
        assert cur["messages"][: len(prev["messages"])] == prev["messages"]  # only appended
    last = reqs[-1]["messages"]
    sigs = [b["signature"] for m in last if m["role"] == "assistant" for b in m["content"]
            if b["type"] == "thinking"]  # fmt: skip
    assert sigs == [f"sig-{i}" for i in range(1, len(reqs))]  # every block replayed, in order
    assert r.turns[2]["malformed"] == "no_tool_call"


def test_env_file_loader(tmp_path, monkeypatch):
    from skillgym.envfile import load_env_file

    p = tmp_path / ".env"
    p.write_text('# comment\nexport SKG_A="one"\nSKG_B=two\nSKG_C=three\nnot a line\n')
    monkeypatch.setenv("SKG_C", "kept")
    monkeypatch.delenv("SKG_A", raising=False)
    monkeypatch.delenv("SKG_B", raising=False)
    assert load_env_file(p) == ["SKG_A", "SKG_B"]
    assert os.environ["SKG_A"] == "one" and os.environ["SKG_C"] == "kept"
    assert load_env_file(tmp_path / "missing") == []
    json.dumps(load_env_file(p))  # names only, nothing secret returned
