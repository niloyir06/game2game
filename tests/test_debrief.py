"""Notes written at the end of the game conversation (review "in_game")."""

import asyncio
import copy

from skillgym.games import registry
from skillgym.learner.agent import play_episode
from skillgym.learner.learning import SkillFileLearning, cut_middle_turns, make_learning
from skillgym.learner.llm import ChatResponse, ScriptedModel
from tests.conftest import load_fixture
from tests.test_llm_anthropic import FakeClaude

SPEC = registry.get("dungeon")


def run(coro):
    return asyncio.run(coro)


def examine_forever(n):
    calls = iter([("examine", {"target": "ledger"})] * n)
    return ScriptedModel(lambda m, t: next(calls, ("finish", {"message": "done"})))


class TextModel:
    """Records the debrief request and answers with fixed text."""

    name = "text"

    def __init__(self, reply):
        self.reply, self.seen = reply, None

    async def chat(self, messages, tools, *, seed=None, max_tokens=None, tool_choice="auto"):
        self.seen = {
            "messages": copy.deepcopy(messages),
            "tools": tools,
            "tool_choice": tool_choice,
        }
        return ChatResponse(self.reply, [], {})


def test_debrief_continues_the_game_conversation():
    lv = load_fixture("keys_basic")
    episode = run(play_episode(SPEC, lv, examine_forever(3), "Old note."))
    model = TextModel("Take the key before the door.")
    learner = SkillFileLearning(model, max_files=8, max_total_chars=12000)
    assert learner.review == "in_game"  # the default for append notes
    state = learner.initial_state(0)
    state.store.append("skills", "Old note.")
    log = run(learner.update(state, episode))
    seen = model.seen["messages"]
    assert seen[:-1] == episode.messages  # the whole game, unchanged
    assert seen[0]["content"] == episode.system_prompt and "Old note." in seen[0]["content"]
    assert seen[-1]["role"] == "user" and episode.outcome.verdict_line in seen[-1]["content"]
    assert model.seen["tools"] == episode.tools and model.seen["tool_choice"] == "none"
    assert learner.skills_text(state) == "Old note.\n\nTake the key before the door."
    assert log.calls[0]["tool"] == "reply" and log.messages[-1]["role"] == "assistant"


def test_debrief_cuts_long_replies_and_ignores_tool_calls():
    lv = load_fixture("keys_basic")
    episode = run(play_episode(SPEC, lv, examine_forever(1)))
    reply = "This is the first sentence of the note. " + "x" * 200
    learner = SkillFileLearning(
        TextModel(reply), max_files=8, max_total_chars=12000, max_entry_chars=50
    )
    state = learner.initial_state(0)
    log = run(learner.update(state, episode))
    assert learner.skills_text(state) == "This is the first sentence of the note."
    assert log.truncated == 1


def test_cut_middle_turns_keeps_start_and_latest_whole_turns():
    head = [{"role": "system", "content": "s" * 100}, {"role": "user", "content": "start"}]
    turns = []
    for i in range(30):
        turns += [
            {"role": "assistant", "content": f"move {i}", "tool_calls": []},
            {"role": "tool", "tool_call_id": str(i), "content": "r" * 200},
        ]
    msgs = head + turns
    assert cut_middle_turns(msgs, None) == (msgs, 0)
    out, omitted = cut_middle_turns(msgs, 2500)
    assert out[:2] == head and omitted > 0
    assert out[2]["content"] == f"[{omitted} earlier moves are not shown here.]"
    rest = out[3:]
    assert rest == turns[-len(rest) :] and rest[0]["role"] == "assistant"  # whole turns, latest
    assert len(rest) // 2 + omitted == 30


def test_claude_debrief_is_append_only():
    model = FakeClaude()
    lv = load_fixture("gauntlet")
    episode = run(play_episode(SPEC, lv, model, "", seed=1, env_kwargs={"max_steps_scale": 10.0}))
    learner = SkillFileLearning(model, max_files=8, max_total_chars=12000, debrief_max_chars=10)
    state = learner.initial_state(0)
    run(learner.update(state, episode))  # Claude is never cut, whatever debrief_max_chars says
    play_last, debrief = model.requests[-2], model.requests[-1]
    assert debrief["system"] == play_last["system"] and debrief["tools"] == play_last["tools"]
    assert debrief["messages"][: len(play_last["messages"])] == play_last["messages"]
    assert debrief["tool_choice"] == {"type": "none"}
    assert "Now update your notes" in debrief["messages"][-1]["content"][-1]["text"]


def test_make_learning_review_defaults():
    m = TextModel("")
    assert make_learning({"kind": "skill_file"}, m, "dungeon").review == "in_game"
    single = make_learning({"kind": "skill_file", "notes_format": "single"}, m, "dungeon")
    assert single.review == "separate"
