"""Pluggable learning steps (PLAN 6.5). Game-agnostic.

| kind        | what the learner gets before a level                         |
|-------------|--------------------------------------------------------------|
| none        | nothing (floor)                                              |
| skill_file  | its own notes, updated after every episode by reflection     |
| transcripts | its most recent condensed episodes, cut to the char budget   |
| oracle      | fixed author-written notes stating the true rules (ceiling)  |
| placebo     | fixed length-matched irrelevant notes (prompt-length control)|
| lora        | reserved for the fine-tuning track                           |
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from skillgym.learner.agent import EpisodeResult, condensed_transcript
from skillgym.learner.llm import ChatModel, with_provider_content
from skillgym.learner.skills import SINGLE_NOTE, SkillStore, strip_line_numbers
from skillgym.paths import PROMPTS

REFLECT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Create or replace a note.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "short note name, e.g. tips"},
                    "content": {"type": "string", "description": "the full text of the note"},
                },
                "required": ["name", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_note",
            "description": "Delete a note.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "the note name"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "done",
            "description": "Finish updating your notes.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


SINGLE_DOC_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_notes",
            "description": "Replace your whole notes document.",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "the full new text of your notes"}
                },
                "required": ["content"],
            },
        },
    },
    REFLECT_TOOLS[2],  # done
]


EDIT_DOC_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add_note",
            "description": "Add text to the end of your notes.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string", "description": "the text to add"}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "replace_lines",
            "description": (
                "Replace lines first_line to last_line of your notes with new_text. "
                "An empty new_text removes those lines."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "first_line": {"type": "integer", "description": "first line to replace"},
                    "last_line": {"type": "integer", "description": "last line to replace"},
                    "new_text": {"type": "string", "description": "the replacement text"},
                },
                "required": ["first_line", "last_line", "new_text"],
            },
        },
    },
    REFLECT_TOOLS[2],  # done
]

NOTES_FORMATS = {
    # format: (reflection prompt, tools)
    "multi": ("learner_reflect.md", REFLECT_TOOLS),
    "single": ("learner_reflect_single.md", SINGLE_DOC_TOOLS),
    "edit": ("learner_reflect_edit.md", EDIT_DOC_TOOLS),
    "append": ("learner_reflect_append.md", [EDIT_DOC_TOOLS[0], REFLECT_TOOLS[2]]),
}


def cut_text(text: str, limit: int) -> str:
    """The longest start of `text` within `limit` that ends at a line or sentence end."""
    if len(text) <= limit:
        return text
    if limit < 20:
        return ""
    head = text[:limit]
    end = max(head.rfind("\n"), head.rfind(". ") + 1)
    return (head[:end] if end >= limit // 2 else head).rstrip()


@dataclass
class LearnerState:
    kind: str
    seed: int
    store: SkillStore | None = None
    recent: list[str] = field(default_factory=list)  # transcripts kind
    static_text: str = ""  # oracle / placebo


@dataclass
class ReflectionLog:
    messages: list[dict] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)
    rejections: int = 0
    unreadable: int = 0
    truncated: int = 0  # append: entries cut to the per-level budget
    n_model_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0


class LearningStep:
    kind = "base"

    def initial_state(self, seed: int) -> LearnerState:
        return LearnerState(kind=self.kind, seed=seed)

    def skills_text(self, state: LearnerState) -> str:
        return ""

    def snapshot(self, state: LearnerState, directory: Path) -> str | None:
        """Save what the learner currently carries; return its content hash."""
        return None

    async def update(
        self,
        state: LearnerState,
        result: EpisodeResult,
        feedback: str | None = None,
        *,
        seed: int | None = None,
    ) -> ReflectionLog | None:
        return None


class NoLearning(LearningStep):
    kind = "none"


class StaticNotes(LearningStep):
    """Fixed notes from a folder (oracle or placebo)."""

    def __init__(self, kind: str, directory: Path, max_files: int, max_total_chars: int):
        self.kind = kind
        self.directory = directory
        store = SkillStore.load(directory, max_files=10**6, max_total_chars=10**9)
        if not store.files:
            raise FileNotFoundError(f"no notes in {directory}")
        if len(store.files) > max_files or store.total_chars() > max_total_chars:
            raise ValueError(
                f"{kind} notes in {directory} exceed the caps "
                f"({len(store.files)} files, {store.total_chars()} chars)"
            )
        self._store = store

    def initial_state(self, seed: int) -> LearnerState:
        return LearnerState(kind=self.kind, seed=seed, static_text=self._store.render())

    def skills_text(self, state: LearnerState) -> str:
        return state.static_text

    def snapshot(self, state: LearnerState, directory: Path) -> str | None:
        return self._store.snapshot(directory)


class TranscriptsLearning(LearningStep):
    """Most recent condensed episodes, newest first, cut to the character budget."""

    kind = "transcripts"

    def __init__(self, max_total_chars: int):
        self.max_total_chars = max_total_chars

    def skills_text(self, state: LearnerState) -> str:
        out: list[str] = []
        used = 0
        for i, t in enumerate(state.recent):
            block = f"### Game {i + 1} (most recent first)\n{t}"
            if used + len(block) > self.max_total_chars:
                remaining = self.max_total_chars - used
                if remaining > 200:
                    out.append(block[: remaining - 4] + " ...")
                break
            out.append(block)
            used += len(block) + 2
        return "\n\n".join(out)

    def snapshot(self, state: LearnerState, directory: Path) -> str | None:
        directory.mkdir(parents=True, exist_ok=True)
        text = self.skills_text(state)
        (directory / "transcripts.md").write_text(text, encoding="utf-8")
        import hashlib

        return hashlib.sha256(text.encode()).hexdigest()[:16]

    async def update(self, state, result, feedback=None, *, seed=None):
        state.recent.insert(0, condensed_transcript(result))
        return None


class SkillFileLearning(LearningStep):
    """Notes the learner writes after each practice level (PLAN 6.5): at the end of
    the game conversation (review "in_game", the default) or in a separate
    reflection call over a condensed transcript (review "separate")."""

    kind = "skill_file"

    def __init__(
        self,
        model: ChatModel,
        max_files: int,
        max_total_chars: int,
        max_reflect_calls: int = 6,
        transcript_chars: int = 8000,
        max_tokens: int = 2048,
        notes_format: str = "append",
        max_edit_lines: int = 10,
        max_edit_chars: int = 500,
        max_entry_chars: int = 1000,
        review: str | None = None,  # default: "in_game" for append notes, else "separate"
        debrief_max_chars: int | None = 90000,
    ):
        if notes_format not in NOTES_FORMATS:
            raise ValueError(f"notes_format must be one of {sorted(NOTES_FORMATS)}")
        if review is None:
            review = "in_game" if notes_format == "append" else "separate"
        if review not in ("in_game", "separate"):
            raise ValueError("review must be 'in_game' or 'separate'")
        if review == "in_game" and notes_format != "append":
            raise ValueError("review 'in_game' writes append-only notes: use notes_format 'append'")
        # in_game: the notes are written at the end of the game conversation itself.
        # separate: a fresh conversation sees a condensed transcript (exp0-exp4).
        self.review = review
        self.debrief_max_chars = debrief_max_chars  # in_game, for models with a small context
        self.notes_format = notes_format
        self.max_edit_lines = max_edit_lines
        self.max_edit_chars = max_edit_chars
        self.max_entry_chars = max_entry_chars  # append: characters added per reflection
        self.model = model
        self.max_files = max_files
        self.max_total_chars = max_total_chars
        self.max_reflect_calls = max_reflect_calls
        self.transcript_chars = transcript_chars
        self.max_tokens = max_tokens

    def initial_state(self, seed: int) -> LearnerState:
        files = self.max_files if self.notes_format == "multi" else 1
        store = SkillStore(max_files=files, max_total_chars=self.max_total_chars)
        return LearnerState(kind=self.kind, seed=seed, store=store)

    def skills_text(self, state: LearnerState) -> str:
        assert state.store is not None
        return state.store.render()

    def snapshot(self, state: LearnerState, directory: Path) -> str | None:
        assert state.store is not None
        return state.store.snapshot(directory)

    async def update(self, state, result, feedback=None, *, seed=None):
        if self.review == "in_game":
            return await self._debrief(state, result, seed)
        store = state.store
        assert store is not None
        fmt = self.notes_format
        prompt_file, tools = NOTES_FORMATS[fmt]
        system = (
            (PROMPTS / prompt_file)
            .read_text(encoding="utf-8")
            .replace("{verdict_line}", result.outcome.verdict_line)
            .replace("{max_files}", str(self.max_files))
            .replace("{max_total_chars}", str(self.max_total_chars))
            .replace("{max_edit_lines}", str(self.max_edit_lines))
            .replace("{max_edit_chars}", str(self.max_edit_chars))
            .replace("{max_entry_chars}", str(self.max_entry_chars))
            .strip()
        )
        notes = store.listing()
        added = 0  # append: characters added in this reflection
        if fmt == "append" and store.total_chars():
            notes = f"{store.total_chars()} of {self.max_total_chars} characters used.\n\n{notes}"
        if fmt == "edit":
            notes = (
                f"{store.total_chars()} of {self.max_total_chars} characters used, "
                f"{store.n_lines(SINGLE_NOTE)} lines.\n{store.numbered(SINGLE_NOTE)}"
                if store.total_chars()
                else "(no notes yet)"
            )
        user = (
            f"## Your current notes\n\n{notes}\n\n"
            f"## What happened in this level\n\n"
            f"{condensed_transcript(result, self.transcript_chars)}"
        )
        if feedback:
            user += f"\n\n## Feedback\n\n{feedback}"
        log = ReflectionLog()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        rejections_before = store.rejections
        for i in range(self.max_reflect_calls):
            resp = await self.model.chat(
                messages,
                tools,
                seed=None if seed is None else seed * 100 + i,
                max_tokens=self.max_tokens,
            )
            log.n_model_calls += 1
            log.tokens_in += resp.tokens_in
            log.tokens_out += resp.tokens_out
            good = [c for c in resp.tool_calls if c.arguments is not None]
            bad = len(resp.tool_calls) - len(good) + (1 if resp.parse_error else 0)
            asst: dict[str, Any] = with_provider_content(
                {"role": "assistant", "content": resp.content or ""}, resp
            )
            if good:
                asst["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments_raw},
                    }
                    for c in good
                ]
            messages.append(asst)
            if not good and not bad:
                break
            finished = False
            for c in good:
                args = c.arguments or {}
                if c.name == "write_notes" and fmt == "single":
                    out = store.save(SINGLE_NOTE, str(args.get("content", "")))
                elif (
                    c.name in ("add_note", "replace_lines")
                    and fmt == "edit"
                    and (len(str(args.get("text", args.get("new_text", "")))) > self.max_edit_chars)
                ):
                    store.rejections += 1
                    out = (
                        f"Rejected: at most {self.max_edit_chars} characters of text per call. "
                        "Make smaller changes, one part at a time."
                    )
                elif c.name == "add_note" and fmt == "append":
                    text = strip_line_numbers(args.get("text", "")).strip()
                    left = self.max_entry_chars - added
                    cut = len(text) > left
                    if cut:
                        # The model cannot count characters, so keep the start, not nothing.
                        text = cut_text(text, left)
                        log.truncated += bool(text)
                    if not text:
                        store.rejections += 1
                        out = "Rejected: there is no room left after this level. Call done."
                    else:
                        out = store.append(SINGLE_NOTE, text)
                        if not out.startswith("Rejected"):
                            added += len(text)
                            if cut:
                                out += (
                                    f" Only the first {len(text)} characters were saved: you "
                                    f"can add at most {self.max_entry_chars} after each level, "
                                    "and the rest was cut."
                                )
                elif c.name == "add_note" and fmt == "edit":
                    out = store.append(SINGLE_NOTE, str(args.get("text", "")))
                elif c.name == "replace_lines" and fmt == "edit":
                    out = store.replace_lines(
                        SINGLE_NOTE,
                        args.get("first_line"),
                        args.get("last_line"),
                        str(args.get("new_text", "")),
                        max_lines=self.max_edit_lines,
                    )
                elif c.name == "save_note" and fmt == "multi":
                    out = store.save(str(args.get("name", "")), str(args.get("content", "")))
                elif c.name == "delete_note" and fmt == "multi":
                    out = store.delete(str(args.get("name", "")))
                elif c.name == "done":
                    out = "Done."
                    finished = True
                else:
                    out = f"Unknown tool '{c.name}'."
                log.calls.append(
                    {"tool": c.name, "args": args, "raw": c.arguments_raw, "result": out}
                )
                messages.append({"role": "tool", "tool_call_id": c.id, "content": out})
            if bad:
                note = "A tool call could not be read (invalid or cut-off arguments). " + (
                    "Keep each change short: replace a few lines at a time, and try again."
                    if fmt == "edit"
                    else "Keep notes short and try again."
                )
                raw_bad = [c.arguments_raw[:2000] for c in resp.tool_calls if c.arguments is None]
                log.calls.append(
                    {"tool": None, "args": {}, "raw": resp.parse_error or raw_bad, "result": note}
                )
                log.unreadable += bad
                messages.append({"role": "user", "content": note})
            if finished:
                break
        log.rejections = store.rejections - rejections_before
        log.messages = messages
        return log

    async def _debrief(self, state, result, seed):
        """Notes written at the end of the game conversation itself (review "in_game").

        The model sees the whole game as it played it (every state block and its own
        reasoning), then one more user message asks for the text to add. The game's
        tools stay in the request (Claude needs an unchanged prefix), but the model is
        asked to answer in text only. Models whose history may be edited get long games
        cut in the middle to fit `debrief_max_chars`; Claude always sees all of it.
        """
        store = state.store
        assert store is not None
        prompt = (
            (PROMPTS / "learner_debrief.md")
            .read_text(encoding="utf-8")
            .replace("{verdict_line}", result.outcome.verdict_line)
            .replace("{max_entry_chars}", str(self.max_entry_chars))
            .strip()
        )
        history = list(result.messages)
        omitted = 0
        if not getattr(self.model, "append_only_history", False):
            history, omitted = cut_middle_turns(history, self.debrief_max_chars)
        messages = history + [{"role": "user", "content": prompt}]
        log = ReflectionLog()
        resp = await self.model.chat(
            messages,
            result.tools,
            seed=None if seed is None else seed * 100,
            max_tokens=self.max_tokens,
            tool_choice="none",
        )
        log.n_model_calls = 1
        log.tokens_in, log.tokens_out = resp.tokens_in, resp.tokens_out
        messages.append(
            with_provider_content({"role": "assistant", "content": resp.content or ""}, resp)
        )
        text = strip_line_numbers(resp.content or "").strip()
        reply = text
        if len(text) > self.max_entry_chars:
            text = cut_text(text, self.max_entry_chars)
            log.truncated = int(bool(text))
        if resp.tool_calls:
            log.unreadable += len(resp.tool_calls)  # asked for text only
        out = store.append(SINGLE_NOTE, text) if text else "Nothing to add."
        if out.startswith("Rejected"):
            log.rejections = 1
        log.calls.append(
            {
                "tool": "reply",
                "args": {"text": reply},
                "raw": None,
                "result": out,
                "omitted_turns": omitted,
                "tool_calls_ignored": [c.name for c in resp.tool_calls],
            }
        )
        log.messages = messages
        return log


def cut_middle_turns(messages: list[dict], max_chars: int | None) -> tuple[list[dict], int]:
    """Keep the opening (system prompt and first observation) and the latest turns that
    fit in `max_chars`; say how many turns were left out. Returns (messages, omitted)."""

    def size(ms: list[dict]) -> int:
        return sum(len(str(m.get("content") or "")) + len(json.dumps(m.get("tool_calls") or []))
                   for m in ms)  # fmt: skip

    if max_chars is None or size(messages) <= max_chars:
        return messages, 0
    head, rest = messages[:2], messages[2:]
    turns: list[list[dict]] = []
    for m in rest:  # a turn starts with the assistant's move
        if m["role"] == "assistant" or not turns:
            turns.append([m])
        else:
            turns[-1].append(m)
    budget = max_chars - size(head) - 100
    kept: list[list[dict]] = []
    for t in reversed(turns):
        if size([m for k in kept for m in k]) + size(t) > budget:
            break
        kept.insert(0, t)
    omitted = len(turns) - len(kept)
    marker = {"role": "user", "content": f"[{omitted} earlier moves are not shown here.]"}
    return head + [marker] + [m for t in kept for m in t], omitted


class LoraLearning(LearningStep):
    kind = "lora"

    def initial_state(self, seed: int) -> LearnerState:
        raise NotImplementedError("the lora learning step belongs to the fine-tuning track")


def make_learning(cfg: dict[str, Any], model: ChatModel | None, game: str) -> LearningStep:
    from skillgym.paths import ROOT

    kind = cfg.get("kind", "none")
    max_files = int(cfg.get("max_files", 8))
    max_chars = int(cfg.get("max_total_chars", 6000))
    if kind == "none":
        return NoLearning()
    if kind == "skill_file":
        assert model is not None
        return SkillFileLearning(
            model,
            max_files,
            max_chars,
            max_reflect_calls=int(cfg.get("max_reflect_calls", 6)),
            transcript_chars=int(cfg.get("transcript_chars", 8000)),
            max_tokens=int(cfg.get("reflect_max_tokens", 2048)),
            max_edit_lines=int(cfg.get("max_edit_lines", 10)),
            max_edit_chars=int(cfg.get("max_edit_chars", 500)),
            notes_format=str(cfg.get("notes_format", "append")),
            max_entry_chars=int(cfg.get("max_entry_chars", 1000)),
            review=cfg.get("review"),
            debrief_max_chars=cfg.get("debrief_max_chars", 90000),
        )
    if kind == "transcripts":
        return TranscriptsLearning(max_chars)
    if kind in ("oracle", "placebo"):
        default = ROOT / ("skills_oracle" if kind == "oracle" else "placebo") / game
        return StaticNotes(kind, Path(cfg.get("dir", default)), max_files, max_chars)
    if kind == "lora":
        return LoraLearning()
    raise ValueError(f"unknown learning kind '{kind}'")


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
