"""Skill store: a capped folder of markdown notes per learner seed (PLAN 6.4)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

SINGLE_NOTE = "skills"  # the file name when notes are one document
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,39}$")
LINE_NUMBER_RE = re.compile(r"^\s*\d+\| ?", re.MULTILINE)


def strip_line_numbers(text: object) -> str:
    """Drop `12| ` prefixes the model may copy from the numbered view."""
    return LINE_NUMBER_RE.sub("", str(text))


def _norm_name(name: str) -> str:
    n = str(name).strip().lower()
    n = n[:-3] if n.endswith(".md") else n
    return re.sub(r"\s+", "_", n)


@dataclass
class SkillStore:
    max_files: int = 8
    max_total_chars: int = 6000
    files: dict[str, str] = field(default_factory=dict)
    rejections: int = 0

    def total_chars(self, files: dict[str, str] | None = None) -> int:
        return sum(len(v) for v in (files if files is not None else self.files).values())

    def save(self, name: str, content: str) -> str:
        n = _norm_name(name)
        if not NAME_RE.match(n):
            self.rejections += 1
            return "Rejected: note names use lowercase letters, digits, - and _ (max 40)."
        new = dict(self.files)
        new[n] = str(content).strip() + "\n"
        if len(new) > self.max_files:
            self.rejections += 1
            return f"Rejected: at most {self.max_files} notes. Delete or merge notes first."
        if self.total_chars(new) > self.max_total_chars:
            self.rejections += 1
            return (
                f"Rejected: notes would total {self.total_chars(new)} characters; the limit is "
                f"{self.max_total_chars}. Shorten or delete notes first."
            )
        self.files = new
        used, cap = self.total_chars(), self.max_total_chars
        return f"Saved note '{n}' ({len(new[n])} characters; {used} of {cap} used)."

    def _put(self, n: str, content: str, what: str) -> str:
        """Store edited content for note `n` if it fits under the cap."""
        new = dict(self.files)
        new[n] = content.strip() + "\n" if content.strip() else ""
        if self.total_chars(new) > self.max_total_chars:
            self.rejections += 1
            return (
                f"Rejected: your notes would be {self.total_chars(new)} characters; the limit is "
                f"{self.max_total_chars}. Use replace_lines to shorten or remove old lines first."
            )
        self.files = new
        return f"{what} ({self.total_chars()} of {self.max_total_chars} characters used)."

    def numbered(self, name: str) -> str:
        """The note with line numbers, as shown to the model in edit mode."""
        lines = self.files.get(_norm_name(name), "").rstrip("\n").splitlines()
        width = len(str(len(lines))) if lines else 1
        return "\n".join(f"{i:>{width}}| {line}" for i, line in enumerate(lines, 1))

    def n_lines(self, name: str) -> int:
        return len(self.files.get(_norm_name(name), "").rstrip("\n").splitlines())

    def append(self, name: str, text: str) -> str:
        """Add text to the end of a note (one-document edit mode)."""
        n = _norm_name(name)
        text = strip_line_numbers(text).strip()
        if not text:
            self.rejections += 1
            return "Rejected: there is no text to add."
        current = self.files.get(n, "").rstrip()
        out = self._put(n, f"{current}\n\n{text}" if current else text, "Added")
        return out if out.startswith("Rejected") else f"{out[:-2]}; {self.n_lines(n)} lines)."

    def replace_lines(
        self, name: str, first: object, last: object, new: str, max_lines: int | None = None
    ) -> str:
        """Replace lines first..last (1-based, inclusive); empty `new` removes them.

        `max_lines` caps how many existing lines one call may touch, so the model cannot
        rewrite the whole document in a single call.
        """
        n = _norm_name(name)
        lines = self.files.get(n, "").rstrip("\n").splitlines()
        try:
            a, b = int(first), int(last)  # type: ignore[call-overload]
        except (TypeError, ValueError):
            a, b = 0, 0
        if not lines or not 1 <= a <= b <= len(lines):
            self.rejections += 1
            return (
                f"Rejected: give first_line and last_line between 1 and {len(lines)}, "
                "with first_line no larger than last_line."
            )
        if max_lines is not None and b - a + 1 > max_lines:
            self.rejections += 1
            return (
                f"Rejected: you can change at most {max_lines} lines at a time "
                f"(you asked for {b - a + 1}). Make smaller changes, one part at a time."
            )
        new = strip_line_numbers(new)
        replacement = new.strip("\n").splitlines() if new.strip() else []
        what = f"{'Replaced' if replacement else 'Removed'} lines {a}-{b}"
        out = self._put(n, "\n".join(lines[: a - 1] + replacement + lines[b:]), what)
        if out.startswith("Rejected"):
            return out
        return f"{out}\nYour notes now (line numbers have changed):\n{self.numbered(n)}"

    def delete(self, name: str) -> str:
        n = _norm_name(name)
        if n not in self.files:
            return f"No note named '{n}'."
        del self.files[n]
        return f"Deleted note '{n}'."

    def render(self) -> str:
        if list(self.files) == [SINGLE_NOTE]:  # one document: no per-file heading
            return self.files[SINGLE_NOTE].strip()
        return "\n\n".join(f"### {n}\n{c.strip()}" for n, c in sorted(self.files.items()))

    def listing(self) -> str:
        if not self.files:
            return "(no notes yet)"
        return self.render()

    def content_hash(self) -> str:
        blob = json.dumps(self.files, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def snapshot(self, directory: Path) -> str:
        directory.mkdir(parents=True, exist_ok=True)
        for old in directory.glob("*.md"):
            old.unlink()
        for n, c in self.files.items():
            (directory / f"{n}.md").write_text(c, encoding="utf-8")
        return self.content_hash()

    @classmethod
    def load(cls, directory: Path, **caps) -> SkillStore:
        store = cls(**caps)
        for p in sorted(directory.glob("*.md")):
            store.files[_norm_name(p.stem)] = p.read_text(encoding="utf-8")
        return store
