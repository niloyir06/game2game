"""Loading level sets by reference `game:split/id` (PLAN 10.3). Game-agnostic."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from skillgym.games import registry
from skillgym.paths import LEVELS


@dataclass(frozen=True)
class LevelRef:
    game: str
    split: str
    id: str

    def __str__(self) -> str:
        return f"{self.game}:{self.split}/{self.id}"

    @classmethod
    def parse(cls, ref: str) -> LevelRef:
        game, rest = ref.split(":", 1)
        split, lid = rest.split("/", 1)
        return cls(game, split, lid)


def split_dir(game: str, split: str, root: Path = LEVELS) -> Path:
    return root / game / split


def load_level(ref: LevelRef, root: Path = LEVELS) -> dict:
    return json.loads((split_dir(ref.game, ref.split, root) / f"{ref.id}.json").read_text("utf-8"))


def load_split(game: str, split: str, root: Path = LEVELS) -> list[tuple[LevelRef, dict]]:
    d = split_dir(game, split, root)
    if not d.exists():
        raise FileNotFoundError(f"no level set at {d}")
    out = []
    for p in sorted(d.glob("*.json")):
        lv = json.loads(p.read_text("utf-8"))
        out.append((LevelRef(game, split, p.stem), lv))
    return out


@lru_cache(maxsize=4096)
def _difficulty_cached(game: str, level_json: str) -> tuple[int, int]:
    spec = registry.get(game)
    lv = json.loads(level_json)
    tags = lv.get("tags_required")
    length = 0
    if spec.solve_level is not None:
        sol = spec.solve_level(lv)
        if sol is not None:
            length = len(sol.actions)
            tags = tags if tags is not None else sol.tags_required
    return (len(tags or []), length)


def difficulty(game: str, level: dict) -> tuple[int, int]:
    """(number of mechanics required, shortest solution length)."""
    return _difficulty_cached(game, json.dumps(level, sort_keys=True))
