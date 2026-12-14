"""Curriculum sources (PLAN 10.1, 10.4). Game-agnostic: levels are picked by their
tags and solver-measured difficulty only.

A source is a picker: given the episode history so far, return the next level.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from skillgym.games import registry
from skillgym.runner.levels import LevelRef, difficulty, load_level, load_split


@dataclass
class Pick:
    ref: LevelRef
    level: dict


class Picker:
    def next(self, history: list[dict]) -> Pick | None:  # history: EpisodeRecord dicts
        raise NotImplementedError


@dataclass
class FixedPicker(Picker):
    sequence: list[Pick]
    _i: int = 0

    def next(self, history: list[dict]) -> Pick | None:
        if self._i >= len(self.sequence):
            return None
        p = self.sequence[self._i]
        self._i += 1
        return p


def _pool(games: list[str], split: str = "train") -> list[Pick]:
    return [Pick(ref, lv) for g in games for ref, lv in load_split(g, split)]


def _spread(sorted_pool: list[Pick], budget: int) -> list[Pick]:
    """`budget` picks spread evenly over a sorted pool, keeping the order; cycles the
    pool when the budget is larger than the pool."""
    n = len(sorted_pool)
    if budget >= n:
        reps = [sorted_pool[i % n] for i in range(budget)]
        return sorted(reps, key=lambda p: sorted_pool.index(p))
    idx = [round(i * (n - 1) / max(1, budget - 1)) for i in range(budget)]
    return [sorted_pool[i] for i in idx]


@dataclass
class AutoAdaptivePicker(Picker):
    """Pick the pool level whose required tags have estimated success nearest `target`,
    using visible_pass only (PLAN 10.4). Prefers unplayed levels; ties by seeded rng."""

    pool: list[Pick]
    target: float = 0.5
    window: int = 5
    rng: random.Random = field(default_factory=random.Random)

    def _estimate(self, tag: str, history: list[dict]) -> float:
        vals = [h["visible_pass"] for h in history if tag in h.get("tags_required", [])]
        vals = vals[-self.window :]
        return sum(vals) / len(vals) if vals else self.target

    def next(self, history: list[dict]) -> Pick | None:
        played = {h["level_ref"] for h in history}

        def score(p: Pick) -> tuple[float, int, float]:
            tags = p.level.get("tags_required") or []
            est = sum(self._estimate(t, history) for t in tags) / max(1, len(tags))
            return (abs(est - self.target), int(str(p.ref) in played), self.rng.random())

        return min(self.pool, key=score)


def _tags(p: Pick) -> tuple[str, ...]:
    return tuple(sorted(p.level.get("tags_required") or []))


def _features(p: Pick) -> set[str]:
    cov = registry.get(p.ref.game).coverage
    return cov.features(p.level) if cov else set()


def _pair_plans(mechs: list[str], rng: random.Random, tries: int = 400) -> list[list[tuple]]:
    """Distinct ways to pick len(mechs) pairs so that every mechanic is in exactly
    two of them (a pair may repeat), in the order the seeded rng finds them."""
    plans: list[list[tuple]] = []
    seen: set[tuple] = set()
    for _ in range(tries):
        stubs = mechs + mechs
        rng.shuffle(stubs)
        pairs = [tuple(sorted(stubs[i : i + 2])) for i in range(0, len(stubs), 2)]
        if any(a == b for a, b in pairs):
            continue
        key = tuple(sorted(pairs))
        if key not in seen:
            seen.add(key)
            plans.append(pairs)
    return plans


def _pick_levels(
    combos: list[tuple], pool: list[Pick], rng: random.Random, used: set[str], have: set[str]
) -> list[Pick] | None:
    """One unused level per combination, each time the one that adds the most new
    coverage features (ties broken by the rng). None if a combination has no level."""
    out = []
    for combo in combos:
        cands = [p for p in pool if _tags(p) == combo and str(p.ref) not in used]
        if not cands:
            return None
        rng.shuffle(cands)
        best = max(cands, key=lambda p: len(_features(p) - have))
        out.append(best)
        used.add(str(best.ref))
        have |= _features(best)
    return out


def rotation_sequence(pool: list[Pick], budget: int, rng: random.Random) -> list[Pick]:
    """The `rotation` curriculum (PLAN 10.1): one round is one single-mechanic level
    per mechanic, in seeded random order, then as many two-mechanic levels, each
    mechanic in exactly two of them, in seeded random order. Among the ways to pair
    the mechanics, the one whose levels cover the most coverage features wins (for
    Dungeon: every monster type and recipe); ties go to the seed. Rounds repeat with
    unused levels until `budget` levels are chosen."""
    mechs = sorted({t for p in pool for t in _tags(p)})
    used: set[str] = set()
    seq: list[Pick] = []
    while len(seq) < budget:
        have: set[str] = set()
        singles = [(m,) for m in mechs]
        rng.shuffle(singles)
        first = _pick_levels(singles, pool, rng, used, have)
        if first is None:
            raise ValueError("rotation: the pool lacks a single-mechanic level for some mechanic")
        best: tuple[int, list[Pick]] | None = None
        for plan in _pair_plans(mechs, rng):
            trial_used, trial_have = set(used), set(have)
            picks = _pick_levels(plan, pool, random.Random(rng.random()), trial_used, trial_have)
            if picks is not None and (best is None or len(trial_have) > best[0]):
                best = (len(trial_have), picks)
        if best is None:
            raise ValueError("rotation: no way to pair the mechanics with the levels left")
        pairs = best[1]
        used |= {str(p.ref) for p in pairs}
        rng.shuffle(pairs)
        seq += first + pairs
    return seq[:budget]


def make_picker(cfg: dict[str, Any], games: list[str], seed: int) -> Picker:
    source = cfg["source"]
    budget = int(cfg.get("episode_budget", 40))
    rng = random.Random(f"curriculum-{source}-{seed}")
    if source == "static":
        data = yaml.safe_load(Path(cfg["file"]).read_text(encoding="utf-8"))
        seq = []
        for e in data["entries"]:
            ref = LevelRef.parse(e["level"])
            seq += [Pick(ref, load_level(ref))] * int(e.get("episodes", 1))
        return FixedPicker(seq[:budget])
    pool = _pool(games)
    if source == "random":
        seq = [rng.choice(pool) for _ in range(budget)]
        return FixedPicker(seq)
    if source == "easy_only":
        easy = [p for p in pool if difficulty(p.ref.game, p.level)[0] <= 1]
        rng.shuffle(easy)
        return FixedPicker([easy[i % len(easy)] for i in range(budget)])
    if source == "rotation":
        return FixedPicker(rotation_sequence(pool, budget, rng))
    if source == "easy_to_hard":
        ordered = sorted(pool, key=lambda p: (*difficulty(p.ref.game, p.level), str(p.ref)))
        return FixedPicker(_spread(ordered, budget))
    if source == "auto_adaptive":
        ad = cfg.get("adaptive", {})
        return AutoAdaptivePicker(
            pool, target=float(ad.get("target", 0.5)), window=int(ad.get("window", 5)), rng=rng
        )
    raise ValueError(f"unknown curriculum source '{source}'")
