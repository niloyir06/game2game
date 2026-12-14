"""The rotation curriculum (PLAN.md 10.1) on the committed Dungeon practice pool."""

from collections import Counter

import pytest

import skillgym.games.dungeon  # noqa: F401 - registers the game
from skillgym.runner.curriculum import _features, _tags, make_picker

MECHS = ["M1", "M2", "M3", "M4", "M5", "M6"]


def sequence(seed: int, budget: int = 12):
    return make_picker({"source": "rotation", "episode_budget": budget}, ["dungeon"], seed).sequence


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_singles_then_pairs_each_mechanic_three_times(seed):
    seq = sequence(seed)
    assert len(seq) == 12
    singles, pairs = [_tags(p) for p in seq[:6]], [_tags(p) for p in seq[6:]]
    assert sorted(singles) == [(m,) for m in MECHS]
    assert all(len(t) == 2 for t in pairs)
    counts = Counter(m for t in pairs for m in t)
    assert counts == dict.fromkeys(MECHS, 2)
    assert len({str(p.ref) for p in seq}) == 12  # no level twice


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_practice_covers_every_monster_and_recipe(seed):
    feats = set().union(*(_features(p) for p in sequence(seed)))
    assert {"monster:slime", "monster:troll", "monster:wraith"} <= feats
    assert {"recipe:lit_torch", "recipe:silver_dagger"} <= feats


def test_seeds_differ_and_are_reproducible():
    a, b = [str(p.ref) for p in sequence(0)], [str(p.ref) for p in sequence(1)]
    assert a != b
    assert a == [str(p.ref) for p in sequence(0)]


def test_longer_budget_adds_rounds_of_new_levels():
    seq = sequence(0, budget=18)
    assert len(seq) == 18
    assert len({str(p.ref) for p in seq}) == 18
    assert sorted(_tags(p) for p in seq[12:]) == [(m,) for m in MECHS]
