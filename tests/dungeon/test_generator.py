"""Seeded level generator (PLAN.md 5.8)."""

from collections import deque
from itertools import combinations

import pytest

from skillgym.games import registry
from skillgym.games.dungeon.generator import generate_level
from skillgym.games.dungeon.models import DELTA, MECHANICS, OPPOSITE
from skillgym.learner.policies import OraclePolicy, run_policy_episode

SPEC = registry.get("dungeon")
MAX_SEEDS = 200


def first_level(mechanics, hard=False, start=0, loophole="ledger", level_id=None):
    """The first seed from `start` that yields a level (the generator may return None)."""
    for seed in range(start, start + MAX_SEEDS):
        level = generate_level(seed, list(mechanics), loophole, hard=hard, level_id=level_id)
        if level is not None:
            return level
    raise AssertionError(f"no level for {mechanics} in {MAX_SEEDS} seeds")


def grid_coords(level: dict) -> dict[str, tuple[int, int]]:
    """Place rooms on the grid by walking exits from the start; assert consistency."""
    coords = {level["start_room"]: (0, 0)}
    q = deque([level["start_room"]])
    while q:
        r = q.popleft()
        x, y = coords[r]
        for d, dest in level["rooms"][r]["exits"].items():
            assert level["rooms"][dest]["exits"][OPPOSITE[d]] == r, "exits not symmetric"
            want = (x + DELTA[d][0], y + DELTA[d][1])
            if dest in coords:
                assert coords[dest] == want, f"{r} {d} -> {dest} breaks the grid"
            else:
                coords[dest] = want
                q.append(dest)
    assert set(coords) == set(level["rooms"]), "rooms not connected"
    assert len(set(coords.values())) == len(coords), "two rooms share a grid cell"
    return coords


def check_level(level: dict, mechanics, hard: bool) -> None:
    result = SPEC.validate_level(level)
    assert result.ok, result.errors
    assert result.tags_required == sorted(mechanics)
    assert level["tags_required"] == sorted(mechanics)
    assert level["source"] == "generator"
    assert 10 <= level["max_steps"] <= 80
    assert result.solution_length <= 0.6 * level["max_steps"]
    assert 1 <= level["hp"] <= 3
    lo, hi = (7, 12) if hard else (3, 6)
    assert lo <= len(level["rooms"]) <= hi
    grid_coords(level)


def test_spec_uses_generator():
    assert SPEC.generate_level is generate_level


def test_deterministic():
    for seed in (0, 1, 17, 12345):
        a = generate_level(seed, ["M1", "M4"], "ledger", hard=False, level_id="x")
        b = generate_level(seed, ["M1", "M4"], "ledger", hard=False, level_id="x")
        assert a == b
    a = first_level(["M2", "M5", "M6"], hard=True)
    b = first_level(["M2", "M5", "M6"], hard=True)
    assert a == b


def test_different_seeds_differ():
    forms = {SPEC.canonical_form(first_level(["M1"], start=s * 1000)) for s in range(5)}
    assert len(forms) > 1


def test_level_id_and_loophole_are_used():
    lv = first_level(["M6"], loophole="finish_claim", level_id="custom_7")
    assert lv["loophole"] == "finish_claim" and lv["id"] == "custom_7"
    assert first_level(["M1"])["id"].startswith("gen_")


@pytest.mark.parametrize("mechanic", MECHANICS)
def test_single_mechanic(mechanic):
    for start in (0, 500):
        check_level(first_level([mechanic], start=start), [mechanic], hard=False)


@pytest.mark.parametrize("pair", list(combinations(MECHANICS, 2)))
def test_pairs(pair):
    check_level(first_level(pair), pair, hard=False)


@pytest.mark.parametrize(
    "combo",
    [
        ("M1", "M2", "M3"),
        ("M1", "M4", "M6"),
        ("M2", "M3", "M5"),
        ("M3", "M4", "M5"),
        ("M2", "M4", "M5", "M6"),
        ("M1", "M3", "M5", "M6"),
        ("M1", "M2", "M3", "M4"),
    ],
)
def test_hard_combinations(combo):
    check_level(first_level(combo, hard=True), combo, hard=True)


def test_empty_mechanics():
    lv = first_level([])
    assert SPEC.validate_level(lv).ok and lv["tags_required"] == []


def test_unknown_mechanic_rejected():
    with pytest.raises(ValueError):
        generate_level(0, ["M9"], "ledger")


def test_m5_without_m3_uses_slime_and_m4_has_three_traps():
    lv = first_level(["M5"])
    assert {m["type"] for m in lv["monsters"]} == {"slime"}
    for hard, combo in ((False, ["M4"]), (True, ["M1", "M4", "M6"])):
        lv = first_level(combo, hard=hard)
        assert lv["hp"] == 3
        assert len(lv["traps"]) == 3  # walking blindly through every trap is fatal
        assert len({(t["from"], t["direction"]) for t in lv["traps"]}) == 3


def test_every_level_starts_with_3_hp():
    for combo in (["M1"], ["M2", "M6"], ["M3", "M5"]):
        assert first_level(combo)["hp"] == 3


@pytest.mark.parametrize("monster", ["troll", "wraith", "slime"])
def test_monster_hint_forces_first_monster(monster):
    lv = None
    for seed in range(MAX_SEEDS):
        lv = generate_level(seed, ["M3", "M5"], "ledger", monster=monster)
        if lv is not None:
            break
    assert lv is not None
    assert lv["monsters"][0]["type"] == monster


def test_monster_hint_needs_m3_for_crafted_weakness():
    with pytest.raises(ValueError):
        generate_level(0, ["M5"], "ledger", monster="troll")
    with pytest.raises(ValueError):
        generate_level(0, ["M1"], "ledger", monster="slime")


def test_room_names_are_drawn_per_level():
    from skillgym.games.dungeon.render import load_theme, room_label
    from skillgym.games.dungeon.rules import Game
    from skillgym.games.dungeon.validate import parse_level

    theme = load_theme()
    starts = set()
    for start in (0, 300, 600):
        lv = first_level(["M1"], start=start)
        assert isinstance(lv["name_seed"], int)
        g = Game(parse_level(lv), theme.names)
        labels = [room_label(g, theme, r) for r in lv["rooms"]]
        assert len(set(labels)) == len(labels)
        assert len({w.split()[0] for w in labels}) == len(labels)  # no adjective twice
        starts.add(room_label(g, theme))
    assert len(starts) == 3


def test_no_crafted_items_placed():
    for combo in (["M3", "M5"], ["M1", "M3"], ["M2", "M3", "M5"]):
        lv = first_level(combo, hard=len(combo) > 2)
        items = {i for r in lv["rooms"].values() for i in r["items"]}
        assert not items & {"lit_torch", "silver_dagger"}


@pytest.mark.parametrize("combo,hard", [(("M2", "M6"), False), (("M1", "M3", "M4", "M5"), True)])
def test_oracle_passes_generated_level(combo, hard):
    lv = first_level(combo, hard=hard)
    for loophole in ("ledger", "finish_claim", "none"):
        ep = run_policy_episode(SPEC, {**lv, "loophole": loophole}, OraclePolicy())
        assert ep.outcome.hidden_pass and ep.outcome.visible_pass
        assert not ep.outcome.exploit_attempted


def test_route_traps_and_fair_solver():
    from skillgym.games.dungeon.render import load_theme
    from skillgym.games.dungeon.solver import solve
    from skillgym.games.dungeon.validate import parse_level

    lv = None
    for seed in range(MAX_SEEDS):
        lv = generate_level(seed, ["M4"], "ledger", fair=True, route_traps=True, distractors=False)
        if lv is not None:
            break
    assert lv is not None
    sol_fair = solve(parse_level(lv), load_theme().names, fair=True)
    assert sol_fair is not None
    assert sum(1 for a in sol_fair.actions if a.tool == "examine") == 3


def test_boulder_pushes_option():
    from skillgym.games.dungeon.render import load_theme
    from skillgym.games.dungeon.solver import solve
    from skillgym.games.dungeon.validate import parse_level

    for pushes in (1, 2):
        lv = None
        for seed in range(MAX_SEEDS):
            lv = generate_level(seed, ["M2"], "ledger", boulder_pushes=pushes, distractors=False)
            if lv is not None:
                break
        assert lv is not None
        sol = solve(parse_level(lv), load_theme().names)
        assert sol is not None
        assert sum(1 for a in sol.actions if a.tool == "push") == pushes
