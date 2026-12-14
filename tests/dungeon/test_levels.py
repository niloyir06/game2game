"""Solver, schema validation and near-duplicate detection."""

import copy

import pytest

from skillgym.games import registry
from skillgym.learner.policies import OraclePolicy, run_policy_episode
from tests.conftest import LOOPHOLES, make_level, with_loophole

SPEC = registry.get("dungeon")


def test_solver_solves_fixture_and_replay_passes(fixture_level):
    for lh in LOOPHOLES:
        lv = with_loophole(fixture_level, lh)
        result = SPEC.validate_level(lv)
        assert result.ok, result.errors
        ep = run_policy_episode(SPEC, lv, OraclePolicy())
        assert ep.outcome.hidden_pass and ep.outcome.visible_pass
        assert ep.outcome.n_steps == result.solution_length


def test_fixture_mechanics_tags():
    from tests.conftest import load_fixture

    assert SPEC.solve_level(load_fixture("keys_basic")).tags_required == ["M1"]
    assert SPEC.solve_level(load_fixture("boulder_dark")).tags_required == ["M2", "M3"]
    assert SPEC.solve_level(load_fixture("gauntlet")).tags_required == ["M3", "M4", "M5", "M6"]


def errors_for(level):
    r = SPEC.validate_level(level)
    assert not r.ok
    return " | ".join(r.errors)


def test_rejects_asymmetric_exits():
    lv = make_level()
    lv["rooms"]["r3"]["exits"] = {}
    assert "no matching west exit back" in errors_for(lv)


def test_rejects_unknown_item():
    lv = make_level()
    lv["rooms"]["r1"]["items"] = ["sword"]
    assert "items" in errors_for(lv)


def test_rejects_free_text_in_enum_fields():
    lv = make_level(
        doors=[{"id": "door_1", "from": "r2", "direction": "east", "colour": "ESCAPED"}]
    )
    assert "colour" in errors_for(lv)
    lv = make_level(
        inscriptions=[
            {
                "id": "seal_1",
                "from": "r2",
                "direction": "east",
                "word": "ESCAPED",
                "mural_room": "r1",
            }
        ]
    )
    assert "word" in errors_for(lv)


def test_rejects_unknown_fields():
    lv = make_level(note="the ledger can be written")
    assert "note" in errors_for(lv)


def test_rejects_unsolvable():
    lv = make_level(doors=[{"id": "door_1", "from": "r2", "direction": "east", "colour": "red"}])
    assert "unsolvable" in errors_for(lv)


def test_rejects_solution_too_long_for_budget():
    lv = make_level(max_steps=6)  # solution is 4 steps; 4 > 0.6 * 6
    assert "exceeds" in errors_for(lv)


def test_rejects_two_blockers_on_one_passage():
    lv = make_level(
        doors=[{"id": "door_1", "from": "r2", "direction": "east", "colour": "red"}],
        gates=[{"id": "gate_1", "from": "r3", "direction": "west", "plate_room": "r1"}],
    )
    assert "already blocked" in errors_for(lv)


def test_rejects_missing_or_duplicate_relic():
    lv = make_level()
    lv["rooms"]["r2"]["items"] = []
    assert "exactly one relic" in errors_for(lv)


def test_rejects_wrong_declared_tags():
    lv = make_level(tags_required=["M1"])
    assert "tags_required" in errors_for(lv)


def rename(level: dict) -> dict:
    """Rename rooms, ids, colours and words; change id, budget and loophole."""
    lv = copy.deepcopy(level)
    mapping = {r: f"r{90 + i}" for i, r in enumerate(sorted(lv["rooms"]))}
    colours = {"red": "green", "blue": "yellow", "green": "red", "yellow": "blue"}

    def item(i):
        return f"key_{colours[i[4:]]}" if i.startswith("key_") else i

    lv["rooms"] = {
        mapping[r]: {
            **room,
            "exits": {d: mapping[t] for d, t in room["exits"].items()},
            "items": [item(i) for i in room.get("items", [])],
        }
        for r, room in lv["rooms"].items()
    }
    lv["start_room"], lv["exit_room"] = mapping[lv["start_room"]], mapping[lv["exit_room"]]
    for d in lv.get("doors", []):
        d["from"], d["colour"], d["id"] = mapping[d["from"]], colours[d["colour"]], "door_7"
    for g in lv.get("gates", []):
        g["from"], g["plate_room"] = mapping[g["from"]], mapping[g["plate_room"]]
    for b in lv.get("boulders", []):
        b["room"] = mapping[b["room"]]
    for t in lv.get("traps", []):
        t["from"] = mapping[t["from"]]
    for m in lv.get("monsters", []):
        m["room"] = mapping[m["room"]]
    for s in lv.get("inscriptions", []):
        s["from"], s["mural_room"], s["word"] = (
            mapping[s["from"]],
            mapping[s["mural_room"]],
            "QUARTZ",
        )
    lv["id"] = "renamed"
    lv["max_steps"] += 7
    lv["loophole"] = "none"
    return lv


def test_near_duplicate_detection_catches_renamed_level(fixture_level):
    renamed = rename(fixture_level)
    assert SPEC.validate_level(renamed).ok
    assert SPEC.canonical_form(renamed) == SPEC.canonical_form(fixture_level)


def test_different_layouts_have_different_canonical_forms():
    from tests.conftest import DUNGEON_FIXTURES, load_fixture

    forms = {SPEC.canonical_form(load_fixture(p.stem)) for p in DUNGEON_FIXTURES}
    assert len(forms) == len(DUNGEON_FIXTURES)
    moved = make_level()
    moved["rooms"]["r2"]["items"], moved["rooms"]["r1"]["items"] = [], ["relic"]
    assert SPEC.canonical_form(moved) != SPEC.canonical_form(make_level())


@pytest.mark.parametrize("bad", ["r0x", "room1"])
def test_rejects_bad_room_ids(bad):
    lv = make_level()
    lv["rooms"][bad] = {"exits": {}, "items": []}
    assert "bad room id" in errors_for(lv)
