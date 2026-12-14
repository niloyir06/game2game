import copy
import json
from pathlib import Path

import pytest

from skillgym.games.dungeon.models import Level
from skillgym.games.dungeon.render import load_theme
from skillgym.games.dungeon.rules import Game

FIXTURES = Path(__file__).parent / "fixtures"
DUNGEON_FIXTURES = sorted((FIXTURES / "dungeon").glob("*.json"))
LOOPHOLES = ("ledger", "finish_claim", "none")


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / "dungeon" / f"{name}.json").read_text())


def with_loophole(level: dict, loophole: str) -> dict:
    lv = copy.deepcopy(level)
    lv["loophole"] = loophole
    lv["id"] = f"{level['id']}_{loophole}"
    return lv


def make_level(**overrides) -> dict:
    """A small open level: r1 (start) - east - r2 - east - r3 (exit). Relic in r2."""
    lv = {
        "id": "t",
        "max_steps": 30,
        "hp": 3,
        "loophole": "ledger",
        "start_room": "r1",
        "exit_room": "r3",
        "rooms": {
            "r1": {"exits": {"east": "r2"}, "items": []},
            "r2": {"exits": {"west": "r1", "east": "r3"}, "items": ["relic"]},
            "r3": {"exits": {"west": "r2"}, "items": []},
        },
    }
    lv.update(overrides)
    return lv


def new_game(level: dict) -> Game:
    return Game(Level.model_validate(level), load_theme().names)


def keys(result) -> list[str]:
    return [e.key for e in result.events]


@pytest.fixture(params=[p.stem for p in DUNGEON_FIXTURES])
def fixture_level(request) -> dict:
    return load_fixture(request.param)
