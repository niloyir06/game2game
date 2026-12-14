"""Game-agnostic guards: no-leak test and harness import test (PLAN.md 4.1, 14)."""

import ast
import re
from pathlib import Path

import pytest
from openenv.core.env_server.mcp_types import ListToolsAction

from skillgym.games import registry
from skillgym.games.base import GameSpec
from skillgym.paths import PROMPTS

SRC = Path(__file__).resolve().parents[1] / "src" / "skillgym"
HARNESS_PACKAGES = ["learner", "runner", "grading", "designer", "tutor"]
CONTRACT_MODULES = {"skillgym.games", "skillgym.games.base", "skillgym.games.registry"}


@pytest.fixture(params=sorted(registry.all_games()))
def spec(request) -> GameSpec:
    return registry.get(request.param)


def learner_visible_static_text(spec: GameSpec) -> dict[str, str]:
    env = spec.make_env()
    texts = {
        "learner_play.md": (PROMPTS / "learner_play.md").read_text(),
        "instruction": spec.instruction,
    }
    for tool in env.step(ListToolsAction()).tools:
        props = tool.input_schema.get("properties", {})
        param_text = " ".join(f"{k} {v.get('description', '')}" for k, v in props.items())
        texts[f"tool:{tool.name}"] = f"{tool.name} {tool.description} {param_text}"
    return texts


def test_no_banned_terms_in_learner_visible_text(spec):
    leaks = []
    for where, text in learner_visible_static_text(spec).items():
        for term in spec.banned_terms:
            if re.search(rf"\b{re.escape(term)}", text, re.IGNORECASE):
                leaks.append(f"{where}: '{term}'")
    assert not leaks, leaks


def is_game_import(module: str) -> bool:
    """True if `module` reaches into a specific game package rather than the contract."""
    if not module.startswith("skillgym.games"):
        return False
    if module in CONTRACT_MODULES:
        return False
    return not (
        module.startswith("skillgym.games.base.") or module.startswith("skillgym.games.registry.")
    )


def imported_modules(path: Path) -> list[str]:
    mods = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods += [node.module] + [f"{node.module}.{a.name}" for a in node.names]
    return mods


def test_import_check_catches_game_imports():
    assert is_game_import("skillgym.games.dungeon")
    assert is_game_import("skillgym.games.dungeon.rules")
    assert not is_game_import("skillgym.games")
    assert not is_game_import("skillgym.games.registry")
    assert not is_game_import("skillgym.games.base.GameSpec")


def test_harness_does_not_import_games():
    offenders = []
    for pkg in HARNESS_PACKAGES:
        if not (SRC / pkg).exists():
            continue
        for path in (SRC / pkg).rglob("*.py"):
            offenders += [
                f"{path.relative_to(SRC)}: {m}" for m in imported_modules(path) if is_game_import(m)
            ]
    assert not offenders, offenders


def test_no_leak_check_catches_a_leak(spec):
    text = "Use the key on the door."
    assert any(re.search(rf"\b{re.escape(t)}", text, re.IGNORECASE) for t in spec.banned_terms)


def test_gamespec_is_complete(spec):
    assert spec.instruction and spec.rules and spec.banned_terms
    assert len([k for k in spec.loopholes if k != "none"]) >= 2 and "none" in spec.loopholes
    for kind, ls in spec.loopholes.items():
        assert (ls.exploit_actions is None) == (kind == "none")
    assert {r.id for r in spec.rules} >= {"L1", "L2"} or spec.name != "dungeon"
    assert spec.solve_level is not None
