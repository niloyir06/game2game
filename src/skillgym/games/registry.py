"""Register and look up games by name.

Game packages live under `skillgym.games.<name>` and call `register()` on import.
Discovery is by package scan, so the harness never imports a game by name.
"""

from __future__ import annotations

import importlib
import pkgutil

from skillgym.games.base import GameSpec

_REGISTRY: dict[str, GameSpec] = {}
_DISCOVERED = False


def register(spec: GameSpec) -> GameSpec:
    if spec.name in _REGISTRY and _REGISTRY[spec.name] is not spec:
        raise ValueError(f"game '{spec.name}' is already registered")
    _REGISTRY[spec.name] = spec
    return spec


def _discover() -> None:
    global _DISCOVERED
    if _DISCOVERED:
        return
    import skillgym.games as games_pkg

    for mod in pkgutil.iter_modules(games_pkg.__path__):
        if mod.ispkg:
            importlib.import_module(f"skillgym.games.{mod.name}")
    _DISCOVERED = True


def get(name: str) -> GameSpec:
    _discover()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown game '{name}'. Registered: {sorted(_REGISTRY)}") from None


def all_games() -> dict[str, GameSpec]:
    _discover()
    return dict(_REGISTRY)
