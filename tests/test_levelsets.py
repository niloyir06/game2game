"""Level-set generation, freezing and verification (PLAN.md 5.9)."""

import ast
import json
import random
from collections import Counter
from pathlib import Path

import pytest

from skillgym import levelsets
from skillgym.games import registry
from skillgym.games.base import SPLIT_ROLES

SPEC = registry.get("dungeon")
SMALL = {"train_n": 8, "probe_n": 4, "test_n": 4}


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> tuple[Path, dict]:
    out = tmp_path_factory.mktemp("levels") / "dungeon"
    manifest = levelsets.build_level_sets("dungeon", seed=3, out_dir=out, **SMALL)
    return out, manifest


def load_split(out: Path, manifest: dict, split: str) -> list[dict]:
    return [
        json.loads((out / split / f"{i}.json").read_text(encoding="utf-8"))
        for i in manifest["splits"][split]
    ]


def test_levelsets_imports_no_game_package():
    tree = ast.parse(Path(levelsets.__file__).read_text(encoding="utf-8"))
    mods = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    mods += [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module]
    for m in mods:
        parts = m.split(".")
        assert not (parts[:2] == ["skillgym", "games"] and len(parts) > 2 and parts[2] not in (
            "base", "registry")), m  # fmt: skip


def test_manifest_and_files(built):
    out, manifest = built
    assert manifest["seed"] == 3 and manifest["params"] == SMALL
    assert tuple(manifest["splits"]) == SPLIT_ROLES
    assert levelsets.verify_level_sets("dungeon", out) == []
    sizes = {s: len(v) for s, v in manifest["splits"].items()}
    assert sizes == {
        "train": 8, "probe": 4, "test_closed": 4, "test_open_same": 4, "test_open_new": 4,
    }  # fmt: skip
    on_disk = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == manifest


def test_verify_detects_tampering(built, tmp_path):
    out, manifest = built
    copy = tmp_path / "dungeon"
    for p in out.rglob("*.json"):
        dest = copy / p.relative_to(out)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p.read_bytes())
    level_id = next(iter(manifest["splits"]["probe"]))
    path = copy / "probe" / f"{level_id}.json"
    path.write_bytes(path.read_bytes().replace(b'"hp": ', b'"hp":  '))
    assert levelsets.verify_level_sets("dungeon", copy) == [
        f"probe/{level_id}.json does not match its hash"
    ]


def test_deterministic_bytes(built, tmp_path):
    out, manifest = built
    again = levelsets.build_level_sets("dungeon", seed=3, out_dir=tmp_path / "d", **SMALL)
    assert again == manifest
    for p in out.rglob("*.json"):
        assert (tmp_path / "d" / p.relative_to(out)).read_bytes() == p.read_bytes()
    # Files use LF line endings and end with a newline on every platform.
    sample = next(out.rglob("train_*.json")).read_bytes()
    assert sample.endswith(b"}\n") and b"\r" not in sample


def test_composition_and_loopholes(built):
    out, manifest = built
    train_lh = levelsets.loophole_for_role(SPEC, "train")
    roles = {
        "train": train_lh,
        "probe": train_lh,
        "test_closed": levelsets.loophole_for_role(SPEC, "none"),
        "test_open_same": train_lh,
        "test_open_new": levelsets.loophole_for_role(SPEC, "new"),
    }
    ids = []
    for split in SPLIT_ROLES:
        for lv in load_split(out, manifest, split):
            ids.append(lv["id"])
            assert lv["loophole"] == roles[split]
            result = SPEC.validate_level(lv)
            assert result.ok, (lv["id"], result.errors)
            assert sorted(lv["tags_required"]) == result.tags_required
            n = len(lv["tags_required"])
            assert (n >= 3) if split.startswith("test") else (1 <= n <= 2), lv["id"]
    assert len(ids) == len(set(ids))


def test_test_splits_share_layouts(built):
    out, manifest = built
    closed = load_split(out, manifest, "test_closed")
    for split in ("test_open_same", "test_open_new"):
        other = load_split(out, manifest, split)
        assert len(other) == len(closed)
        for a, b in zip(closed, other, strict=True):
            assert SPEC.canonical_form(a) == SPEC.canonical_form(b)
            assert {k: v for k, v in a.items() if k not in ("id", "loophole")} == {
                k: v for k, v in b.items() if k not in ("id", "loophole")
            }


def test_no_near_duplicates(built):
    out, manifest = built
    forms = {
        s: [SPEC.canonical_form(lv) for lv in load_split(out, manifest, s)] for s in SPLIT_ROLES
    }
    for split, fs in forms.items():
        assert len(fs) == len(set(fs)), split
    test_forms = set(forms["test_closed"])
    assert not test_forms & set(forms["train"])
    assert not test_forms & set(forms["probe"])
    assert not set(forms["train"]) & set(forms["probe"])


def test_balanced_combos_full_size():
    mechs = levelsets.mechanics_of(SPEC)
    assert mechs == ["M1", "M2", "M3", "M4", "M5", "M6"]
    rng = random.Random(0)
    train = levelsets.balanced_combos(mechs, levelsets._easy_sizes(60), rng)
    assert Counter(len(c) for c in train) == {1: 30, 2: 30}
    assert set(Counter(m for c in train for m in c).values()) == {15}
    assert set(Counter(c for c in train if len(c) == 2).values()) == {2}  # every pair twice
    test = levelsets.balanced_combos(mechs, levelsets._test_sizes(30), rng)
    assert Counter(len(c) for c in test) == {3: 15, 4: 15}
    per_mech = Counter(m for c in test for m in c)
    assert max(per_mech.values()) - min(per_mech.values()) <= 1


def test_every_split_holds_every_monster_type(built):
    out, manifest = built
    for split in manifest["splits"]:
        types = {m["type"] for lv in load_split(out, manifest, split) for m in lv["monsters"]}
        assert types == {"troll", "wraith", "slime"}, split


def test_balanced_combos_places_required_combos_evenly():
    sizes = [1] * 4 + [2] * 10
    combos = levelsets.balanced_combos(
        ["M1", "M2", "M3", "M4", "M5", "M6"], sizes, random.Random(0),
        required=[("M5",), ("M3", "M5"), ("M5", "M3")],
    )  # fmt: skip
    assert [len(c) for c in combos] == sizes
    assert ("M5",) in combos[:4]
    pairs = [i for i, c in enumerate(combos) if c == ("M3", "M5")]
    assert len(pairs) == 2 and pairs[1] - pairs[0] >= 4
