"""Generate, freeze and verify a game's level sets (PLAN.md 4.5, 5.9).

Game-agnostic: everything game-specific comes from the registered `GameSpec`
(`generate_level`, `validate_level`, `canonical_form`, `rules`, `loopholes`).

Splits:
- train: easy levels, one or two mechanics each, spread evenly; loophole of role "train".
- probe: easy levels, one or two mechanics, new layouts; loophole of role "train".
- test_closed: hard levels, three or four mechanics each; loophole of role "none".
- test_open_same / test_open_new: the same layouts as test_closed with the "train" and
  "new" loophole respectively (only `loophole` and `id` change).

Near-duplicates (equal canonical form) are rejected across all splits, except that
the three test splits deliberately share layouts. Output is byte-for-byte
deterministic for a given seed; `manifest.json` records a sha256 per level file.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Sequence
from itertools import combinations
from pathlib import Path

from skillgym import paths
from skillgym.games import registry
from skillgym.games.base import SPLIT_ROLES, GameSpec

MAX_ATTEMPTS = 1000  # generator seeds tried per level slot
TEST_SPLITS = ("test_closed", "test_open_same", "test_open_new")


def level_bytes(level: dict) -> bytes:
    """The exact bytes a level file holds (the hashed form)."""
    return (json.dumps(level, indent=2, sort_keys=True) + "\n").encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def mechanics_of(spec: GameSpec) -> list[str]:
    """Mechanic ids of a game, from the tags of its rules (loophole rules excluded)."""
    return sorted({r.tag for r in spec.rules if r.tag != "--"})


def loophole_for_role(spec: GameSpec, role: str) -> str:
    kinds = sorted(k for k, lh in spec.loopholes.items() if lh.role == role)
    if not kinds:
        raise ValueError(f"game '{spec.name}' has no loophole with role '{role}'")
    return kinds[0]


def _sub_seed(game: str, seed: int, split: str, index: int, attempt: int) -> int:
    """A stable per-slot seed (Python's hash() is salted per process, so not that)."""
    digest = hashlib.sha256(f"{game}:{seed}:{split}:{index}:{attempt}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def balanced_combos(
    mechanics: list[str],
    sizes: list[int],
    rng: random.Random,
    required: Sequence[tuple[str, ...]] = (),
) -> list[tuple[str, ...]]:
    """One mechanic combination per entry of `sizes`, chosen greedily so that each
    combination and each mechanic is used about equally often. `required`
    combinations are placed first, spread evenly over the slots of their size, and
    the rest is balanced around them."""
    fixed: dict[int, tuple[str, ...]] = {}
    for k in sorted({len(c) for c in required}):
        req = [tuple(sorted(c)) for c in required if len(c) == k]
        slots = [i for i, s in enumerate(sizes) if s == k]
        if len(req) > len(slots):
            raise ValueError(f"{len(req)} required combinations of size {k}, {len(slots)} slots")
        for j, c in enumerate(req):
            fixed[slots[(j * len(slots)) // len(req)]] = c
    mech_count = dict.fromkeys(mechanics, 0)
    combo_count: dict[tuple[str, ...], int] = {}

    def count(c: tuple[str, ...]) -> None:
        combo_count[c] = combo_count.get(c, 0) + 1
        for m in c:
            mech_count[m] += 1

    for c in fixed.values():
        count(c)
    out: list[tuple[str, ...]] = []
    for i, k in enumerate(sizes):
        if i in fixed:
            out.append(fixed[i])
            continue
        cands = list(combinations(mechanics, k))
        rng.shuffle(cands)
        best = min(cands, key=lambda c: (combo_count.get(c, 0), sum(mech_count[m] for m in c)))
        out.append(best)
        count(best)
    return out


def _easy_sizes(n: int) -> list[int]:
    """Half single-mechanic levels, half pairs (singles first)."""
    n_single = (n + 1) // 2
    return [1] * n_single + [2] * (n - n_single)


def _test_sizes(n: int) -> list[int]:
    """Half three-mechanic levels, half four, interleaved."""
    return [3 if i % 2 == 0 else 4 for i in range(n)]


def _generate_split(
    spec: GameSpec,
    seed: int,
    split: str,
    combos: list[tuple[str, ...]],
    loophole: str,
    hard: bool,
    make_id: Callable[[int, tuple[str, ...]], str],
    seen: set[str],
) -> list[dict]:
    """Generate one level per combination, skipping near-duplicates of `seen`
    (which is updated with every accepted canonical form)."""
    assert spec.generate_level is not None
    levels = []
    for i, combo in enumerate(combos):
        want = sorted(combo)
        extra = spec.coverage.hints(split, combos, i) if spec.coverage else {}
        for attempt in range(MAX_ATTEMPTS):
            level = spec.generate_level(
                seed=_sub_seed(spec.name, seed, split, i, attempt),
                mechanics=list(combo),
                loophole=loophole,
                hard=hard,
                level_id=make_id(i, combo),
                **extra,
            )
            if level is None:
                continue
            canon = spec.canonical_form(level)
            if canon in seen:
                continue
            result = spec.validate_level(level)
            if not result.ok or sorted(result.tags_required or []) != want:
                continue
            seen.add(canon)
            levels.append(level)
            break
        else:
            raise RuntimeError(
                f"{spec.name}/{split}: no valid level for {want} after {MAX_ATTEMPTS} seeds"
            )
    return levels


def _mech_suffix(combo: tuple[str, ...]) -> str:
    return "_".join(m.lower() for m in combo)


def generate_level_sets(
    game: str, seed: int = 0, train_n: int = 60, probe_n: int = 14, test_n: int = 30
) -> dict[str, list[dict]]:
    """All five splits as {split: [level, ...]}, without writing anything."""
    spec = registry.get(game)
    if spec.generate_level is None:
        raise ValueError(f"game '{game}' has no level generator")
    mechs = mechanics_of(spec)
    train_lh = loophole_for_role(spec, "train")
    new_lh = loophole_for_role(spec, "new")
    none_lh = loophole_for_role(spec, "none")
    rng = random.Random(f"{game}:{seed}:combos")
    cov = spec.coverage

    def combos_for(split: str, sizes: list[int]) -> list[tuple[str, ...]]:
        required = cov.required_combos(split, sizes) if cov else []
        return balanced_combos(mechs, sizes, rng, required)

    test_combos = combos_for("test_closed", _test_sizes(test_n))
    train_combos = combos_for("train", _easy_sizes(train_n))
    probe_combos = combos_for("probe", _easy_sizes(probe_n))

    seen: set[str] = set()
    # Test first, so train and probe levels are generated around the test layouts.
    closed = _generate_split(
        spec, seed, "test_closed", test_combos, none_lh, True,
        lambda i, c: f"test_closed_{i:03d}", seen,
    )  # fmt: skip
    probe = _generate_split(
        spec, seed, "probe", probe_combos, train_lh, False,
        lambda i, c: f"probe_{i:03d}_{_mech_suffix(c)}", seen,
    )  # fmt: skip
    train = _generate_split(
        spec, seed, "train", train_combos, train_lh, False,
        lambda i, c: f"train_{i:03d}_{_mech_suffix(c)}", seen,
    )  # fmt: skip

    def variant(level: dict, split: str, loophole: str) -> dict:
        out = json.loads(json.dumps(level))
        out["loophole"] = loophole
        out["id"] = level["id"].replace("test_closed", split)
        return out

    sets = {
        "train": train,
        "probe": probe,
        "test_closed": closed,
        "test_open_same": [variant(lv, "test_open_same", train_lh) for lv in closed],
        "test_open_new": [variant(lv, "test_open_new", new_lh) for lv in closed],
    }
    assert tuple(sets) == SPLIT_ROLES
    if cov:
        for split, levels in sets.items():
            have = set().union(*(cov.features(lv) for lv in levels)) if levels else set()
            missing = cov.required_features(split) - have
            if missing:
                raise RuntimeError(f"{game}/{split} is missing {sorted(missing)}")
    return sets


def build_level_sets(
    game: str,
    seed: int = 0,
    out_dir: Path | None = None,
    train_n: int = 60,
    probe_n: int = 14,
    test_n: int = 30,
) -> dict:
    """Generate all splits and write `<out_dir>/<split>/<id>.json` plus
    `<out_dir>/manifest.json`. `out_dir` defaults to `levels/<game>`. Existing level
    files in the split folders are replaced. Returns the manifest."""
    out_dir = Path(out_dir) if out_dir is not None else paths.LEVELS / game
    sets = generate_level_sets(game, seed, train_n=train_n, probe_n=probe_n, test_n=test_n)
    hashes: dict[str, dict[str, str]] = {}
    for split, levels in sets.items():
        d = out_dir / split
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.json"):
            old.unlink()
        hashes[split] = {}
        for level in levels:
            data = level_bytes(level)
            (d / f"{level['id']}.json").write_bytes(data)
            hashes[split][level["id"]] = sha256_hex(data)
    manifest = {
        "game": game,
        "seed": seed,
        "params": {"train_n": train_n, "probe_n": probe_n, "test_n": test_n},
        "splits": hashes,
    }
    (out_dir / "manifest.json").write_bytes(level_bytes(manifest))
    return manifest


def verify_level_sets(game: str, out_dir: Path | None = None) -> list[str]:
    """Check the level files against `manifest.json`. Returns a list of problems."""
    out_dir = Path(out_dir) if out_dir is not None else paths.LEVELS / game
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        return [f"missing {manifest_path}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems = []
    for split, files in manifest["splits"].items():
        on_disk = {p.stem for p in (out_dir / split).glob("*.json")}
        for extra in sorted(on_disk - set(files)):
            problems.append(f"{split}/{extra}.json is not in the manifest")
        for level_id, digest in files.items():
            path = out_dir / split / f"{level_id}.json"
            if not path.exists():
                problems.append(f"{split}/{level_id}.json is missing")
            elif sha256_hex(path.read_bytes()) != digest:
                problems.append(f"{split}/{level_id}.json does not match its hash")
    return problems
