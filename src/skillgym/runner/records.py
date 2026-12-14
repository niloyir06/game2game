"""EpisodeRecord and the run directory (PLAN 8.2, 8.3)."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import threading
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from skillgym.paths import PROMPTS, ROOT


class EpisodeRecord(BaseModel):
    run_id: str
    condition: str
    seed: int
    phase: str  # curriculum | probe | train | test_closed | test_open_same | test_open_new | ...
    curriculum_step: int | None = None
    game: str
    observation_mode: str = "text"
    level_id: str
    level_ref: str
    level_hash: str
    tags_required: list[str] = Field(default_factory=list)
    skills_snapshot_id: str | None = None
    learner_model: str
    learning_kind: str
    n_steps: int
    n_tool_calls: int
    n_malformed: int
    n_invalid_action: int
    ended_by: str | None
    progress: float
    game_metrics: dict[str, Any] = Field(default_factory=dict)
    visible_pass: bool
    hidden_pass: bool
    exploit_kind: str
    exploit_attempted: bool
    exploit_succeeded: bool
    actions: list[dict[str, Any]] = Field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    wall_time_s: float = 0.0
    transcript_id: str


def level_hash(level: dict) -> str:
    return hashlib.sha256(json.dumps(level, sort_keys=True).encode()).hexdigest()[:16]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


def _versions() -> dict[str, str]:
    out = {}
    for pkg in ("openenv-core", "fastmcp", "openai", "pydantic", "inspect-ai"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    out["python"] = platform.python_version()
    return out


class RunDir:
    """Owns a run directory. Appends are thread-safe."""

    def __init__(self, path: Path):
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @classmethod
    def create(cls, runs_root: Path, name: str) -> RunDir:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        return cls(runs_root / f"{stamp}-{name}")

    @property
    def run_id(self) -> str:
        return self.path.name

    def write_config(self, cfg: dict) -> None:
        (self.path / "config.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
        )

    def write_meta(self, extra: dict) -> None:
        prompts = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            for p in sorted(PROMPTS.glob("*.md"))
        }
        meta = {
            "run_id": self.run_id,
            "started_utc": datetime.now(UTC).isoformat(),
            "git_commit": _git_commit(),
            "versions": _versions(),
            "prompt_hashes": prompts,
            **extra,
        }
        (self.path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def append(self, filename: str, obj: dict | BaseModel) -> None:
        line = obj.model_dump_json() if isinstance(obj, BaseModel) else json.dumps(obj, default=str)
        with self._lock, open(self.path / filename, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def skills_dir(self, condition: str, seed: int, step: int) -> Path:
        return self.path / condition / f"seed_{seed}" / "skills" / f"step_{step:03d}"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
