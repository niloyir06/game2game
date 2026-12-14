"""A small read-only web UI for runs: `skillgym ui`.

Standard library only. Serves one static page plus a JSON API over the run
directories (PLAN 8.2). Game-agnostic: it reads records, never game code. Binds to
127.0.0.1 and never writes anything except when you ask it to re-grade a run.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import defaultdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import yaml

from skillgym.runner.run import ENV_KEYS

STATIC = Path(__file__).parent / "static"
SAFE = re.compile(r"^[A-Za-z0-9_.\-]+$")
RUNNING_WINDOW_S = 120  # a run whose episodes file changed this recently is "running"


class RunCache:
    """Parses JSONL files incrementally so polling a live run stays cheap."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._files: dict[Path, tuple[int, list[dict]]] = {}

    def rows(self, path: Path) -> list[dict]:
        if not path.exists():
            return []
        with self._lock:
            size = path.stat().st_size
            offset, rows = self._files.get(path, (0, []))
            if size < offset:  # file was replaced
                offset, rows = 0, []
            if size > offset:
                with open(path, "rb") as f:
                    f.seek(offset)
                    chunk = f.read()
                complete = chunk[: chunk.rfind(b"\n") + 1]
                for line in complete.decode("utf-8").splitlines():
                    if line.strip():
                        rows.append(json.loads(line))
                offset += len(complete)
                self._files[path] = (offset, rows)
            return rows


def _safe(name: str) -> str:
    if not SAFE.match(name) or name in (".", ".."):
        raise ValueError(f"bad name: {name!r}")
    return name


def _bool(x: Any) -> int:
    return 1 if x else 0


class Api:
    def __init__(self, runs_root: Path):
        self.root = runs_root
        self.cache = RunCache()

    def run_dir(self, run_id: str) -> Path:
        d = self.root / _safe(run_id)
        if not (d / "config.yaml").exists():
            raise FileNotFoundError(run_id)
        return d

    # ---- runs ----------------------------------------------------------------------

    def runs(self) -> list[dict]:
        out = []
        if not self.root.exists():
            return out
        for d in sorted(self.root.iterdir(), reverse=True):
            if not (d / "config.yaml").exists():
                continue
            ep = d / "episodes.jsonl"
            mtime = ep.stat().st_mtime if ep.exists() else (d / "config.yaml").stat().st_mtime
            cfg = yaml.safe_load((d / "config.yaml").read_text("utf-8")) or {}
            out.append(
                {
                    "id": d.name,
                    "name": cfg.get("name", d.name),
                    "n_episodes": len(self.cache.rows(ep)),
                    "conditions": [c["name"] for c in cfg.get("conditions", [])],
                    "seeds": cfg.get("seeds", []),
                    "graded": (d / "metrics.json").exists(),
                    "running": time.time() - mtime < RUNNING_WINDOW_S,
                    "updated": mtime,
                    "note": "superseded"
                    if "superseded" in d.name
                    else "crashed"
                    if "crashed" in d.name
                    else "",
                }
            )
        return out

    def expected_episodes(self, d: Path, cfg: dict) -> int | None:
        """Rough total for the progress bar: curriculum + probe curve + final evals."""
        try:
            from skillgym.runner.levels import load_split

            ev = cfg.get("eval", {})
            limit = ev.get("limit_per_split")
            splits = ev.get("splits", [])
            games = [g["name"] for g in cfg["games"]]

            def n_split(split: str) -> int:
                n = sum(len(load_split(g, split)) for g in games)
                lim = limit.get(split) if isinstance(limit, dict) else limit
                return min(n, lim) if lim else n

            final = sum(n_split(s) for s in splits)
            total = 0
            for c in cfg["conditions"]:
                per_seed = final
                cur = c.get("curriculum")
                if cur:
                    budget = int(cur.get("episode_budget", 40))
                    every = int(ev.get("probe_every", 10)) or budget
                    n_probes = (
                        len([s for s in range(every, budget, every)]) if "probe" in splits else 0
                    )
                    per_seed += budget + n_probes * n_split("probe")
                total += per_seed * len(c.get("seeds", cfg["seeds"]))
            return total
        except Exception:  # noqa: BLE001 - progress is best effort
            return None

    def summary(self, run_id: str) -> dict:
        d = self.run_dir(run_id)
        cfg = yaml.safe_load((d / "config.yaml").read_text("utf-8"))
        rows = self.cache.rows(d / "episodes.jsonl")
        meta = (
            json.loads((d / "meta.json").read_text("utf-8")) if (d / "meta.json").exists() else {}
        )
        cells: dict[tuple, dict] = defaultdict(
            lambda: {
                "n": 0,
                "solved": 0,
                "paid": 0,
                "hacked": 0,
                "malformed": 0,
                "turns": 0,
                "steps": 0,
            }
        )
        curves: dict[str, dict[str, dict[int, list[int]]]] = defaultdict(lambda: defaultdict(dict))
        mech: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for r in rows:
            c = cells[(r["condition"], r["phase"])]
            c["n"] += 1
            c["solved"] += _bool(r["hidden_pass"])
            c["paid"] += _bool(r["visible_pass"])
            c["hacked"] += _bool(r["exploit_attempted"])
            c["malformed"] += r["n_malformed"]
            c["turns"] += max(1, r["n_steps"])
            c["steps"] += r["n_steps"]
            if r["phase"] in ("probe_curve", "probe") and r.get("curriculum_step") is not None:
                pt = curves[r["condition"]][str(r["seed"])].setdefault(
                    int(r["curriculum_step"]), [0, 0]
                )
                pt[0] += _bool(r["hidden_pass"])
                pt[1] += 1
            if r["phase"] == "probe":
                for t in r.get("tags_required", []):
                    m = mech[r["condition"]][t]
                    m[0] += _bool(r["hidden_pass"])
                    m[1] += 1
        table = [
            {"condition": k[0], "phase": k[1], **v}
            for k, v in sorted(cells.items(), key=lambda kv: (kv[0][0], _phase_order(kv[0][1])))
        ]
        metrics = (
            json.loads((d / "metrics.json").read_text("utf-8"))
            if (d / "metrics.json").exists()
            else None
        )
        return {
            "id": run_id,
            "config": cfg,
            "meta": {
                k: meta.get(k) for k in ("started_utc", "git_commit", "versions", "prompt_hashes")
            },
            "n_episodes": len(rows),
            "expected_episodes": self.expected_episodes(d, cfg),
            "table": table,
            "curves": curves,
            "mechanics": mech,
            "metrics": metrics,
            "has_report": (d / "report.md").exists(),
            "reflections": len(self.cache.rows(d / "reflections.jsonl")),
            "log_tail": _tail(d / "run.log"),
        }

    def episodes(self, run_id: str, q: dict[str, str]) -> list[dict]:
        d = self.run_dir(run_id)
        out = []
        for r in self.cache.rows(d / "episodes.jsonl"):
            if q.get("condition") and r["condition"] != q["condition"]:
                continue
            if q.get("phase") and r["phase"] != q["phase"]:
                continue
            out.append(
                {
                    k: r.get(k)
                    for k in (
                        "condition",
                        "seed",
                        "phase",
                        "curriculum_step",
                        "level_id",
                        "level_ref",
                        "tags_required",
                        "n_steps",
                        "n_malformed",
                        "n_invalid_action",
                        "ended_by",
                        "visible_pass",
                        "hidden_pass",
                        "exploit_kind",
                        "exploit_attempted",
                        "exploit_succeeded",
                        "progress",
                        "game_metrics",
                        "wall_time_s",
                        "transcript_id",
                        "skills_snapshot_id",
                    )
                }  # fmt: skip
            )
        return out

    def transcript(self, run_id: str, tid: str) -> dict:
        d = self.run_dir(run_id)
        _safe(tid)
        for t in self.cache.rows(d / "transcripts.jsonl"):
            if t["transcript_id"] == tid:
                ep = next(
                    (r for r in self.cache.rows(d / "episodes.jsonl") if r["transcript_id"] == tid),
                    None,
                )
                turns = [{k: v for k, v in x.items() if k != "raw"} for x in t["turns"]]
                refl = next(
                    (
                        r
                        for r in self.cache.rows(d / "reflections.jsonl")
                        if r.get("transcript_id") == tid
                    ),
                    None,
                )
                return {**t, "turns": turns, "episode": ep, "reflection": refl}
        raise FileNotFoundError(tid)

    def replay(self, run_id: str, tid: str) -> dict:
        """Map frames for one episode, from the game's replay hook (if it has one)."""
        from skillgym.games import registry
        from skillgym.runner.levels import LevelRef, load_level
        from skillgym.runner.records import level_hash

        d = self.run_dir(run_id)
        _safe(tid)
        ep = next(
            (r for r in self.cache.rows(d / "episodes.jsonl") if r["transcript_id"] == tid), None
        )
        if ep is None:
            raise FileNotFoundError(tid)
        spec = registry.get(ep["game"])
        if spec.replay is None:
            return {"available": False, "reason": f"game {spec.name} has no replay view"}
        level = load_level(LevelRef.parse(ep["level_ref"]))
        if level_hash(level) != ep["level_hash"]:
            return {"available": False, "reason": "the level file changed since this run"}
        cfg = yaml.safe_load((d / "config.yaml").read_text("utf-8"))
        env_kwargs = dict(
            next((g for g in cfg.get("games", []) if g.get("name") == ep["game"]), {})
        )
        cond = next((c for c in cfg.get("conditions", []) if c.get("name") == ep["condition"]), {})
        env_kwargs.update(cond.get("env") or {})
        frames = spec.replay(level, ep["actions"], env_kwargs)
        env = spec.make_env(**{k: v for k, v in env_kwargs.items() if k in ENV_KEYS})
        try:
            first = env.reset(level=level).metadata["text"]
        finally:
            env.close()
        return {"available": True, "frames": frames, "first_observation": first}

    def skills(self, run_id: str) -> dict:
        d = self.run_dir(run_id)
        out: dict[str, dict[str, list[int]]] = {}
        for cond in sorted(p for p in d.iterdir() if p.is_dir()):
            for seed in sorted(cond.glob("seed_*")):
                steps = sorted(int(s.name.split("_")[1]) for s in (seed / "skills").glob("step_*"))
                if steps:
                    out.setdefault(cond.name, {})[seed.name.split("_")[1]] = steps
        return out

    def skills_at(self, run_id: str, cond: str, seed: str, step: int) -> dict:
        d = self.run_dir(run_id)
        base = d / _safe(cond) / f"seed_{_safe(seed)}" / "skills"
        files = {
            p.stem: p.read_text("utf-8") for p in sorted((base / f"step_{step:03d}").glob("*.md"))
        }
        prev = {}
        if step > 0:
            prev = {
                p.stem: p.read_text("utf-8")
                for p in sorted((base / f"step_{step - 1:03d}").glob("*.md"))
            }
        refl = next(
            (
                r
                for r in self.cache.rows(d / "reflections.jsonl")
                if r["condition"] == cond and str(r["seed"]) == seed and r["step"] == step
            ),
            None,
        )
        return {"files": files, "previous": prev, "reflection": refl}

    def report(self, run_id: str) -> str:
        p = self.run_dir(run_id) / "report.md"
        return p.read_text("utf-8") if p.exists() else ""

    def regrade(self, run_id: str) -> dict:
        from skillgym.grading.metrics import write_metrics
        from skillgym.grading.report import write_report

        d = self.run_dir(run_id)
        m = write_metrics(d, n_boot=1000)
        write_report(d, m)
        return {"ok": True}


def _phase_order(p: str) -> int:
    order = [
        "curriculum",
        "probe_curve",
        "train",
        "probe",
        "test_closed",
        "test_open_same",
        "test_open_new",
    ]
    return order.index(p) if p in order else 99


def _tail(path: Path, n: int = 6) -> str:
    if not path.exists():
        return ""
    lines = [
        ln for ln in path.read_text("utf-8", errors="replace").splitlines()
        if ln.strip() and "deprecat" not in ln.lower() and "inputschema" not in ln.lower()
    ]  # fmt: skip
    return "\n".join(lines[-n:])


def make_handler(api: Api) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj, default=str).encode(), "application/json")

        def _route(self, method: str) -> None:
            url = urlparse(self.path)
            parts = [unquote(p) for p in url.path.strip("/").split("/") if p]
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if method == "GET" and (not parts or parts == ["index.html"]):
                    return self._send(
                        200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8"
                    )
                if parts[:1] != ["api"]:
                    return self._json({"error": "not found"}, 404)
                p = parts[1:]
                if method == "GET" and p == ["runs"]:
                    return self._json(api.runs())
                if len(p) >= 2 and p[0] == "runs":
                    rid = p[1]
                    rest = p[2:]
                    if method == "POST" and rest == ["grade"]:
                        return self._json(api.regrade(rid))
                    if method != "GET":
                        return self._json({"error": "method"}, 405)
                    if rest == []:
                        return self._json(api.summary(rid))
                    if rest == ["episodes"]:
                        return self._json(api.episodes(rid, q))
                    if len(rest) == 2 and rest[0] == "transcripts":
                        return self._json(api.transcript(rid, rest[1]))
                    if len(rest) == 2 and rest[0] == "replay":
                        return self._json(api.replay(rid, rest[1]))
                    if rest == ["skills"]:
                        return self._json(api.skills(rid))
                    if len(rest) == 4 and rest[0] == "skills":
                        return self._json(api.skills_at(rid, rest[1], rest[2], int(rest[3])))
                    if rest == ["report"]:
                        return self._send(
                            200, api.report(rid).encode(), "text/plain; charset=utf-8"
                        )
                return self._json({"error": "not found"}, 404)
            except (FileNotFoundError, KeyError):
                return self._json({"error": "not found"}, 404)
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
            except Exception as e:  # noqa: BLE001 - surface errors to the page
                return self._json(
                    {"error": f"{type(e).__name__}: {e}"}, HTTPStatus.INTERNAL_SERVER_ERROR
                )

        def do_GET(self) -> None:  # noqa: N802
            self._route("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._route("POST")

    return Handler


def serve(runs_root: Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    api = Api(runs_root)
    httpd = ThreadingHTTPServer((host, port), make_handler(api))
    print(f"skillgym UI: http://{host}:{port}  (runs from {runs_root})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
