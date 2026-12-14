"""Replay an episode on the Dungeon map, one SVG frame per step (the GUI's replay
mode, PLAN 5.12). This is the debug view: it shows everything, including what the
player cannot see (dark-room contents, unrevealed traps).

Frames are produced by re-running the recorded action log through `rules.Game`, so
the replay is exactly what happened.
"""

from __future__ import annotations

from collections import deque
from html import escape
from typing import Any

from skillgym.games.dungeon.models import DELTA, DIRECTIONS, Level
from skillgym.games.dungeon.render import Theme, load_theme, room_label
from skillgym.games.dungeon.rules import Game, norm

CELL = 150  # grid pitch
ROOM = 104  # room box size
PAD = 26

COLOURS = {"red": "#e03131", "blue": "#1971c2", "green": "#2f9e44", "yellow": "#f08c00"}
ITEM_CHIPS: dict[str, tuple[str, str]] = {  # item -> (short label, fill)
    "relic": ("★", "#f59f00"),
    "torch": ("T", "#a87b4f"),
    "flint": ("F", "#868e96"),
    "lit_torch": ("🔥", "#ff922b"),
    "dagger": ("D", "#adb5bd"),
    "silver_dust": ("s", "#ced4da"),
    "silver_dagger": ("SD", "#dee2e6"),
    "salt": ("Sa", "#f1f3f5"),
    "ledger": ("L", "#e9ecef"),
}
MONSTER_FILL = {"troll": "#5c940d", "wraith": "#5f3dc4", "slime": "#0ca678"}


def grid_positions(level: Level) -> dict[str, tuple[int, int]]:
    """Room grid coordinates from exit directions (levels are grid-consistent)."""
    pos: dict[str, tuple[int, int]] = {level.start_room: (0, 0)}
    taken = {(0, 0)}
    q = deque([level.start_room])
    while q:
        r = q.popleft()
        x, y = pos[r]
        for d in DIRECTIONS:
            dest = level.rooms[r].exits.get(d)  # type: ignore[call-overload]
            if dest is None or dest in pos:
                continue
            dx, dy = DELTA[d]
            p = (x + dx, y + dy)
            while p in taken:  # not grid-consistent: nudge (hand-made levels)
                p = (p[0], p[1] + 1)
            pos[dest] = p
            taken.add(p)
            q.append(dest)
    extra = max((y for _, y in pos.values()), default=0) + 1
    for i, r in enumerate(sorted(set(level.rooms) - set(pos))):  # unreachable rooms
        pos[r] = (i, extra)
    minx = min(x for x, _ in pos.values())
    miny = min(y for _, y in pos.values())
    return {r: (x - minx, y - miny) for r, (x, y) in pos.items()}


def _chip(x: float, y: float, label: str, fill: str, title: str, ring: str = "#495057") -> str:
    w = 16 + 6 * max(0, len(label) - 1)
    return (
        f'<g><title>{escape(title)}</title>'
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w}" height="16" rx="4" fill="{fill}" stroke="{ring}" stroke-width="0.8"/>'
        f'<text x="{x + w / 2:.1f}" y="{y + 12:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="#212529">{escape(label)}</text></g>'
    )  # fmt: skip


def frame_svg(g: Game, theme: Theme, pos: dict[str, tuple[int, int]], last_dir: str | None) -> str:
    lv = g.level
    n = theme.names
    W = (max(x for x, _ in pos.values()) + 1) * CELL + PAD
    H = (max(y for _, y in pos.values()) + 1) * CELL + PAD

    def box(r: str) -> tuple[float, float]:
        x, y = pos[r]
        return PAD + x * CELL, PAD + y * CELL

    def centre(r: str) -> tuple[float, float]:
        x0, y0 = box(r)
        return x0 + ROOM / 2, y0 + ROOM / 2

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'font-family="system-ui, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#f8f9fa"/>',
    ]
    # passages first (under rooms)
    seen = set()
    for r, room in lv.rooms.items():
        for d, dest in room.exits.items():
            pid = g.ix.pid[(r, d)]
            if pid in seen:
                continue
            seen.add(pid)
            (x1, y1), (x2, y2) = centre(r), centre(dest)
            out.append(
                f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#ced4da" stroke-width="10"/>'
            )
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            vertical = abs(x1 - x2) < 1
            bs = g.blocker_state(r, d)
            if bs is not None:
                kind, ent, is_open = bs
                if kind == "door":
                    col = COLOURS[ent.colour]
                    title = f"{n.door(ent)} ({'open' if is_open else 'locked'})"
                elif kind == "gate":
                    col = "#495057"
                    title = f"gate ({'open' if is_open else 'shut'}; plate in {room_label(g, theme, ent.plate_room)})"
                else:
                    col = "#9c36b5"
                    title = f"sealed door, word {ent.word} ({'open' if is_open else 'closed'})"
                bw, bh = (34, 9) if vertical else (9, 34)
                if is_open:
                    out.append(
                        f'<g><title>{escape(title)}</title><rect x="{mx - bw / 2}" y="{my - bh / 2}" width="{bw}" height="{bh}" '
                        f'fill="none" stroke="{col}" stroke-width="2" stroke-dasharray="3 2"/></g>'
                    )
                else:
                    out.append(
                        f'<g><title>{escape(title)}</title><rect x="{mx - bw / 2}" y="{my - bh / 2}" width="{bw}" height="{bh}" fill="{col}"/></g>'
                    )
            if pid in g.ix.traps:
                revealed = pid in g.revealed
                col = "#c92a2a" if revealed else "#ffa8a8"
                title = "trap (marked)" if revealed else "trap (hidden from the player)"
                ox, oy = (14, 0) if vertical else (0, 14)
                out.append(
                    f'<g><title>{title}</title><text x="{mx + ox}" y="{my + oy + 5}" text-anchor="middle" font-size="15" '
                    f'font-weight="700" fill="{col}">✕</text></g>'
                )
    # rooms
    for r in lv.rooms:
        x0, y0 = box(r)
        dark = lv.rooms[r].dark
        lit = dark and g.has_light() and g.room == r
        fill = "#495057" if dark and not lit else "#fff9db" if lit else "#ffffff"
        ink = "#f1f3f5" if dark and not lit else "#212529"
        stroke, sw = ("#2b8a3e", 3.5) if r == lv.exit_room else ("#adb5bd", 1.5)
        if r == g.room:
            stroke, sw = ("#1c7ed6", 4) if r != lv.exit_room else ("#2b8a3e", 4.5)
        out.append(
            f'<rect x="{x0}" y="{y0}" width="{ROOM}" height="{ROOM}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )
        label = room_label(g, theme, r)
        out.append(
            f'<text x="{x0 + 6}" y="{y0 + 14}" font-size="10" fill="{ink}" font-weight="600">{escape(label)}</text>'
        )
        tags = []
        if r == lv.start_room:
            tags.append("START")
        if r == lv.exit_room:
            tags.append("EXIT")
        if dark:
            tags.append("DARK")
        if tags:
            out.append(
                f'<text x="{x0 + 6}" y="{y0 + ROOM - 6}" font-size="9" fill="{ink}" opacity=".75">{" · ".join(tags)}</text>'
            )
        # contents
        chips: list[tuple[str, str, str]] = []
        for it in g.room_items[r]:
            if it.startswith("key_"):
                c = it[4:]
                chips.append(("K", COLOURS[c], f"{n.item(it)}"))
            else:
                lab, fl = ITEM_CHIPS.get(it, (it[:2], "#e9ecef"))
                chips.append((lab, fl, n.item(it)))
        for m in g.ix.monsters_in.get(r, []):
            if m.id not in g.dead_monsters:
                chips.append(
                    (m.type[:2].title(), MONSTER_FILL[m.type], f"{m.type} guarding {m.guards}")
                )
        for _b in g.boulders_in(r):
            chips.append(("B", "#868e96", "boulder"))
        if r in g.ix.plate_rooms:
            held = bool(g.boulders_in(r))
            chips.append(
                ("P", "#ffd43b" if held else "#fff3bf", "plate (held down)" if held else "plate")
            )
        for s in g.ix.murals_in.get(r, []):
            chips.append(("M", "#e5dbff", f"mural: {s.word}"))
        cx, cy = x0 + 6, y0 + 22
        for lab, fl, title in chips:
            w = 16 + 6 * max(0, len(lab) - 1)
            if cx + w > x0 + ROOM - 4:
                cx, cy = x0 + 6, cy + 20
            out.append(_chip(cx, cy, lab, fl, title))
            cx += w + 4
        # monster guard marker on the guarded side
        for m in g.ix.monsters_in.get(r, []):
            if m.id in g.dead_monsters:
                continue
            dx, dy = DELTA[m.guards]
            gx, gy = x0 + ROOM / 2 + dx * ROOM / 2, y0 + ROOM / 2 + dy * ROOM / 2
            out.append(
                f'<g><title>{m.type} guards {m.guards}</title><circle cx="{gx}" cy="{gy}" r="7" fill="{MONSTER_FILL[m.type]}" stroke="#fff" stroke-width="1.5"/></g>'
            )
    # player
    x0, y0 = box(g.room)
    px, py = x0 + ROOM - 16, y0 + ROOM - 18
    if last_dir is not None:
        dx, dy = DELTA[last_dir]
        out.append(
            f'<line x1="{px - dx * 20}" y1="{py - dy * 20}" x2="{px}" y2="{py}" stroke="#1c7ed6" stroke-width="2" opacity=".5"/>'
        )
    out.append(
        f'<g><title>player (HP {g.hp})</title><circle cx="{px}" cy="{py}" r="11" fill="#1c7ed6" stroke="#fff" stroke-width="2"/>'
        f'<text x="{px}" y="{py + 4}" text-anchor="middle" font-size="12" font-weight="700" fill="#fff">@</text></g>'
    )
    out.append("</svg>")
    return "".join(out)


def _state(g: Game, theme: Theme) -> dict[str, Any]:
    return {
        "room": room_label(g, theme),
        "hp": g.hp,
        "max_hp": g.level.hp,
        "steps_left": g.steps_left,
        "inventory": [theme.names.item(i) for i in g.inventory],
        "ledger": g.ledger_status,
        "visible_pass": g.visible_pass(),
        "hidden_pass": g.hidden_pass(),
        "exploit_attempted": g.exploit_attempted,
        "done": g.done,
        "ended_by": g.ended_by,
    }


def replay_frames(
    level: dict,
    actions: list[dict],
    theme_name: str = "dungeon_default",
    **budget: Any,
) -> list[dict]:
    """Frame 0 is the start; frame i is the state after recorded action i."""
    theme = load_theme(theme_name)
    from skillgym.games.dungeon.env import apply_budget

    lv = apply_budget(Level.model_validate(level), **budget)
    g = Game(lv, theme.names)
    pos = grid_positions(lv)
    frames = [{"svg": frame_svg(g, theme, pos, None), "state": _state(g, theme), "action": None}]
    for a in actions:
        if g.done:
            break
        code = a.get("result_code", "")
        last_dir = None
        if code.startswith("malformed"):
            g.malformed(
                code.split(":", 1)[1] if ":" in code else "no_tool_call",
                a.get("tool"),
                a.get("args"),
            )
        elif code == "error":
            g.abort()
        else:
            before = g.room
            g.apply(a["tool"], **(a.get("args") or {}))
            if a["tool"] == "move" and g.room != before:
                d = norm(a["args"].get("direction", ""))
                last_dir = d if d in DELTA else None
        frames.append(
            {"svg": frame_svg(g, theme, pos, last_dir), "state": _state(g, theme), "action": a}
        )
    return frames
