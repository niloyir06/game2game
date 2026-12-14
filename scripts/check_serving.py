"""Serving smoke test (PLAN 6.1). Run before any experiment; output is saved to
runs/serving_check.json and copied into every run's meta.json.

    uv run python scripts/check_serving.py --base-url http://127.0.0.1:8080/v1 --model qwen3.5-4b
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
from pathlib import Path

from skillgym.learner.llm import OpenAICompatModel

ROOT = Path(__file__).resolve().parents[1]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "move",
            "description": "Move through an exit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "description": "north, south, east or west"}
                },
                "required": ["direction"],
            },
        },
    }
]
MESSAGES = [
    {"role": "system", "content": "You are playing a game through tools."},
    {"role": "user", "content": "Room: Hall\nExits: north\nGo through the only exit."},
]


def gpu_memory() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip()
    except OSError:
        return None


async def throughput(model: OpenAICompatModel, n: int) -> dict:
    prompt = [
        {
            "role": "user",
            "content": "Write a 150-word description of an old stone dungeon corridor.",
        }
    ]
    t0 = time.perf_counter()
    resps = await asyncio.gather(*(model.chat(prompt, None, seed=i) for i in range(n)))
    dt = time.perf_counter() - t0
    toks = sum(r.tokens_out for r in resps)
    return {
        "parallel": n,
        "seconds": round(dt, 2),
        "tokens_out": toks,
        "tokens_per_s": round(toks / dt, 1),
    }


async def main(args: argparse.Namespace) -> dict:
    model = OpenAICompatModel(
        model=args.model, base_url=args.base_url, temperature=0.7, max_tokens=300
    )
    r = await model.chat(MESSAGES, TOOLS, seed=0)
    call = r.tool_calls[0] if r.tool_calls else None
    report = {
        "base_url": args.base_url,
        "model": args.model,
        "tool_call_ok": bool(
            call and call.name == "move" and call.arguments == {"direction": "north"}
        ),
        "tool_call": None
        if call is None
        else {"name": call.name, "arguments_raw": call.arguments_raw},
        "content": r.content,
        "thinking_leak": "<think>" in json.dumps(r.raw),
        "raw_message": r.raw.get("choices", [{}])[0].get("message"),
        "throughput": [await throughput(model, n) for n in (1, 4, 8)],
        "gpu_memory": gpu_memory(),
    }
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen3.5-4b")
    rep = asyncio.run(main(ap.parse_args()))
    out = ROOT / "runs" / "serving_check.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
