#!/usr/bin/env python3
"""Constrói o lote piloto curado para o Ciclo Piloto 2 (`CAMÕES-v0.2-SFT`) a partir do
dataset completo descontaminado `data/phase1/camoes_sft_clean.jsonl`.

Garante 100% do self-replay de tool-calling (~8–10% do lote) + código/thinking +
equilíbrio entre pt-PT (`linguistics_if`, `PT-Culture_Data`, `smoltalk2_everyday_conv_pt`)
e Replay técnico (`Nemotron-SFT-Math-v3`, `Nemotron-SFT-SWE-v2`).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser(description="Construir lote piloto curado para CAMÕES-v0.2-SFT")
    parser.add_argument("--input", type=Path, default=Path("data/phase1/camoes_sft_clean.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/phase1/camoes_sft_v02_pilot.jsonl"))
    parser.add_argument("--n-culture", type=int, default=505)
    parser.add_argument("--n-everyday", type=int, default=500)
    parser.add_argument("--n-math", type=int, default=180)
    parser.add_argument("--n-swe", type=int, default=140)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_source[str(row.get("source", "unknown"))].append(row)

    rng = random.Random(args.seed)
    selected: list[dict[str, Any]] = []

    def take(src_substr: str, limit: int | None) -> int:
        matched: list[dict[str, Any]] = []
        for k, v in by_source.items():
            if src_substr in k:
                matched.extend(v)
        rng.shuffle(matched)
        chosen = matched if limit is None else matched[:limit]
        selected.extend(chosen)
        return len(chosen)

    n_ling = take("ptpt-linguistics-if", None)
    n_cult = take("PT-Culture_Data", args.n_culture)
    n_ev = take("smoltalk2_everyday_conv_pt", args.n_everyday)
    n_math = take("Nemotron-SFT-Math", args.n_math)
    n_swe = take("Nemotron-SFT-SWE", args.n_swe)
    n_sr = take("self_replay", None)

    rng.shuffle(selected)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in selected:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    sub_counts = Counter(str(r.get("subsource") or r.get("source")) for r in selected)
    tool_examples = sum(1 for r in selected if r.get("tools"))
    tool_call_turns = sum(
        1 for r in selected if any(m.get("tool_calls") for m in r.get("messages", []))
    )

    manifest = {
        "input": str(args.input),
        "output": str(args.output),
        "total_examples": len(selected),
        "counts": {
            "linguistics_if": n_ling,
            "pt_culture": n_cult,
            "everyday_conv_pt": n_ev,
            "nemotron_math": n_math,
            "nemotron_swe": n_swe,
            "self_replay_total": n_sr,
        },
        "tool_examples_with_schema": tool_examples,
        "tool_examples_pct": round(tool_examples / max(len(selected), 1) * 100.0, 2),
        "tool_examples_with_tool_call": tool_call_turns,
        "subsource_breakdown": dict(sub_counts),
        "seed": args.seed,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
