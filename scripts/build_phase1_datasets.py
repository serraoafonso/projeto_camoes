#!/usr/bin/env python3
"""Constrói o dataset SFT equilibrado da Fase 1 (Camada 1) com descontaminação + Replay técnico real.

Mistura equilibrada (Qualidade > Quantidade):
1. Cultura portuguesa (`amalia-llm/PT-Culture_Data`, ~3 000 exemplos)
2. Rigor linguístico pt-PT (`amalia-llm/ptpt-linguistics-if`, ~555 exemplos)
3. Conversa quotidiana multi-turno em pt-PT (`amalia-llm/smoltalk2_everyday_conv_pt`, ~2 000 exemplos)
4. Replay técnico REAL (15%–20%):
   - Matemática (`amalia-llm/amalia-Nemotron-SFT-Math-v3`)
   - Engenharia de software / código (`amalia-llm/amalia-Nemotron-SFT-SWE-v2`)
   - Self-replay do modelo base (`data/phase1/self_replay_qwen35.jsonl`: tool-calling nativo,
     `<think>` e código explicado em pt-PT — garantido a 100% na mistura final!)

Uso:
    python scripts/build_phase1_datasets.py \
      --max-culture 3000 --max-everyday 2000 \
      --max-math-replay 700 --max-swe-replay 500 \
      --self-replay-file data/phase1/self_replay_qwen35.jsonl \
      --replay-ratio 0.18
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from camoes.data.phase1_lab import (
    build_benchmark_ngram_index,
    filter_sft_records,
    load_amalia_everyday_conv_pt,
    load_amalia_pt_culture,
    load_amalia_pt_linguistics_if,
    load_nemotron_math_replay,
    load_nemotron_swe_replay,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fase 1 — Construir dataset SFT equilibrado com Replay real")
    parser.add_argument("--output-dir", type=Path, default=Path("data/phase1"))
    parser.add_argument("--max-culture", type=int, default=3000)
    parser.add_argument("--max-everyday", type=int, default=2000)
    parser.add_argument("--max-math-replay", type=int, default=700)
    parser.add_argument("--max-swe-replay", type=int, default=500)
    parser.add_argument(
        "--self-replay-file",
        type=Path,
        default=Path("data/phase1/self_replay_qwen35.jsonl"),
        help="JSONL local de self-replay do modelo base (tools + thinking + código).",
    )
    parser.add_argument("--replay-ratio", type=float, default=0.18, help="Fração alvo de replay (0.15–0.20).")
    parser.add_argument("--max-pt-br-score", type=float, default=0.10)
    parser.add_argument("--ngram", type=int, default=13)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("1/6 A construir índice de descontaminação n-grams de todos os benchmarks...")
    bench_ngrams = build_benchmark_ngram_index(n=args.ngram)
    print(f"    Índice pronto: {len(bench_ngrams):,} {args.ngram}-grams protegidos.")

    print("2/6 A filtrar amalia-llm/ptpt-linguistics-if...")
    ling_clean, ling_stats = filter_sft_records(
        load_amalia_pt_linguistics_if(),
        source_name="amalia-llm/ptpt-linguistics-if",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=args.max_pt_br_score,
        ngram=args.ngram,
    )

    print(f"3/6 A filtrar amalia-llm/PT-Culture_Data (até {args.max_culture} exemplos)...")
    cult_clean, cult_stats = filter_sft_records(
        load_amalia_pt_culture(max_rows=args.max_culture + 300),
        source_name="amalia-llm/PT-Culture_Data",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=args.max_pt_br_score,
        ngram=args.ngram,
        max_keep=args.max_culture,
    )

    print(f"4/6 A filtrar amalia-llm/smoltalk2_everyday_conv_pt (até {args.max_everyday} conversas)...")
    ev_clean, ev_stats = filter_sft_records(
        load_amalia_everyday_conv_pt(max_rows=args.max_everyday + 500),
        source_name="amalia-llm/smoltalk2_everyday_conv_pt",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=args.max_pt_br_score,
        ngram=args.ngram,
        max_keep=args.max_everyday,
    )

    print("5/6 A carregar e descontaminar Replay técnico real (Math + SWE)...")
    math_clean, math_stats = filter_sft_records(
        load_nemotron_math_replay(max_rows=args.max_math_replay),
        source_name="amalia-llm/amalia-Nemotron-SFT-Math-v3",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=1.0,  # Matemática técnica bilingue
        ngram=args.ngram,
    )
    swe_clean, swe_stats = filter_sft_records(
        load_nemotron_swe_replay(max_rows=args.max_swe_replay),
        source_name="amalia-llm/amalia-Nemotron-SFT-SWE-v2",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=1.0,  # Engenharia de software/código
        ngram=args.ngram,
    )

    self_replay_clean = []
    sources_stats = [
        ling_stats.to_dict(),
        cult_stats.to_dict(),
        ev_stats.to_dict(),
        math_stats.to_dict(),
        swe_stats.to_dict(),
    ]
    if args.self_replay_file and args.self_replay_file.exists():
        print(f"6/6 A incluir self-replay do modelo base ({args.self_replay_file})...")
        sr_raw = [
            json.loads(line)
            for line in args.self_replay_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self_replay_clean, sr_stats = filter_sft_records(
            sr_raw,
            source_name=str(args.self_replay_file),
            bench_ngrams=bench_ngrams,
            max_pt_br_score=args.max_pt_br_score,
            ngram=args.ngram,
        )
        sources_stats.append(sr_stats.to_dict())
    else:
        print("6/6 Sem ficheiro local de self-replay (usa scripts/generate_self_replay.py para adicionar tools/thinking).")

    rng = random.Random(args.seed)
    pt_pt_pool = ling_clean + cult_clean + ev_clean
    target_replay = int(round(len(pt_pt_pool) * args.replay_ratio / (1.0 - args.replay_ratio)))

    # Garante 100% do self-replay (tools + thinking + código pt-PT) e completa com Math + SWE equilibrados
    tech_pool = math_clean + swe_clean
    rng.shuffle(tech_pool)
    remaining_slots = max(0, target_replay - len(self_replay_clean))
    selected_replay = self_replay_clean + tech_pool[:remaining_slots]

    final_sft = pt_pt_pool + selected_replay
    rng.shuffle(final_sft)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.output_dir / "camoes_sft_clean.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in final_sft:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "output_file": str(out_jsonl),
        "total_examples": len(final_sft),
        "pt_pt_examples": len(pt_pt_pool),
        "pt_pt_breakdown": {
            "linguistics_if": len(ling_clean),
            "pt_culture": len(cult_clean),
            "everyday_conv_pt": len(ev_clean),
        },
        "replay_examples_added": len(selected_replay),
        "replay_breakdown": {
            "self_replay_tools_thinking_code": len(self_replay_clean),
            "nemotron_math_swe": len(selected_replay) - len(self_replay_clean),
        },
        "effective_replay_ratio": round(len(selected_replay) / max(len(final_sft), 1), 4),
        "ngram": args.ngram,
        "max_pt_br_score": args.max_pt_br_score,
        "seed": args.seed,
        "sources": sources_stats,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
