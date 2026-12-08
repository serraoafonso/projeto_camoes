#!/usr/bin/env python3
"""Constrói o dataset SFT limpo da Fase 1 (Camada 1) com descontaminação + Replay.

Fontes públicas do AMALIA reutilizadas:
- `amalia-llm/ptpt-linguistics-if` (instruções linguísticas pt-PT)
- `amalia-llm/PT-Culture_Data` (cultura e património português)
- Replay (10%–20%): exemplos de raciocínio/matemática/código (`AMALIA-LLM-0626-SFT-Dataset`
  ou ficheiro local gerado pelo próprio modelo base).

Uso:
    python scripts/build_phase1_datasets.py --max-culture 3000 --replay-ratio 0.15
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from camoes.data.phase1_lab import (
    build_benchmark_ngram_index,
    filter_sft_records,
    load_amalia_pt_culture,
    load_amalia_pt_linguistics_if,
    load_amalia_sft_replay_subset,
    mix_with_replay,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fase 1 — Construir dataset SFT limpo com Replay")
    parser.add_argument("--output-dir", type=Path, default=Path("data/phase1"))
    parser.add_argument("--max-culture", type=int, default=3000)
    parser.add_argument("--max-replay-fetch", type=int, default=800)
    parser.add_argument("--replay-file", type=Path, default=None, help="JSONL local de self-replay do modelo base.")
    parser.add_argument("--replay-ratio", type=float, default=0.15, help="Fração de replay (0.10–0.20).")
    parser.add_argument("--max-pt-br-score", type=float, default=0.10)
    parser.add_argument("--ngram", type=int, default=13)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("1/4 A construir índice de descontaminação n-grams de todos os benchmarks...")
    bench_ngrams = build_benchmark_ngram_index(n=args.ngram)
    print(f"    Índice pronto: {len(bench_ngrams):,} {args.ngram}-grams protegidos.")

    print("2/4 A filtrar amalia-llm/ptpt-linguistics-if...")
    ling_raw = load_amalia_pt_linguistics_if()
    ling_clean, ling_stats = filter_sft_records(
        ling_raw,
        source_name="amalia-llm/ptpt-linguistics-if",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=args.max_pt_br_score,
        ngram=args.ngram,
    )

    print(f"3/4 A filtrar amalia-llm/PT-Culture_Data (até {args.max_culture} linhas)...")
    cult_raw = load_amalia_pt_culture(max_rows=args.max_culture)
    cult_clean, cult_stats = filter_sft_records(
        cult_raw,
        source_name="amalia-llm/PT-Culture_Data",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=args.max_pt_br_score,
        ngram=args.ngram,
    )

    print("4/4 A preparar Replay de proteção de inteligência...")
    if args.replay_file and args.replay_file.exists():
        rep_raw = [
            json.loads(line)
            for line in args.replay_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rep_source = str(args.replay_file)
    else:
        rep_raw = load_amalia_sft_replay_subset(max_rows=args.max_replay_fetch)
        rep_source = "amalia-llm/AMALIA-LLM-0626-SFT-Dataset:ramp_down"

    # No Replay técnico (matemática/código, frequentemente bilingue) descontaminamos rigorosamente
    # mas permitimos texto técnico sem rejeitar inglês/código.
    rep_clean, rep_stats = filter_sft_records(
        rep_raw,
        source_name=rep_source,
        bench_ngrams=bench_ngrams,
        max_pt_br_score=1.0,
        ngram=args.ngram,
    )

    pt_pt_pool = ling_clean + cult_clean
    final_sft = mix_with_replay(
        pt_pt_pool,
        rep_clean,
        replay_ratio=args.replay_ratio,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.output_dir / "camoes_sft_clean.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in final_sft:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "output_file": str(out_jsonl),
        "total_examples": len(final_sft),
        "pt_pt_examples": len(pt_pt_pool),
        "replay_examples_added": len(final_sft) - len(pt_pt_pool),
        "effective_replay_ratio": round(
            (len(final_sft) - len(pt_pt_pool)) / max(len(final_sft), 1), 4
        ),
        "ngram": args.ngram,
        "max_pt_br_score": args.max_pt_br_score,
        "seed": args.seed,
        "sources": [ling_stats.to_dict(), cult_stats.to_dict(), rep_stats.to_dict()],
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
