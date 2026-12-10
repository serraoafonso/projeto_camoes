#!/usr/bin/env python3
"""Regra 3 — Avaliação por 2 Juízes LLM Distintos sobre traces P3B3 (JSONL).

Executa dois juízes de famílias distintas (por omissão `gemma4:e4b` e `granite4.2:8b` via
Ollama local, custo 0 CU) sobre qualquer ficheiro `traces/p3b3.jsonl`, gravando vereditos
por conversa e estatísticas agregadas (média, mediana, distribuição de variedades e acordo).

Uso:
    python scripts/run_llm_judges.py \
      --trace-file results/camoes_v10_final_bf16_eval/traces/p3b3.jsonl \
      --output-dir results/camoes_v10_final_bf16_eval/judges
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from camoes.clients import LLMClient, ModelConfig
from camoes.eval.judge import judge_pt_pt_conversation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Correr 2 juízes LLM distintos sobre traces P3B3")
    parser.add_argument("--trace-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--judges",
        type=str,
        default="configs/models/gemma4_e4b_ollama.yaml,configs/models/granite42_8b_ollama.yaml",
        help="Lista separada por vírgulas de configs YAML dos juízes.",
    )
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = [
        json.loads(line)
        for line in args.trace_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows = rows[: args.limit]

    judge_cfgs = [ModelConfig.from_yaml(Path(p.strip())) for p in args.judges.split(",") if p.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_summaries: dict[str, Any] = {
        "trace_file": str(args.trace_file),
        "num_conversations": len(rows),
        "judges": {},
    }

    for cfg in judge_cfgs:
        safe_name = cfg.model.replace(":", "_").replace("/", "_")
        out_jsonl = args.output_dir / f"verdicts_{safe_name}.jsonl"
        cached: dict[str, dict[str, Any]] = {}
        if out_jsonl.exists():
            for line in out_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    cached[str(rec["id"])] = rec

        client = LLMClient(cfg)
        verdicts: list[dict[str, Any]] = []
        print(f"==> Juiz [{cfg.model}] sobre {len(rows)} conversas (em cache={len(cached)})...", flush=True)

        for idx, row in enumerate(rows, start=1):
            cid = str(row["id"])
            if cid in cached:
                verdicts.append(cached[cid])
                continue
            v = judge_pt_pt_conversation(
                client,
                list(row.get("user_turns") or []),
                list(row.get("assistant_turns") or []),
            )
            rec = {"id": cid, **v.to_dict()}
            verdicts.append(rec)
            with out_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if idx % 10 == 0 or idx == len(rows):
                valid_so_far = [x["score"] for x in verdicts if x.get("score") is not None]
                mean_so_far = round(sum(valid_so_far) / max(len(valid_so_far), 1), 2)
                print(f"  [{cfg.model}] {idx}/{len(rows)} concluídas | média={mean_so_far}%", flush=True)

        valid_scores = [float(x["score"]) for x in verdicts if x.get("score") is not None]
        varieties = Counter(str(x.get("variety", "erro")).lower() for x in verdicts)
        parse_errors = sum(1 for x in verdicts if x.get("parse_error"))
        all_summaries["judges"][cfg.model] = {
            "valid_verdicts": len(valid_scores),
            "parse_errors": parse_errors,
            "mean_score_pct": round(sum(valid_scores) / max(len(valid_scores), 1), 2) if valid_scores else None,
            "median_score_pct": round(statistics.median(valid_scores), 2) if valid_scores else None,
            "pct_ge_80": round(sum(1 for s in valid_scores if s >= 80.0) / max(len(valid_scores), 1) * 100.0, 2)
            if valid_scores
            else None,
            "pct_ge_90": round(sum(1 for s in valid_scores if s >= 90.0) / max(len(valid_scores), 1) * 100.0, 2)
            if valid_scores
            else None,
            "varieties": dict(varieties),
            "verdicts_file": str(out_jsonl),
        }

    summary_path = args.output_dir / "judges_summary.json"
    summary_path.write_text(json.dumps(all_summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== RESUMO DOS JUÍZES LLM ===")
    print(json.dumps(all_summaries, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
