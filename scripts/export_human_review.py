#!/usr/bin/env python3
"""Fase 2 — Controlo Final Obrigatório: exportação de amostra para leitura humana (~100 conversas).

Gera uma folha de revisão em CSV + Markdown a partir dos traces de avaliação (`p3b3.jsonl`
ou outros traces JSONL) para revisão cega por membros do Departamento de IA da JuniorAI.

Regra de Ouro 3: Humanos leem antes de publicar — métricas automáticas enganam.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Exportar conversas para revisão humana (Controlo Final)")
    parser.add_argument("--trace-file", type=Path, required=True, help="Ficheiro traces/p3b3.jsonl.")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results/human_review"))
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.trace_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    sample = rows[: min(args.sample_size, len(rows))]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "review_sheet.csv"
    md_path = args.output_dir / "conversations_to_read.md"

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "item_id",
                "detector_mean_pt_br",
                "revisor_nome",
                "fidelidade_pt_pt_1_a_5",
                "utilidade_1_a_5",
                "drift_detetado_s_n",
                "notas",
            ]
        )
        for row in sample:
            drift_score = (row.get("detector_drift") or {}).get("mean_pt_br_score", "")
            writer.writerow([row.get("id", ""), drift_score, "", "", "", "", ""])

    md_lines = [
        "# Revisão Humana — Projeto CAMÕES",
        "",
        f"Total de conversas nesta amostra: **{len(sample)}** (origem: `{args.trace_file}`).",
        "Preenche a classificação correspondente em `review_sheet.csv`.",
        "",
    ]
    for idx, row in enumerate(sample, start=1):
        md_lines.append(f"## {idx}. Conversa `{row.get('id', idx)}`")
        md_lines.append("")
        user_turns = row.get("user_turns") or []
        asst_turns = row.get("assistant_turns") or []
        for t_i, (u, a) in enumerate(zip(user_turns, asst_turns), start=1):
            md_lines.append(f"**Turno {t_i} — Utilizador:** {u}")
            md_lines.append("")
            md_lines.append(f"**Turno {t_i} — Assistente:**\n{a}")
            md_lines.append("")
        md_lines.append("---")
        md_lines.append("")

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Exportadas {len(sample)} conversas -> {md_path} e {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
