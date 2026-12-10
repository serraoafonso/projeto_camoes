#!/usr/bin/env python3
"""Desoculta e agrega os vereditos da Revisão Humana Cega A/B (Regra de Ouro 3)."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def score_blind_verdicts(
    verdicts_rows: list[dict[str, str]],
    answer_key: dict[str, Any],
) -> dict[str, Any]:
    key_by_pair = {p["pair_id"]: p for p in answer_key["pairs"]}
    by_matchup: dict[str, dict[str, Any]] = {}

    per_item: list[dict[str, Any]] = []
    reviewers: set[str] = set()
    completed = 0

    for row in verdicts_rows:
        pid = (row.get("pair_id") or "").strip()
        if pid not in key_by_pair:
            continue
        meta = key_by_pair[pid]
        pt_v = (row.get("pt_pt_winner") or "").strip().upper()
        ov_v = (row.get("overall_winner") or "").strip().upper()
        if pt_v not in {"A", "B", "TIE"} and ov_v not in {"A", "B", "TIE"}:
            continue

        completed += 1
        rev = (row.get("revisor_nome") or "").strip()
        if rev:
            reviewers.add(rev)

        matchup = meta["matchup"]
        cand = meta["candidate_label"]
        opp = meta["opponent_label"]
        model_a = meta["model_a"]
        model_b = meta["model_b"]

        bucket = by_matchup.setdefault(
            matchup,
            {
                "candidate": cand,
                "opponent": opp,
                "n": 0,
                "pt_pt": defaultdict(int),
                "overall": defaultdict(int),
            },
        )
        bucket["n"] += 1

        def _resolve(choice: str) -> str:
            if choice == "A":
                return "candidate" if model_a == cand else "opponent"
            if choice == "B":
                return "candidate" if model_b == cand else "opponent"
            if choice == "TIE":
                return "tie"
            return "missing"

        pt_res = _resolve(pt_v)
        ov_res = _resolve(ov_v)
        bucket["pt_pt"][pt_res] += 1
        bucket["overall"][ov_res] += 1

        per_item.append(
            {
                "pair_id": pid,
                "item_id": meta["item_id"],
                "matchup": matchup,
                "model_a": model_a,
                "model_b": model_b,
                "raw_pt_pt": pt_v,
                "raw_overall": ov_v,
                "resolved_pt_pt": pt_res,
                "resolved_overall": ov_res,
                "notes": (row.get("notas") or "").strip(),
            }
        )

    summary_matchups: dict[str, Any] = {}
    for matchup, data in by_matchup.items():
        n = data["n"]
        pt = dict(data["pt_pt"])
        ov = dict(data["overall"])
        summary_matchups[matchup] = {
            "candidate": data["candidate"],
            "opponent": data["opponent"],
            "n": n,
            "pt_pt": {
                "candidate_wins": pt.get("candidate", 0),
                "opponent_wins": pt.get("opponent", 0),
                "ties": pt.get("tie", 0),
                "candidate_win_rate": round(pt.get("candidate", 0) / n, 4) if n else 0.0,
            },
            "overall": {
                "candidate_wins": ov.get("candidate", 0),
                "opponent_wins": ov.get("opponent", 0),
                "ties": ov.get("tie", 0),
                "candidate_win_rate": round(ov.get("candidate", 0) / n, 4) if n else 0.0,
            },
        }

    return {
        "completed_pairs": completed,
        "total_pairs": len(answer_key["pairs"]),
        "reviewers": sorted(reviewers),
        "matchups": summary_matchups,
        "items": per_item,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Calcular placar desocultado da revisão humana A/B")
    parser.add_argument("--verdicts-csv", type=Path, required=True)
    parser.add_argument("--answer-key", type=Path, default=Path("results/human_review_v11_ab/answer_key.json"))
    parser.add_argument("--output-json", type=Path, default=Path("results/human_review_v11_ab/human_ab_summary.json"))
    args = parser.parse_args()

    answer_key = json.loads(args.answer_key.read_text(encoding="utf-8"))
    with args.verdicts_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    report = score_blind_verdicts(rows, answer_key)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Revisão Humana Cega A/B — {report['completed_pairs']}/{report['total_pairs']} pares concluídos")
    if report["reviewers"]:
        print(f"Revisores: {', '.join(report['reviewers'])}")
    print("")
    for matchup, m in report["matchups"].items():
        pt = m["pt_pt"]
        ov = m["overall"]
        print(f"### {matchup} (n={m['n']})")
        print(
            f"  pt-PT:  {pt['candidate_wins']}-{pt['opponent_wins']}-{pt['ties']} "
            f"({pt['candidate_win_rate']*100:.1f}% vitórias {m['candidate']})"
        )
        print(
            f"  Global: {ov['candidate_wins']}-{ov['opponent_wins']}-{ov['ties']} "
            f"({ov['candidate_win_rate']*100:.1f}% vitórias {m['candidate']})"
        )
    print(f"\nRelatório guardado em {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
