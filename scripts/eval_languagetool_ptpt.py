#!/usr/bin/env python3
"""Avalia o LanguageTool local (`pt-PT`) contra as falhas reais anotadas nas duas auditorias (B.7, Ciclo 3).

Critério pré-registado (`docs/PHASE5_CYCLE3_PLAN.md` §3):
  - Mede a taxa de deteção (recall) do LanguageTool local `pt-PT` sobre os spans errados exatos
    anotados nas auditorias (`data/benchmarks/ptpt_minimal_pairs_ruler/ruler.jsonl`), verificando
    se alguma correspondência do LanguageTool sobrepõe o intervalo `[span_start, span_end]` de `wrong_span`.
  - Mede também a taxa de falsos positivos nas frases corrigidas correspondentes (`correct_sentence`).
  - **Só entra como filtro no pipeline se apanhar `>= 25%` das falhas anotadas.**
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ruler", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--language", default="pt-PT")
    args = ap.parse_args()

    import language_tool_python

    items = [json.loads(l) for l in args.ruler.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[INFO] A iniciar LanguageTool local ({args.language}) para {len(items)} falhas anotadas...", flush=True)
    t0 = time.perf_counter()
    tool = language_tool_python.LanguageTool(args.language)
    print(f"[OK] LanguageTool pronto em {time.perf_counter() - t0:.1f}s.", flush=True)

    detected_span = 0
    detected_any_in_sent = 0
    fp_on_correct_span = 0
    fp_any_in_correct_sent = 0
    by_cat_total: Counter[str] = Counter()
    by_cat_hit_span: Counter[str] = Counter()
    by_cat_hit_any: Counter[str] = Counter()
    rule_hits: Counter[str] = Counter()
    sample_hits: list[dict[str, Any]] = []
    sample_misses: list[dict[str, Any]] = []

    try:
        for idx, it in enumerate(items, start=1):
            cat = it["category"]
            w_sent = it["wrong_sentence"]
            c_sent = it["correct_sentence"]
            w_span = it["wrong_span"]
            c_span = it["correct_span"]
            by_cat_total[cat] += 1

            s_start = w_sent.find(w_span)
            s_end = s_start + len(w_span) if s_start >= 0 else -1

            w_matches = tool.check(w_sent)
            hit_exact = False
            matched_rules = []
            for m in w_matches:
                m_start = m.offset
                m_end = m.offset + m.error_length
                # Sobreposição de intervalos com o span errado
                if s_start >= 0 and max(s_start, m_start) < min(s_end, m_end):
                    hit_exact = True
                    rid = getattr(m, "rule_id", None) or getattr(m, "ruleId", "UNKNOWN")
                    matched_rules.append(rid)
                    rule_hits[rid] += 1

            if hit_exact:
                detected_span += 1
                by_cat_hit_span[cat] += 1
                if len(sample_hits) < 15:
                    sample_hits.append(
                        {"id": it["id"], "cat": cat, "wrong_span": w_span, "correct_span": c_span, "rules": matched_rules}
                    )
            else:
                if len(sample_misses) < 15:
                    sample_misses.append({"id": it["id"], "cat": cat, "wrong_span": w_span, "correct_span": c_span})

            if w_matches:
                detected_any_in_sent += 1
                by_cat_hit_any[cat] += 1

            # Verificar falsos positivos na frase corrigida
            c_start = c_sent.find(c_span)
            c_end = c_start + len(c_span) if c_start >= 0 else -1
            c_matches = tool.check(c_sent)
            if c_matches:
                fp_any_in_correct_sent += 1
            for m in c_matches:
                if c_start >= 0 and max(c_start, m.offset) < min(c_end, m.offset + m.error_length):
                    fp_on_correct_span += 1
                    break

            if idx % 100 == 0 or idx == len(items):
                print(f"  [LT] {idx}/{len(items)} | span_recall={100*detected_span/idx:.1f}%", flush=True)
    finally:
        tool.close()

    n = max(1, len(items))
    recall_span_pct = round(100.0 * detected_span / n, 2)
    recall_any_pct = round(100.0 * detected_any_in_sent / n, 2)
    fp_span_pct = round(100.0 * fp_on_correct_span / n, 2)
    fp_sent_pct = round(100.0 * fp_any_in_correct_sent / n, 2)
    by_cat_summary = {
        c: {
            "total": by_cat_total[c],
            "span_hits": by_cat_hit_span[c],
            "span_recall_pct": round(100.0 * by_cat_hit_span[c] / max(1, by_cat_total[c]), 2),
            "any_sent_hits": by_cat_hit_any[c],
            "any_sent_recall_pct": round(100.0 * by_cat_hit_any[c] / max(1, by_cat_total[c]), 2),
        }
        for c in sorted(by_cat_total)
    }

    report = {
        "language": args.language,
        "ruler_path": str(args.ruler),
        "total_annotated_failures": len(items),
        "span_exact_hits": detected_span,
        "span_exact_recall_pct": recall_span_pct,
        "any_match_in_wrong_sentence_hits": detected_any_in_sent,
        "any_match_in_wrong_sentence_pct": recall_any_pct,
        "fp_on_correct_span_count": fp_on_correct_span,
        "fp_on_correct_span_pct": fp_span_pct,
        "fp_any_in_correct_sentence_count": fp_any_in_correct_sent,
        "fp_any_in_correct_sentence_pct": fp_sent_pct,
        "passed_25pct_threshold": recall_span_pct >= 25.0,
        "by_category": by_cat_summary,
        "top_rules_triggered": dict(rule_hits.most_common(15)),
        "sample_hits": sample_hits,
        "sample_misses": sample_misses,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"sample_hits", "sample_misses"}}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
