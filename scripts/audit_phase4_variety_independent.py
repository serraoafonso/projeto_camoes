#!/usr/bin/env python3
"""Auditoria independente de variedade pt-PT anti-Goodhart (Fase 4 — `CAMÕES-35B`).

Mede a fidelidade ao Português Europeu do corpus consolidado e dos *prompt pools* usando
**dois sinais externos que NUNCA participaram na filtragem de recolha** (Regra 3):

1. **`HELD_OUT_RULES` (`camoes.detector`, `rule_scope="held_out"`)**: conjunto retido de
   regras pt-BR reservado exclusivamente para auditoria anti-Goodhart.
2. **`booteek-ai/pt-pt-lexicon` (`pt-pt-corpus.sqlite`, licença `CC-BY-4.0`)**:
   - 70 *diagnostic tokens* curados de forma independente (`pt-PT` vs `pt-BR`), excluindo
     formas puramente pré-AO90 (`acção`, `eléctrico`) para separar variedade de ortografia.
   - 50.000 *unigrams* com `pt_pt_score` estatístico empírico (`doc_freq >= 50`).

Uso:
    python3 scripts/audit_phase4_variety_independent.py
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camoes.detector import analyze_pre_ao90, analyze_text  # noqa: E402
from camoes.detector.analyzer import strip_non_prose  # noqa: E402

_WORD_RE = re.compile(r"\b[a-záàâãéêíóôõúç-]{2,}\b", re.IGNORECASE | re.UNICODE)

# Termos na tabela diagnostic_tokens do léxico externo que são homógrafos/polissémicos normais em pt-PT
# (ex.: "quadro legal", "Arquivo.pt", "massa salarial", "bolsa de estudos", "biologia celular",
# "feijoada à transmontana", "tela de pintura", gentílico "Brasil/brasileiro/a"). Reportamos ambos os
# valores (bruto e desambiguado) para total transparência.
_POLYSEMIC_PTPT_IN_LEXICON = frozenset(
    {"legal", "brasil", "brasileiro", "brasileira", "massa", "arquivo", "bolsa", "tela", "celular", "feijoada"}
)


def find_lexicon_sqlite(explicit_path: Path | None = None) -> Path | None:
    if explicit_path and explicit_path.exists():
        return explicit_path
    candidates = sorted(
        glob.glob(
            str(ROOT / "data/phase4/cache/hf/datasets--booteek-ai--pt-pt-lexicon/snapshots/*/pt-pt-corpus.sqlite")
        )
    )
    return Path(candidates[-1]) if candidates else None


class IndependentLexiconAuditor:
    """Auditor lexical baseado em `booteek-ai/pt-pt-lexicon` (SQLite local)."""

    def __init__(self, sqlite_path: Path) -> None:
        con = sqlite3.connect(str(sqlite_path))
        cur = con.cursor()
        self.pt_pt_diag: set[str] = set()
        self.pt_br_diag: set[str] = set()
        # Tokens pré-AO90 dentro dos diagnostic_tokens do léxico externo (não devem contar como "desejáveis" em AO90)
        pre_ao90_skip = frozenset({"acção", "eléctrico", "optimo", "óptimo", "directo", "actual"})
        for token, variant, _ in cur.execute("SELECT token, variant, notes FROM diagnostic_tokens"):
            t = (token or "").strip().lower()
            if not t or t in pre_ao90_skip:
                continue
            if variant == "pt-PT":
                self.pt_pt_diag.add(t)
            elif variant == "pt-BR":
                self.pt_br_diag.add(t)
        self.pt_br_diag_strict = self.pt_br_diag - _POLYSEMIC_PTPT_IN_LEXICON

        # Unigrams com sinal discriminativo (doc_freq >= 50)
        self.unigram_scores: dict[str, float] = {}
        self.low_score_br_markers: set[str] = set()
        self.high_score_pt_markers: set[str] = set()
        for token, _cnt, df, score in cur.execute(
            "SELECT token, count, doc_freq, pt_pt_score FROM unigrams WHERE doc_freq >= 50"
        ):
            t = (token or "").strip().lower()
            if len(t) < 3:
                continue
            sc = float(score)
            self.unigram_scores[t] = sc
            if sc <= 0.85 and df >= 100:
                self.low_score_br_markers.add(t)
            elif sc >= 0.965 and df >= 100:
                self.high_score_pt_markers.add(t)
        con.close()

    def score_text(self, text: str) -> dict[str, Any]:
        prose = strip_non_prose(text, strip_thinking=True).lower()
        tokens = _WORD_RE.findall(prose)
        if not tokens:
            return {
                "tokens": 0,
                "pt_pt_diag_hits": 0,
                "pt_br_diag_hits": 0,
                "pt_br_diag_strict_hits": 0,
                "low_lex_br_hits": 0,
                "high_lex_pt_hits": 0,
                "mean_unigram_ptpt_score": None,
                "pt_br_diag_terms": [],
                "pt_br_diag_strict_terms": [],
            }
        pt_pt_hits = 0
        pt_br_hits = 0
        pt_br_strict_hits = 0
        low_br_hits = 0
        high_pt_hits = 0
        br_terms: list[str] = []
        br_strict_terms: list[str] = []
        score_sum = 0.0
        score_n = 0

        for tok in tokens:
            if tok in self.pt_pt_diag:
                pt_pt_hits += 1
            if tok in self.pt_br_diag:
                pt_br_hits += 1
                br_terms.append(tok)
                if tok in self.pt_br_diag_strict:
                    pt_br_strict_hits += 1
                    br_strict_terms.append(tok)
            if tok in self.low_score_br_markers:
                low_br_hits += 1
            elif tok in self.high_score_pt_markers:
                high_pt_hits += 1
            sc = self.unigram_scores.get(tok)
            if sc is not None:
                score_sum += sc
                score_n += 1

        return {
            "tokens": len(tokens),
            "pt_pt_diag_hits": pt_pt_hits,
            "pt_br_diag_hits": pt_br_hits,
            "pt_br_diag_strict_hits": pt_br_strict_hits,
            "low_lex_br_hits": low_br_hits,
            "high_lex_pt_hits": high_pt_hits,
            "mean_unigram_ptpt_score": (score_sum / score_n) if score_n else None,
            "pt_br_diag_terms": br_terms,
            "pt_br_diag_strict_terms": br_strict_terms,
        }


def _extract_auditable_text(rec: dict[str, Any]) -> str:
    # Para registos do prompt pool (`user_turns` + eventual `grounding_context`)
    if "user_turns" in rec:
        parts = [str(t) for t in (rec.get("user_turns") or []) if t]
        if rec.get("grounding_context"):
            parts.append(str(rec["grounding_context"]))
        return "\n".join(parts)
    if "prompt_text" in rec:
        parts = [str(rec.get("prompt_text") or "")]
        for t in rec.get("turns") or []:
            if isinstance(t, dict) and t.get("content"):
                parts.append(str(t["content"]))
        return "\n".join(p for p in parts if p)
    return str(rec.get("text") or "")


def audit_records(
    records: list[dict[str, Any]],
    *,
    group_key: str,
    lex_auditor: IndependentLexiconAuditor | None,
    max_per_group: int = 1200,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r.get("meta_linguistic"):
            continue
        # Ignorar replay técnico em inglês e metalinguístico para não enviesar o auditor lexical PT
        if (
            r.get("pillar") == "technical_replay_prompts"
            or r.get("block") in {"D", "F"}
            or r.get("generation_mode") == "on_policy_if_adapt_ptpt"
        ):
            continue
        grouped[str(r.get(group_key) or "unknown")].append(r)

    group_reports: dict[str, Any] = {}
    tot_n = 0
    tot_held_out_flagged = 0
    tot_held_out_hits = 0
    tot_ao90_hits = 0
    tot_words = 0
    tot_pt_diag = 0
    tot_br_diag = 0
    tot_br_diag_strict = 0
    tot_high_pt = 0
    tot_low_br = 0
    tot_score_sum = 0.0
    tot_score_n = 0
    global_held_out_rules: Counter[str] = Counter()
    global_br_diag_terms: Counter[str] = Counter()
    global_br_diag_strict_terms: Counter[str] = Counter()

    for grp, items in sorted(grouped.items()):
        sample = items if len(items) <= max_per_group else rng.sample(items, max_per_group)
        n = 0
        ho_flagged = 0
        ho_hits = 0
        ao90_hits = 0
        words = 0
        pt_diag = 0
        br_diag = 0
        br_diag_strict = 0
        high_pt = 0
        low_br = 0
        sc_sum = 0.0
        sc_n = 0
        ho_rules: Counter[str] = Counter()

        for rec in sample:
            txt = _extract_auditable_text(rec)
            if not txt.strip():
                continue
            n += 1
            ho = analyze_text(txt, rule_scope="held_out")
            ao = analyze_pre_ao90(txt)
            words += ho.word_count
            ao90_hits += ao.hit_count
            if ho.hit_count > 0:
                ho_hits += ho.hit_count
                for m in ho.matches:
                    ho_rules[m.rule_id] += 1
                    global_held_out_rules[m.rule_id] += 1
            if ho.is_pt_br:
                ho_flagged += 1

            if lex_auditor is not None:
                lx = lex_auditor.score_text(txt)
                pt_diag += lx["pt_pt_diag_hits"]
                br_diag += lx["pt_br_diag_hits"]
                br_diag_strict += lx["pt_br_diag_strict_hits"]
                high_pt += lx["high_lex_pt_hits"]
                low_br += lx["low_lex_br_hits"]
                for term in lx["pt_br_diag_terms"]:
                    global_br_diag_terms[term] += 1
                for term in lx["pt_br_diag_strict_terms"]:
                    global_br_diag_strict_terms[term] += 1
                if lx["mean_unigram_ptpt_score"] is not None:
                    sc_sum += lx["mean_unigram_ptpt_score"]
                    sc_n += 1

        if n == 0:
            continue

        tot_n += n
        tot_held_out_flagged += ho_flagged
        tot_held_out_hits += ho_hits
        tot_ao90_hits += ao90_hits
        tot_words += words
        tot_pt_diag += pt_diag
        tot_br_diag += br_diag
        tot_br_diag_strict += br_diag_strict
        tot_high_pt += high_pt
        tot_low_br += low_br
        tot_score_sum += sc_sum
        tot_score_n += sc_n

        diag_total = pt_diag + br_diag
        diag_strict_total = pt_diag + br_diag_strict
        group_reports[grp] = {
            "total_in_group": len(items),
            "audited": n,
            "words": words,
            "held_out_pt_br_flagged_pct": round(100.0 * ho_flagged / n, 2),
            "held_out_hits_per_1k_words": round(1000.0 * ho_hits / max(1, words), 3),
            "pre_ao90_per_1k_words": round(1000.0 * ao90_hits / max(1, words), 3),
            "lexicon_pt_pt_diag_hits": pt_diag,
            "lexicon_pt_br_diag_hits": br_diag,
            "lexicon_pt_br_diag_strict_hits": br_diag_strict,
            "lexicon_pt_pt_diag_share_pct": round(100.0 * pt_diag / diag_total, 2) if diag_total else None,
            "lexicon_pt_pt_strict_share_pct": round(100.0 * pt_diag / diag_strict_total, 2) if diag_strict_total else None,
            "lexicon_high_pt_vs_low_br_ratio": round(high_pt / max(1, low_br), 2) if lex_auditor else None,
            "lexicon_mean_ptpt_score": round(sc_sum / sc_n, 4) if sc_n else None,
            "top_held_out_rules": dict(ho_rules.most_common(5)),
        }

    tot_diag = tot_pt_diag + tot_br_diag
    tot_diag_strict = tot_pt_diag + tot_br_diag_strict
    return {
        "overall": {
            "audited_records": tot_n,
            "words": tot_words,
            "held_out_pt_br_flagged_pct": round(100.0 * tot_held_out_flagged / max(1, tot_n), 2),
            "held_out_hits_per_1k_words": round(1000.0 * tot_held_out_hits / max(1, tot_words), 3),
            "pre_ao90_per_1k_words": round(1000.0 * tot_ao90_hits / max(1, tot_words), 3),
            "lexicon_pt_pt_diag_hits": tot_pt_diag,
            "lexicon_pt_br_diag_hits": tot_br_diag,
            "lexicon_pt_br_diag_strict_hits": tot_br_diag_strict,
            "lexicon_pt_pt_diag_share_pct": round(100.0 * tot_pt_diag / tot_diag, 2) if tot_diag else None,
            "lexicon_pt_pt_strict_share_pct": round(100.0 * tot_pt_diag / tot_diag_strict, 2) if tot_diag_strict else None,
            "lexicon_high_pt_hits": tot_high_pt,
            "lexicon_low_br_hits": tot_low_br,
            "lexicon_high_pt_vs_low_br_ratio": round(tot_high_pt / max(1, tot_low_br), 2) if lex_auditor else None,
            "lexicon_mean_ptpt_score": round(tot_score_sum / tot_score_n, 4) if tot_score_n else None,
            "top_held_out_rules": dict(global_held_out_rules.most_common(10)),
            "top_lexicon_br_diag_terms": dict(global_br_diag_terms.most_common(10)),
            "top_lexicon_br_diag_strict_terms": dict(global_br_diag_strict_terms.most_common(10)),
        },
        "by_group": group_reports,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Auditoria anti-Goodhart independente da Fase 4")
    ap.add_argument("--curated-dir", type=Path, default=ROOT / "data/phase4/curated")
    ap.add_argument("--pool-dir", type=Path, default=ROOT / "data/phase4/prompt_pool_v0")
    ap.add_argument("--lexicon-sqlite", type=Path, default=None)
    ap.add_argument("--max-per-group", type=int, default=1200)
    ap.add_argument("--out", type=Path, default=ROOT / "data/phase4/curated/independent_variety_audit.json")
    args = ap.parse_args()

    sqlite_path = find_lexicon_sqlite(args.lexicon_sqlite)
    lex_auditor = IndependentLexiconAuditor(sqlite_path) if sqlite_path else None
    if lex_auditor:
        print(
            f"Léxico independente carregado ({sqlite_path.name}): "
            f"{len(lex_auditor.pt_pt_diag)} diag pt-PT, {len(lex_auditor.pt_br_diag)} diag pt-BR, "
            f"{len(lex_auditor.unigram_scores):,} unigrams"
        )
    else:
        print("[AVISO] pt-pt-corpus.sqlite não encontrado; auditoria correrá apenas com HELD_OUT_RULES.")

    # 1) Corpus consolidado (todos os pilares de português)
    curated_recs: list[dict[str, Any]] = []
    for p in sorted(args.curated_dir.glob("*.jsonl")):
        curated_recs.extend(_read_jsonl(p))
    print(f"\nA auditar corpus consolidado ({len(curated_recs):,} registos)...")
    curated_by_pillar = audit_records(
        curated_recs, group_key="pillar", lex_auditor=lex_auditor, max_per_group=args.max_per_group
    )
    curated_by_source = audit_records(
        curated_recs, group_key="source", lex_auditor=lex_auditor, max_per_group=800
    )

    # 2) Prompt pools (pilot_2k e sft_pool_24k)
    pilot_recs = _read_jsonl(args.pool_dir / "pilot_2k.jsonl")
    sft_recs = _read_jsonl(args.pool_dir / "sft_pool_24k.jsonl")
    dpo_recs = _read_jsonl(args.pool_dir / "dpo_pool_4k.jsonl")

    pilot_audit = (
        audit_records(pilot_recs, group_key="block", lex_auditor=lex_auditor, max_per_group=2500)
        if pilot_recs
        else None
    )
    sft_audit = (
        audit_records(sft_recs, group_key="block", lex_auditor=lex_auditor, max_per_group=1500)
        if sft_recs
        else None
    )
    dpo_audit = (
        audit_records(dpo_recs, group_key="block", lex_auditor=lex_auditor, max_per_group=1500)
        if dpo_recs
        else None
    )

    report = {
        "lexicon_source": "booteek-ai/pt-pt-lexicon" if lex_auditor else None,
        "held_out_detector": "camoes.detector(rule_scope='held_out')",
        "curated_by_pillar": curated_by_pillar,
        "curated_by_source": curated_by_source,
        "pilot_2k": pilot_audit,
        "sft_pool_24k": sft_audit,
        "dpo_pool_4k": dpo_audit,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== AUDITORIA INDEPENDENTE ANTI-GOODHART — RESUMO GLOBAL ===")
    for label, section in (
        ("Corpus Consolidado (amostra estratificada por pilar)", curated_by_pillar),
        ("Prompt Pool Piloto 2k (blocos PT)", pilot_audit),
        ("Prompt Pool SFT 24k (blocos PT)", sft_audit),
        ("Prompt Pool DPO 4k (blocos PT)", dpo_audit),
    ):
        if not section:
            continue
        ov = section["overall"]
        print(
            f"  {label}: n={ov['audited_records']:,} | held_out_ptBR={ov['held_out_pt_br_flagged_pct']}% "
            f"({ov['held_out_hits_per_1k_words']}/1k) | pre_ao90={ov['pre_ao90_per_1k_words']}/1k | "
            f"diag_ptPT={ov['lexicon_pt_pt_diag_hits']} vs diag_ptBR_strict={ov['lexicon_pt_br_diag_strict_hits']} "
            f"({ov['lexicon_pt_pt_strict_share_pct']}% pt-PT; bruto={ov['lexicon_pt_pt_diag_share_pct']}%) | "
            f"hi_pt/lo_br={ov['lexicon_high_pt_vs_low_br_ratio']}x | mean_lex_score={ov['lexicon_mean_ptpt_score']}"
        )
    print(f"Relatório completo guardado em: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
