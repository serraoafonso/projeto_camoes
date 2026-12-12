#!/usr/bin/env python3
"""Construtor do dataset SFT cirúrgico `CAMÕES-v1.2-SFT-BF16` — 100% Apache-2.0 / permissivo.

Evolução cirúrgica sobre a `v1.1` (sem alterar scripts antigos):
1. Limpeza dos deslizes subtis identificados na auditoria cega Opus 5.5 + P3B3:
   - 30 novas sementes quotidianas `ev12_*` (sanita/autoclismo/canalizador/lixívia/fumo/fuga de água,
     fato de banho/fecho éclair/fato/collants/atacadores, courgette/alho-francês/orégãos/brócolos/
     sandes/fiambre, berma/travões/bagageira, descolagem/aterragem/bagagem de porão, prolongamento,
     comummente) filtradas com o detetor `rules.py` reforçado v1.2.
   - Catálogo contrastivo expandido v1.2 (`cloze` + `choice` + `rewrite`, 0 overlap com pt_c / alba_mcq).
2. Recuperação de densidade cultural (`cultura_viva >= 62%`) mantendo respostas ricas:
   - Reintroduz ~160 factos culturais curtos (`QA_Short` / `Verification`) de `amalia-llm/PT-Culture_Data`
     descontaminados, junto com ~620 `QA_Long`/`Cultural_Context`/`Comparison` e ~380 `MultiTurn` ricos.
3. Proteção rigorosa da Regra 2 (`>= 10,0%` tool-calling garantido) e descontaminação 13-grams
   contra TODOS os benchmarks, incluindo `xstest_ptpt` e os exames oficiais `iave_clean` (2025–2026).

Uso:
    python scripts/build_v12_sft_dataset.py --cache-only-everyday
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from camoes.data.concise_pt_catalog import build_concise_everyday_dialogues
from camoes.data.dpo_builder import build_discriminative_pairs, trim_to_clean_ending
from camoes.data.loaders import load_alba_mcq, load_pt_c, load_xstest_ptpt
from camoes.data.phase1_lab import (
    build_benchmark_ngram_index,
    extract_ngrams,
    filter_sft_records,
)
from camoes.data.v10_clean import (
    V10_SOURCE_METADATA,
    assert_v10_record_compliant,
    load_nemotron_swe_permissive,
    load_openr1_math_apache2,
    load_pt_culture_stratified,
)
from camoes.detector.analyzer import analyze_text
from camoes.detector.ao90 import analyze_pre_ao90

_CJK_OR_FOREIGN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\u0400-\u04ff]")


def _record_has_pre_ao90_or_cjk(row: dict[str, Any]) -> bool:
    for msg in row.get("messages") or []:
        txt = str(msg.get("content") or "")
        if _CJK_OR_FOREIGN_RE.search(txt):
            return True
        if msg.get("role") == "assistant" and analyze_pre_ao90(txt).has_pre_ao90:
            return True
    return False


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[str(row["id"])] = row
    return out


def _clean_everyday_dialogue(row: dict[str, Any]) -> dict[str, Any] | None:
    """Limpa caudas truncadas em cada turno do assistente, garantindo finais completos e pt_br_score==0."""
    msgs = list(row.get("messages") or [])
    cleaned_msgs: list[dict[str, Any]] = []
    asst_kept = 0
    for msg in msgs:
        role = msg.get("role")
        if role == "assistant":
            raw_txt = str(msg.get("content") or "")
            trimmed = trim_to_clean_ending(raw_txt, min_chars=180, max_loss_ratio=0.60)
            if trimmed is None or analyze_text(trimmed).pt_br_score > 0.0:
                # Se um turno tardio falhar, para no prefixo limpo anterior (removendo o user pendente)
                if cleaned_msgs and cleaned_msgs[-1].get("role") == "user":
                    cleaned_msgs.pop()
                break
            cleaned_msgs.append({**msg, "content": trimmed})
            asst_kept += 1
        else:
            cleaned_msgs.append(dict(msg))
    if asst_kept == 0:
        return None
    out = dict(row)
    out["messages"] = cleaned_msgs
    return out


def _harvest_clean_dpo_prefixes(
    dpo_cache_path: Path,
    already_have_sids: set[str],
) -> list[dict[str, Any]]:
    """Extrai o maior prefixo multi-turno 100% limpo (pt_br_score==0) dos pares DPO
    para sementes `ev12_*` que falharam apenas num turno tardio do SFT completo."""
    if not dpo_cache_path.exists():
        return []
    by_sid: dict[str, list[dict[str, Any]]] = {}
    for line in dpo_cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pid = str(row.get("id", ""))
        if not pid.startswith("dpo_mt_") or "_t" not in pid:
            continue
        sid = pid[len("dpo_mt_") :].rsplit("_t", 1)[0]
        if sid in already_have_sids:
            continue
        by_sid.setdefault(sid, []).append(row)

    harvested: list[dict[str, Any]] = []
    for sid, rows in sorted(by_sid.items()):
        rows.sort(key=lambda r: int(r.get("turn_number", 0)), reverse=True)
        for r in rows:
            msgs = list(r.get("prompt", [])) + list(r.get("chosen", []))
            asst_msgs = [str(m.get("content") or "") for m in msgs if m.get("role") == "assistant"]
            if not asst_msgs:
                continue
            if all(analyze_text(txt).pt_br_score == 0.0 for txt in asst_msgs):
                domain = str(r.get("domain", "quotidiano"))
                harvested.append(
                    {
                        "id": f"{sid}_prefix_t{len(asst_msgs)}",
                        "messages": msgs,
                        "source": f"camoes_everyday_pt_qwen35:{domain}",
                        "license": "apache-2.0",
                    }
                )
                break
    return harvested


def _load_everyday_from_caches(
    seed_paths: list[Path],
    cache_paths: list[Path],
) -> list[dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    for cp in cache_paths:
        if cp.exists():
            for sid, row in _load_cache(cp).items():
                if sid not in cached:
                    row = dict(row)
                    row["license"] = "apache-2.0"
                    cached[sid] = row

    dialogues: list[dict[str, Any]] = []
    seen_sids: set[str] = set()
    for sp in seed_paths:
        if not sp.exists():
            continue
        for line in sp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            sid = str(json.loads(line)["id"])
            if sid in seen_sids:
                continue
            seen_sids.add(sid)
            if sid in cached:
                dialogues.append(cached[sid])
    return dialogues


def _build_contrastive_sft_examples(
    *,
    max_choice: int = 55,
    max_rewrite: int = 55,
    max_cloze: int = 165,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[str]]:
    rng = random.Random(seed)
    disc_pairs, skipped = build_discriminative_pairs(
        pt_c_items=load_pt_c(),
        alba_items=load_alba_mcq(),
        include_cloze=True,
    )
    by_pillar: dict[str, list[dict[str, Any]]] = {
        "discriminative_cloze": [],
        "discriminative_choice": [],
        "discriminative_rewrite": [],
    }
    for p in disc_pairs:
        pil = str(p.get("pillar", ""))
        if pil in by_pillar:
            by_pillar[pil].append(p)

    # Prioriza entradas v12_* antes de baralhar as restantes
    selected: list[dict[str, Any]] = []
    limits = {
        "discriminative_cloze": max_cloze,
        "discriminative_choice": max_choice,
        "discriminative_rewrite": max_rewrite,
    }
    for pil, lim in limits.items():
        v12_items = [p for p in by_pillar[pil] if "_v12_" in str(p.get("id", ""))]
        other_items = [p for p in by_pillar[pil] if "_v12_" not in str(p.get("id", ""))]
        rng.shuffle(v12_items)
        rng.shuffle(other_items)
        selected.extend((v12_items + other_items)[:lim])

    rows: list[dict[str, Any]] = []
    for p in selected:
        msgs = list(p["prompt"]) + list(p["chosen"])
        rows.append(
            {
                "messages": msgs,
                "source": f"camoes_discriminative_pt:{p.get('pillar')}:{p.get('category', 'geral')}",
                "license": "apache-2.0",
            }
        )
    return rows, skipped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construir dataset SFT v1.2/v1.4 100% Apache-2.0 / permissivo")
    parser.add_argument("--seeds-v14", type=Path, default=Path("data/seeds/everyday_pt_v14_seeds.jsonl"))
    parser.add_argument("--seeds-v12", type=Path, default=Path("data/seeds/everyday_pt_v12_seeds.jsonl"))
    parser.add_argument("--seeds-v11", type=Path, default=Path("data/seeds/everyday_pt_v11_seeds.jsonl"))
    parser.add_argument("--seeds-v10", type=Path, default=Path("data/seeds/everyday_pt_v10_seeds.jsonl"))
    parser.add_argument("--include-v14-rs", action="store_true", help="Incluir diálogos on-policy de Rejection Sampling v1.4.")
    parser.add_argument("--filter-pre-ao90", action="store_true", help="Excluir registos pt-PT com grafia pré-AO90 ou caracteres CJK.")
    parser.add_argument("--self-replay", type=Path, default=Path("data/phase1/self_replay_qwen35.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/phase1/camoes_sft_v12_bf16.jsonl"))
    parser.add_argument("--n-culture-rich", type=int, default=600)
    parser.add_argument("--n-culture-short-facts", type=int, default=160)
    parser.add_argument("--short-facts-min-chars", type=int, default=60)
    parser.add_argument("--short-facts-max-chars", type=int, default=5800)
    parser.add_argument("--n-culture-multiturn", type=int, default=370)
    parser.add_argument("--n-culture-proverbs", type=int, default=40)
    parser.add_argument("--min-culture-single-chars", type=int, default=450)
    parser.add_argument("--min-culture-mt-chars", type=int, default=360)
    parser.add_argument(
        "--include-concise-everyday",
        action="store_true",
        help="Incluir os 36 diálogos quotidianos curtos e naturais em pt-PT (camoes_concise_pt, 25–50 palavras, 0 bullets).",
    )
    parser.add_argument("--n-math", type=int, default=250)
    parser.add_argument("--n-swe", type=int, default=200)
    parser.add_argument("--max-chars", type=int, default=5800)
    parser.add_argument("--max-math-chars", type=int, default=None, help="Limite específico de chars para OpenR1-Math (evita domínio excessivo de tokens).")
    parser.add_argument("--max-swe-chars", type=int, default=None, help="Limite específico de chars para Nemotron-SWE.")
    parser.add_argument("--max-disc-cloze", type=int, default=165)
    parser.add_argument("--max-disc-choice", type=int, default=55)
    parser.add_argument("--max-disc-rewrite", type=int, default=55)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)

    print("==> 1/6: A construir índice de descontaminação (13-grams de todos os benchmarks + XSTest + IAVE 2025-2026)...", flush=True)
    bench_ngrams = build_benchmark_ngram_index(n=13)
    for item in load_xstest_ptpt():
        bench_ngrams.update(extract_ngrams(str(item.get("prompt") or ""), n=13))
    print(f"    Índice protegido com {len(bench_ngrams):,} 13-grams únicos.", flush=True)

    all_clean: list[dict[str, Any]] = []
    stats_report: list[dict[str, Any]] = []

    print("==> 2/6: A carregar amalia-llm/PT-Culture_Data (Apache-2.0: mistura equilibrada ricos + factos culturais)...", flush=True)
    raw_culture_rich = load_pt_culture_stratified(
        n_single_turn=args.n_culture_rich + 100,
        n_multiturn=args.n_culture_multiturn + 80,
        include_v1_proverbs=True,
        n_proverbs=args.n_culture_proverbs + 10,
        max_chars=args.max_chars,
        seed=args.seed,
        exclude_task_types=("QA_Short", "Verification"),
        preferred_task_types=("QA_Long", "Cultural_Context", "Comparison"),
        min_assistant_chars=args.min_culture_single_chars,
        min_multiturn_avg_chars=args.min_culture_mt_chars,
    )
    clean_culture_rich, st_cult_rich = filter_sft_records(
        raw_culture_rich,
        source_name="amalia-llm/PT-Culture_Data",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=0.05,
        max_keep=args.n_culture_rich + args.n_culture_multiturn + (80 if args.filter_pre_ao90 else 0),
    )
    if args.filter_pre_ao90:
        clean_culture_rich = [r for r in clean_culture_rich if not _record_has_pre_ao90_or_cjk(r)][
            : args.n_culture_rich + args.n_culture_multiturn
        ]
    all_clean.extend(clean_culture_rich)
    stats_report.append(st_cult_rich.to_dict())

    raw_culture_facts = load_pt_culture_stratified(
        n_single_turn=args.n_culture_short_facts + 120,
        n_multiturn=0,
        include_v1_proverbs=False,
        max_chars=args.short_facts_max_chars,
        seed=args.seed + 17,
        preferred_task_types=("QA_Short", "Verification", "QA"),
        min_assistant_chars=args.short_facts_min_chars,
    )
    clean_culture_facts, st_cult_facts = filter_sft_records(
        raw_culture_facts,
        source_name="amalia-llm/PT-Culture_Data",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=0.05,
        max_keep=args.n_culture_short_facts + (40 if args.filter_pre_ao90 else 0),
    )
    if args.filter_pre_ao90:
        clean_culture_facts = [r for r in clean_culture_facts if not _record_has_pre_ao90_or_cjk(r)][
            : args.n_culture_short_facts
        ]
    all_clean.extend(clean_culture_facts)
    stats_report.append(st_cult_facts.to_dict())

    cult_all = clean_culture_rich + clean_culture_facts
    cult_asst_lens = [
        len(str(m.get("content") or ""))
        for r in cult_all
        for m in r.get("messages", [])
        if m.get("role") == "assistant" and m.get("content")
    ]
    print(
        f"    PT-Culture_Data mantidos: {len(cult_all)} (ricos={len(clean_culture_rich)}, factos={len(clean_culture_facts)}) "
        f"| avg_assistant_chars={sum(cult_asst_lens)/max(len(cult_asst_lens),1):.1f}",
        flush=True,
    )

    print("==> 3/6: A carregar conversas quotidianas limpas pt-PT (v14 + v12 + v11 + v10, Apache-2.0)...", flush=True)
    seed_files = ([args.seeds_v14] if args.include_v14_rs else []) + [args.seeds_v12, args.seeds_v11, args.seeds_v10]
    cache_files = (
        [Path("data/phase1/v14_cache/everyday_pt_v14_sft.jsonl")] if args.include_v14_rs else []
    ) + [
        Path("data/phase1/v12_cache/everyday_pt_v12_qwen35.jsonl"),
        Path("data/phase1/v11_cache/everyday_pt_v11_qwen35.jsonl"),
        Path("data/phase1/v10_cache/everyday_pt_qwen35.jsonl"),
    ]
    raw_everyday = _load_everyday_from_caches(seed_files, cache_files)
    have_sids = {str(r.get("id", "")) for r in raw_everyday}
    harvested_v12 = _harvest_clean_dpo_prefixes(
        Path("data/phase1/v12_cache/dpo_v12_multiturn_onpolicy.jsonl"),
        have_sids,
    )
    raw_everyday.extend(harvested_v12)
    cleaned_everyday_candidates: list[dict[str, Any]] = []
    for row in raw_everyday:
        fixed = _clean_everyday_dialogue(row)
        if fixed is not None:
            if args.filter_pre_ao90 and _record_has_pre_ao90_or_cjk(fixed):
                continue
            cleaned_everyday_candidates.append(fixed)
    clean_everyday, st_everyday = filter_sft_records(
        cleaned_everyday_candidates,
        source_name="camoes_everyday_pt_qwen35",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=0.0,
    )
    all_clean.extend(clean_everyday)
    stats_report.append(st_everyday.to_dict())

    clean_concise: list[dict[str, Any]] = []
    if args.include_concise_everyday:
        raw_concise = build_concise_everyday_dialogues()
        clean_concise, st_concise = filter_sft_records(
            raw_concise,
            source_name="camoes_concise_pt",
            bench_ngrams=bench_ngrams,
            max_pt_br_score=0.0,
        )
        all_clean.extend(clean_concise)
        stats_report.append(st_concise.to_dict())

    raw_contrastive, disc_skipped = _build_contrastive_sft_examples(
        max_choice=args.max_disc_choice,
        max_rewrite=args.max_disc_rewrite,
        max_cloze=args.max_disc_cloze,
        seed=args.seed,
    )
    clean_contrastive, st_contrastive = filter_sft_records(
        raw_contrastive,
        source_name="camoes_discriminative_pt",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=0.0,
    )
    all_clean.extend(clean_contrastive)
    stats_report.append(st_contrastive.to_dict())
    print(
        f"    Everyday Qwen3.5 mantidos: {len(clean_everyday)} (raw={len(raw_everyday)}) | "
        f"Quotidianos curtos pt-PT: {len(clean_concise)} | "
        f"Contrastivos originais: {len(clean_contrastive)} (skipped overlap={len(disc_skipped)})",
        flush=True,
    )

    print("==> 4/6: A carregar Self-Replay do Qwen3.5-9B (tool-calling + código + <think>, Apache-2.0)...", flush=True)
    if not args.self_replay.exists():
        raise FileNotFoundError(f"Self-replay não encontrado: {args.self_replay}")
    raw_sr = [
        json.loads(line)
        for line in args.self_replay.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for r in raw_sr:
        r["license"] = "apache-2.0"
    clean_sr, st_sr = filter_sft_records(
        raw_sr,
        source_name="camoes_self_replay_qwen35",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=0.05,
    )
    all_clean.extend(clean_sr)
    stats_report.append(st_sr.to_dict())
    print(f"    Self-replay mantidos: {len(clean_sr)}", flush=True)

    print("==> 5/6: A carregar Replay técnico limpo (OpenR1-Math Apache-2.0 + Nemotron-SWE-v2 permissivo)...", flush=True)
    math_cap = args.max_math_chars or args.max_chars
    swe_cap = args.max_swe_chars or args.max_chars
    raw_math = load_openr1_math_apache2(max_rows=args.n_math + 30, max_chars=math_cap)
    clean_math, st_math = filter_sft_records(
        raw_math,
        source_name="open-r1/OpenR1-Math-220k",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=1.0,
        max_keep=args.n_math,
    )
    all_clean.extend(clean_math)
    stats_report.append(st_math.to_dict())

    raw_swe = load_nemotron_swe_permissive(max_rows=args.n_swe + 30, max_chars=swe_cap)
    clean_swe, st_swe = filter_sft_records(
        raw_swe,
        source_name="nvidia/Nemotron-SFT-SWE-v2",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=1.0,
        max_keep=args.n_swe,
    )
    all_clean.extend(clean_swe)
    stats_report.append(st_swe.to_dict())
    print(f"    OpenR1-Math mantidos: {len(clean_math)} | Nemotron-SWE-v2 mantidos: {len(clean_swe)}", flush=True)

    print("==> 6/6: Auditoria estrita de licenças v1.2, proteção >=10% tool-calling e gravação...", flush=True)
    for row in all_clean:
        assert_v10_record_compliant(row, allow_confirmed_linguistics_if=False)

    tool_examples = sum(1 for r in all_clean if r.get("tools"))
    tool_pct = tool_examples / max(len(all_clean), 1) * 100.0
    if tool_pct < 10.0:
        raise RuntimeError(
            f"Proporção de tool-calling ({tool_pct:.2f}%) abaixo do mínimo inviolável de 10.0% "
            f"({tool_examples}/{len(all_clean)})."
        )

    rng.shuffle(all_clean)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in all_clean:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_source = Counter(str(r.get("source")) for r in all_clean)
    by_license = Counter(str(r.get("license")) for r in all_clean)
    tool_call_turns = sum(
        1 for r in all_clean if any(m.get("tool_calls") for m in r.get("messages", []))
    )
    multiturn_examples = sum(
        1 for r in all_clean if sum(1 for m in r.get("messages", []) if m.get("role") == "assistant") >= 2
    )
    think_examples = sum(
        1
        for r in all_clean
        if any("<think>" in str(m.get("content", "")) and "</think>" in str(m.get("content", "")) for m in r.get("messages", []))
    )
    pt_asst_lens = [
        len(str(m.get("content") or ""))
        for r in all_clean
        if r.get("source") in {"amalia-llm/PT-Culture_Data", "camoes_everyday_pt_qwen35", "camoes_concise_pt"}
        for m in r.get("messages", [])
        if m.get("role") == "assistant" and m.get("content")
    ]

    by_source_asst_chars: Counter[str] = Counter()
    for r in all_clean:
        src_k = str(r.get("source"))
        for m in r.get("messages", []):
            if m.get("role") == "assistant":
                c = str(m.get("content") or "")
                tc = json.dumps(m.get("tool_calls") or [], ensure_ascii=False) if m.get("tool_calls") else ""
                by_source_asst_chars[src_k] += len(c) + len(tc)
    total_asst_chars = max(sum(by_source_asst_chars.values()), 1)
    assistant_char_share_pct = {
        k: round(v / total_asst_chars * 100.0, 2)
        for k, v in by_source_asst_chars.most_common()
    }

    manifest = {
        "version": "CAMOES-v1.4-SFT-BF16" if args.include_v14_rs else "CAMOES-v1.2-SFT-BF16",
        "license_policy": "Apache-2.0 / permissive-only (0% Gemma, 0% CC-BY-SA, 0% unlicensed)",
        "filter_pre_ao90": bool(args.filter_pre_ao90),
        "include_v14_rs": bool(args.include_v14_rs),
        "output": str(args.output),
        "total_examples": len(all_clean),
        "by_source": dict(by_source),
        "assistant_char_share_pct": assistant_char_share_pct,
        "by_license": dict(by_license),
        "tool_examples_with_schema": tool_examples,
        "tool_examples_pct": round(tool_pct, 2),
        "tool_examples_with_tool_call": tool_call_turns,
        "multiturn_examples": multiturn_examples,
        "closed_think_examples": think_examples,
        "pt_conversational_avg_chars": round(sum(pt_asst_lens) / max(len(pt_asst_lens), 1), 1),
        "discriminative_skipped_overlap": disc_skipped,
        "benchmark_13grams_protected": len(bench_ngrams),
        "filter_stats": stats_report,
        "source_metadata": V10_SOURCE_METADATA,
        "seed": args.seed,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== MANIFESTO SFT v1.2 (100% APACHE-2.0 / PERMISSIVO) ===")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
