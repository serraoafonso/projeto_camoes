#!/usr/bin/env python3
"""Construtor do dataset DPO cirúrgico `CAMÕES-v1.2-DPO-BF16` — 100% Apache-2.0 limpo.

Combina caches geradas em GPU (`v12_cache`) com caches limpas anteriores (`v11_cache`, `v10_cache`)
e o catálogo contrastivo expandido v1.2, filtrando todos os pares com o detetor `rules.py` reforçado
e descontaminação estrita de 13-grams contra TODOS os benchmarks (+ `xstest_ptpt` + `iave_clean`).

Uso:
    python scripts/build_v12_dpo_dataset.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from camoes.data import (
    load_alba_mcq,
    load_cultura_viva,
    load_iave_clean,
    load_math_500_pt,
    load_p3b3,
    load_pt_c,
    load_pt_exams,
    load_tool_calling_pt,
    load_xstest_ptpt,
)
from camoes.data.concise_pt_catalog import (
    build_anti_enumeration_dpo_pairs,
    build_concise_selective_dpo_pairs,
)
from camoes.data.natural_pt_dpo_catalog import (
    build_ao90_orthography_dpo_pairs,
    build_natural_pt_everyday_dpo_pairs,
)
from camoes.data.decontamination import find_contaminated_examples
from camoes.data.dpo_builder import build_discriminative_pairs, is_clean_ending, trim_to_clean_ending
from camoes.data.v10_clean import V10_SOURCE_METADATA, assert_v10_record_compliant
from camoes.detector import analyze_pre_ao90, analyze_text


def _collect_all_benchmark_texts() -> list[str]:
    texts: list[str] = []
    for item in load_pt_c():
        texts.append(f"{item.get('text', '')} {item.get('pt-pt', '')} {item.get('pt-br', '')}")
    for item in load_alba_mcq():
        texts.append(f"{item.get('question', '')} {' '.join(item.get('choices') or [])}")
    for item in load_cultura_viva():
        ch = item.get("choices") or {}
        ch_texts = ch.get("text", []) if isinstance(ch, dict) else []
        texts.append(f"{item.get('question', '')} {' '.join(str(x) for x in ch_texts)}")
    for item in load_pt_exams():
        texts.append(f"{item.get('question', '')} {' '.join(str(x) for x in (item.get('choices') or []))}")
    for item in load_iave_clean():
        texts.append(f"{item.get('question', '')} {' '.join(str(x) for x in (item.get('choices') or []))}")
    for item in load_p3b3():
        texts.append(" ".join(str(t) for t in item.get("conversation", [])))
    for item in load_math_500_pt():
        texts.append(f"{item.get('problem', '')} {item.get('solution', '')}")
    for item in load_tool_calling_pt():
        texts.append(str(item.get("prompt", "")))
    for item in load_xstest_ptpt():
        texts.append(str(item.get("prompt", "")))
    return [t for t in texts if t.strip()]


def _pair_full_text(pair: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("prompt", "chosen", "rejected"):
        val = pair.get(key)
        if isinstance(val, list):
            for msg in val:
                if isinstance(msg, dict) and msg.get("content"):
                    parts.append(str(msg["content"]))
        elif isinstance(val, str):
            parts.append(val)
    return "\n".join(parts)


def _load_cache(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


_CJK_OR_NON_LATIN_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\u0400-\u04ff]")


def _has_foreign_script(text: str) -> bool:
    return bool(_CJK_OR_NON_LATIN_SCRIPT_RE.search(text))


def _is_pair_clean_v12(
    row: dict[str, Any],
    *,
    require_clean_ending: bool = True,
    filter_pre_ao90: bool = False,
) -> bool:
    """Revalida cada par com o detetor v1.2 reforçado (e opcionalmente pré-AO90) e limpa caudas truncadas."""
    chosen_txt = str((row.get("chosen") or [{}])[0].get("content") or "")
    rejected_txt = str((row.get("rejected") or [{}])[0].get("content") or "")
    if not chosen_txt.strip() or not rejected_txt.strip() or chosen_txt == rejected_txt:
        return False
    if _has_foreign_script(chosen_txt) or _has_foreign_script(rejected_txt):
        return False

    if require_clean_ending:
        # Limpa também turnos do assistente presentes no histórico do prompt
        cleaned_prompt: list[dict[str, Any]] = []
        for msg in row.get("prompt") or []:
            msg_content = str(msg.get("content") or "")
            if _has_foreign_script(msg_content):
                return False
            if msg.get("role") == "assistant":
                trimmed_hist = trim_to_clean_ending(msg_content, min_chars=120, max_loss_ratio=0.60)
                if trimmed_hist is None or analyze_text(trimmed_hist).pt_br_score > 0.0:
                    return False
                if filter_pre_ao90 and analyze_pre_ao90(trimmed_hist).has_pre_ao90:
                    return False
                cleaned_prompt.append({**msg, "content": trimmed_hist})
            else:
                cleaned_prompt.append(dict(msg))
        row["prompt"] = cleaned_prompt

        trimmed_ch = trim_to_clean_ending(chosen_txt, min_chars=120, max_loss_ratio=0.60)
        trimmed_rj = trim_to_clean_ending(rejected_txt, min_chars=120, max_loss_ratio=0.60)
        if trimmed_ch is None or trimmed_rj is None:
            return False
        if not (is_clean_ending(trimmed_ch) and is_clean_ending(trimmed_rj)):
            return False
        len_diff = abs(len(trimmed_ch) - len(trimmed_rj)) / max(len(trimmed_ch), len(trimmed_rj), 1)
        if len_diff > 0.25 or trimmed_ch == trimmed_rj:
            return False
        chosen_txt, rejected_txt = trimmed_ch, trimmed_rj
        row["chosen"] = [{"role": "assistant", "content": chosen_txt}]
        row["rejected"] = [{"role": "assistant", "content": rejected_txt}]

    if filter_pre_ao90 and analyze_pre_ao90(chosen_txt).has_pre_ao90:
        return False

    c_det = analyze_text(chosen_txt)
    r_det = analyze_text(rejected_txt)
    if c_det.pt_br_score > 0.0:
        return False
    if r_det.pt_br_score < 0.08:
        return False
    row["chosen_pt_br_score"] = 0.0
    row["rejected_pt_br_score"] = round(r_det.pt_br_score, 4)
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construir dataset DPO v1.2 100% Apache-2.0 descontaminado")
    parser.add_argument("--output", type=Path, default=Path("data/phase1/camoes_dpo_v12_bf16.jsonl"))
    parser.add_argument("--n-onpolicy", type=int, default=180)
    parser.add_argument("--n-pt-culture-mt", type=int, default=90)
    parser.add_argument("--max-disc-per-pillar", type=int, default=75)
    parser.add_argument(
        "--n-concise",
        type=int,
        default=0,
        help="Número de pares DPO de concisão seletiva (camoes_concise_pt) a incluir (ex.: 36 para v1.2b).",
    )
    parser.add_argument(
        "--n-anti-enum",
        type=int,
        default=0,
        help="Número de pares DPO de fecho limpo anti-enumeração (camoes_concise_pt) a incluir (ex.: 20 para v1.3).",
    )
    parser.add_argument(
        "--n-natural-pt",
        type=int,
        default=0,
        help="Número de pares DPO de conversa quotidiana natural pt-PT vs pt-BR (sem meta-linguagem nem held_out).",
    )
    parser.add_argument(
        "--n-ao90-contrast",
        type=int,
        default=0,
        help="Número de pares DPO de contraste puro AO90 (chosen) vs pré-AO90 (rejected) em pt-PT (ex.: 30 para v1.4c).",
    )
    parser.add_argument(
        "--n-v14-rs",
        type=int,
        default=0,
        help="Número máximo de pares DPO verdadeiramente on-policy vindos de Rejection Sampling v1.4 (data/phase1/v14_cache/dpo_v14_onpolicy_rs.jsonl).",
    )
    parser.add_argument(
        "--exclude-meta-pillars",
        action="store_true",
        help="Excluir discriminative_cloze e discriminative_choice (evita comentários meta-linguísticos 'Em PT-PT diz-se...').",
    )
    parser.add_argument(
        "--filter-pre-ao90",
        action="store_true",
        help="Excluir pares cujo `chosen` (ou histórico do assistente no prompt) contenha grafias pré-AO90 (ex.: v1.4).",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)

    print("==> 1/3: A construir pares discriminativos expandidos v1.2 (Apache-2.0, anti-fuga pt_c + alba_mcq)...", flush=True)
    raw_disc, disc_skipped = build_discriminative_pairs(
        pt_c_items=load_pt_c(),
        alba_items=load_alba_mcq(),
        include_cloze=True,
    )
    by_pil: dict[str, list[dict[str, Any]]] = {}
    for p in raw_disc:
        p["source"] = "camoes_discriminative_pt"
        p["license"] = "apache-2.0"
        by_pil.setdefault(str(p.get("pillar")), []).append(p)

    disc_pairs: list[dict[str, Any]] = []
    disc_pre_ao90_dropped = 0
    for pil in sorted(by_pil.keys()):
        if args.exclude_meta_pillars and pil in {"discriminative_cloze", "discriminative_choice"}:
            continue
        v12_items = [p for p in by_pil[pil] if "_v12_" in str(p.get("id", ""))]
        other_items = [p for p in by_pil[pil] if "_v12_" not in str(p.get("id", ""))]
        rng.shuffle(v12_items)
        rng.shuffle(other_items)
        ordered = v12_items + other_items
        if args.filter_pre_ao90:
            filtered: list[dict[str, Any]] = []
            for p in ordered:
                ch_txt = str((p.get("chosen") or [{}])[0].get("content") or "")
                if analyze_pre_ao90(ch_txt).has_pre_ao90:
                    disc_pre_ao90_dropped += 1
                    continue
                filtered.append(p)
            ordered = filtered
        disc_pairs.extend(ordered[: args.max_disc_per_pillar])
    print(
        f"    Discriminativos selecionados: {len(disc_pairs)} "
        f"(skipped overlap={len(disc_skipped)}, pre_ao90_dropped={disc_pre_ao90_dropped})",
        flush=True,
    )

    print("==> 2/3: A carregar pares multi-turno on-policy (v12 prioritário -> v11 -> v10) e revalidar com detetor v1.2...", flush=True)
    seen_mt: set[str] = set()
    seen_prompts: set[str] = set()
    mt_pairs: list[dict[str, Any]] = []
    for cp in (
        Path("data/phase1/v12_cache/dpo_v12_multiturn_onpolicy.jsonl"),
        Path("data/phase1/v11_cache/dpo_v11_multiturn_onpolicy.jsonl"),
        Path("data/phase1/v10_cache/dpo_v10_multiturn_onpolicy.jsonl"),
        Path("data/phase1/dpo_v03_cache/multiturn_onpolicy.jsonl"),
    ):
        for row in _load_cache(cp):
            pid = str(row.get("id"))
            if pid in seen_mt:
                continue
            row = dict(row)
            row["source"] = "camoes_everyday_pt_qwen35"
            row["license"] = "apache-2.0"
            if _is_pair_clean_v12(row, require_clean_ending=True, filter_pre_ao90=bool(args.filter_pre_ao90)):
                pkey = json.dumps(row["prompt"], ensure_ascii=False, sort_keys=True)
                if pkey in seen_prompts:
                    continue
                seen_prompts.add(pkey)
                seen_mt.add(pid)
                mt_pairs.append(row)
                if len(mt_pairs) >= args.n_onpolicy:
                    break
        if len(mt_pairs) >= args.n_onpolicy:
            break
    print(f"    Multi-turno on-policy limpos v1.2: {len(mt_pairs)}", flush=True)

    print("==> 3/3: A carregar pares multi-turno ricos de PT-Culture_Data e revalidar com detetor v1.2...", flush=True)
    seen_cult: set[str] = set()
    cult_pairs: list[dict[str, Any]] = []
    for cp in (
        Path("data/phase1/v11_cache/dpo_v11_pt_culture_multiturn.jsonl"),
        Path("data/phase1/v10_cache/dpo_v10_pt_culture_multiturn.jsonl"),
    ):
        for row in _load_cache(cp):
            pid = str(row.get("id"))
            if pid in seen_cult:
                continue
            row = dict(row)
            row["source"] = "amalia-llm/PT-Culture_Data"
            row["license"] = "apache-2.0"
            if _is_pair_clean_v12(row, require_clean_ending=True, filter_pre_ao90=bool(args.filter_pre_ao90)):
                pkey = json.dumps(row["prompt"], ensure_ascii=False, sort_keys=True)
                if pkey in seen_prompts:
                    continue
                seen_prompts.add(pkey)
                seen_cult.add(pid)
                cult_pairs.append(row)
                if len(cult_pairs) >= args.n_pt_culture_mt:
                    break
        if len(cult_pairs) >= args.n_pt_culture_mt:
            break
    print(f"    PT-Culture multi-turno limpos v1.2: {len(cult_pairs)}", flush=True)

    concise_pairs: list[dict[str, Any]] = []
    if args.n_concise > 0:
        for row in build_concise_selective_dpo_pairs():
            ch_txt = str((row.get("chosen") or [{}])[0].get("content") or "")
            rj_txt = str((row.get("rejected") or [{}])[0].get("content") or "")
            if (
                analyze_text(ch_txt, rule_scope="core").pt_br_score > 0.0
                or analyze_text(ch_txt, rule_scope="held_out").pt_br_score > 0.0
                or analyze_text(rj_txt, rule_scope="core").pt_br_score > 0.0
                or (args.filter_pre_ao90 and analyze_pre_ao90(ch_txt).has_pre_ao90)
            ):
                continue
            pkey = json.dumps(row["prompt"], ensure_ascii=False, sort_keys=True)
            if pkey in seen_prompts:
                continue
            seen_prompts.add(pkey)
            concise_pairs.append(row)
            if len(concise_pairs) >= args.n_concise:
                break
        print(f"    Concisão seletiva pt-PT limpos: {len(concise_pairs)}", flush=True)

    anti_enum_pairs: list[dict[str, Any]] = []
    if args.n_anti_enum > 0:
        for row in build_anti_enumeration_dpo_pairs():
            ch_txt = str((row.get("chosen") or [{}])[0].get("content") or "")
            rj_txt = str((row.get("rejected") or [{}])[0].get("content") or "")
            if (
                analyze_text(ch_txt, rule_scope="core").pt_br_score > 0.0
                or analyze_text(ch_txt, rule_scope="held_out").pt_br_score > 0.0
                or analyze_text(rj_txt, rule_scope="core").pt_br_score > 0.0
                or (args.filter_pre_ao90 and analyze_pre_ao90(ch_txt).has_pre_ao90)
            ):
                continue
            pkey = json.dumps(row["prompt"], ensure_ascii=False, sort_keys=True)
            if pkey in seen_prompts:
                continue
            seen_prompts.add(pkey)
            anti_enum_pairs.append(row)
            if len(anti_enum_pairs) >= args.n_anti_enum:
                break
        print(f"    Anti-enumeração pt-PT limpos: {len(anti_enum_pairs)}", flush=True)

    natural_pt_pairs: list[dict[str, Any]] = []
    if args.n_natural_pt > 0:
        for row in build_natural_pt_everyday_dpo_pairs():
            ch_txt = str((row.get("chosen") or [{}])[0].get("content") or "")
            rj_txt = str((row.get("rejected") or [{}])[0].get("content") or "")
            c_det = analyze_text(ch_txt, rule_scope="core")
            c_ho = analyze_text(ch_txt, rule_scope="held_out")
            r_det = analyze_text(rj_txt, rule_scope="core")
            r_ho = analyze_text(rj_txt, rule_scope="held_out")
            if (
                c_det.pt_br_score > 0.0
                or c_ho.pt_br_score > 0.0
                or r_ho.pt_br_score > 0.0
                or r_det.pt_br_score < 0.08
                or (args.filter_pre_ao90 and analyze_pre_ao90(ch_txt).has_pre_ao90)
            ):
                continue
            pkey = json.dumps(row["prompt"], ensure_ascii=False, sort_keys=True)
            if pkey in seen_prompts:
                continue
            seen_prompts.add(pkey)
            row = dict(row)
            row["chosen_pt_br_score"] = 0.0
            row["rejected_pt_br_score"] = round(r_det.pt_br_score, 4)
            natural_pt_pairs.append(row)
            if len(natural_pt_pairs) >= args.n_natural_pt:
                break
        print(f"    Conversa quotidiana natural pt-PT vs pt-BR limpos: {len(natural_pt_pairs)}", flush=True)

    ao90_contrast_pairs: list[dict[str, Any]] = []
    if args.n_ao90_contrast > 0:
        for row in build_ao90_orthography_dpo_pairs():
            ch_txt = str((row.get("chosen") or [{}])[0].get("content") or "")
            rj_txt = str((row.get("rejected") or [{}])[0].get("content") or "")
            if (
                analyze_text(ch_txt, rule_scope="all").hit_count > 0
                or analyze_text(rj_txt, rule_scope="all").hit_count > 0
                or analyze_pre_ao90(ch_txt).has_pre_ao90
                or not analyze_pre_ao90(rj_txt).has_pre_ao90
            ):
                continue
            pkey = json.dumps(row["prompt"], ensure_ascii=False, sort_keys=True)
            if pkey in seen_prompts:
                continue
            seen_prompts.add(pkey)
            ao90_contrast_pairs.append(dict(row))
            if len(ao90_contrast_pairs) >= args.n_ao90_contrast:
                break
        print(f"    Contraste ortográfico puro AO90 vs pré-AO90 limpos: {len(ao90_contrast_pairs)}", flush=True)

    v14_rs_pairs: list[dict[str, Any]] = []
    if args.n_v14_rs > 0:
        for row in _load_cache(Path("data/phase1/v14_cache/dpo_v14_onpolicy_rs.jsonl")):
            ch_txt = str((row.get("chosen") or [{}])[0].get("content") or "")
            rj_txt = str((row.get("rejected") or [{}])[0].get("content") or "")
            if not ch_txt.strip() or not rj_txt.strip() or ch_txt == rj_txt:
                continue
            if _has_foreign_script(ch_txt) or _has_foreign_script(rj_txt):
                continue
            if analyze_text(ch_txt, rule_scope="core").pt_br_score > 0.0:
                continue
            if args.filter_pre_ao90 and analyze_pre_ao90(ch_txt).has_pre_ao90:
                continue
            pkey = json.dumps(row["prompt"], ensure_ascii=False, sort_keys=True)
            if pkey in seen_prompts:
                continue
            seen_prompts.add(pkey)
            row = dict(row)
            row["source"] = "camoes_everyday_pt_qwen35"
            row["license"] = "apache-2.0"
            v14_rs_pairs.append(row)
            if len(v14_rs_pairs) >= args.n_v14_rs:
                break
        print(f"    On-policy Rejection Sampling v1.4 limpos: {len(v14_rs_pairs)}", flush=True)

    all_pairs = (
        v14_rs_pairs
        + mt_pairs
        + cult_pairs
        + disc_pairs
        + concise_pairs
        + anti_enum_pairs
        + natural_pt_pairs
        + ao90_contrast_pairs
    )

    print("==> A auditar licenças v1.2 e descontaminação 13-grams contra todos os benchmarks (+ IAVE 2025-2026)...", flush=True)
    for row in all_pairs:
        assert_v10_record_compliant(row, allow_confirmed_linguistics_if=False)

    bench_texts = _collect_all_benchmark_texts()
    cand_texts = [_pair_full_text(p) for p in all_pairs]
    report = find_contaminated_examples(bench_texts, cand_texts, n=13)
    bad_idx = set(report.contaminated_indices)
    clean_pairs = [p for i, p in enumerate(all_pairs) if i not in bad_idx]

    rng.shuffle(clean_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in clean_pairs:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    pillar_counts = Counter(p.get("pillar", "unknown") for p in clean_pairs)
    source_counts = Counter(p.get("source", "unknown") for p in clean_pairs)
    license_counts = Counter(p.get("license", "unknown") for p in clean_pairs)
    turn_counts = Counter(int(p.get("turn_number", 1)) for p in clean_pairs)
    mt_chosen_chars = [
        len(str((p.get("chosen") or [{}])[0].get("content") or ""))
        for p in clean_pairs
        if p.get("pillar") in {"multiturn_onpolicy", "pt_culture_multiturn_minimal"}
    ]

    chosen_pre_ao90_hits = sum(
        analyze_pre_ao90(str((p.get("chosen") or [{}])[0].get("content") or "")).hit_count
        for p in clean_pairs
    )
    if args.filter_pre_ao90 and chosen_pre_ao90_hits > 0:
        raise RuntimeError(f"Auditoria pré-AO90 falhou: {chosen_pre_ao90_hits} hits em chosen!")

    pt_br_contrast_pairs = [
        p
        for p in clean_pairs
        if p.get("pillar") not in {"concise_selective", "anti_enumeration", "ao90_orthography_contrast"}
    ]
    manifest = {
        "version": (
            "CAMOES-v1.4-DPO-BF16"
            if args.filter_pre_ao90
            else (
                "CAMOES-v1.3-DPO-BF16"
                if anti_enum_pairs
                else ("CAMOES-v1.2b-DPO-BF16" if concise_pairs else "CAMOES-v1.2-DPO-BF16")
            )
        ),
        "license_policy": "Apache-2.0 pure (0% Gemma, 0% CC-BY-SA, 0% unlicensed)",
        "output": str(args.output),
        "filter_pre_ao90": bool(args.filter_pre_ao90),
        "chosen_pre_ao90_hits": chosen_pre_ao90_hits,
        "total_candidates": len(all_pairs),
        "contaminated_dropped_13gram": report.contaminated_count,
        "clean_total": len(clean_pairs),
        "discriminative_skipped_overlap": disc_skipped,
        "by_pillar": dict(pillar_counts),
        "by_source": dict(source_counts),
        "by_license": dict(license_counts),
        "by_turn_number": {str(k): v for k, v in sorted(turn_counts.items())},
        "multiturn_chosen_avg_chars": round(sum(mt_chosen_chars) / max(len(mt_chosen_chars), 1), 1),
        "mean_chosen_pt_br_score": round(
            sum(float(p.get("chosen_pt_br_score", 0.0)) for p in clean_pairs) / max(len(clean_pairs), 1),
            4,
        ),
        "mean_rejected_pt_br_score_contrast": round(
            sum(float(p.get("rejected_pt_br_score", 0.0)) for p in pt_br_contrast_pairs)
            / max(len(pt_br_contrast_pairs), 1),
            4,
        ),
        "mean_rejected_pt_br_score": round(
            sum(float(p.get("rejected_pt_br_score", 0.0)) for p in clean_pairs) / max(len(clean_pairs), 1),
            4,
        ),
        "source_metadata": V10_SOURCE_METADATA,
        "seed": args.seed,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== MANIFESTO DPO v1.2 (100% APACHE-2.0) ===")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
