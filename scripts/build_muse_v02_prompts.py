#!/usr/bin/env python3
"""Constrói o pool DPO limpo do Ciclo 2 (`data/phase5/muse_v02/dpo_prompts.jsonl`) segundo `docs/PHASE5_V01_BLIND_AUDIT.md` §10.

Princípios invioláveis do Ciclo 2:
1. **Conversas multi-turno (2 a 3 turnos) em português:** ~1 100 conversas reais e diversas
   (eliminando o desajuste single-turn do Ciclo 1), filtrando prompts em pt-BR integral.
2. **Metade com `DEFAULT_PT_PT_SYSTEM_PROMPT` (`use_eval_system_prompt=True`), metade sem (`False`):**
   alinha a distribuição de treino tanto com a avaliação (`P3B3` / `camoes_eval_60`) como com o uso
   sem *system prompt*.
3. **Limpeza dos pares curados:**
   - **REMOVIDOS:** os 30 pares `curated_muse_*` (origem P3B3), os 48 `curated_ptpt_everyday`
     (respostas curtas não-mínimas) e os 30 pares da Fase 4 não-mínimos/artificiais
     (`q4_pt_lex_011..017,020`, `q4v02_ao90_006,010`, `q4v02_es_*`, `q4v02_en_*`, `q4v02_gen_*`, `q4v02_lex_*`).
   - **MANTIDOS (50 pares auditados um a um):** os 30 `curated_ao90` (`build_ao90_orthography_dpo_pairs`)
     + os 20 pares AO90 estritamente de edição mínima da Fase 4 (`q4_ao90_001..010`, `q4_pt_lex_018`,
     `q4_pt_lex_019`, `q4v02_ao90_001..005`, `q4v02_ao90_007..009`).
4. **Descontaminação obrigatória de *13-grams*** contra TODOS os benchmarks oficiais **mais**
   o novo conjunto selado `data/benchmarks/camoes_eval_60/conversations.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_phase4_qwen4_prompts import (  # noqa: E402
    TARGETED_QWEN4_AO90_DPO_PAIRS,
    TARGETED_QWEN4_V02_PURITY_DPO_PAIRS,
    _collect_benchmark_texts,
    _load_jsonl,
    _prompt_fingerprint,
    looks_portuguese,
)
from camoes.data.decontamination import find_contaminated_examples  # noqa: E402
from camoes.data.minimal_edit_dpo import check_integral_ptpt_variety, is_mostly_english  # noqa: E402
from camoes.data.natural_pt_dpo_catalog import build_ao90_orthography_dpo_pairs  # noqa: E402
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT  # noqa: E402

# Excluir prompts metalinguísticos sobre variedades do português (AGENTS.md §5: nunca entram em DPO automático)
_METALINGUISTIC_RE = re.compile(
    r"\b(?:variedades?\s+do\s+portugu[eê]s|portugu[eê]s\s+(?:europeu|brasileiro|do\s+brasil|de\s+portugal)|"
    r"acordo\s+ortogr[aá]fico|ao90|pt-pt|pt-br|brasileirism|sotaque\s+brasileiro|"
    r"diferen[cç]as?\s+entre\s+o\s+portugu[eê]s|consoantes?\s+mudas?|ortografia\s+(?:antiga|nova))\b",
    re.IGNORECASE | re.UNICODE,
)

# 20 pares da Fase 4 auditados um a um como edição mínima AO90 pura (zero portunhol/CJK/rewrites).
AUDITED_PHASE4_MINIMAL_AO90_IDS: frozenset[str] = frozenset(
    {
        "q4_ao90_001",
        "q4_ao90_002",
        "q4_ao90_003",
        "q4_ao90_004",
        "q4_ao90_005",
        "q4_ao90_006",
        "q4_ao90_007",
        "q4_ao90_008",
        "q4_ao90_009",
        "q4_ao90_010",
        "q4_pt_lex_018",
        "q4_pt_lex_019",
        "q4v02_ao90_001",
        "q4v02_ao90_002",
        "q4v02_ao90_003",
        "q4v02_ao90_004",
        "q4v02_ao90_005",
        "q4v02_ao90_007",
        "q4v02_ao90_008",
        "q4v02_ao90_009",
    }
)


# Fingerprints excluídos por proximidade temática ao `camoes_eval_60` (incl. colisões de índice `018`)
EXCLUDED_CAMOES_EVAL_60_FINGERPRINTS: frozenset[str] = frozenset(
    {
        "4cfd253017272930",  # phase4_everyday_conversational_seeds (ralo do chuveiro)
        "36aefa6e0eb0b572",  # phase4_everyday_conversational_seeds (despedida de solteiro)
        "44aa9519550db838",  # phase4_portugal_culture_seeds (mudar de emprego / aviso prévio)
        "ca132c86334077ca",  # everyday_pt_v14_seeds (aspirador vertical)
        "69eafa5aa4c7814b",  # everyday_pt_v14_seeds (ensino secundário)
        "0150b8f99be5c285",  # everyday_pt_v14_seeds (disjuntor do quadro elétrico)
        "67ab9a3bec0b548f",  # everyday_pt_v10_seeds (colisão 018)
        "ccaabb456950a236",  # everyday_pt_v11_seeds (colisão 018)
        "de608c407e3aab6f",  # everyday_pt_v12_seeds (colisão 018)
    }
)


def _norm_msgs(prompt_obj: Any) -> list[dict[str, str]]:
    if isinstance(prompt_obj, str):
        return [{"role": "user", "content": prompt_obj.strip()}]
    if isinstance(prompt_obj, list):
        return [
            {"role": str(m["role"]), "content": str(m["content"]).strip()}
            for m in prompt_obj
            if isinstance(m, dict) and m.get("role") != "system" and str(m.get("content", "")).strip()
        ]
    return []


def _norm_reply(reply_obj: Any) -> str:
    if isinstance(reply_obj, str):
        return reply_obj.strip()
    if isinstance(reply_obj, list) and reply_obj and isinstance(reply_obj[-1], dict):
        return str(reply_obj[-1].get("content", "")).strip()
    return str(reply_obj).strip()


def _collect_all_eval_texts_including_c60() -> list[str]:
    texts = list(_collect_benchmark_texts())
    c60 = ROOT / "data" / "benchmarks" / "camoes_eval_60" / "conversations.jsonl"
    if c60.exists():
        for row in _load_jsonl(c60):
            turns = row.get("user_turns") or row.get("conversation") or []
            if turns:
                texts.append("\n".join(str(t) for t in turns))
    return texts


def build_muse_v02_dpo_prompts(
    out_dir: Path,
    *,
    seed: int = 20261222,
    mine_quota: int = 1150,
    single_turn_reserve_quota: int = 3500,
) -> dict[str, Any]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "m5v02"

    seen_fp: set[str] = set()
    mine_items: list[dict[str, Any]] = []
    reserve_items: list[dict[str, Any]] = []

    def _clean_prompt_ok(turns: list[str], g_ctx: str) -> tuple[bool, str]:
        if not turns or len(turns[0]) < 20:
            return False, ""
        if not all(looks_portuguese(t) and not is_mostly_english(t) for t in turns):
            return False, ""
        joined = "\n".join(turns)
        if _METALINGUISTIC_RE.search(joined):
            return False, ""
        ok_u, _ = check_integral_ptpt_variety(joined)
        if not ok_u:
            return False, ""
        fp = _prompt_fingerprint(turns, g_ctx)
        if fp in seen_fp or fp in EXCLUDED_CAMOES_EVAL_60_FINGERPRINTS:
            return False, ""
        return True, fp

    def _try_add_multiturn(
        task_id: str,
        turns: list[str],
        *,
        source: str,
        license_str: str,
        domain: str,
        grounding_context: str = "",
    ) -> bool:
        clean_turns = [str(t).strip() for t in turns if str(t).strip()][:3]
        if len(clean_turns) < 2:
            return False
        g_ctx = grounding_context.strip()
        if len(g_ctx) > 1500:
            g_ctx = g_ctx[:1500].rsplit(" ", 1)[0] + "…"
        ok, fp = _clean_prompt_ok(clean_turns, g_ctx)
        if not ok:
            return False
        seen_fp.add(fp)
        mine_items.append(
            {
                "task_id": task_id,
                "kind": "mine_minimal_edit",
                "block": "MT",
                "generation_mode": "on_policy_multiturn",
                "user_turns": clean_turns,
                "grounding_context": g_ctx,
                "chosen_system_prompt": DEFAULT_PT_PT_SYSTEM_PROMPT,
                "source": source,
                "license": license_str,
                "domain": domain,
            }
        )
        return True

    def _try_add_reserve(
        task_id: str,
        turns: list[str],
        *,
        source: str,
        license_str: str,
        domain: str,
        grounding_context: str = "",
    ) -> bool:
        clean_turns = [str(t).strip() for t in turns if str(t).strip()][:1]
        if not clean_turns or len(clean_turns[0]) < 30:
            return False
        g_ctx = grounding_context.strip()
        if len(g_ctx) > 1500:
            g_ctx = g_ctx[:1500].rsplit(" ", 1)[0] + "…"
        ok, fp = _clean_prompt_ok(clean_turns, g_ctx)
        if not ok:
            return False
        seen_fp.add(fp)
        reserve_items.append(
            {
                "task_id": task_id,
                "kind": "mine_minimal_edit",
                "block": "ST_RES",
                "generation_mode": "on_policy_everyday",
                "user_turns": clean_turns,
                "grounding_context": g_ctx,
                "chosen_system_prompt": DEFAULT_PT_PT_SYSTEM_PROMPT,
                "source": source,
                "license": license_str,
                "domain": domain,
            }
        )
        return True

    # 1. Sementes multi-turno pt-PT próprias (Apache-2.0, 2-3 turnos, zero P3B3)
    seed_specs = [
        ("phase4_everyday_conversational_seeds.jsonl", "camoes/phase4_everyday_conversational_seeds"),
        ("phase4_portugal_culture_seeds.jsonl", "camoes/phase4_portugal_culture_seeds"),
        ("everyday_pt_v14_seeds.jsonl", "camoes/everyday_pt_v14_seeds"),
        ("everyday_pt_v10_seeds.jsonl", "camoes/everyday_pt_v10_seeds"),
        ("everyday_pt_v11_seeds.jsonl", "camoes/everyday_pt_v11_seeds"),
        ("everyday_pt_v12_seeds.jsonl", "camoes/everyday_pt_v12_seeds"),
        ("multiturn_dpo_seeds.jsonl", "camoes/multiturn_dpo_seeds"),
        ("phase4_safety_ptpt_seeds.jsonl", "camoes/phase4_safety_ptpt_seeds"),
    ]
    for fname, src_name in seed_specs:
        spath = ROOT / "data" / "seeds" / fname
        if not spath.exists():
            continue
        rows = _load_jsonl(spath)
        rng.shuffle(rows)
        short_src = fname.replace("_seeds.jsonl", "").replace(".jsonl", "")
        for idx, row in enumerate(rows):
            turns = row.get("turns") or row.get("user_turns") or []
            _try_add_multiturn(
                f"{tag}_sd_{short_src}_{idx:03d}",
                list(turns),
                source=src_name,
                license_str="apache-2.0",
                domain=str(row.get("domain") or "quotidiano_ptpt"),
            )

    # 2. Conversas multi-turno reais em português dos pools da Fase 4 (PT-Culture_Data + WildChat-1M pt-PT)
    pool_dir = ROOT / "data" / "phase4" / "prompt_pool_v0"
    pool_rows: list[dict[str, Any]] = []
    for pname in ("dpo_pool_4k.jsonl", "sft_pool_24k.jsonl"):
        ppath = pool_dir / pname
        if ppath.exists():
            pool_rows.extend(_load_jsonl(ppath))
    rng.shuffle(pool_rows)

    excluded_sources = {"nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1", "nvidia/Nemotron-RL-Instruction-Following-MultiTurnChat-v1"}
    excluded_modes = {
        "human_sft_target",
        "on_policy_ao90_linguistics",
        "on_policy_if_adapt_ptpt",
        "on_policy_tool_calling_native",
        "on_policy_math_replay",
        "on_policy_swe_replay",
    }

    for row in pool_rows:
        if len(mine_items) >= mine_quota:
            break
        if str(row.get("license", "")).lower() == "other":
            continue
        if row.get("source") in excluded_sources or row.get("generation_mode") in excluded_modes:
            continue
        turns = row.get("user_turns") or []
        if len(turns) < 2:
            continue
        _try_add_multiturn(
            f"{tag}_pl_{row['task_id']}",
            list(turns),
            source=str(row.get("source") or ""),
            license_str=str(row.get("license") or ""),
            domain=str(row.get("domain") or ""),
            grounding_context=str(row.get("grounding_context") or ""),
        )

    # 2b. Reserva diversa de prompts limpos em português (single-turn, usados só se MT não atingir meta de 600-800 pares)
    for row in pool_rows:
        if len(reserve_items) >= single_turn_reserve_quota:
            break
        if str(row.get("license", "")).lower() == "other":
            continue
        if row.get("source") in excluded_sources or row.get("generation_mode") in excluded_modes:
            continue
        turns = row.get("user_turns") or []
        if len(turns) != 1:
            continue
        _try_add_reserve(
            f"{tag}_rs_{row['task_id']}",
            list(turns),
            source=str(row.get("source") or ""),
            license_str=str(row.get("license") or ""),
            domain=str(row.get("domain") or ""),
            grounding_context=str(row.get("grounding_context") or ""),
        )

    rng.shuffle(mine_items)
    mine_items = mine_items[:mine_quota]
    for i, item in enumerate(mine_items):
        item["use_eval_system_prompt"] = (i % 2 == 0)

    rng.shuffle(reserve_items)
    reserve_items = reserve_items[:single_turn_reserve_quota]
    for i, item in enumerate(reserve_items):
        item["use_eval_system_prompt"] = (i % 2 == 0)

    # 3. Apenas os 50 pares curados auditados de edição mínima AO90 (30 curated_ao90 + 20 Fase 4 AO90)
    curated_pairs: list[dict[str, Any]] = []
    for p in build_ao90_orthography_dpo_pairs():
        msgs = _norm_msgs(p["prompt"])
        if msgs:
            curated_pairs.append(
                {
                    "task_id": f"{tag}_cur_{p['id']}",
                    "kind": "curated_pair",
                    "domain": p.get("domain", "ao90"),
                    "source": "camoes/natural_pt_dpo_catalog",
                    "license": "apache-2.0",
                    "messages_prompt": msgs,
                    "chosen": _norm_reply(p["chosen"]),
                    "rejected": _norm_reply(p["rejected"]),
                    "reason": "curated_ao90",
                }
            )
    for p in TARGETED_QWEN4_AO90_DPO_PAIRS + TARGETED_QWEN4_V02_PURITY_DPO_PAIRS:
        if p["id"] not in AUDITED_PHASE4_MINIMAL_AO90_IDS:
            continue
        curated_pairs.append(
            {
                "task_id": f"{tag}_cur_{p['id']}",
                "kind": "curated_pair",
                "domain": p["domain"],
                "source": "camoes/phase4_audited_minimal_ao90",
                "license": "apache-2.0",
                "messages_prompt": [{"role": "user", "content": p["prompt"]}],
                "chosen": p["chosen"],
                "rejected": p["rejected"],
                "reason": f"curated_p4_ao90_{p['domain']}",
            }
        )
    rng.shuffle(curated_pairs)
    for i, item in enumerate(curated_pairs):
        item["use_eval_system_prompt"] = (i % 2 == 0)

    # 4. Descontaminação obrigatória de 13-grams contra TODOS os benchmarks + camoes_eval_60
    bench_texts = _collect_all_eval_texts_including_c60()

    def _decontam(rows: list[dict[str, Any]], text_fn: Any) -> tuple[list[dict[str, Any]], int]:
        rep = find_contaminated_examples(bench_texts, [text_fn(r) for r in rows], n=13)
        bad = set(rep.contaminated_indices)
        return [r for i, r in enumerate(rows) if i not in bad], rep.contaminated_count

    mine_clean, mine_rem = _decontam(
        mine_items, lambda r: "\n".join(r["user_turns"]) + "\n" + r.get("grounding_context", "")
    )
    res_clean, res_rem = _decontam(
        reserve_items, lambda r: "\n".join(r["user_turns"]) + "\n" + r.get("grounding_context", "")
    )
    cur_clean, cur_rem = _decontam(
        curated_pairs,
        lambda r: "\n".join(m["content"] for m in r["messages_prompt"]) + "\n" + r["chosen"] + "\n" + r["rejected"],
    )

    # Ordem: 50 curados -> todos os multi-turno (2-3 turnos) -> reserva single-turn limpa até --target-kept
    all_dpo = cur_clean + mine_clean + res_clean
    dpo_path = out_dir / "dpo_prompts.jsonl"
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in all_dpo:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    sha = hashlib.sha256(dpo_path.read_bytes()).hexdigest()
    manifest = {
        "tag": tag,
        "seed": seed,
        "total_prompts": len(all_dpo),
        "curated_ao90_audited": len(cur_clean),
        "multiturn_mine_prompts": len(mine_clean),
        "single_turn_reserve_prompts": len(res_clean),
        "contaminated_removed": {"mine": mine_rem, "reserve": res_rem, "curated": cur_rem},
        "eval_system_prompt_counts": Counter(bool(r.get("use_eval_system_prompt")) for r in all_dpo),
        "turn_counts_mine": Counter(len(r["user_turns"]) for r in mine_clean),
        "sources_mine": Counter(r["source"] for r in mine_clean),
        "sources_reserve": Counter(r["source"] for r in res_clean),
        "dpo_prompts_sha256": sha,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=dict), encoding="utf-8"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/phase5/muse_v02")
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--mine-quota", type=int, default=1150)
    args = ap.parse_args()
    manifest = build_muse_v02_dpo_prompts(args.out_dir, seed=args.seed, mine_quota=args.mine_quota)
    print(json.dumps(manifest, indent=2, ensure_ascii=False, default=dict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
