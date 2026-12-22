#!/usr/bin/env python3
"""Constrói o dataset final 100% verificado por leitura integral Neon High (`data/phase5/muse_v02_verified/`).

Regras:
1. Carrega TODOS os pares minerados pela Proposta 1b (`dpo_p1b_mined.jsonl` + `dpo_p1b_evalsys_extra.jsonl`).
2. Carrega todas as auditorias integrais Neon High (`qa_sample_60_neon_audit.json` + `batch1..4_audit.json`)
   e mantém **APENAS** os pares minerados explicitamente aprovados (`ok == True`, i.e., `edit_ok == True`
   e `chosen_integral_ptpt == True`), garantindo 0 pares reprovados.
3. Junta os 50 pares curados auditados de edição mínima AO90 (`13/13 = 100%` na auditoria QA).
4. Descontaminação 13-grams obrigatória contra TODOS os benchmarks + `camoes_eval_60`.
5. Split estratificado com **30 pares fixos de validação** (`conv_id` 100% disjuntos do treino!).
6. Ajuste exato do *system prompt* para **~35% sem *system prompt*** no treino e na validação:
   como os pares recuperados sem *system prompt* já vêm sem `system`, só remove `system` a pares
   `eval_sys=True` adicionais (agrupados por `conv_id`, semente fixa) se o total sem `system` estiver
   abaixo de 35%.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_muse_v02_prompts import _collect_all_eval_texts_including_c60  # noqa: E402
from camoes.data.decontamination import find_contaminated_examples  # noqa: E402
from camoes.data.minimal_edit_dpo import changed_words, check_integral_ptpt_variety, collect_flags  # noqa: E402
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT  # noqa: E402
from prepare_muse_v02_dpo_split import (  # noqa: E402
    EXCLUDED_AUDITED_TASK_IDS,
    _has_excluded_bad_swap,
    _load_jsonl,
    _pair_text_for_decontam,
)


def _has_sys(row: dict[str, Any]) -> bool:
    return any(m.get("role") == "system" for m in (row.get("messages_prompt") or []))


def _top_up_nosys_to_target(
    rows: list[dict[str, Any]],
    *,
    target_nosys_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], int]:
    """Remove `system` a pares minerados `eval_sys=True` (por conv_id) SÓ até atingir ~`target_nosys_ratio` sem system."""
    n_total = len(rows)
    cur_nosys = sum(1 for r in rows if not _has_sys(r))
    target_nosys = int(round(n_total * target_nosys_ratio))
    need = max(0, target_nosys - cur_nosys)

    if need == 0:
        out = []
        for r in rows:
            rc = dict(r)
            rc["train_has_system_prompt"] = _has_sys(rc)
            rc["system_prompt_stripped_opcd"] = False
            out.append(rc)
        return out, 0

    # Candidatos: conv_ids de pares minerados que atualmente têm system prompt
    by_cid: dict[str, list[int]] = {}
    for idx, r in enumerate(rows):
        if r.get("dpo_mode") != "curated_ao90" and _has_sys(r):
            by_cid.setdefault(str(r["conv_id"]), []).append(idx)

    cids = sorted(by_cid)
    random.Random(seed).shuffle(cids)
    strip_cids: set[str] = set()
    added = 0
    for cid in cids:
        if added >= need:
            break
        strip_cids.add(cid)
        added += len(by_cid[cid])

    stripped = 0
    out = []
    for r in rows:
        rc = dict(r)
        if rc.get("dpo_mode") != "curated_ao90" and str(rc["conv_id"]) in strip_cids and _has_sys(rc):
            rc["messages_prompt"] = [m for m in (rc.get("messages_prompt") or []) if m.get("role") != "system"]
            rc["train_has_system_prompt"] = False
            rc["system_prompt_stripped_opcd"] = True
            stripped += 1
        else:
            rc["train_has_system_prompt"] = _has_sys(rc)
            rc["system_prompt_stripped_opcd"] = False
        out.append(rc)
    return out, stripped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/phase5/muse_v02_verified")
    ap.add_argument("--val-size", type=int, default=30)
    ap.add_argument("--target-nosys-ratio", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Consolidar TODAS as decisões individuais da auditoria integral Neon High
    audit_files = [
        ROOT / "data/phase5/muse_v02/qa_sample_60_neon_audit.json",
        ROOT / "data/phase5/muse_v02/neon_recovery_audit/batch1_audit.json",
        ROOT / "data/phase5/muse_v02/neon_recovery_audit/batch2_audit.json",
        ROOT / "data/phase5/muse_v02/neon_recovery_audit/batch3_audit.json",
        ROOT / "data/phase5/muse_v02/neon_recovery_audit/batch4_audit.json",
    ]
    verdicts: dict[str, dict[str, Any]] = {}
    audit_breakdown: dict[str, dict[str, int]] = {}
    for af in audit_files:
        if not af.exists():
            raise FileNotFoundError(f"Auditoria em falta: {af}")
        d = json.loads(af.read_text(encoding="utf-8"))
        ok_n = fail_n = 0
        for it in d["items"]:
            tid = str(it["task_id"])
            ok = bool(it.get("ok")) and bool(it.get("edit_ok", True)) and bool(it.get("chosen_integral_ptpt", True))
            verdicts[tid] = {"ok": ok, "source_audit": af.name, "note": it.get("note", "")}
            if ok:
                ok_n += 1
            else:
                fail_n += 1
        audit_breakdown[af.name] = {"ok": ok_n, "fail": fail_n, "total": ok_n + fail_n}

    # 2. Carregar todos os pares minerados e filtrar APENAS os aprovados individualmente
    mined_raw = _load_jsonl(ROOT / "data/phase5/muse_v02/dpo_p1b_mined.jsonl") + _load_jsonl(
        ROOT / "data/phase5/muse_v02/dpo_p1b_evalsys_extra.jsonl"
    )
    seen_ids: set[str] = set()
    approved_mined: list[dict[str, Any]] = []
    rejected_by_audit = 0
    unaudited_skipped = 0
    for r in mined_raw:
        tid = str(r["task_id"])
        if tid in seen_ids:
            continue
        seen_ids.add(tid)
        if tid in EXCLUDED_AUDITED_TASK_IDS or _has_excluded_bad_swap(r):
            rejected_by_audit += 1
            continue
        v = verdicts.get(tid)
        if v is None:
            unaudited_skipped += 1
            continue
        if not v["ok"]:
            rejected_by_audit += 1
            continue
        if not r.get("conv_id"):
            r["conv_id"] = tid.rsplit("_t", 1)[0]
        r["neon_verified"] = True
        r["neon_audit_file"] = v["source_audit"]
        approved_mined.append(r)

    # 3. Carregar os 50 pares curados auditados AO90 (100% limpos)
    curated_pairs: list[dict[str, Any]] = []
    for item in _load_jsonl(ROOT / "data/phase5/muse_v02/dpo_prompts.jsonl"):
        if item.get("kind") != "curated_pair":
            continue
        used_sys = bool(item.get("use_eval_system_prompt", False))
        base_msgs = [m for m in item["messages_prompt"] if m.get("role") != "system"]
        prompt_msgs = ([{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}] if used_sys else []) + base_msgs
        prompt_txt = " ".join(m.get("content", "") for m in base_msgs)
        chosen_s = str(item["chosen"]).strip()
        rejected_s = str(item["rejected"]).strip()
        if collect_flags(chosen_s, prompt_text=prompt_txt, rule_scope="core", include_extra_hints=False):
            continue
        ok_var, _ = check_integral_ptpt_variety(chosen_s, prompt_text=prompt_txt)
        if not ok_var:
            continue
        curated_pairs.append(
            {
                "task_id": item["task_id"],
                "conv_id": item["task_id"],
                "domain": item.get("domain", "ao90"),
                "source": item.get("source", "camoes/curated_ao90"),
                "license": item.get("license", "apache-2.0"),
                "dpo_mode": "curated_ao90",
                "turn_index": 1,
                "used_eval_system_prompt": used_sys,
                "messages_prompt": prompt_msgs,
                "chosen": chosen_s,
                "rejected": rejected_s,
                "reason": item.get("reason", "curated_ao90"),
                "changed_words": changed_words(rejected_s, chosen_s),
                "neon_verified": True,
            }
        )

    all_clean_raw = approved_mined + curated_pairs

    # 4. Descontaminação 13-grams obrigatória contra todos os benchmarks + camoes_eval_60
    bench_texts = _collect_all_eval_texts_including_c60()
    rep13 = find_contaminated_examples(bench_texts, [_pair_text_for_decontam(r) for r in all_clean_raw], n=13)
    bad_idx = set(rep13.contaminated_indices)
    clean_all = [r for i, r in enumerate(all_clean_raw) if i not in bad_idx]

    mined_clean = [r for r in clean_all if r.get("dpo_mode") != "curated_ao90"]
    curated_clean = [r for r in clean_all if r.get("dpo_mode") == "curated_ao90"]

    # 5. Validação fixa com 30 pares (ZERO conv_id partilhado com treino!)
    by_conv: dict[str, list[dict[str, Any]]] = {}
    for r in mined_clean:
        by_conv.setdefault(str(r["conv_id"]), []).append(r)

    cur_t = [r for r in curated_clean if _has_sys(r)]
    cur_f = [r for r in curated_clean if not _has_sys(r)]
    rng.shuffle(cur_t)
    rng.shuffle(cur_f)
    val_cur_n = min(4, len(curated_clean) // 6)
    val_cur = cur_t[: val_cur_n // 2] + cur_f[: val_cur_n - val_cur_n // 2]
    val_cur_ids = {r["task_id"] for r in val_cur}
    train_cur = [r for r in curated_clean if r["task_id"] not in val_cur_ids]

    # Estratificar conv_ids minerados entre com-system e sem-system (para validação refletir ~35% sem-sys)
    cids_sys = [cid for cid, grp in by_conv.items() if _has_sys(grp[0])]
    cids_nosys = [cid for cid, grp in by_conv.items() if not _has_sys(grp[0])]
    rng.shuffle(cids_sys)
    rng.shuffle(cids_nosys)

    target_mined_val = max(0, args.val_size - len(val_cur))
    target_val_nosys = int(round(target_mined_val * args.target_nosys_ratio))
    val_mined: list[dict[str, Any]] = []
    val_cids: set[str] = set()

    def _take_cids(cid_list: list[str], quota: int) -> None:
        taken = 0
        for cid in cid_list:
            if taken >= quota:
                break
            grp = by_conv[cid]
            val_cids.add(cid)
            if taken + len(grp) <= quota:
                val_mined.extend(grp)
                taken += len(grp)
            else:
                val_mined.append(grp[0])
                taken += 1

    _take_cids(cids_nosys, target_val_nosys)
    _take_cids(cids_sys, target_mined_val - len(val_mined))

    train_mined = [r for r in mined_clean if str(r["conv_id"]) not in val_cids]
    train_rows = train_mined + train_cur
    val_rows = val_mined + val_cur

    overlap = {str(r["conv_id"]) for r in train_rows} & {str(r["conv_id"]) for r in val_rows}
    if overlap:
        raise RuntimeError(f"Sobreposição conv_id treino/val: {overlap}")

    # 6. Ajustar system prompt apenas se sem-system < 35%
    train_rows, train_stripped = _top_up_nosys_to_target(
        train_rows, target_nosys_ratio=args.target_nosys_ratio, seed=args.seed + 11
    )
    val_rows, val_stripped = _top_up_nosys_to_target(
        val_rows, target_nosys_ratio=args.target_nosys_ratio, seed=args.seed + 22
    )
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    train_p = args.out_dir / "dpo_train.jsonl"
    val_p = args.out_dir / "dpo_val.jsonl"
    for p, rows in ((train_p, train_rows), (val_p, val_rows)):
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    train_sys_c = Counter(_has_sys(r) for r in train_rows)
    val_sys_c = Counter(_has_sys(r) for r in val_rows)
    manifest = {
        "seed": args.seed,
        "audit_breakdown": audit_breakdown,
        "mined_total_unique": len(seen_ids),
        "mined_approved_by_neon": len(approved_mined),
        "mined_rejected_by_neon": rejected_by_audit,
        "mined_unaudited_skipped": unaudited_skipped,
        "curated_ao90_count": len(curated_pairs),
        "contaminated_13gram_removed": rep13.contaminated_count,
        "train_count": len(train_rows),
        "train_mined_count": len(train_mined),
        "train_curated_count": len(train_cur),
        "val_count": len(val_rows),
        "val_mined_count": len(val_mined),
        "val_curated_count": len(val_cur),
        "train_val_conv_overlap": 0,
        "train_extra_sys_stripped": train_stripped,
        "val_extra_sys_stripped": val_stripped,
        "train_effective_sys_prompt_counts": {str(k): v for k, v in train_sys_c.items()},
        "train_nosys_pct": round(100.0 * train_sys_c[False] / max(1, len(train_rows)), 1),
        "val_effective_sys_prompt_counts": {str(k): v for k, v in val_sys_c.items()},
        "val_nosys_pct": round(100.0 * val_sys_c[False] / max(1, len(val_rows)), 1),
        "train_turn_index_counts": dict(Counter(int(r.get("turn_index", 1)) for r in train_rows)),
        "train_sources": dict(Counter(str(r.get("source", "")) for r in train_rows)),
        "train_sha256": hashlib.sha256(train_p.read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256(val_p.read_bytes()).hexdigest(),
    }
    (args.out_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
