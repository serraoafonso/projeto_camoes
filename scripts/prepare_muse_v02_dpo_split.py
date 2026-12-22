#!/usr/bin/env python3
"""Prepara o split final DPO do Ciclo 2 (`dpo_train.jsonl` + `dpo_val.jsonl` + amostra cega de 60 pares QA).

Garantias:
1. Junta os pares minerados pela Proposta 1b (`dpo_p1b_mined.jsonl`) com os 50 pares curados
   auditados de edição mínima AO90 (`kind == 'curated_pair'` de `dpo_prompts.jsonl`, 50/50 com
   `DEFAULT_PT_PT_SYSTEM_PROMPT`).
2. Revalida descontaminação de 13-grams contra TODOS os benchmarks oficiais + `camoes_eval_60`
   e verifica 0 sobreposição de `conv_id` entre treino e validação.
3. Constrói `dpo_val.jsonl` fixo com exatamente 40 pares estratificados (`conv_id` estritamente
   disjuntos do treino!) e `qa_sample_60.json` com 60 pares sorteados do conjunto de treino
   para o gate obrigatório de ≥ 90% (≥ 54/60) antes de ligar a GPU da Sessão B.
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


# Trocas erradas ou pares auditados com pré-AO90 residual a excluir do treino/validação
EXCLUDED_BAD_SWAPS: tuple[tuple[str, str], ...] = (
    ("portuguesa", "adaptada"),
    ("costelinha", "costeletas"),
    ("tenha sempre", "tens sempre"),
    ("porquê que", "por que"),
    ("dreno", "escoadouro"),
    ("não me interpretem mal", "sem ofender"),
)

EXCLUDED_AUDITED_TASK_IDS: frozenset[str] = frozenset(
    {
        "m5v02_sd_phase4_portugal_culture_103_t1",  # pré-AO90 residual (meses maiúsculos + 'ruptura')
    }
)


def _has_excluded_bad_swap(row: dict[str, Any]) -> str | None:
    """Devolve a razão se o par contiver alguma das trocas erradas auditadas manualmente."""
    cw = row.get("changed_words") or []
    rej_l = str(row.get("rejected") or "").lower()
    cho_l = str(row.get("chosen") or "").lower()
    for bad_a, bad_b in EXCLUDED_BAD_SWAPS:
        # 1. Correspondência direta em changed_words
        for a, b in cw:
            if bad_a in str(a).lower() and bad_b in str(b).lower():
                return f"{bad_a}->{bad_b}"
        # 2. Correspondência no par completo (termo presente em rejected e substituído em chosen)
        if bad_a in rej_l and bad_a not in cho_l and bad_b in cho_l and bad_b not in rej_l:
            return f"{bad_a}->{bad_b}"
    return None


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _pair_text_for_decontam(row: dict[str, Any]) -> str:
    msgs = row.get("messages_prompt") or []
    user_txt = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") == "user")
    return f"{user_txt}\n{row.get('chosen', '')}\n{row.get('rejected', '')}"


def _strip_system_prompt_by_conv(
    rows: list[dict[str, Any]],
    *,
    ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], int]:
    """Remove a mensagem `system` a ~`ratio` dos pares minerados, agrupado por `conv_id` e semente fixa.

    Preserva intactos os textos `chosen`/`rejected` (gerados limpos com `eval_sys=True`) para ensinar
    ao modelo a responder em pt-PT limpo também quando o utilizador não envia *system prompt*.
    """
    if ratio <= 0.0:
        return rows, 0
    mined_cids = sorted({str(r["conv_id"]) for r in rows if r.get("dpo_mode") != "curated_ao90"})
    rng_s = random.Random(seed)
    rng_s.shuffle(mined_cids)
    n_strip = int(round(len(mined_cids) * ratio))
    strip_cids = set(mined_cids[:n_strip])

    stripped_pairs = 0
    out: list[dict[str, Any]] = []
    for r in rows:
        rc = dict(r)
        if rc.get("dpo_mode") != "curated_ao90" and str(rc["conv_id"]) in strip_cids:
            rc["messages_prompt"] = [m for m in (rc.get("messages_prompt") or []) if m.get("role") != "system"]
            rc["train_has_system_prompt"] = False
            rc["system_prompt_stripped_opcd"] = True
            stripped_pairs += 1
        else:
            has_sys = any(m.get("role") == "system" for m in (rc.get("messages_prompt") or []))
            rc["train_has_system_prompt"] = has_sys
            rc["system_prompt_stripped_opcd"] = False
        out.append(rc)
    return out, stripped_pairs


def build_v02_split(
    *,
    mined_path: Path | list[Path],
    prompts_path: Path,
    out_dir: Path,
    val_size: int = 40,
    qa_sample_size: int = 60,
    seed: int = 20261222,
    only_eval_sys_mined: bool = False,
    strip_mined_sys_ratio: float | None = None,
) -> dict[str, Any]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Carregar pares minerados Proposta 1b (suporta múltiplos ficheiros, deduplica por task_id e filtra)
    mined_paths = [mined_path] if isinstance(mined_path, Path) else list(mined_path)
    mined_raw: list[dict[str, Any]] = []
    for mp in mined_paths:
        mined_raw.extend(_load_jsonl(mp))
    seen_ids: set[str] = set()
    mined_pairs: list[dict[str, Any]] = []
    excluded_bad_swaps: list[dict[str, str]] = []
    excluded_no_sys = 0
    for r in mined_raw:
        tid = str(r["task_id"])
        if tid in seen_ids:
            continue
        seen_ids.add(tid)
        if only_eval_sys_mined and not bool(r.get("used_eval_system_prompt", False)):
            excluded_no_sys += 1
            continue
        if tid in EXCLUDED_AUDITED_TASK_IDS:
            excluded_bad_swaps.append({"task_id": tid, "matched": "audited_task_id"})
            continue
        bad_hit = _has_excluded_bad_swap(r)
        if bad_hit:
            excluded_bad_swaps.append({"task_id": tid, "matched": bad_hit})
            continue
        if not r.get("conv_id"):
            r["conv_id"] = tid.rsplit("_t", 1)[0]
        mined_pairs.append(r)

    # 2. Carregar os 50 pares curados auditados AO90 (aplicando DEFAULT_PT_PT_SYSTEM_PROMPT em 50%)
    curated_pairs: list[dict[str, Any]] = []
    for item in _load_jsonl(prompts_path):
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
            }
        )

    all_raw = mined_pairs + curated_pairs

    # 3. Descontaminação obrigatória de 13-grams contra TODOS os benchmarks + camoes_eval_60
    bench_texts = _collect_all_eval_texts_including_c60()
    rep13 = find_contaminated_examples(bench_texts, [_pair_text_for_decontam(r) for r in all_raw], n=13)
    bad_idx = set(rep13.contaminated_indices)
    clean_all = [r for i, r in enumerate(all_raw) if i not in bad_idx]

    # Verificar também 8-grams contra P3B3 e camoes_eval_60 (apenas diagnóstico informativo)
    c60_path = ROOT / "data" / "benchmarks" / "camoes_eval_60" / "conversations.jsonl"
    c60_texts = ["\n".join(r["user_turns"]) for r in _load_jsonl(c60_path)] if c60_path.exists() else []
    rep8_c60 = find_contaminated_examples(c60_texts, [_pair_text_for_decontam(r) for r in clean_all], n=8) if c60_texts else None

    # 4. Separar por `conv_id` (ZERO conversas partilhadas entre treino e validação!)
    mined_clean = [r for r in clean_all if r.get("dpo_mode") != "curated_ao90"]
    curated_clean = [r for r in clean_all if r.get("dpo_mode") == "curated_ao90"]

    by_conv: dict[str, list[dict[str, Any]]] = {}
    for r in mined_clean:
        by_conv.setdefault(str(r["conv_id"]), []).append(r)

    # Reservar 6 pares curados AO90 (3 sys=True, 3 sys=False) + ~34 pares minerados de conversas exclusivas
    cur_sys_t = [r for r in curated_clean if r.get("used_eval_system_prompt")]
    cur_sys_f = [r for r in curated_clean if not r.get("used_eval_system_prompt")]
    rng.shuffle(cur_sys_t)
    rng.shuffle(cur_sys_f)
    val_cur_n = min(6, len(curated_clean) // 5)
    val_cur = cur_sys_t[: val_cur_n // 2] + cur_sys_f[: val_cur_n - val_cur_n // 2]
    val_cur_ids = {r["task_id"] for r in val_cur}
    train_cur = [r for r in curated_clean if r["task_id"] not in val_cur_ids]

    # Agrupar conv_ids minerados por (eval_sys) e sortear até atingir val_size
    conv_ids_t = [cid for cid, grp in by_conv.items() if grp[0].get("used_eval_system_prompt")]
    conv_ids_f = [cid for cid, grp in by_conv.items() if not grp[0].get("used_eval_system_prompt")]
    rng.shuffle(conv_ids_t)
    rng.shuffle(conv_ids_f)

    val_mined: list[dict[str, Any]] = []
    val_conv_ids: set[str] = set()
    target_mined_val = max(0, val_size - len(val_cur))
    it_t, it_f = iter(conv_ids_t), iter(conv_ids_f)
    turn_toggle = True
    while len(val_mined) < target_mined_val:
        cid = next(it_t, None) if turn_toggle else next(it_f, None)
        if cid is None:
            cid = next(it_f, None) if turn_toggle else next(it_t, None)
        if cid is None:
            break
        turn_toggle = not turn_toggle
        grp = by_conv[cid]
        # Se adicionar o grupo inteiro ultrapassar, escolher 1 par deste conv_id e ainda assim excluir o conv_id do treino!
        val_conv_ids.add(cid)
        if len(val_mined) + len(grp) <= target_mined_val:
            val_mined.extend(grp)
        else:
            val_mined.append(grp[0])

    train_mined = [r for r in mined_clean if str(r["conv_id"]) not in val_conv_ids]
    val_rows = val_mined + val_cur
    train_rows = train_mined + train_cur
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # Invariante absoluto: ZERO conv_ids em comum entre treino e validação!
    overlap_convs = {str(r["conv_id"]) for r in train_rows} & {str(r["conv_id"]) for r in val_rows}
    if overlap_convs:
        raise RuntimeError(f"BUG: sobreposição de conv_id entre treino e validação: {overlap_convs}")

    # Ajuste OPCD: quando só entram minerados `eval_sys=True`, remover `system` a ~35% dos minerados
    # em treino e validação (por `conv_id`, semente fixa) para cobrir uso sem *system prompt* mantendo texto limpo!
    eff_strip_ratio = (
        0.35 if (strip_mined_sys_ratio is None and only_eval_sys_mined) else float(strip_mined_sys_ratio or 0.0)
    )
    train_rows, train_stripped = _strip_system_prompt_by_conv(train_rows, ratio=eff_strip_ratio, seed=seed + 101)
    val_rows, val_stripped = _strip_system_prompt_by_conv(val_rows, ratio=eff_strip_ratio, seed=seed + 202)

    train_path = out_dir / "dpo_train.jsonl"
    val_path = out_dir / "dpo_val.jsonl"
    for p, rows in ((train_path, train_rows), (val_path, val_rows)):
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 5. Sortear amostra aleatória de 60 pares do TREINO para o gate QA >= 90% (Neon High + side chat)
    sample_pool = list(train_rows)
    rng.shuffle(sample_pool)
    qa_sample = sample_pool[: min(qa_sample_size, len(sample_pool))]
    qa_path = out_dir / "qa_sample_60.json"
    qa_path.write_text(json.dumps(qa_sample, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "seed": seed,
        "only_eval_sys_mined": only_eval_sys_mined,
        "strip_mined_sys_ratio": eff_strip_ratio,
        "mined_input_count": len(mined_raw),
        "excluded_no_sys_count": excluded_no_sys,
        "excluded_bad_swaps_count": len(excluded_bad_swaps),
        "excluded_bad_swaps": excluded_bad_swaps,
        "mined_after_audit_filter_count": len(mined_pairs),
        "curated_ao90_count": len(curated_pairs),
        "contaminated_13gram_removed": rep13.contaminated_count,
        "c60_8gram_overlap_diagnostic": rep8_c60.contaminated_count if rep8_c60 else 0,
        "train_count": len(train_rows),
        "train_mined_count": len(train_mined),
        "train_curated_count": len(train_cur),
        "val_count": len(val_rows),
        "val_mined_count": len(val_mined),
        "val_curated_count": len(val_cur),
        "train_val_conv_overlap": 0,
        "train_mined_sys_stripped_count": train_stripped,
        "val_mined_sys_stripped_count": val_stripped,
        "train_effective_sys_prompt_counts": dict(
            Counter(any(m.get("role") == "system" for m in (r.get("messages_prompt") or [])) for r in train_rows)
        ),
        "val_effective_sys_prompt_counts": dict(
            Counter(any(m.get("role") == "system" for m in (r.get("messages_prompt") or [])) for r in val_rows)
        ),
        "train_eval_sys_counts": dict(Counter(bool(r.get("used_eval_system_prompt")) for r in train_rows)),
        "val_eval_sys_counts": dict(Counter(bool(r.get("used_eval_system_prompt")) for r in val_rows)),
        "train_turn_index_counts": dict(Counter(int(r.get("turn_index", 1)) for r in train_rows)),
        "train_sources": dict(Counter(str(r.get("source", "")) for r in train_rows)),
        "qa_sample_count": len(qa_sample),
        "qa_sample_mined_count": sum(1 for r in qa_sample if r.get("dpo_mode") != "curated_ao90"),
        "qa_sample_task_ids": [r["task_id"] for r in qa_sample],
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256(val_path.read_bytes()).hexdigest(),
    }
    (out_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mined", type=Path, nargs="+", default=[ROOT / "data/phase5/muse_v02/dpo_p1b_mined.jsonl"])
    ap.add_argument("--prompts", type=Path, default=ROOT / "data/phase5/muse_v02/dpo_prompts.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/phase5/muse_v02")
    ap.add_argument("--val-size", type=int, default=40)
    ap.add_argument("--qa-sample-size", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--only-eval-sys-mined", action="store_true", help="Mantém apenas pares minerados com used_eval_system_prompt=True (95,2% limpos na auditoria QA).")
    ap.add_argument("--strip-mined-sys-ratio", type=float, default=None, help="Fração de pares minerados (por conv_id) a que remover `system` no treino/val (por omissão 0,35 com --only-eval-sys-mined).")
    args = ap.parse_args()
    m = build_v02_split(
        mined_path=args.mined,
        prompts_path=args.prompts,
        out_dir=args.out_dir,
        val_size=args.val_size,
        qa_sample_size=args.qa_sample_size,
        seed=args.seed,
        only_eval_sys_mined=args.only_eval_sys_mined,
        strip_mined_sys_ratio=args.strip_mined_sys_ratio,
    )
    print(json.dumps(m, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
