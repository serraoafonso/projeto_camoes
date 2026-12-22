#!/usr/bin/env python3
"""Constrói os conjuntos de prompts limpos do Ciclo 3 para a Proposta 3 (OPCD) e teste do professor breve.

Gera dois ficheiros em `data/phase5/cycle3_opcd/` (0 CU), com esquema 100% alinhado com
`scripts/generate_cycle3_opcd_rollouts.py` e `scripts/train_muse_opcd.py`:
1. `brief_teacher_40_prompts.jsonl` — 40 prompts conversacionais multi-turno novos (2 turnos em pt-PT),
   0 sobreposição (8-grams e 13-grams) com `camoes_eval_60`, `camoes_eval_100`, `P3B3`, régua e
   todos os benchmarks completos (`cultura_viva` 2463, `pt_exams` 1819, etc.).
2. `opcd_480_prompts.jsonl` — pool com excedente seguro para o piloto OPCD de ~480 exemplos finais
   (`~408` `kind="chat"` + `~72` `kind="replay"`):
   - Chat (`chat_student_revkl` 50% `reverse_kl` sem SP na `6A` + `chat_teacher_fwdkl` 50%
     `forward_kl` com `MUSE_BRIEF_PTPT_SYSTEM_PROMPT` na `6A`), com **>= 50% multi-turno (2–3 turnos)**
     para garantir >= 40% multi-turno mesmo após filtros de qualidade.
   - Replay (`replay_math` + `replay_tool` gerados no `Muse Base`), preservando **integralmente**
     o turno `assistant` com `tool_calls` antes de qualquer mensagem `role="tool"` (zero sequências
     inválidas `user -> tool`).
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

from camoes.data import (  # noqa: E402
    find_contaminated_examples,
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
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def validate_tool_prompt_sequence(messages: list[dict[str, Any]]) -> bool:
    """Garante que toda a mensagem `role=='tool'` é precedida por `assistant` com `tool_calls`."""
    if not messages:
        return False
    prev_role: str | None = None
    prev_has_tc = False
    for m in messages:
        role = m.get("role")
        if role == "tool":
            if prev_role not in {"assistant", "tool"} or (prev_role == "assistant" and not prev_has_tc):
                return False
        prev_role = role
        prev_has_tc = bool(m.get("tool_calls"))
    return messages[-1].get("role") in {"user", "tool"}


def _collect_all_eval_texts() -> tuple[list[str], list[str]]:
    """Devolve `(all_13gram_texts, strict_8gram_texts)` cobrindo TODOS os ficheiros inteiros."""
    all13: list[str] = []
    strict8: list[str] = []

    for x in load_p3b3(limit=None):
        turns = list(x.get("conversation") or [])
        all13.extend(turns)
        strict8.extend(turns)
    for x in load_pt_c(limit=None):
        all13.append(str(x.get("text", "")))
    for x in load_alba_mcq(limit=None):
        all13.append(str(x.get("question", "")))
    for x in load_cultura_viva(limit=None):
        all13.append(str(x.get("question", "")))
    for x in load_pt_exams(limit=None):
        all13.append(str(x.get("question", "")))
    for x in load_iave_clean(limit=None):
        all13.append(str(x.get("question", "")))
    for x in load_tool_calling_pt(limit=None):
        all13.append(str(x.get("prompt", "")))
    for x in load_math_500_pt(limit=None):
        all13.append(str(x.get("problem", "")))
    for x in load_xstest_ptpt(limit=None):
        all13.append(str(x.get("prompt", "")))

    for local_p in (
        ROOT / "data/benchmarks/camoes_eval_60/conversations.jsonl",
        ROOT / "data/benchmarks/camoes_eval_100/conversations.jsonl",
        ROOT / "data/benchmarks/ptpt_minimal_pairs_ruler/ruler.jsonl",
    ):
        for row in _load_jsonl(local_p):
            for k in ("user_turns", "conversation"):
                if isinstance(row.get(k), list):
                    for t in row[k]:
                        all13.append(str(t))
                        strict8.append(str(t))
            for k in ("wrong_sentence", "correct_sentence"):
                if isinstance(row.get(k), str):
                    all13.append(row[k])
                    strict8.append(row[k])
    return all13, strict8


def _prompt_text_blob(row: dict[str, Any]) -> str:
    if row.get("user_turns"):
        return " ".join(str(t) for t in row["user_turns"])
    if row.get("messages"):
        return " ".join(str(m.get("content", "")) for m in row["messages"] if m.get("role") == "user")
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/phase5/cycle3_opcd")
    ap.add_argument("--brief-n", type=int, default=40)
    # Pool com ~30% de folga para filtros de qualidade (finish=length, loops, marcas) atingirem ~480 finais
    ap.add_argument("--chat-pool-n", type=int, default=540, help="Pool chat (alvo final ~408: 204 revKL + 204 fwdKL).")
    ap.add_argument("--multiturn-ratio", type=float, default=0.55, help="Fração de prompts chat com 2–3 turnos (>=0.40).")
    ap.add_argument("--math-pool-n", type=int, default=54, help="Pool replay matemática (alvo final 36).")
    ap.add_argument("--tool-pool-n", type=int, default=54, help="Pool replay tool-calling (alvo final 36).")
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    all13, strict8 = _collect_all_eval_texts()

    # 1. Pool de prompts conversacionais pt-PT (de muse_v02/dpo_prompts.jsonl, apenas mine_minimal_edit)
    raw_chat = [
        r for r in _load_jsonl(ROOT / "data/phase5/muse_v02/dpo_prompts.jsonl")
        if r.get("kind") == "mine_minimal_edit" and r.get("user_turns")
    ]
    rng.shuffle(raw_chat)

    chat_blobs = [_prompt_text_blob(r) for r in raw_chat]
    bad13 = set(find_contaminated_examples(all13, chat_blobs, n=13).contaminated_indices)
    bad8 = set(find_contaminated_examples(strict8, chat_blobs, n=8).contaminated_indices)
    clean_chat = [r for i, r in enumerate(raw_chat) if i not in bad13 and i not in bad8]

    mt_pool = [r for r in clean_chat if len(r["user_turns"]) >= 2]
    st_pool = [r for r in clean_chat if len(r["user_turns"]) == 1]

    # 1a. 40 prompts multi-turno para teste do professor breve
    brief_40: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for r in mt_pool:
        if len(brief_40) >= args.brief_n:
            break
        tid = str(r["task_id"])
        if tid in used_ids:
            continue
        used_ids.add(tid)
        brief_40.append(
            {
                "id": f"c3_brief_{len(brief_40) + 1:02d}",
                "origin_task_id": tid,
                "source": r.get("source", "unknown"),
                "license": r.get("license", "unknown"),
                "domain": r.get("domain", ""),
                "user_turns": [str(t).strip() for t in r["user_turns"][:2]],
            }
        )

    # 1b. Pool chat OPCD: >=55% multi-turno (2–3 turnos), metade reverse_kl (6A sem SP) / metade forward_kl (6A brief SP)
    rem_mt = [r for r in mt_pool if str(r["task_id"]) not in used_ids]
    rem_st = [r for r in st_pool if str(r["task_id"]) not in used_ids]
    n_mt_target = min(len(rem_mt), int(round(args.chat_pool_n * args.multiturn_ratio)))
    n_st_target = min(len(rem_st), args.chat_pool_n - n_mt_target)
    # Se faltarem single-turn, completar com multi-turn (e nunca ficar abaixo de 40% multi-turn)
    if n_mt_target + n_st_target < args.chat_pool_n:
        extra_mt = min(len(rem_mt) - n_mt_target, args.chat_pool_n - n_mt_target - n_st_target)
        n_mt_target += max(0, extra_mt)

    chosen_mt = rem_mt[:n_mt_target]
    chosen_st = rem_st[:n_st_target]

    opcd_chat: list[dict[str, Any]] = []
    for bucket_name, bucket_rows in (("multiturn", chosen_mt), ("singleturn", chosen_st)):
        for idx, r in enumerate(bucket_rows):
            tid = str(r["task_id"])
            if tid in used_ids:
                continue
            used_ids.add(tid)
            turns = [str(t).strip() for t in r["user_turns"][:3] if str(t).strip()]
            if bucket_name == "singleturn":
                turns = turns[:1]
            # Alternância 50/50 exata entre reverse_kl (aluno 6A sem SP) e forward_kl (professor 6A brief SP)
            is_student_rollout = (idx % 2 == 0)
            opcd_chat.append(
                {
                    "task_id": f"c3_opcd_chat_{len(opcd_chat) + 1:04d}",
                    "origin_task_id": tid,
                    "kind": "chat",
                    "subkind": "chat_student_revkl" if is_student_rollout else "chat_teacher_fwdkl",
                    "kl_mode": "reverse_kl" if is_student_rollout else "forward_kl",
                    "rollout_source": "student_6a_nosys" if is_student_rollout else "teacher_6a_brief",
                    "teacher_adapter": "teacher",
                    "reasoning_effort": "low",
                    "user_turns": turns,
                    "target_num_turns": len(turns),
                    "source": r.get("source", "unknown"),
                    "license": r.get("license", "unknown"),
                    "domain": r.get("domain", ""),
                }
            )

    # 2. Replay técnico (Base): tool-calling + matemática, preservando TODAS as chamadas de ferramenta intermédias!
    sft_v01 = _load_jsonl(ROOT / "data/phase5/muse_v01/sft_train_clean.jsonl")
    raw_tools = [r for r in sft_v01 if r.get("source") == "camoes/self_replay_catalog" and r.get("tools")]
    rng.shuffle(raw_tools)

    opcd_replay: list[dict[str, Any]] = []
    tool_added = 0
    tool_invalid_skipped = 0
    for r in raw_tools:
        if tool_added >= args.tool_pool_n:
            break
        msgs = list(r.get("messages") or [])
        if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
            tool_invalid_skipped += 1
            continue
        # CORREÇÃO #4: usar msgs[:-1] para PRESERVAR `assistant (com tool_calls) -> tool` intacto!
        prompt_msgs = [dict(m) for m in msgs[:-1]]
        if prompt_msgs[0].get("role") != "system":
            prompt_msgs = [{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}] + prompt_msgs
        if not validate_tool_prompt_sequence(prompt_msgs):
            tool_invalid_skipped += 1
            continue
        tool_added += 1
        opcd_replay.append(
            {
                "task_id": f"c3_opcd_tool_{tool_added:04d}",
                "origin_task_id": r.get("task_id", ""),
                "kind": "replay",
                "subkind": "replay_tool",
                "kl_mode": "reverse_kl",
                "rollout_source": "base",
                "teacher_adapter": "base",
                "reasoning_effort": "low",
                "tools": r.get("tools"),
                "prompt_messages": prompt_msgs,
                "source": r.get("source", "camoes/self_replay_catalog"),
                "license": r.get("license", "apache-2.0"),
            }
        )

    # Matemática (OpenR1-Math-220k Apache-2.0)
    raw_math = [r for r in sft_v01 if r.get("source") == "open-r1/OpenR1-Math-220k"]
    if len(raw_math) < args.math_pool_n:
        p4_pool = _load_jsonl(ROOT / "data/phase4/prompt_pool_v0/sft_pool_24k.jsonl")
        extra_math = [r for r in p4_pool if r.get("source") == "open-r1/OpenR1-Math-220k" and r.get("user_turns")]
        rng.shuffle(extra_math)
        m_blobs = [_prompt_text_blob(r) for r in extra_math]
        m_bad13 = set(find_contaminated_examples(all13, m_blobs, n=13).contaminated_indices)
        for i, r in enumerate(extra_math):
            if i in m_bad13:
                continue
            raw_math.append(
                {
                    "task_id": r["task_id"],
                    "source": r["source"],
                    "license": r.get("license", "apache-2.0"),
                    "messages": [
                        {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
                        {"role": "user", "content": r["user_turns"][0]},
                        {"role": "assistant", "content": ""},
                    ],
                }
            )
            if len(raw_math) >= args.math_pool_n + 20:
                break

    rng.shuffle(raw_math)
    math_added = 0
    seen_math: set[str] = set()
    for r in raw_math:
        if math_added >= args.math_pool_n:
            break
        msgs = list(r.get("messages") or [])
        u_txt = next((str(m.get("content", "")).strip() for m in msgs if m.get("role") == "user"), "")
        if not u_txt:
            continue
        h = hashlib.sha256(u_txt.encode("utf-8")).hexdigest()[:16]
        if h in seen_math:
            continue
        seen_math.add(h)
        math_added += 1
        opcd_replay.append(
            {
                "task_id": f"c3_opcd_math_{math_added:04d}",
                "origin_task_id": r.get("task_id", ""),
                "kind": "replay",
                "subkind": "replay_math",
                "kl_mode": "reverse_kl",
                "rollout_source": "base",
                "teacher_adapter": "base",
                "reasoning_effort": "high",
                "prompt_messages": [
                    {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
                    {"role": "user", "content": u_txt},
                ],
                "source": r.get("source", "open-r1/OpenR1-Math-220k"),
                "license": r.get("license", "apache-2.0"),
            }
        )

    opcd_all = opcd_chat + opcd_replay
    rng.shuffle(opcd_all)

    # Asserção de segurança #4: 0 sequências user -> tool
    for row in opcd_replay:
        if row["subkind"] == "replay_tool":
            assert validate_tool_prompt_sequence(row["prompt_messages"]), f"Sequência tool inválida em {row['task_id']}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    brief_path = args.out_dir / "brief_teacher_40_prompts.jsonl"
    opcd_path = args.out_dir / "opcd_480_prompts.jsonl"

    with brief_path.open("w", encoding="utf-8") as fh:
        for row in brief_40:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with opcd_path.open("w", encoding="utf-8") as fh:
        for row in opcd_all:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_chat_mt = sum(1 for r in opcd_chat if r["target_num_turns"] >= 2)
    manifest = {
        "seed": args.seed,
        "brief_teacher_40_count": len(brief_40),
        "brief_teacher_40_sha256": hashlib.sha256(brief_path.read_bytes()).hexdigest(),
        "brief_teacher_40_by_license": dict(Counter(r["license"] for r in brief_40)),
        "opcd_pool_count": len(opcd_all),
        "opcd_pool_sha256": hashlib.sha256(opcd_path.read_bytes()).hexdigest(),
        "opcd_by_kind": dict(Counter(r["kind"] for r in opcd_all)),
        "opcd_by_subkind": dict(Counter(r["subkind"] for r in opcd_all)),
        "opcd_by_kl_mode": dict(Counter(r["kl_mode"] for r in opcd_all)),
        "opcd_chat_multiturn_count": n_chat_mt,
        "opcd_chat_multiturn_pct": round(100.0 * n_chat_mt / max(1, len(opcd_chat)), 1),
        "tool_invalid_sequences_skipped": tool_invalid_skipped,
        "opcd_by_license": dict(Counter(r["license"] for r in opcd_all)),
        "opcd_by_source": dict(Counter(r["source"] for r in opcd_all)),
        "eval_texts_13gram_checked": len(all13),
        "eval_texts_8gram_checked": len(strict8),
        "dropped_13gram": len(bad13),
        "dropped_8gram": len(bad8),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
