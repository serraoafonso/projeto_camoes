#!/usr/bin/env python3
"""Constrói os conjuntos de prompts limpos do Ciclo 3 para a Proposta 3 (OPCD) e teste do professor breve.

Gera dois ficheiros em `data/phase5/cycle3_opcd/` (0 CU):
1. `brief_teacher_40_prompts.jsonl` — 40 prompts conversacionais novos (1–2 turnos em pt-PT),
   0 sobreposição (8-grams e 13-grams) com `camoes_eval_60`, `camoes_eval_100`, `P3B3`, régua e
   todos os benchmarks do placar (incl. `cultura_viva` 2463 e `pt_exams` 1819 completos), para o
   teste de refutação do professor breve (Passo 3 da Etapa 1).
2. `opcd_600_prompts.jsonl` — 600 prompts para o piloto OPCD da Etapa 1 (`510` chat pt-PT sem
   system prompt no aluno + `MUSE_BRIEF_PTPT_SYSTEM_PROMPT` no professor `6A`; `90` replay
   técnico = `45` matemática + `45` tool-calling ancorados no `Muse Base` via `disable_adapter()`),
   totalmente disjuntos de `brief_teacher_40_prompts.jsonl` e com registo exato de fonte e licença.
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
from muse_utils import MUSE_BRIEF_PTPT_SYSTEM_PROMPT  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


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
    ap.add_argument("--opcd-chat-n", type=int, default=510)
    ap.add_argument("--opcd-math-n", type=int, default=45)
    ap.add_argument("--opcd-tool-n", type=int, default=45)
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

    # Descontaminação estrita 13-grams (todos os benchmarks completos) e 8-grams (eval60/eval100/P3B3/régua)
    chat_blobs = [_prompt_text_blob(r) for r in raw_chat]
    bad13 = set(find_contaminated_examples(all13, chat_blobs, n=13).contaminated_indices)
    bad8 = set(find_contaminated_examples(strict8, chat_blobs, n=8).contaminated_indices)
    clean_chat = [r for i, r in enumerate(raw_chat) if i not in bad13 and i not in bad8]

    # Preferir prompts multi-turno limpos para o teste do professor breve (40) e equilibrar fontes para OPCD (510)
    multiturn_chat = [r for r in clean_chat if len(r["user_turns"]) >= 2]
    singleturn_chat = [r for r in clean_chat if len(r["user_turns"]) == 1]

    brief_40: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for r in multiturn_chat:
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
                "user_turns": list(r["user_turns"][:2]),
            }
        )

    opcd_chat: list[dict[str, Any]] = []
    for r in multiturn_chat + singleturn_chat:
        if len(opcd_chat) >= args.opcd_chat_n:
            break
        tid = str(r["task_id"])
        if tid in used_ids:
            continue
        used_ids.add(tid)
        turns = list(r["user_turns"][:2])
        opcd_chat.append(
            {
                "task_id": f"c3_opcd_chat_{len(opcd_chat) + 1:04d}",
                "origin_task_id": tid,
                "opcd_role": "chat_brief_ptpt",
                "teacher_adapter": "teacher_6a",
                "source": r.get("source", "unknown"),
                "license": r.get("license", "unknown"),
                "domain": r.get("domain", ""),
                "student_messages_prompt": [{"role": "user", "content": turns[0]}],
                "teacher_messages_prompt": [
                    {"role": "system", "content": MUSE_BRIEF_PTPT_SYSTEM_PROMPT},
                    {"role": "user", "content": turns[0]},
                ],
                "followup_user_turns": turns[1:],
            }
        )

    # 2. Replay técnico (45 matemática + 45 tool-calling), ancorado no Muse Base (`disable_adapter()`)
    sft_v01 = _load_jsonl(ROOT / "data/phase5/muse_v01/sft_train_clean.jsonl")
    tool_pool = [r for r in sft_v01 if r.get("source") == "camoes/self_replay_catalog" and r.get("tools")]
    math_pool = [r for r in sft_v01 if r.get("source") == "open-r1/OpenR1-Math-220k"]

    # Completar matemática se < 45 a partir de data/phase4/prompt_pool_v0/sft_pool_24k.jsonl
    if len(math_pool) < args.opcd_math_n:
        p4_pool = _load_jsonl(ROOT / "data/phase4/prompt_pool_v0/sft_pool_24k.jsonl")
        extra_math = [
            r for r in p4_pool
            if r.get("source") == "open-r1/OpenR1-Math-220k" and r.get("user_turns")
        ]
        rng.shuffle(extra_math)
        m_blobs = [_prompt_text_blob(r) for r in extra_math]
        m_bad13 = set(find_contaminated_examples(all13, m_blobs, n=13).contaminated_indices)
        for i, r in enumerate(extra_math):
            if i in m_bad13:
                continue
            math_pool.append(
                {
                    "task_id": r["task_id"],
                    "source": r["source"],
                    "license": r.get("license", "apache-2.0"),
                    "messages": [
                        {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
                        {"role": "user", "content": r["user_turns"][0]},
                    ],
                }
            )
            if len(math_pool) >= args.opcd_math_n + 20:
                break

    rng.shuffle(tool_pool)
    rng.shuffle(math_pool)

    opcd_replay: list[dict[str, Any]] = []
    for r in tool_pool[: args.opcd_tool_n]:
        prompt_msgs = [m for m in r["messages"] if m.get("role") != "assistant"]
        if not prompt_msgs:
            continue
        opcd_replay.append(
            {
                "task_id": f"c3_opcd_tool_{len(opcd_replay) + 1:04d}",
                "origin_task_id": r.get("task_id", ""),
                "opcd_role": "replay_tool_base",
                "teacher_adapter": "base",
                "source": r.get("source", "camoes/self_replay_catalog"),
                "license": r.get("license", "apache-2.0"),
                "tools": r.get("tools"),
                "student_messages_prompt": prompt_msgs,
                "teacher_messages_prompt": prompt_msgs,
            }
        )

    math_added = 0
    seen_math: set[str] = set()
    for r in math_pool:
        if math_added >= args.opcd_math_n:
            break
        prompt_msgs = [m for m in r["messages"] if m.get("role") != "assistant"]
        if not prompt_msgs:
            continue
        u_txt = next((m["content"] for m in prompt_msgs if m.get("role") == "user"), "")
        h = hashlib.sha256(u_txt.encode("utf-8")).hexdigest()[:16]
        if h in seen_math:
            continue
        seen_math.add(h)
        math_added += 1
        opcd_replay.append(
            {
                "task_id": f"c3_opcd_math_{math_added:04d}",
                "origin_task_id": r.get("task_id", ""),
                "opcd_role": "replay_math_base",
                "teacher_adapter": "base",
                "source": r.get("source", "open-r1/OpenR1-Math-220k"),
                "license": r.get("license", "apache-2.0"),
                "student_messages_prompt": prompt_msgs,
                "teacher_messages_prompt": prompt_msgs,
            }
        )

    opcd_all = opcd_chat + opcd_replay
    rng.shuffle(opcd_all)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    brief_path = args.out_dir / "brief_teacher_40_prompts.jsonl"
    opcd_path = args.out_dir / "opcd_600_prompts.jsonl"

    with brief_path.open("w", encoding="utf-8") as fh:
        for row in brief_40:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with opcd_path.open("w", encoding="utf-8") as fh:
        for row in opcd_all:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "seed": args.seed,
        "brief_teacher_40_count": len(brief_40),
        "brief_teacher_40_sha256": hashlib.sha256(brief_path.read_bytes()).hexdigest(),
        "brief_teacher_40_by_license": dict(Counter(r["license"] for r in brief_40)),
        "brief_teacher_40_by_source": dict(Counter(r["source"] for r in brief_40)),
        "opcd_600_count": len(opcd_all),
        "opcd_600_sha256": hashlib.sha256(opcd_path.read_bytes()).hexdigest(),
        "opcd_600_by_role": dict(Counter(r["opcd_role"] for r in opcd_all)),
        "opcd_600_by_license": dict(Counter(r["license"] for r in opcd_all)),
        "opcd_600_by_source": dict(Counter(r["source"] for r in opcd_all)),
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
