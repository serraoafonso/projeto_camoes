#!/usr/bin/env python3
"""Validação obrigatória (Teste 11) com o tokenizer e `chat_template.jinja` REAIS do `Muse-Glimmer-1.5-30B` em CPU.

Verifica 100% das linhas reais de:
  1. `data/phase5/cycle3_opcd/opcd_480_prompts.jsonl` (simulando respostas realistas com
     `reasoning_content` + multi-turno + matemática `high` + `tool_calls` ATEM) através de
     `render_opcd_example()` — exige 0 descartadas sem explicação e 0 sequências `user -> tool`.
  2. `data/phase5/cycle3_injected_grammar/injected_grammar_pairs.jsonl` (todas as linhas reais)
     através de `_dpo_row_to_ruler_item()` + `_render_pair_token_sequences()` — exige 0 `se_fores`
     e 0 descartadas sem explicação.
  3. `data/benchmarks/ptpt_minimal_pairs_ruler/ruler.jsonl` (todos os 276 itens imparciais
     Base+AMALIA em `with_sp` e `no_sp` a `max_seq_len=768`) — exige 0 descartadas sem explicação.

Imprime ainda a inspeção manual detalhada de máscara e alinhamento em 5 exemplos concretos:
  - Ex. 1: Chat single-turn (`reverse_kl`, sem SP no aluno vs brief SP no professor, sem reasoning)
  - Ex. 2: Chat multi-turn (`forward_kl`, histórico de 2 turnos, COM `reasoning_content`)
  - Ex. 3: Replay Matemática (`high`, COM `reasoning_content` `to=self`)
  - Ex. 4: Replay Tool-Calling (`user -> assistant+tool_calls -> tool -> assistant`, preservando chamada!)
  - Ex. 5: Régua de pares mínimos (`with_sp` e `no_sp`, prefixo comum `lcp` + continuações)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_cycle3_opcd_prompts import validate_tool_prompt_sequence  # noqa: E402
from muse_utils import MUSE_BRIEF_PTPT_SYSTEM_PROMPT, MUSE_MODEL_ID  # noqa: E402
from score_minimal_pairs_ruler import (  # noqa: E402
    UNBIASED_ORIGIN_MODELS,
    _dpo_row_to_ruler_item,
    _render_pair_token_sequences,
)
from train_muse_opcd import render_opcd_example  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _prompt_row_to_mock_rollout(row: dict[str, Any]) -> dict[str, Any]:
    """Constrói um rollout realista a partir de uma linha de `opcd_480_prompts.jsonl`."""
    kind = row["kind"]
    subkind = row["subkind"]
    if kind == "chat":
        turns = list(row["user_turns"])
        hist: list[dict[str, Any]] = []
        for t in turns[:-1]:
            hist.append({"role": "user", "content": t})
            hist.append({"role": "assistant", "content": "Claro, posso ajudar-te com esse passo de forma simples e direta."})
        hist.append({"role": "user", "content": turns[-1]})
        include_rc = (subkind == "chat_teacher_fwdkl")
        return {
            "task_id": row["task_id"],
            "kind": "chat",
            "subkind": subkind,
            "kl_mode": row["kl_mode"],
            "rollout_source": row["rollout_source"],
            "reasoning_effort": row.get("reasoning_effort", "low"),
            "num_turns": len(turns),
            "student_messages": hist,
            "teacher_messages": [{"role": "system", "content": MUSE_BRIEF_PTPT_SYSTEM_PROMPT}] + hist,
            "response_text": "Podes resolver isso diretamente no portal em poucos minutos, confirmando primeiro os dados principais.",
            "reasoning_content": "Responder de forma concisa em pt-PT AO90." if include_rc else None,
        }
    if subkind == "replay_math":
        pm = list(row["prompt_messages"])
        return {
            "task_id": row["task_id"],
            "kind": "replay",
            "subkind": subkind,
            "kl_mode": row["kl_mode"],
            "rollout_source": "base",
            "reasoning_effort": "high",
            "num_turns": 1,
            "student_messages": pm,
            "teacher_messages": pm,
            "response_text": "Portanto, o valor final é $\\boxed{42}$.",
            "reasoning_content": "Vamos simplificar a equação passo a passo até isolar o resultado final.",
        }
    # replay_tool
    pm = list(row["prompt_messages"])
    tools = row.get("tools") or []
    ends_with_tool = pm[-1].get("role") == "tool"
    if ends_with_tool:
        resp_text = "Segundo os dados devolvidos pela ferramenta, o pedido foi confirmado com sucesso."
        tc = None
    else:
        fn_name = tools[0]["function"]["name"] if tools else "consultar_servico"
        req = (tools[0]["function"].get("parameters", {}).get("required") or []) if tools else []
        args = {k: "valor_exemplo" for k in req}
        resp_text = ""
        tc = [{"id": "call_1", "type": "function", "function": {"name": fn_name, "arguments": args}}]
    return {
        "task_id": row["task_id"],
        "kind": "replay",
        "subkind": subkind,
        "kl_mode": row["kl_mode"],
        "rollout_source": "base",
        "reasoning_effort": "low",
        "num_turns": sum(1 for m in pm if m.get("role") == "user"),
        "student_messages": pm,
        "teacher_messages": pm,
        "response_text": resp_text,
        "reasoning_content": "Preciso de chamar a ferramenta adequada para obter os dados." if tc else "Vou sintetizar o resultado da ferramenta em pt-PT.",
        "tool_calls": tc,
        "tools": tools,
    }


def _inspect_opcd_example(tok: Any, label: str, ex: dict[str, Any]) -> None:
    s_ids = ex["student_ids"]
    t_ids = ex["teacher_ids"]
    s_pos = ex["s_pos"]
    t_pos = ex["t_pos"]
    tgts = ex["target_ids"]
    s_active = [s_ids[p + 1] for p in s_pos]
    t_active = [t_ids[p + 1] for p in t_pos]
    assert s_active == t_active == tgts, f"Desalinhamento em {label}!"

    s_prefix_tail = tok.decode(s_ids[max(0, s_pos[0] - 12) : s_pos[0] + 1], skip_special_tokens=False)
    t_prefix_tail = tok.decode(t_ids[max(0, t_pos[0] - 12) : t_pos[0] + 1], skip_special_tokens=False)
    active_decoded = tok.decode(tgts, skip_special_tokens=False)
    print(f"\n--- [{label}] task_id={ex['task_id']} | kind={ex['kind']} | subkind={ex['subkind']} | kl={ex['kl_mode']} ---")
    print(f"  len(student_ids)={len(s_ids)}, len(teacher_ids)={len(t_ids)}, active_tokens={len(tgts)}, exact_match=True")
    print(f"  student_pred_range=[{s_pos[0]}..{s_pos[-1]}], teacher_pred_range=[{t_pos[0]}..{t_pos[-1]}]")
    print(f"  student masked boundary tail : {s_prefix_tail!r}")
    print(f"  teacher masked boundary tail : {t_prefix_tail!r}")
    print(f"  ACTIVE unmasked target text  : {active_decoded!r}")


def main() -> int:
    print(f"[INFO] A carregar tokenizer REAL em CPU: {MUSE_MODEL_ID}", flush=True)
    tok = AutoTokenizer.from_pretrained(MUSE_MODEL_ID, trust_remote_code=True)
    print(f"[OK] Tokenizer carregado: vocab={len(tok)}, chat_template_len={len(tok.chat_template or '')}", flush=True)

    # 1. OPCD prompts reais (todos)
    opcd_path = ROOT / "data/phase5/cycle3_opcd/opcd_480_prompts.jsonl"
    opcd_prompts = _load_jsonl(opcd_path)
    opcd_rendered: list[dict[str, Any]] = []
    opcd_drops: list[tuple[str, str]] = []
    tool_user_tool_bugs = 0
    for row in opcd_prompts:
        if row["subkind"] == "replay_tool":
            if not validate_tool_prompt_sequence(row["prompt_messages"]):
                tool_user_tool_bugs += 1
        mock = _prompt_row_to_mock_rollout(row)
        ex = render_opcd_example(tok, mock, max_seq_len=3072)
        if ex is None:
            opcd_drops.append((row["task_id"], row["subkind"]))
        else:
            opcd_rendered.append(ex)

    print(
        f"\n[CHECK 1 — OPCD REAL TOKENIZER] total={len(opcd_prompts)} | aligned={len(opcd_rendered)} | "
        f"dropped={len(opcd_drops)} | user->tool_bugs={tool_user_tool_bugs}",
        flush=True,
    )
    if opcd_drops:
        print("  DROPS:", opcd_drops[:10])

    # 2. Pares injetados regenerados (todos)
    inj_path = ROOT / "data/phase5/cycle3_injected_grammar/injected_grammar_pairs.jsonl"
    inj_rows = _load_jsonl(inj_path)
    se_fores_hits = sum(1 for r in inj_rows if r.get("subcategory") in {"se_fores", "se_quiseres", "se_tiveres", "se_puderes"})
    inj_ok = 0
    inj_drops = 0
    for r in inj_rows:
        conv = _dpo_row_to_ruler_item(r)
        it = _render_pair_token_sequences(tok, conv, prompt_mode="with_sp", max_seq_len=768) if conv else None
        if it is None:
            inj_drops += 1
        else:
            inj_ok += 1
    print(
        f"[CHECK 2 — INJECTED PAIRS REAL TOKENIZER] total={len(inj_rows)} | rendered={inj_ok} | "
        f"dropped={inj_drops} | se_*_bugs={se_fores_hits}",
        flush=True,
    )

    # 3. Régua imparcial (Base + AMALIA = 276 itens × 2 modos = 552 pares a max_seq_len=768)
    ruler_path = ROOT / "data/benchmarks/ptpt_minimal_pairs_ruler/ruler.jsonl"
    ruler_unbiased = [r for r in _load_jsonl(ruler_path) if r["origin_model"] in UNBIASED_ORIGIN_MODELS]
    r_ok = 0
    r_drops: list[tuple[str, str]] = []
    sample_ruler_pair: dict[str, dict[str, Any]] = {}
    for r in ruler_unbiased:
        for pm in ("with_sp", "no_sp"):
            it = _render_pair_token_sequences(tok, r, prompt_mode=pm, max_seq_len=768)
            if it is None:
                r_drops.append((r["id"], pm))
            else:
                r_ok += 1
                if pm not in sample_ruler_pair:
                    sample_ruler_pair[pm] = it
    print(
        f"[CHECK 3 — RULER UNBIASED (276×2) REAL TOKENIZER] total={len(ruler_unbiased)*2} | "
        f"rendered={r_ok} | dropped={len(r_drops)}",
        flush=True,
    )
    if r_drops:
        print("  RULER DROPS:", r_drops[:10])

    # 4. Inspeção manual de 5 exemplos concretos (incluindo raciocínio e ferramentas!)
    ex1 = next(e for e in opcd_rendered if e["subkind"] == "chat_student_revkl" and e["num_turns"] == 1)
    ex2 = next(e for e in opcd_rendered if e["subkind"] == "chat_teacher_fwdkl" and e["num_turns"] >= 2)
    ex3 = next(e for e in opcd_rendered if e["subkind"] == "replay_math")
    # Preferir um replay_tool multi-passo com `user -> assistant+tc -> tool -> assistant` E um com emissão `assistant+tc`!
    tool_multi_ids = {
        r["task_id"]
        for r in opcd_prompts
        if r["subkind"] == "replay_tool" and any(m.get("role") == "tool" for m in r["prompt_messages"])
    }
    tool_emit_ids = {
        r["task_id"]
        for r in opcd_prompts
        if r["subkind"] == "replay_tool" and not any(m.get("role") == "tool" for m in r["prompt_messages"])
    }
    ex4a = next(e for e in opcd_rendered if e["task_id"] in tool_emit_ids)
    ex4b = next(e for e in opcd_rendered if e["task_id"] in tool_multi_ids)

    print("\n================ INSPEÇÃO MANUAL DE MÁSCARA E ALINHAMENTO (6 EXEMPLOS) ================")
    _inspect_opcd_example(tok, "EX 1: Chat single-turn revKL (sem reasoning -> máscara de cabeçalho)", ex1)
    _inspect_opcd_example(tok, "EX 2: Chat multi-turn fwdKL (COM reasoning to=self + histórico)", ex2)
    _inspect_opcd_example(tok, "EX 3: Replay Matemática (effort=high, COM reasoning to=self)", ex3)
    _inspect_opcd_example(tok, "EX 4a: Replay Tool-Calling emissão (user -> assistant+tool_calls)", ex4a)
    _inspect_opcd_example(tok, "EX 4b: Replay Tool-Calling síntese (user -> assistant+tc -> tool -> assistant)", ex4b)

    print("\n--- [EX 5: Régua de pares mínimos (with_sp vs no_sp, max_seq_len=768)] ---")
    for pm in ("with_sp", "no_sp"):
        it = sample_ruler_pair[pm]
        lcp = it["lcp"]
        pref_tail = tok.decode(it["correct_ids"][max(0, lcp - 14) : lcp], skip_special_tokens=False)
        c_dec = tok.decode(it["correct_ids"][lcp:], skip_special_tokens=False)
        w_dec = tok.decode(it["wrong_ids"][lcp:], skip_special_tokens=False)
        assert it["correct_ids"][:lcp] == it["wrong_ids"][:lcp]
        print(
            f"  [{pm}] id={it['id']} | lcp={lcp} | n_c={it['n_c_tokens']} | n_w={it['n_w_tokens']} | "
            f"pref_tail={pref_tail!r}\n"
            f"         correct_cont={c_dec!r}\n"
            f"         wrong_cont  ={w_dec!r}"
        )

    assert len(opcd_drops) == 0, f"Houve {len(opcd_drops)} drops em OPCD!"
    assert tool_user_tool_bugs == 0, f"Houve {tool_user_tool_bugs} bugs user->tool!"
    assert se_fores_hits == 0, f"Houve {se_fores_hits} linhas se_* em injected_grammar_pairs!"
    assert inj_drops == 0, f"Houve {inj_drops} drops em injected_grammar_pairs!"
    assert len(r_drops) == 0, f"Houve {len(r_drops)} drops na régua!"
    print("\n[SUCESSO TOTAL] Teste 11 com tokenizer REAL do Muse 100% VERDE (0 drops, 0 bugs).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
