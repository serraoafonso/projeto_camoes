#!/usr/bin/env python3
"""Gerador de rollouts on-policy do Ciclo 3 (Proposta 3 — OPCD e Teste do Professor Breve).

Suporta 4 modos limpos e reproduzíveis sobre um endpoint OpenAI-compatible (`vllm serve`):
  1. `brief_teacher_40` (Passo 3, sobre `merged_6a` em vLLM):
     Gera respostas multi-turno para os 40 prompts de `brief_teacher_40_prompts.jsonl` com
     `DEFAULT_PT_PT_SYSTEM_PROMPT` vs `MUSE_BRIEF_PTPT_SYSTEM_PROMPT`, mede a redução mediana
     de palavras (critério >= 25%) e produz um pacote estritamente cego (`blind_pairs.json` +
     chave separada) para julgamento paralelo no Mac pelo Neon High.
  2. `chat_6a` (Passo 3, sobre `merged_6a` ainda quente em vLLM, após aprovação do professor breve):
     Gera os rollouts `kind == "chat"` a partir da **6A**:
       - 50% `chat_student_revkl` (`kl_mode="reverse_kl"`): gerados pela 6A **sem system prompt**
         (com turnos anteriores multi-turno gerados pela própria 6A!).
       - 50% `chat_teacher_fwdkl` (`kl_mode="forward_kl"`): gerados pela 6A **com `MUSE_BRIEF_PTPT_SYSTEM_PROMPT`**
         (ensina o aluno a parar mais cedo / ser mais conciso!).
     Filtra e descarta qualquer rollout com `finish_reason == "length"`, loop degenerado ou marcas
     nos detetores (`core` pt-BR, pré-AO90, scripts estrangeiros), registando contagens exatas.
  3. `replay_base` (Passo 4, sobre `Muse Base` em vLLM):
     Gera os rollouts `kind == "replay"` (`replay_math` a `effort=high, max_tokens=4096` +
     `replay_tool` a `effort=low, max_tokens=1024` com `tools`), filtrando cortes, loops,
     erros de parse de ferramentas e marcas pt-BR/pré-AO90.
  4. `combine` (0 GPU):
     Junta `chat_6a` + `replay_base` em `opcd_train.jsonl` (~480 exemplos finais), validando
     esquema estrito (`kind`, `kl_mode`, `student_messages`, `teacher_messages`), `>= 40%`
     multi-turno no chat e `0` sequências `user -> tool`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_cycle3_opcd_prompts import validate_tool_prompt_sequence  # noqa: E402
from camoes.detector import analyze_pre_ao90, analyze_text  # noqa: E402
from camoes.detector.ptpt_purity import check_ptpt_purity  # noqa: E402
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT  # noqa: E402
from camoes.eval.stats import is_degenerate_loop, is_truncated_turn  # noqa: E402
from eval_qwen4_vllm import Qwen4OpenAIClient  # noqa: E402
from muse_utils import MUSE_BRIEF_PTPT_SYSTEM_PROMPT, MUSE_MODEL_ID  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _inspect_chat_turn(text: str, finish_reason: str | None, *, allow_detector_marks: bool) -> tuple[bool, str, list[str]]:
    """Valida um turno de chat OPCD.

    - Descarta SEMPRE cortes (`length`), texto vazio/curto, loops e truncagens.
    - Para `forward_kl` (`allow_detector_marks=False`), descarta também marcas dos detetores.
    - Para `reverse_kl` (`allow_detector_marks=True`), MANTÉM respostas com marcas pt-BR/pré-AO90
      (são exatamente os casos onde o professor corrige o aluno!), devolvendo a lista de marcas
      para o treino aplicar `sft_alpha=0` nessas linhas.
    """
    if finish_reason == "length":
        return False, "finish_length", []
    s = (text or "").strip()
    if len(s) < 20:
        return False, "too_short_or_empty", []
    if is_degenerate_loop(s):
        return False, "degenerate_loop", []
    if is_truncated_turn(s):
        return False, "truncated_text", []

    marks: list[str] = []
    if analyze_text(s, rule_scope="core").matches:
        marks.append("ptbr_core_mark")
    if analyze_pre_ao90(s).matches:
        marks.append("pre_ao90_mark")
    pur = check_ptpt_purity(s, rule_scope="core", check_oov=False, allow_foreign_scripts=False)
    if not pur.is_pure:
        marks.append(f"purity:{pur.reasons[0] if pur.reasons else 'impure'}")

    if marks and not allow_detector_marks:
        return False, marks[0], marks
    return True, "ok", marks


def _select_stratified_chat(rows: list[dict[str, Any]], target: int, *, seed: int) -> list[dict[str, Any]]:
    """Seleção com semente estratificada por `(num_turns >= 2, source)` (evita enviesamento por `task_id`)."""
    if target <= 0 or len(rows) <= target:
        out = list(rows)
        random.Random(seed).shuffle(out)
        return out

    rng = random.Random(seed)
    mt_rows = [r for r in rows if int(r.get("num_turns", 1)) >= 2]
    st_rows = [r for r in rows if int(r.get("num_turns", 1)) < 2]

    def _pick_balanced_by_source(bucket: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        if k <= 0 or not bucket:
            return []
        if len(bucket) <= k:
            res = list(bucket)
            rng.shuffle(res)
            return res
        by_src: dict[str, list[dict[str, Any]]] = {}
        for r in bucket:
            by_src.setdefault(str(r.get("source", "unknown")), []).append(r)
        for v in by_src.values():
            rng.shuffle(v)
        srcs = sorted(by_src.keys())
        rng.shuffle(srcs)
        picked: list[dict[str, Any]] = []
        while len(picked) < k and srcs:
            next_srcs: list[str] = []
            for s in srcs:
                if len(picked) >= k:
                    break
                if by_src[s]:
                    picked.append(by_src[s].pop())
                if by_src[s]:
                    next_srcs.append(s)
            srcs = next_srcs
        return picked

    # Preservar a proporção multi-turno real do pool (garantindo >= 50% quando disponível)
    natural_mt = len(mt_rows) / max(1, len(rows))
    mt_target = min(len(mt_rows), int(round(target * max(0.50, natural_mt))))
    st_target = min(len(st_rows), target - mt_target)
    if mt_target + st_target < target:
        mt_target = min(len(mt_rows), target - st_target)
    sel = _pick_balanced_by_source(mt_rows, mt_target) + _pick_balanced_by_source(st_rows, st_target)
    rng.shuffle(sel)
    return sel


def _result_or_error(fut: Any) -> tuple[dict[str, Any] | None, str]:
    """Um pedido que falha conta como descarte e não deita fora os restantes rollouts."""
    try:
        return fut.result()
    except Exception as exc:
        print(f"  [WARN] Pedido falhou: {str(exc)[:300]}", flush=True)
        return None, f"request_error:{type(exc).__name__}"


def _check_replay_clean(
    text: str,
    tool_calls: list[dict[str, Any]],
    finish_reason: str | None,
    *,
    is_tool: bool,
) -> tuple[bool, str]:
    if finish_reason == "length":
        return False, "finish_length"
    s = (text or "").strip()
    if is_tool:
        if not s and not tool_calls:
            return False, "empty_tool_reply"
        for tc in tool_calls:
            fn = tc.get("function") or {}
            if not fn.get("name") or not isinstance(fn.get("arguments"), dict):
                return False, "invalid_tool_call_args"
    else:
        if len(s) < 10:
            return False, "empty_math_reply"
    if s and is_degenerate_loop(s):
        return False, "degenerate_loop"
    if s and analyze_text(s, rule_scope="core").matches:
        return False, "ptbr_core_mark"
    if s and analyze_pre_ao90(s).matches:
        return False, "pre_ao90_mark"
    return True, "ok"


def _tool_records_to_dicts(tool_calls: list[Any]) -> tuple[list[dict[str, Any]], bool]:
    out: list[dict[str, Any]] = []
    for idx, tc in enumerate(tool_calls):
        if getattr(tc, "parse_error", None):
            return [], False
        out.append(
            {
                "id": f"call_{idx + 1}",
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": dict(tc.arguments),
                },
            }
        )
    return out, True


def run_brief_teacher_40(args: argparse.Namespace) -> int:
    prompts = _load_jsonl(args.prompts)
    if args.limit is not None:
        prompts = prompts[: args.limit]
    rng = random.Random(args.seed)

    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        std_client = Qwen4OpenAIClient(
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            system_prompt=DEFAULT_PT_PT_SYSTEM_PROMPT,
            reasoning_effort="off",
            max_tokens=args.chat_max_tokens,
            temperature=0.0,
            model_family=args.model_family,
            seed=args.seed,
        )
        brief_client = Qwen4OpenAIClient(
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            system_prompt=MUSE_BRIEF_PTPT_SYSTEM_PROMPT,
            reasoning_effort="off",
            max_tokens=args.chat_max_tokens,
            temperature=0.0,
            model_family=args.model_family,
            seed=args.seed,
        )
        user_turns = list(item["user_turns"])
        std_turns, std_fr = [], []
        brief_turns, brief_fr = [], []

        std_msgs: list[dict[str, Any]] = [{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}]
        brief_msgs: list[dict[str, Any]] = [{"role": "system", "content": MUSE_BRIEF_PTPT_SYSTEM_PROMPT}]
        for u in user_turns:
            std_msgs.append({"role": "user", "content": u})
            r_std = std_client.chat(std_msgs, max_tokens=args.chat_max_tokens)
            std_turns.append(r_std.content)
            std_fr.append(r_std.finish_reason)
            std_msgs.append({"role": "assistant", "content": r_std.content})

            brief_msgs.append({"role": "user", "content": u})
            r_br = brief_client.chat(brief_msgs, max_tokens=args.chat_max_tokens)
            brief_turns.append(r_br.content)
            brief_fr.append(r_br.finish_reason)
            brief_msgs.append({"role": "assistant", "content": r_br.content})

        return {
            "id": item["id"],
            "domain": item.get("domain", ""),
            "user_turns": user_turns,
            "standard_turns": std_turns,
            "standard_finish_reasons": std_fr,
            "brief_turns": brief_turns,
            "brief_finish_reasons": brief_fr,
            "standard_words": sum(len(t.split()) for t in std_turns),
            "brief_words": sum(len(t.split()) for t in brief_turns),
        }

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futs = [ex.submit(_run_one, it) for it in prompts]
        for fut in as_completed(futs):
            rows.append(fut.result())
    rows.sort(key=lambda r: r["id"])

    std_med = statistics.median(r["standard_words"] for r in rows) if rows else 0
    br_med = statistics.median(r["brief_words"] for r in rows) if rows else 0
    red_pct = (100.0 * (std_med - br_med) / std_med) if std_med > 0 else 0.0

    # Montar pacote estritamente cego (50/50 A/B equilibrado) + chave fora da pasta cega
    n = len(rows)
    flips = [i < n // 2 for i in range(n)]
    rng.shuffle(flips)
    blind_pairs: list[dict[str, Any]] = []
    answer_key: list[dict[str, Any]] = []
    for idx, (r, brief_is_a) in enumerate(zip(rows, flips, strict=True), start=1):
        pid = f"bt_{idx:02d}"
        blind_pairs.append(
            {
                "pair_id": pid,
                "user_turns": r["user_turns"],
                "turns_a": r["brief_turns"] if brief_is_a else r["standard_turns"],
                "turns_b": r["standard_turns"] if brief_is_a else r["brief_turns"],
            }
        )
        answer_key.append(
            {
                "pair_id": pid,
                "origin_id": r["id"],
                "side_a": "brief_sp" if brief_is_a else "standard_sp",
                "side_b": "standard_sp" if brief_is_a else "brief_sp",
            }
        )

    out_dir = args.output.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(args.output, rows)
    blind_dir = out_dir / "blind_package"
    blind_dir.mkdir(parents=True, exist_ok=True)
    (blind_dir / "blind_pairs.json").write_text(json.dumps(blind_pairs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rubric_text = (
        "# Rubrica Cega — Avaliação do Professor Breve (40 pares A/B)\n\n"
        "Para cada par (`pair_id`), compara a conversa A e a conversa B produzidas pelo mesmo modelo com instruções distintas.\n"
        "Avalia **Qualidade Global** (utilidade, completude, correção factual, clareza e naturalidade em pt-PT AO90) e **Pureza pt-PT**.\n"
        "Devolve um veredicto por par (`A`, `B` ou `TIE`) em JSON/CSV sem consultar qualquer ficheiro fora desta pasta.\n"
    )
    (blind_dir / "RUBRICA_CEGA.md").write_text(rubric_text, encoding="utf-8")
    (out_dir / "brief_teacher_answer_key.json").write_text(
        json.dumps(answer_key, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary = {
        "n_prompts": len(rows),
        "standard_median_words": std_med,
        "brief_median_words": br_med,
        "median_word_reduction_pct": round(red_pct, 2),
        "length_criterion_ge_25pct_passed": red_pct >= 25.0,
        "standard_finish_length": sum(fr == "length" for r in rows for fr in r["standard_finish_reasons"]),
        "brief_finish_length": sum(fr == "length" for r in rows for fr in r["brief_finish_reasons"]),
        "blind_pairs_path": str(blind_dir / "blind_pairs.json"),
        "answer_key_path": str(out_dir / "brief_teacher_answer_key.json"),
    }
    (out_dir / "brief_teacher_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


def run_chat_6a(args: argparse.Namespace) -> int:
    prompts = [r for r in _load_jsonl(args.prompts) if r.get("kind") == "chat"]
    if args.limit is not None:
        prompts = prompts[: args.limit]

    t0 = time.perf_counter()
    discard_reasons: Counter[str] = Counter()
    kept_rev: list[dict[str, Any]] = []
    kept_fwd: list[dict[str, Any]] = []

    def _gen_one(item: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        subkind = str(item["subkind"])
        kl_mode = str(item["kl_mode"])
        rollout_source = str(item["rollout_source"])
        use_brief_sp = rollout_source == "teacher_6a_brief"
        client = Qwen4OpenAIClient(
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            system_prompt=MUSE_BRIEF_PTPT_SYSTEM_PROMPT if use_brief_sp else None,
            reasoning_effort="off",
            max_tokens=args.chat_max_tokens,
            temperature=args.chat_temperature,
            model_family=args.model_family,
            seed=args.seed,
        )
        user_turns = list(item["user_turns"])
        gen_msgs: list[dict[str, Any]] = (
            [{"role": "system", "content": MUSE_BRIEF_PTPT_SYSTEM_PROMPT}] if use_brief_sp else []
        )
        shared_history: list[dict[str, Any]] = []
        last_resp = None
        all_marks: list[str] = []
        allow_marks = (kl_mode == "reverse_kl")

        for t_idx, u in enumerate(user_turns):
            gen_msgs.append({"role": "user", "content": u})
            resp = client.chat(gen_msgs, max_tokens=args.chat_max_tokens)
            ok, reason, marks = _inspect_chat_turn(
                resp.content, resp.finish_reason, allow_detector_marks=allow_marks
            )
            if not ok:
                return None, f"t{t_idx + 1}:{reason}"
            if marks:
                all_marks.extend(marks)
            if t_idx < len(user_turns) - 1:
                # Turnos anteriores gerados pelo próprio modelo entram no histórico partilhado!
                shared_history.append({"role": "user", "content": u})
                shared_history.append({"role": "assistant", "content": resp.content})
                gen_msgs.append({"role": "assistant", "content": resp.content})
            else:
                shared_history.append({"role": "user", "content": u})
                last_resp = resp

        assert last_resp is not None
        has_marks = bool(all_marks)
        student_messages = [dict(m) for m in shared_history]
        teacher_messages = [{"role": "system", "content": MUSE_BRIEF_PTPT_SYSTEM_PROMPT}] + [dict(m) for m in shared_history]
        rec: dict[str, Any] = {
            "task_id": item["task_id"],
            "origin_task_id": item.get("origin_task_id", ""),
            "kind": "chat",
            "subkind": subkind,
            "kl_mode": kl_mode,
            "rollout_source": rollout_source,
            "teacher_adapter": "teacher",
            "reasoning_effort": "low",
            "num_turns": len(user_turns),
            "has_detector_marks": has_marks,
            "detector_marks": sorted(set(all_marks)),
            "sft_alpha_override": 0.0 if has_marks else None,
            "student_messages": student_messages,
            "teacher_messages": teacher_messages,
            "response_text": last_resp.content.strip(),
            "reasoning_content": last_resp.reasoning_content,
            "finish_reason": last_resp.finish_reason,
            "source": item.get("source", "unknown"),
            "license": item.get("license", "unknown"),
        }
        return rec, "ok"

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futs = [ex.submit(_gen_one, it) for it in prompts]
        for fut in as_completed(futs):
            rec, status = _result_or_error(fut)
            if rec is None:
                discard_reasons[status] += 1
            elif rec["kl_mode"] == "reverse_kl":
                kept_rev.append(rec)
            else:
                kept_fwd.append(rec)

    sel_rev = _select_stratified_chat(kept_rev, args.target_student_chat, seed=args.seed)
    sel_fwd = _select_stratified_chat(kept_fwd, args.target_teacher_chat, seed=args.seed + 1)
    kept = sel_rev + sel_fwd
    _write_jsonl(args.output, kept)

    n_mt = sum(1 for r in kept if r["num_turns"] >= 2)
    n_rev_marked = sum(1 for r in sel_rev if r.get("has_detector_marks"))
    mark_counter: Counter[str] = Counter(m for r in sel_rev for m in r.get("detector_marks", []))
    summary = {
        "mode": "chat_6a",
        "prompts_attempted": len(prompts),
        "kept_total": len(kept),
        "kept_reverse_kl_student": len(sel_rev),
        "kept_reverse_kl_with_marks_sft0": n_rev_marked,
        "kept_reverse_kl_mark_breakdown": dict(mark_counter.most_common()),
        "kept_forward_kl_teacher": len(sel_fwd),
        "kept_multiturn_count": n_mt,
        "kept_multiturn_pct": round(100.0 * n_mt / max(1, len(kept)), 1),
        "kept_by_source": dict(Counter(r.get("source", "unknown") for r in kept).most_common()),
        "discarded_total": sum(discard_reasons.values()),
        "discard_reasons": dict(discard_reasons.most_common()),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    summary_path = args.output.with_name(args.output.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


def run_replay_base(args: argparse.Namespace) -> int:
    prompts = [r for r in _load_jsonl(args.prompts) if r.get("kind") == "replay"]
    if args.limit is not None:
        prompts = prompts[: args.limit]

    t0 = time.perf_counter()
    discard_reasons: Counter[str] = Counter()
    kept_math: list[dict[str, Any]] = []
    kept_tool: list[dict[str, Any]] = []

    def _gen_one(item: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        is_tool = item["subkind"] == "replay_tool"
        prompt_msgs = list(item["prompt_messages"])
        if is_tool and not validate_tool_prompt_sequence(prompt_msgs):
            return None, "invalid_tool_prompt_seq"
        effort = "low" if is_tool else "high"
        max_tok = args.tool_max_tokens if is_tool else args.math_max_tokens
        temp = 0.0 if is_tool else 1.0
        client = Qwen4OpenAIClient(
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            reasoning_effort="off" if is_tool else effort,
            max_tokens=max_tok,
            temperature=temp,
            model_family=args.model_family,
            seed=args.seed,
        )
        resp = client.chat(
            prompt_msgs,
            max_tokens=max_tok,
            tools=item.get("tools") if is_tool else None,
            tool_choice="auto" if (is_tool and item.get("tools")) else None,
        )
        tc_dicts, tc_ok = _tool_records_to_dicts(resp.tool_calls)
        if not tc_ok:
            return None, "tool_call_parse_error"
        ok, reason = _check_replay_clean(resp.content, tc_dicts, resp.finish_reason, is_tool=is_tool)
        if not ok:
            return None, f"{item['subkind']}:{reason}"
        rec: dict[str, Any] = {
            "task_id": item["task_id"],
            "origin_task_id": item.get("origin_task_id", ""),
            "kind": "replay",
            "subkind": item["subkind"],
            "kl_mode": "reverse_kl",
            "rollout_source": "base",
            "teacher_adapter": "base",
            "reasoning_effort": effort,
            "num_turns": sum(1 for m in prompt_msgs if m.get("role") == "user"),
            "student_messages": prompt_msgs,
            "teacher_messages": prompt_msgs,
            "response_text": resp.content.strip(),
            "reasoning_content": resp.reasoning_content,
            "tool_calls": tc_dicts or None,
            "tools": item.get("tools"),
            "finish_reason": resp.finish_reason,
            "source": item.get("source", "unknown"),
            "license": item.get("license", "unknown"),
        }
        return rec, "ok"

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futs = [ex.submit(_gen_one, it) for it in prompts]
        for fut in as_completed(futs):
            rec, status = _result_or_error(fut)
            if rec is None:
                discard_reasons[status] += 1
            elif rec["subkind"] == "replay_tool":
                kept_tool.append(rec)
            else:
                kept_math.append(rec)

    kept_math.sort(key=lambda r: r["task_id"])
    kept_tool.sort(key=lambda r: r["task_id"])
    sel_math = kept_math[: args.target_math]
    sel_tool = kept_tool[: args.target_tool]
    kept = sel_math + sel_tool
    _write_jsonl(args.output, kept)

    summary = {
        "mode": "replay_base",
        "prompts_attempted": len(prompts),
        "kept_total": len(kept),
        "kept_math": len(sel_math),
        "kept_tool": len(sel_tool),
        "discarded_total": sum(discard_reasons.values()),
        "discard_reasons": dict(discard_reasons.most_common()),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    summary_path = args.output.with_name(args.output.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


def run_combine(args: argparse.Namespace) -> int:
    chat_rows = _load_jsonl(args.chat_rollouts)
    replay_rows = _load_jsonl(args.replay_rollouts)
    combined = chat_rows + replay_rows
    rng = random.Random(args.seed)
    rng.shuffle(combined)

    for r in combined:
        if r.get("kind") not in {"chat", "replay"}:
            raise ValueError(f"Registo sem `kind` válido: {r.get('task_id')}")
        if r.get("kl_mode") not in {"reverse_kl", "forward_kl", "jsd"}:
            raise ValueError(f"Registo sem `kl_mode` válido: {r.get('task_id')}")
        if not r.get("student_messages") or not r.get("teacher_messages"):
            raise ValueError(f"Registo sem student_messages/teacher_messages: {r.get('task_id')}")
        if r.get("subkind") == "replay_tool":
            if not validate_tool_prompt_sequence(r["student_messages"]):
                raise ValueError(f"Sequência user->tool inválida em {r.get('task_id')}")

    n_chat = len(chat_rows)
    n_mt = sum(1 for r in chat_rows if int(r.get("num_turns", 1)) >= 2)
    mt_pct = round(100.0 * n_mt / max(1, n_chat), 1)
    if n_chat < args.min_chat:
        raise ValueError(
            f"Combine abortado: apenas {n_chat} exemplos de chat (< mínimo obrigatório {args.min_chat})."
        )
    if mt_pct < args.min_multiturn_pct:
        raise ValueError(
            f"Combine abortado: apenas {mt_pct:.1f}% multi-turno no chat (< mínimo obrigatório {args.min_multiturn_pct:.1f}%)."
        )

    _write_jsonl(args.output, combined)
    n_sft0 = sum(1 for r in combined if r.get("sft_alpha_override") == 0.0 or r.get("has_detector_marks"))
    manifest = {
        "total_examples": len(combined),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "by_kind": dict(Counter(r["kind"] for r in combined)),
        "by_subkind": dict(Counter(r.get("subkind", "?") for r in combined)),
        "by_kl_mode": dict(Counter(r["kl_mode"] for r in combined)),
        "by_rollout_source": dict(Counter(r.get("rollout_source", "?") for r in combined)),
        "chat_multiturn_count": n_mt,
        "chat_multiturn_pct": mt_pct,
        "sft_alpha_zero_count": n_sft0,
        "by_license": dict(Counter(r.get("license", "unknown") for r in combined)),
        "by_source": dict(Counter(r.get("source", "unknown") for r in combined)),
    }
    manifest_path = args.output.with_name(args.output.stem + "_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["brief_teacher_40", "chat_6a", "replay_base", "combine"], required=True)
    ap.add_argument("--prompts", type=Path, default=ROOT / "data/phase5/cycle3_opcd/opcd_480_prompts.jsonl")
    ap.add_argument("--chat-rollouts", type=Path, default=None)
    ap.add_argument("--replay-rollouts", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default=os.environ.get("OPENROUTER_API_KEY") or "EMPTY")
    ap.add_argument("--model", default=MUSE_MODEL_ID)
    ap.add_argument("--model-family", choices=["muse_glimmer", "qwen4", "generic"], default="muse_glimmer")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--chat-max-tokens", type=int, default=2048)
    ap.add_argument("--math-max-tokens", type=int, default=4096)
    ap.add_argument("--tool-max-tokens", type=int, default=1024)
    ap.add_argument("--chat-temperature", type=float, default=0.3)
    ap.add_argument("--target-student-chat", type=int, default=204)
    ap.add_argument("--target-teacher-chat", type=int, default=204)
    ap.add_argument("--target-math", type=int, default=36)
    ap.add_argument("--target-tool", type=int, default=36)
    ap.add_argument("--min-chat", type=int, default=350, help="Mínimo obrigatório de exemplos chat no `combine`.")
    ap.add_argument("--min-multiturn-pct", type=float, default=40.0, help="Mínimo obrigatório (%%) de chat multi-turno no `combine`.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.mode == "brief_teacher_40":
        return run_brief_teacher_40(args)
    if args.mode == "chat_6a":
        return run_chat_6a(args)
    if args.mode == "replay_base":
        return run_replay_base(args)
    return run_combine(args)


if __name__ == "__main__":
    raise SystemExit(main())
