#!/usr/bin/env python3
"""Gera dados *on-policy* SFT (OPCD leve + Replay Técnico) e **DPO de Edição Mínima** para `Muse-Glimmer-1.5-30B`.

Diferenças-chave face à Fase 4 (Qwen4):
1. **DPO de Edição Mínima *On-Policy* (`mine_minimal_edit`):**
   - O `Muse-Glimmer-1.5-30B` responde ao prompt na sua distribuição natural (sem system prompt,
     `reasoning_effort="low"`, `temperature=0.30`).
   - `collect_flags()` assinala todas as falhas concretas (pt-BR, pré-AO90, espanholismos, inglês,
     género e dicas lexicais/contextuais da `v0.3.0`).
   - O próprio `Muse-Glimmer-1.5-30B` (`reasoning_effort="medium"`, `temperature=0.15`) reescreve
     com **EDIÇÃO MÍNIMA** via `build_rewrite_messages()`.
   - `validate_minimal_edit()` só aceita o par se `flags_after == 0`, `similarity >= 0.90`,
     `abs(length_ratio - 1.0) <= 0.08`, estrutura Markdown preservada, `0` novos OOV e `0` CJK.
   - Guarda `changed_words` no JSONL para auditoria humana transparente!
2. **SFT OPCD Leve + Replay Técnico Regra 2:**
   - Respostas PT-PT geradas com `MUSE_OPCD_TEACHER_PROMPT` (Best-of-3 filtrado por
     `check_ptpt_purity` + `collect_flags == []`), gravadas sem system prompt (`train_system_prompt=""`).
   - Replay técnico nativo: *tool-calling* (`--tool-call-parser muse_glimmer`), Matemática
     (`OpenR1-Math-220k`, `effort="high"`, `reasoning_content` preservado e resposta verificada) e SWE.
3. **100% resumível** (grava cada linha de imediato e salta `task_id` já concluídos).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from camoes.clients.llm import split_thinking  # noqa: E402
from camoes.data.minimal_edit_dpo import (  # noqa: E402
    build_direct_rewrite_critic_messages,
    build_llm_critic_messages,
    build_rewrite_messages,
    changed_words,
    check_integral_ptpt_variety,
    collect_flags,
    is_mostly_english,
    parse_llm_critic_response,
    validate_critic_minimal_edit,
    validate_minimal_edit,
)
from camoes.detector.ptpt_purity import check_ptpt_purity  # noqa: E402
from camoes.eval.extractors import extract_math_answer, math_answers_equivalent  # noqa: E402
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT  # noqa: E402
from camoes.eval.stats import is_degenerate_loop, is_truncated_turn  # noqa: E402
from muse_utils import MUSE_MODEL_ID, normalize_muse_effort  # noqa: E402

_BEST_OF_TEMPS: tuple[float, ...] = (0.30, 0.48, 0.65)


def _normalize_math_pt(ans: str | None) -> str:
    if not ans:
        return ""
    s = ans.strip().replace("{,}", ".")
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)
    s = re.sub(r"\s*\\text\{[^}]*\}\s*$", "", s)
    s = s.replace("\\dfrac", "\\frac")
    return s.strip()


def _check_math_match(response_text: str, reference: str) -> bool:
    pred = extract_math_answer(response_text)
    if not pred:
        return False
    if math_answers_equivalent(pred, reference):
        return True
    return math_answers_equivalent(_normalize_math_pt(pred), _normalize_math_pt(reference))


def _is_muse_ptpt_pure(
    text: str,
    finish_reason: str | None,
    *,
    prompt_text: str = "",
    check_oov: bool = True,
    max_oov: int = 0,
    rule_scope: str = "core",
    include_extra_hints: bool = False,
    check_integral_variety: bool = True,
) -> tuple[bool, dict[str, Any]]:
    if not text or len(text.strip()) < 20:
        return False, {"reason": "empty_or_short"}
    if finish_reason == "length":
        return False, {"reason": "finish_length"}
    if is_degenerate_loop(text):
        return False, {"reason": "loop"}
    if is_truncated_turn(text):
        return False, {"reason": "truncated"}
    flags = collect_flags(
        text,
        prompt_text=prompt_text,
        rule_scope=rule_scope,
        include_extra_hints=include_extra_hints,
    )
    if flags:
        return False, {"reason": f"flag_{flags[0].kind}", "flags": len(flags)}
    if check_integral_variety:
        ok_var, var_markers = check_integral_ptpt_variety(text, prompt_text=prompt_text)
        if not ok_var:
            return False, {"reason": f"integral_ptbr_{var_markers[0]}", "markers": var_markers}
    rep = check_ptpt_purity(
        text,
        prompt_text=prompt_text,
        rule_scope=rule_scope,
        check_oov=check_oov,
        max_oov=max_oov,
    )
    if not rep.is_pure:
        primary = rep.reasons[0].split(":")[0] if rep.reasons else "impure"
        return False, {"reason": primary, "reasons": rep.reasons}
    return True, {"oov_count": len(rep.oov_words)}


class MuseVLLMGenerator:
    def __init__(
        self,
        base_url: str,
        model: str = MUSE_MODEL_ID,
        api_key: str = "EMPTY",
        timeout: float = 180.0,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.max_retries = max_retries
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: str = "low",
        temperature: float = 0.30,
        max_tokens: int = 950,
        top_p: float = 0.95,
        top_k: int = 40,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> dict[str, Any]:
        eff = normalize_muse_effort(reasoning_effort)
        extra: dict[str, Any] = {"chat_template_kwargs": {"reasoning_effort": eff}}
        if temperature > 0.0 and top_k > 0:
            extra["top_k"] = top_k

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "extra_body": extra,
        }
        if temperature > 0.0:
            payload["top_p"] = float(top_p)
        if tools:
            payload["tools"] = tools
            if tool_choice:
                payload["tool_choice"] = tool_choice

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                comp = self._client.chat.completions.create(**payload)
                choice = comp.choices[0]
                msg = choice.message
                raw_content = msg.content or ""
                visible, inline_r = split_thinking(raw_content)
                ext_r = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
                reasoning = (ext_r or inline_r or "").strip()

                tool_calls_out: list[dict[str, Any]] = []
                if getattr(msg, "tool_calls", None):
                    for idx, tc in enumerate(msg.tool_calls):
                        raw_args = tc.function.arguments or "{}"
                        try:
                            args_dict = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                            if not isinstance(args_dict, dict):
                                args_dict = {"_value": args_dict}
                        except Exception:
                            args_dict = {}
                        tool_calls_out.append(
                            {
                                "id": getattr(tc, "id", None) or f"call_{idx}",
                                "type": "function",
                                "function": {"name": tc.function.name, "arguments": args_dict},
                            }
                        )
                return {
                    "content": visible.strip(),
                    "reasoning_content": reasoning,
                    "tool_calls": tool_calls_out,
                    "finish_reason": choice.finish_reason,
                }
            except Exception as exc:
                last_err = exc
                time.sleep(min(2.0 * (attempt + 1), 6.0))
        raise RuntimeError(f"Muse vLLM call failed: {last_err}") from last_err


def _resolve_eval_system_prompt(item: dict[str, Any], eval_sys_prompt_ratio: float | None) -> bool:
    """Decide deterministicamente se o par usa `DEFAULT_PT_PT_SYSTEM_PROMPT`."""
    if eval_sys_prompt_ratio is None:
        return bool(item.get("use_eval_system_prompt", False))
    if eval_sys_prompt_ratio <= 0.0:
        return False
    if eval_sys_prompt_ratio >= 1.0:
        return True
    # Hash determinístico por task_id para reprodutibilidade exata mesmo com retoma/concorrência
    import hashlib

    h = int(hashlib.sha256(str(item.get("task_id", "")).encode("utf-8")).hexdigest()[:8], 16)
    return (h / 0xFFFFFFFF) < eval_sys_prompt_ratio


def _try_edit_turn(
    gen: MuseVLLMGenerator,
    *,
    item: dict[str, Any],
    target_prompt: list[dict[str, Any]],
    user_turns_so_far: list[str],
    rej_text: str,
    full_prompt_txt: str,
    used_eval_sys: bool,
    turn_index: int,
    dpo_mode: str,
    rewrite_effort: str,
    critic_effort: str,
    rule_scope: str,
    include_extra_hints: bool,
) -> tuple[dict[str, Any] | None, str]:
    """Tenta construir um par DPO de edição mínima (`llm_critic_rewrite`, `llm_critic` ou `rules_core`)."""
    if dpo_mode == "llm_critic_rewrite":
        last_reason = "critic_rw_unknown"
        for temp in (0.10, 0.20):
            critic_msgs = build_direct_rewrite_critic_messages(user_turns_so_far, rej_text)
            rw = gen.complete(
                critic_msgs,
                reasoning_effort=critic_effort,
                temperature=temp,
                max_tokens=min(4096, max(2200, int(len(rej_text) * 0.85) + 1200)),
            )
            raw_out = (rw.get("content") or "").strip()
            if not raw_out or rw["finish_reason"] == "length":
                last_reason = "critic_rw_empty_or_length"
                continue
            if is_truncated_turn(raw_out) or is_degenerate_loop(raw_out):
                last_reason = "critic_rw_trunc_or_loop"
                continue
            chosen, rep = validate_critic_minimal_edit(
                rej_text,
                raw_out,
                prompt_text=full_prompt_txt,
                min_similarity=0.84,
                max_length_delta=0.10,
                rule_scope=rule_scope,
            )
            if chosen == rej_text:
                return None, "critic_rw_clean"
            if rep.accepted:
                c_words = changed_words(rej_text, chosen)
                return {
                    "task_id": item["task_id"],
                    "domain": item.get("domain", ""),
                    "source": item.get("source", ""),
                    "license": item.get("license", ""),
                    "dpo_mode": "llm_critic_rewrite",
                    "turn_index": turn_index,
                    "used_eval_system_prompt": used_eval_sys,
                    "messages_prompt": target_prompt,
                    "chosen": chosen,
                    "rejected": rej_text,
                    "reason": f"llm_critic_rewrite:edits_{len(c_words)}",
                    "minimal_edit_report": rep.to_dict(),
                    "changed_words": c_words,
                }, "ok_llm_critic_rewrite"
            last_reason = rep.reasons[0] if rep.reasons else "critic_rw_rejected"
        return None, f"dpo_critic_rw_rejected_{last_reason}"

    if dpo_mode == "llm_critic":
        last_reason = "critic_unknown"
        for temp in (0.15, 0.25):
            critic_msgs = build_llm_critic_messages(user_turns_so_far, rej_text)
            rw = gen.complete(
                critic_msgs,
                reasoning_effort=critic_effort,
                temperature=temp,
                max_tokens=min(4096, max(2400, int(len(rej_text) * 0.65) + 1800)),
            )
            if not rw["content"] or rw["finish_reason"] == "length":
                last_reason = "critic_empty_or_length"
                continue
            parsed = parse_llm_critic_response(rw["content"])
            if not parsed:
                last_reason = "critic_bad_json"
                continue
            if parsed["status"] == "clean" or not parsed["issues"]:
                return None, "critic_clean"
            rewritten = parsed.get("rewritten")
            if not rewritten:
                last_reason = "critic_missing_rewritten"
                continue
            if is_truncated_turn(rewritten) or is_degenerate_loop(rewritten):
                last_reason = "critic_trunc_or_loop"
                continue
            chosen, rep = validate_critic_minimal_edit(
                rej_text,
                rewritten,
                prompt_text=full_prompt_txt,
                min_similarity=0.84,
                max_length_delta=0.10,
                rule_scope=rule_scope,
            )
            if rep.accepted:
                cat_counts = Counter(
                    str(iss.get("category") or "other").strip().lower()
                    for iss in parsed["issues"]
                    if isinstance(iss, dict)
                )
                reason = "llm_critic:" + "+".join(f"{k}:{v}" for k, v in sorted(cat_counts.items()))
                return {
                    "task_id": item["task_id"],
                    "domain": item.get("domain", ""),
                    "source": item.get("source", ""),
                    "license": item.get("license", ""),
                    "dpo_mode": "llm_critic",
                    "turn_index": turn_index,
                    "used_eval_system_prompt": used_eval_sys,
                    "messages_prompt": target_prompt,
                    "chosen": chosen,
                    "rejected": rej_text,
                    "reason": reason,
                    "critic_issues": parsed["issues"],
                    "minimal_edit_report": rep.to_dict(),
                    "changed_words": changed_words(rej_text, chosen),
                }, "ok_llm_critic"
            last_reason = rep.reasons[0] if rep.reasons else "critic_rejected"
        return None, f"dpo_critic_rejected_{last_reason}"

    # Modo `rules_core` (regras core + AO90 + porteiro sem vazar held_out, + filtro integral pt-PT)
    flags = collect_flags(
        rej_text,
        prompt_text=full_prompt_txt,
        rule_scope=rule_scope,
        include_extra_hints=include_extra_hints,
    )
    if not flags:
        return None, "dpo_base_already_clean"

    last_reasons: list[str] = []
    for temp in (0.15, 0.25):
        rw_msgs = build_rewrite_messages(rej_text, flags)
        rw = gen.complete(
            rw_msgs,
            reasoning_effort=rewrite_effort,
            temperature=temp,
            max_tokens=min(3200, max(1600, int(len(rej_text) * 0.7) + 1200)),
        )
        if not rw["content"] or rw["finish_reason"] == "length":
            last_reasons = ["rewrite_empty_or_length"]
            continue
        if is_truncated_turn(rw["content"]) or is_degenerate_loop(rw["content"]):
            last_reasons = ["rewrite_trunc_or_loop"]
            continue
        chosen, rep = validate_minimal_edit(
            rej_text,
            rw["content"],
            prompt_text=full_prompt_txt,
            min_similarity=0.90,
            max_length_delta=0.08,
            rule_scope=rule_scope,
            include_extra_hints=include_extra_hints,
            check_integral_variety=True,
        )
        if rep.accepted:
            kind_counts = Counter(f.kind for f in flags)
            reason = "minimal_edit:" + "+".join(f"{k}:{v}" for k, v in sorted(kind_counts.items()))
            return {
                "task_id": item["task_id"],
                "domain": item.get("domain", ""),
                "source": item.get("source", ""),
                "license": item.get("license", ""),
                "dpo_mode": "rules_core",
                "turn_index": turn_index,
                "used_eval_system_prompt": used_eval_sys,
                "messages_prompt": target_prompt,
                "chosen": chosen,
                "rejected": rej_text,
                "reason": reason,
                "minimal_edit_report": rep.to_dict(),
                "changed_words": changed_words(rej_text, chosen),
            }, "ok_minimal_edit"
        last_reasons = rep.reasons

    return None, f"dpo_edit_rejected_{last_reasons[0] if last_reasons else 'unknown'}"


def _mine_minimal_edit_dpo_item(
    gen: MuseVLLMGenerator,
    item: dict[str, Any],
    *,
    dpo_mode: str = "rules_core",
    rewrite_effort: str = "medium",
    critic_effort: str = "high",
    rule_scope: str = "core",
    include_extra_hints: bool = False,
    eval_sys_prompt_ratio: float | None = None,
    check_oov: bool = True,
    max_oov: int = 0,
    allow_concision_fallback: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    used_eval_sys = _resolve_eval_system_prompt(item, eval_sys_prompt_ratio)

    # 1. Par curado cirúrgico direto (validado pelo porteiro + filtro de variedade integral)
    if item.get("kind") == "curated_pair":
        base_msgs = [m for m in item["messages_prompt"] if m.get("role") != "system"]
        prompt_msgs = ([{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}] if used_eval_sys else []) + base_msgs
        prompt_txt = " ".join(m.get("content", "") for m in base_msgs)
        chosen_s = str(item["chosen"])
        if collect_flags(chosen_s, prompt_text=prompt_txt, rule_scope=rule_scope, include_extra_hints=False):
            return None, "curated_chosen_flagged"
        ok_var, var_m = check_integral_ptpt_variety(chosen_s, prompt_text=prompt_txt)
        if not ok_var:
            return None, f"curated_chosen_integral_ptbr_{var_m[0]}"
        ch_rep = check_ptpt_purity(chosen_s, prompt_text=prompt_txt, rule_scope=rule_scope, check_oov=False)
        if not ch_rep.is_pure:
            return None, f"curated_chosen_impure_{ch_rep.reasons[0]}"
        return {
            "task_id": item["task_id"],
            "domain": item.get("domain", ""),
            "source": item.get("source", ""),
            "license": item.get("license", "apache-2.0"),
            "dpo_mode": "curated",
            "used_eval_system_prompt": used_eval_sys,
            "messages_prompt": prompt_msgs,
            "chosen": chosen_s,
            "rejected": item["rejected"],
            "reason": item.get("reason", "curated"),
            "changed_words": changed_words(item["rejected"], chosen_s),
        }, "ok_curated"

    user_turns = list(item["user_turns"])
    g_ctx = str(item.get("grounding_context") or "").strip()
    u0 = f"{user_turns[0]}\n\nContexto de referência:\n{g_ctx}" if g_ctx else user_turns[0]
    eff_turns = [u0] + user_turns[1:]
    full_prompt_txt = f"{g_ctx}\n" + "\n".join(user_turns)

    # Construir prefixo limpo para turno 1 (e em conversas 3-turnos, tentar minerar turno 2 ou turno 3)
    prefix_msgs: list[dict[str, Any]] = []
    chosen_sys = str(item.get("chosen_system_prompt") or DEFAULT_PT_PT_SYSTEM_PROMPT).strip()
    eval_sys_prefix = [{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}] if used_eval_sys else []

    if len(eff_turns) > 1:
        # Turno 0 (prefixo limpo em pt-PT para ancorar a conversa multi-turno;
        # usa max_tokens=1536 para incluir to=self e check_oov=False para não descartar siglas/nomes próprios)
        sys_prefix = [{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT if used_eval_sys else chosen_sys}]
        ok_p_text = None
        for temp in (0.30, 0.50):
            res_p = gen.complete(
                sys_prefix + [{"role": "user", "content": eff_turns[0]}],
                reasoning_effort="low",
                temperature=temp,
                max_tokens=1536,
            )
            if is_mostly_english(res_p["content"]):
                continue
            ok_p, _ = _is_muse_ptpt_pure(
                res_p["content"],
                res_p["finish_reason"],
                prompt_text=full_prompt_txt,
                check_oov=False,
                max_oov=max_oov,
                rule_scope=rule_scope,
                include_extra_hints=include_extra_hints,
                check_integral_variety=True,
            )
            if ok_p:
                ok_p_text = res_p["content"]
                break
        if not ok_p_text:
            return None, "dpo_prefix_impure"
        prefix_msgs.append({"role": "user", "content": eff_turns[0]})
        prefix_msgs.append({"role": "assistant", "content": ok_p_text})

    # Percorrer os turnos seguintes (em 2 turnos: turno 2; em 3 turnos: tenta turno 2 e, se limpo, avança para turno 3)
    candidate_indices = [0] if len(eff_turns) == 1 else list(range(1, len(eff_turns)))
    last_status = "dpo_base_already_clean"

    for t_idx in candidate_indices:
        target_prompt = eval_sys_prefix + prefix_msgs + [{"role": "user", "content": eff_turns[t_idx]}]
        rej = gen.complete(target_prompt, reasoning_effort="low", temperature=0.35, max_tokens=1536)
        rej_text = rej["content"]
        if not rej_text or len(rej_text) < 30:
            last_status = "dpo_rej_empty"
            return None, last_status
        if is_mostly_english(rej_text):
            last_status = "dpo_rej_english"
            return None, last_status
        if rej["finish_reason"] == "length" or is_truncated_turn(rej_text) or is_degenerate_loop(rej_text):
            last_status = "dpo_rej_trunc_or_loop"
            return None, last_status

        rec, status = _try_edit_turn(
            gen,
            item=item,
            target_prompt=target_prompt,
            user_turns_so_far=eff_turns[: t_idx + 1],
            rej_text=rej_text,
            full_prompt_txt=full_prompt_txt,
            used_eval_sys=used_eval_sys,
            turn_index=t_idx + 1,
            dpo_mode=dpo_mode,
            rewrite_effort=rewrite_effort,
            critic_effort=critic_effort,
            rule_scope=rule_scope,
            include_extra_hints=include_extra_hints,
        )
        if rec is not None:
            return rec, status
        last_status = status

        # Se este turno já estava limpo e ainda há um próximo turno na conversa, avançar com ele no prefixo!
        if t_idx < len(eff_turns) - 1:
            ok_next, _ = _is_muse_ptpt_pure(
                rej_text,
                rej["finish_reason"],
                prompt_text=full_prompt_txt,
                check_oov=False,
                max_oov=max_oov,
                rule_scope=rule_scope,
                include_extra_hints=include_extra_hints,
                check_integral_variety=True,
            )
            if ok_next:
                prefix_msgs.append({"role": "user", "content": eff_turns[t_idx]})
                prefix_msgs.append({"role": "assistant", "content": rej_text})
                continue
            return None, last_status

    if (
        allow_concision_fallback
        and dpo_mode == "rules_core"
        and last_status == "dpo_base_already_clean"
        and len(rej_text) >= 1800
        and chosen_sys
    ):
        ch_c = gen.complete(
            [{"role": "system", "content": chosen_sys}] + prefix_msgs + [{"role": "user", "content": eff_turns[-1]}],
            reasoning_effort="low",
            temperature=0.30,
            max_tokens=750,
        )
        ok_c, _ = _is_muse_ptpt_pure(
            ch_c["content"],
            ch_c["finish_reason"],
            prompt_text=full_prompt_txt,
            check_oov=check_oov,
            max_oov=max_oov,
            rule_scope=rule_scope,
            include_extra_hints=include_extra_hints,
            check_integral_variety=True,
        )
        if ok_c and 180 <= len(ch_c["content"]) <= int(0.68 * len(rej_text)):
            return {
                "task_id": item["task_id"],
                "domain": item.get("domain", ""),
                "source": item.get("source", ""),
                "license": item.get("license", ""),
                "dpo_mode": "concision_opcd",
                "used_eval_system_prompt": used_eval_sys,
                "messages_prompt": target_prompt,
                "chosen": ch_c["content"],
                "rejected": rej_text,
                "reason": "concision_opcd",
            }, "ok_concise"

    return None, last_status


def _generate_muse_sft_item(
    gen: MuseVLLMGenerator,
    item: dict[str, Any],
    *,
    best_of: int = 3,
    check_oov: bool = True,
    max_oov: int = 0,
) -> tuple[dict[str, Any] | None, str]:
    mode = item["generation_mode"]
    effort = normalize_muse_effort(item.get("reasoning_effort"))
    preserve_thinking = bool(item.get("preserve_thinking", False))
    gen_sys = str(item.get("generation_system_prompt") or "").strip()
    train_sys = str(item.get("train_system_prompt") or "").strip()
    temps = _BEST_OF_TEMPS[: max(1, min(best_of, len(_BEST_OF_TEMPS)))]

    # 1. Human gold SFT target (Apache-2.0 ptpt-linguistics-if)
    if mode == "human_sft_target":
        ref = str(item.get("reference_response") or "").strip()
        if not ref:
            return None, "missing_human_ref"
        msgs = ([{"role": "system", "content": train_sys}] if train_sys else []) + [
            {"role": "user", "content": item["user_turns"][0]},
            {"role": "assistant", "content": ref},
        ]
        return {
            "task_id": item["task_id"],
            "block": item["block"],
            "generation_mode": mode,
            "reasoning_effort": "low",
            "preserve_thinking": False,
            "source": item.get("source", ""),
            "license": item.get("license", ""),
            "messages": msgs,
        }, "ok"

    # 2. Tool-calling nativo (ATEM via vLLM `--tool-call-parser muse_glimmer`)
    if mode == "on_policy_tool_calling_native":
        tools = item["tools"]
        expected_tool = item.get("expected_tool")
        required_keys = item.get("required_keys") or []
        tool_mode = item.get("tool_mode", "full_loop")
        user_msg = item["user_turns"][0]

        gen_msgs = ([{"role": "system", "content": gen_sys}] if gen_sys else []) + [
            {"role": "user", "content": user_msg}
        ]
        res1 = gen.complete(
            gen_msgs,
            reasoning_effort="low",
            temperature=0.20,
            max_tokens=512,
            tools=tools,
            tool_choice="auto",
        )
        calls = res1["tool_calls"]
        if expected_tool is None:
            if calls:
                return None, "tool_unexpected_call"
            ok, info = _is_muse_ptpt_pure(
                res1["content"], res1["finish_reason"], prompt_text=user_msg, check_oov=check_oov, max_oov=max_oov
            )
            if not ok:
                return None, f"tool_notool_{info['reason']}"
            train_msgs = ([{"role": "system", "content": train_sys}] if train_sys else []) + [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": res1["content"]},
            ]
            return {
                "task_id": item["task_id"],
                "block": item["block"],
                "generation_mode": mode,
                "reasoning_effort": "low",
                "preserve_thinking": False,
                "tools": tools,
                "source": item.get("source", ""),
                "license": item.get("license", ""),
                "messages": train_msgs,
            }, "ok"

        matching = [c for c in calls if c["function"]["name"] == expected_tool]
        if not matching:
            return None, "tool_wrong_name"
        chosen_call = matching[0]
        args_dict = chosen_call["function"]["arguments"]
        if not all(k in args_dict for k in required_keys):
            return None, "tool_missing_keys"

        train_msgs = ([{"role": "system", "content": train_sys}] if train_sys else []) + [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": "", "tool_calls": [chosen_call]},
        ]
        if tool_mode == "full_loop" and item.get("mock_tool_output") is not None:
            tool_payload = json.dumps(item["mock_tool_output"], ensure_ascii=False)
            tool_msg = {
                "role": "tool",
                "name": chosen_call["function"]["name"],
                "tool_call_id": chosen_call["id"],
                "content": tool_payload,
            }
            api_call = {
                "id": chosen_call["id"],
                "type": "function",
                "function": {
                    "name": chosen_call["function"]["name"],
                    "arguments": json.dumps(args_dict, ensure_ascii=False),
                },
            }
            res2 = gen.complete(
                gen_msgs + [{"role": "assistant", "content": None, "tool_calls": [api_call]}, tool_msg],
                reasoning_effort="low",
                temperature=0.30,
                max_tokens=512,
                tools=tools,
            )
            ok2, info2 = _is_muse_ptpt_pure(
                res2["content"],
                res2["finish_reason"],
                prompt_text=user_msg + " " + tool_payload,
                check_oov=check_oov,
                max_oov=max_oov,
            )
            if not ok2:
                return None, f"tool_final_{info2['reason']}"
            train_msgs.append(tool_msg)
            train_msgs.append({"role": "assistant", "content": res2["content"]})

        return {
            "task_id": item["task_id"],
            "block": item["block"],
            "generation_mode": mode,
            "reasoning_effort": "low",
            "preserve_thinking": False,
            "tools": tools,
            "source": item.get("source", ""),
            "license": item.get("license", ""),
            "messages": train_msgs,
        }, "ok"

    # 3. Replay Técnico Math / SWE (preserva raciocínio nativo `to=self`!)
    if mode in {"on_policy_math_replay", "on_policy_swe_replay"}:
        user_msg = item["user_turns"][0]
        res = gen.complete(
            [{"role": "user", "content": user_msg}],
            reasoning_effort="high",
            temperature=0.60,
            max_tokens=2048 if mode == "on_policy_math_replay" else 1700,
        )
        if res["finish_reason"] == "length" or not res["content"] or is_degenerate_loop(res["content"]):
            return None, f"{mode}_invalid"
        if mode == "on_policy_math_replay" and item.get("reference_response"):
            if not _check_math_match(res["content"], str(item["reference_response"])):
                return None, "math_wrong_answer"
        asst: dict[str, Any] = {"role": "assistant", "content": res["content"]}
        if preserve_thinking and res["reasoning_content"]:
            asst["reasoning_content"] = res["reasoning_content"]
        return {
            "task_id": item["task_id"],
            "block": item["block"],
            "generation_mode": mode,
            "reasoning_effort": "high",
            "preserve_thinking": preserve_thinking,
            "source": item.get("source", ""),
            "license": item.get("license", ""),
            "messages": [{"role": "user", "content": user_msg}, asst],
        }, "ok"

    # 4. OPCD pt-PT (single-turn ou multi-turno) com Best-of-N estritamente puro
    user_turns = list(item["user_turns"])
    g_ctx = str(item.get("grounding_context") or "").strip()
    strip_g = bool(item.get("strip_grounding_at_train", False))
    u0_gen = f"{user_turns[0]}\n\nContexto de referência:\n{g_ctx}" if g_ctx else user_turns[0]
    u0_train = str(item.get("train_user_turn_0") or user_turns[0]) if strip_g else u0_gen
    gen_turns = [u0_gen] + user_turns[1:]
    train_turns = [u0_train] + user_turns[1:]
    full_prompt_txt = f"{g_ctx}\n" + "\n".join(user_turns)

    gen_history: list[dict[str, Any]] = [{"role": "system", "content": gen_sys}] if gen_sys else []
    train_history: list[dict[str, Any]] = [{"role": "system", "content": train_sys}] if train_sys else []

    for u_gen, u_train in zip(gen_turns, train_turns, strict=True):
        gen_history.append({"role": "user", "content": u_gen})
        chosen_res = None
        last_reason = "impure"
        for temp in temps:
            res = gen.complete(
                gen_history,
                reasoning_effort=effort,
                temperature=temp,
                max_tokens=950 if effort == "low" else 1400,
            )
            ok, info = _is_muse_ptpt_pure(
                res["content"],
                res["finish_reason"],
                prompt_text=full_prompt_txt,
                check_oov=check_oov,
                max_oov=max_oov,
            )
            if ok:
                chosen_res = res
                break
            last_reason = str(info.get("reason", "impure"))
        if chosen_res is None:
            return None, f"ptpt_rejected_{last_reason}"

        gen_history.append({"role": "assistant", "content": chosen_res["content"]})
        train_history.append({"role": "user", "content": u_train})
        asst_msg: dict[str, Any] = {"role": "assistant", "content": chosen_res["content"]}
        if preserve_thinking and chosen_res["reasoning_content"]:
            asst_msg["reasoning_content"] = chosen_res["reasoning_content"]
        train_history.append(asst_msg)

    return {
        "task_id": item["task_id"],
        "block": item["block"],
        "generation_mode": mode,
        "reasoning_effort": effort,
        "preserve_thinking": preserve_thinking,
        "source": item.get("source", ""),
        "license": item.get("license", ""),
        "messages": train_history,
    }, "ok"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _run_pool(
    items: list[dict[str, Any]],
    out_path: Path,
    worker_fn: Any,
    *,
    concurrency: int,
    label: str,
    target_kept: int | None = None,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = {str(r["task_id"]) for r in _load_jsonl(out_path)} if out_path.exists() else set()
    pending = [it for it in items if str(it["task_id"]) not in done_ids]
    print(
        f"\n=== [Muse {label}] total={len(items)}, já_feitos={len(done_ids)}, "
        f"pendentes={len(pending)}, target_kept={target_kept} ===",
        flush=True,
    )
    if not pending or (target_kept is not None and len(done_ids) >= target_kept):
        return {"total_prompts": len(items), "already_done": len(done_ids), "kept_new": 0, "total_kept": len(done_ids)}

    lock = threading.Lock()
    stats: Counter[str] = Counter()
    kept_new = 0
    processed = 0
    t0 = time.perf_counter()
    batch_sz = max(concurrency * 2, 100)

    with out_path.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            for b_start in range(0, len(pending), batch_sz):
                if target_kept is not None and (len(done_ids) + kept_new) >= target_kept:
                    break
                chunk = pending[b_start : b_start + batch_sz]
                futs = [ex.submit(worker_fn, it) for it in chunk]
                for fut in as_completed(futs):
                    try:
                        rec, status = fut.result()
                    except Exception as exc:
                        rec, status = None, f"err:{type(exc).__name__}"
                    with lock:
                        processed += 1
                        stats[status] += 1
                        if rec is not None and (target_kept is None or (len(done_ids) + kept_new) < target_kept):
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fh.flush()
                            kept_new += 1
                        if processed % 50 == 0 or processed == len(pending):
                            elapsed = max(0.01, time.perf_counter() - t0)
                            print(
                                f"  [Muse {label}] {processed}/{len(pending)} "
                                f"({processed / elapsed:.2f} itens/s, kept={len(done_ids) + kept_new}, {elapsed:.1f}s) "
                                f"top={stats.most_common(4)}",
                                flush=True,
                            )
    return {
        "total_prompts": len(items),
        "already_done": len(done_ids),
        "processed": processed,
        "kept_new": kept_new,
        "total_kept": len(done_ids) + kept_new,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "status_counts": dict(stats),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default=os.environ.get("OPENROUTER_API_KEY") or "EMPTY")
    ap.add_argument("--model", default=MUSE_MODEL_ID)
    ap.add_argument("--sft-prompts", type=Path, default=ROOT / "data/phase5/muse_v01/sft_prompts.jsonl")
    ap.add_argument("--dpo-prompts", type=Path, default=ROOT / "data/phase5/muse_v01/dpo_prompts.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/phase5/muse_v01")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--best-of", type=int, default=3)
    ap.add_argument("--dpo-mode", choices=["rules_core", "llm_critic", "llm_critic_rewrite"], default="rules_core")
    ap.add_argument("--rewrite-effort", choices=["low", "medium", "high"], default="medium")
    ap.add_argument("--critic-effort", choices=["low", "medium", "high"], default="high")
    ap.add_argument("--rule-scope", choices=["core", "all"], default="core")
    ap.add_argument("--include-extra-hints", action="store_true", help="Desligado por omissão no Ciclo 2 (evita fugas P3B3).")
    ap.add_argument(
        "--eval-sys-prompt-ratio",
        type=float,
        default=None,
        help="Sobrepõe a fração [0..1] de pares com DEFAULT_PT_PT_SYSTEM_PROMPT (omisso: usa campo do prompt JSONL).",
    )
    ap.add_argument("--dpo-out-name", default="dpo_minimal_edit_train.jsonl")
    ap.add_argument("--max-oov", type=int, default=0)
    ap.add_argument("--disable-oov-check", action="store_true")
    ap.add_argument("--allow-concision-fallback", action="store_true")
    ap.add_argument("--skip-sft", action="store_true")
    ap.add_argument("--skip-dpo", action="store_true")
    ap.add_argument("--sft-limit", type=int, default=None)
    ap.add_argument("--dpo-limit", type=int, default=None)
    ap.add_argument("--target-kept", type=int, default=None, help="Para a mineração assim que total_kept atingir este alvo.")
    args = ap.parse_args()

    check_oov = not args.disable_oov_check
    if check_oov:
        from camoes.detector.ptpt_purity import get_ptpt_dictionary

        d_obj = get_ptpt_dictionary(auto_download=True)
        print(
            f"[INFO] Porteiro pt-PT v0.2 + MinimalEdit v0.4 ativo "
            f"(mode={args.dpo_mode}, scope={args.rule_scope}, extra_hints={args.include_extra_hints}, hunspell={d_obj is not None})",
            flush=True,
        )

    gen = MuseVLLMGenerator(base_url=args.base_url, model=args.model, api_key=args.api_key)
    summary: dict[str, Any] = {
        "model": args.model,
        "dpo_mode": args.dpo_mode,
        "rule_scope": args.rule_scope,
        "include_extra_hints": args.include_extra_hints,
        "rewrite_effort": args.rewrite_effort,
        "critic_effort": args.critic_effort,
        "eval_sys_prompt_ratio": args.eval_sys_prompt_ratio,
    }

    if not args.skip_dpo and args.dpo_prompts.exists():
        dpo_items = _load_jsonl(args.dpo_prompts)
        if args.dpo_limit:
            dpo_items = dpo_items[: args.dpo_limit]
        summary["dpo"] = _run_pool(
            dpo_items,
            args.out_dir / args.dpo_out_name,
            lambda it: _mine_minimal_edit_dpo_item(
                gen,
                it,
                dpo_mode=args.dpo_mode,
                rewrite_effort=args.rewrite_effort,
                critic_effort=args.critic_effort,
                rule_scope=args.rule_scope,
                include_extra_hints=args.include_extra_hints,
                eval_sys_prompt_ratio=args.eval_sys_prompt_ratio,
                check_oov=check_oov,
                max_oov=args.max_oov,
                allow_concision_fallback=args.allow_concision_fallback,
            ),
            concurrency=args.concurrency,
            label=f"DPO-{args.dpo_mode}",
            target_kept=args.target_kept,
        )

    if not args.skip_sft and args.sft_prompts.exists():
        sft_items = _load_jsonl(args.sft_prompts)
        if args.sft_limit:
            sft_items = sft_items[: args.sft_limit]
        summary["sft"] = _run_pool(
            sft_items,
            args.out_dir / "sft_train.jsonl",
            lambda it: _generate_muse_sft_item(
                gen, it, best_of=args.best_of, check_oov=check_oov, max_oov=args.max_oov
            ),
            concurrency=args.concurrency,
            label="SFT",
        )

    (args.out_dir / "generation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n[CONCLUÍDO] Resumo da geração Muse:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
