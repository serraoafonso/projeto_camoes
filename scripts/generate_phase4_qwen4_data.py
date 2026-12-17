#!/usr/bin/env python3
"""Gera datasets *on-policy* SFT e DPO para `Qwen/Qwen4-35B-A3B` via servidor `vLLM` concorrente.

Caraterísticas principais:
- **OPCD (Context Distillation):** gera respostas pt-PT com `generation_system_prompt` e guarda
  o registo de treino sem *system prompt* (`train_system_prompt=""`), internalizando o pt-PT AO90
  e a concisão diretamente nos pesos.
- **Best-of-2 Rejection Sampling:** cada turno pt-PT é validado por `analyze_text(..., rule_scope="all")`,
  `analyze_pre_ao90`, `is_degenerate_loop`, `is_truncated_turn` e `finish_reason != "length"`.
  Só entram no SFT respostas com `0` hits pt-BR (`core` + `held_out`), `0` pré-AO90 e `0` truncagens.
- **Tool-Calling Nativo (Regra 2):** envia `tools` OpenAI ao `vLLM` (`tool_call_parser=qwen4`),
  valida `expected_tool` e `required_keys`, executa o turno `role="tool"` com `mock_tool_output`
  em `full_loop` e guarda `id`/`tool_call_id` alinhados para `Qwen4ChatEncoder`.
- **Math/SWE `<think>` Replay (Regra 2):** preserva `reasoning_content` (`preserve_thinking=True`)
  e valida respostas matemáticas contra `reference_response`.
- **DPO *On-Policy* Cirúrgico:** compara resposta *Base* (sem *system prompt*) vs resposta *OPCD*
  limpa, mantendo apenas pares com ganho real mensurável (eliminação de pt-BR, pré-AO90 ou verbosidade)
  e funde com os pares curados AO90/quotidiano.
- **Resumível:** grava cada linha imediatamente e retoma automaticamente em caso de interrupção.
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
from camoes.detector.analyzer import analyze_text  # noqa: E402
from camoes.detector.ao90 import analyze_pre_ao90  # noqa: E402
from camoes.eval.extractors import extract_math_answer, math_answers_equivalent  # noqa: E402
from camoes.eval.stats import is_degenerate_loop, is_truncated_turn  # noqa: E402
from eval_adapter_gpu import parse_qwen35_tool_calls  # noqa: E402


def _normalize_math_pt(ans: str | None) -> str:
    if not ans:
        return ""
    s = ans.strip()
    s = s.replace("{,}", ".")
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


def _is_ptpt_clean(text: str, finish_reason: str | None) -> tuple[bool, dict[str, Any]]:
    if not text or len(text.strip()) < 15:
        return False, {"reason": "empty_or_short"}
    if finish_reason == "length":
        return False, {"reason": "finish_length"}
    if is_degenerate_loop(text):
        return False, {"reason": "loop"}
    if is_truncated_turn(text):
        return False, {"reason": "truncated"}
    det_all = analyze_text(text, rule_scope="all")
    ao90 = analyze_pre_ao90(text)
    if det_all.hit_count > 0:
        return False, {"reason": "pt_br", "pt_br_hits": det_all.hit_count}
    if ao90.hit_count > 0:
        return False, {"reason": "pre_ao90", "pre_ao90_hits": ao90.hit_count}
    return True, {"pt_br_hits": 0, "pre_ao90_hits": 0}


class VLLMGenerator:
    def __init__(
        self,
        base_url: str,
        model: str,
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
        reasoning_effort: str = "off",
        temperature: float = 0.4,
        max_tokens: int = 900,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> dict[str, Any]:
        eff = reasoning_effort if reasoning_effort in {"off", "low", "high", "xhigh"} else "off"
        temp = temperature
        if eff != "off" and temp <= 0.0:
            temp = 0.7
        extra: dict[str, Any] = {
            "chat_template_kwargs": {
                "reasoning_effort": eff,
                "preserve_thinking": eff != "off",
            }
        }
        if eff != "off":
            extra["top_k"] = 20

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temp),
            "max_tokens": int(max_tokens),
            "extra_body": extra,
        }
        if temp > 0.0:
            payload["top_p"] = 0.95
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
                elif tools and ("<tool_call>" in visible or "<function=" in visible):
                    parsed, visible = parse_qwen35_tool_calls(visible, tools=tools)
                    for idx, tc in enumerate(parsed):
                        if tc.parse_error is None:
                            tool_calls_out.append(
                                {
                                    "id": f"call_{idx}",
                                    "type": "function",
                                    "function": {"name": tc.name, "arguments": tc.arguments},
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
        raise RuntimeError(f"vLLM call failed after {self.max_retries} retries: {last_err}") from last_err


def _generate_sft_item(gen: VLLMGenerator, item: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    mode = item["generation_mode"]
    effort = item.get("reasoning_effort", "off")
    preserve_thinking = bool(item.get("preserve_thinking", effort != "off"))
    gen_sys = str(item.get("generation_system_prompt") or "").strip()
    train_sys = str(item.get("train_system_prompt") or "").strip()

    # 1. Human gold SFT target (amalia-llm/ptpt-linguistics-if Apache-2.0 — intocado!)
    if mode == "human_sft_target":
        ref = str(item.get("reference_response") or "").strip()
        if not ref:
            return None, "missing_human_ref"
        msgs = []
        if train_sys:
            msgs.append({"role": "system", "content": train_sys})
        msgs.append({"role": "user", "content": item["user_turns"][0]})
        msgs.append({"role": "assistant", "content": ref})
        return {
            "task_id": item["task_id"],
            "block": item["block"],
            "generation_mode": mode,
            "reasoning_effort": "off",
            "preserve_thinking": False,
            "source": item.get("source", ""),
            "license": item.get("license", ""),
            "messages": msgs,
        }, "ok"

    # 2. Native Tool-Calling Self-Replay com schemas OpenAI reais
    if mode == "on_policy_tool_calling_native":
        tools = item["tools"]
        expected_tool = item.get("expected_tool")
        required_keys = item.get("required_keys") or []
        tool_mode = item.get("tool_mode", "full_loop")
        user_msg = item["user_turns"][0]

        gen_msgs: list[dict[str, Any]] = []
        if gen_sys:
            gen_msgs.append({"role": "system", "content": gen_sys})
        gen_msgs.append({"role": "user", "content": user_msg})

        res1 = gen.complete(
            gen_msgs,
            reasoning_effort="off",
            temperature=0.2,
            max_tokens=512,
            tools=tools,
            tool_choice="auto",
        )
        calls = res1["tool_calls"]

        # Caso no_tool: não deve chamar nenhuma ferramenta e deve responder em pt-PT limpo
        if expected_tool is None:
            if calls:
                return None, "tool_unexpected_call"
            ok, info = _is_ptpt_clean(res1["content"], res1["finish_reason"])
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
                "reasoning_effort": "off",
                "preserve_thinking": False,
                "tools": tools,
                "source": item.get("source", ""),
                "license": item.get("license", ""),
                "messages": train_msgs,
            }, "ok"

        # Caso tool call esperado: validar nome exato e chaves obrigatórias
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
            tool_msg = {"role": "tool", "tool_call_id": chosen_call["id"], "content": tool_payload}
            # Para enviar ao servidor OpenAI/vLLM, serializar arguments como string JSON
            api_call = {
                "id": chosen_call["id"],
                "type": "function",
                "function": {
                    "name": chosen_call["function"]["name"],
                    "arguments": json.dumps(args_dict, ensure_ascii=False),
                },
            }
            followup_msgs = gen_msgs + [
                {"role": "assistant", "content": "", "tool_calls": [api_call]},
                tool_msg,
            ]
            # Best-of-2 para resposta final em pt-PT AO90 limpo
            final_content = None
            for temp in (0.35, 0.65):
                res2 = gen.complete(
                    followup_msgs,
                    reasoning_effort="off",
                    temperature=temp,
                    max_tokens=512,
                    tools=tools,
                )
                ok, _ = _is_ptpt_clean(res2["content"], res2["finish_reason"])
                if ok and not res2["tool_calls"]:
                    final_content = res2["content"]
                    break
            if not final_content:
                return None, "tool_final_impure"
            train_msgs.append(tool_msg)
            train_msgs.append({"role": "assistant", "content": final_content})

        return {
            "task_id": item["task_id"],
            "block": item["block"],
            "generation_mode": mode,
            "reasoning_effort": "off",
            "preserve_thinking": False,
            "tools": tools,
            "source": item.get("source", ""),
            "license": item.get("license", ""),
            "messages": train_msgs,
        }, "ok"

    # 3. Replay Técnico Math / SWE (preserva língua original e <think>)
    if mode in {"on_policy_math_replay", "on_policy_swe_replay"}:
        user_msg = item["user_turns"][0]
        max_tok = 2048 if mode == "on_policy_math_replay" else 1536
        res = gen.complete(
            [{"role": "user", "content": user_msg}],
            reasoning_effort=effort,
            temperature=0.6,
            max_tokens=max_tok,
        )
        if res["finish_reason"] == "length" or not res["content"] or is_degenerate_loop(res["content"]):
            return None, f"{mode}_trunc_or_empty"
        if mode == "on_policy_math_replay" and item.get("reference_response"):
            if not _check_math_match(res["content"], str(item["reference_response"])):
                return None, "math_wrong_answer"
        asst_msg: dict[str, Any] = {"role": "assistant", "content": res["content"]}
        if preserve_thinking and res["reasoning_content"]:
            asst_msg["reasoning_content"] = res["reasoning_content"]
        return {
            "task_id": item["task_id"],
            "block": item["block"],
            "generation_mode": mode,
            "reasoning_effort": effort,
            "preserve_thinking": preserve_thinking,
            "source": item.get("source", ""),
            "license": item.get("license", ""),
            "messages": [{"role": "user", "content": user_msg}, asst_msg],
        }, "ok"

    # 4. Tarefas pt-PT (OPCD Single-Turn, Multi-Turn, Grounded, Fact-Card, IF, Safety)
    user_turns = list(item["user_turns"])
    g_ctx = str(item.get("grounding_context") or "").strip()
    strip_g = bool(item.get("strip_grounding_at_train", False))

    gen_user_0 = user_turns[0]
    if g_ctx:
        gen_user_0 = f"{user_turns[0]}\n\nContexto de referência:\n{g_ctx}"
    if strip_g:
        train_user_0 = str(item.get("train_user_turn_0") or user_turns[0])
    else:
        train_user_0 = gen_user_0

    gen_history: list[dict[str, Any]] = []
    if gen_sys:
        gen_history.append({"role": "system", "content": gen_sys})
    train_history: list[dict[str, Any]] = []
    if train_sys:
        train_history.append({"role": "system", "content": train_sys})

    max_tok = 900 if effort == "off" else 1400
    if mode in {"on_policy_long_context_ptpt", "on_policy_grounded"}:
        max_tok = max(max_tok, 1200)

    for t_idx, raw_u in enumerate(user_turns):
        u_gen = gen_user_0 if t_idx == 0 else raw_u
        u_train = train_user_0 if t_idx == 0 else raw_u
        gen_history.append({"role": "user", "content": u_gen})

        chosen_res = None
        last_reason = "unknown"
        for temp in (0.45, 0.72):
            res = gen.complete(
                gen_history,
                reasoning_effort=effort,
                temperature=temp,
                max_tokens=max_tok,
            )
            ok, info = _is_ptpt_clean(res["content"], res["finish_reason"])
            if ok:
                chosen_res = res
                break
            last_reason = str(info.get("reason", "impure"))

        if chosen_res is None:
            return None, f"ptpt_rejected_{last_reason}"

        gen_history.append({"role": "assistant", "content": chosen_res["content"]})
        train_history.append({"role": "user", "content": u_train})
        asst_msg = {"role": "assistant", "content": chosen_res["content"]}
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


def _mine_dpo_item(gen: VLLMGenerator, item: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    # Par curado direto (AO90 / pt-PT quotidiano)
    if item.get("kind") == "curated_pair":
        return {
            "task_id": item["task_id"],
            "domain": item.get("domain", ""),
            "source": item.get("source", ""),
            "license": item.get("license", "apache-2.0"),
            "messages_prompt": item["messages_prompt"],
            "chosen": item["chosen"],
            "rejected": item["rejected"],
            "reason": item.get("reason", "curated"),
        }, "ok_curated"

    # Mineração on-policy: gera turno(s) com Base (sem system prompt) vs OPCD (limpo)
    user_turns = list(item["user_turns"])
    g_ctx = str(item.get("grounding_context") or "").strip()
    u0 = f"{user_turns[0]}\n\nContexto de referência:\n{g_ctx}" if g_ctx else user_turns[0]
    eff_turns = [u0] + user_turns[1:]

    # Se multi-turno, construir prefixo limpo até ao último turno e contrastar no turno alvo
    prefix_msgs: list[dict[str, Any]] = []
    chosen_sys = str(item.get("chosen_system_prompt") or "").strip()
    if len(eff_turns) > 1:
        sys_prefix = [{"role": "system", "content": chosen_sys}] if chosen_sys else []
        for u_prev in eff_turns[:-1]:
            res_p = gen.complete(
                sys_prefix + prefix_msgs + [{"role": "user", "content": u_prev}],
                reasoning_effort="off",
                temperature=0.4,
                max_tokens=700,
            )
            ok_p, _ = _is_ptpt_clean(res_p["content"], res_p["finish_reason"])
            if not ok_p:
                return None, "dpo_prefix_impure"
            prefix_msgs.append({"role": "user", "content": u_prev})
            prefix_msgs.append({"role": "assistant", "content": res_p["content"]})

    target_prompt = prefix_msgs + [{"role": "user", "content": eff_turns[-1]}]

    # 1) Rejected: Qwen4 Base sem system prompt (distribuição natural do modelo base)
    rej = gen.complete(target_prompt, reasoning_effort="off", temperature=0.35, max_tokens=950)
    rej_text = rej["content"]
    if not rej_text or len(rej_text) < 25:
        return None, "dpo_rej_empty"

    rej_ptbr = analyze_text(rej_text, rule_scope="all").hit_count
    rej_ao90 = analyze_pre_ao90(rej_text).hit_count
    rej_trunc = rej["finish_reason"] == "length" or is_truncated_turn(rej_text)
    rej_loop = is_degenerate_loop(rej_text)

    # 2) Chosen: Qwen4 OPCD com prompt pt-PT AO90 conciso (Best-of-2 estritamente limpo)
    sys_chosen = [{"role": "system", "content": chosen_sys}] if chosen_sys else []
    ch_text = None
    for temp in (0.4, 0.7):
        ch = gen.complete(sys_chosen + target_prompt, reasoning_effort="off", temperature=temp, max_tokens=850)
        ok, _ = _is_ptpt_clean(ch["content"], ch["finish_reason"])
        if ok:
            ch_text = ch["content"]
            break
    if not ch_text:
        return None, "dpo_chosen_impure"

    # Só guardar par se houver sinal claro e genuíno de melhoria!
    reasons: list[str] = []
    if rej_ptbr > 0:
        reasons.append(f"ptbr:{rej_ptbr}")
    if rej_ao90 > 0:
        reasons.append(f"ao90:{rej_ao90}")
    if rej_trunc:
        reasons.append("trunc")
    if rej_loop:
        reasons.append("loop")
    if not reasons and len(rej_text) > max(1200, int(1.65 * len(ch_text))) and len(ch_text) >= 140:
        reasons.append("concise")

    if not reasons:
        return None, "dpo_no_delta"
    if ch_text.strip() == rej_text.strip():
        return None, "dpo_identical"

    return {
        "task_id": item["task_id"],
        "domain": item.get("domain", ""),
        "source": item.get("source", ""),
        "license": item.get("license", ""),
        "messages_prompt": target_prompt,
        "chosen": ch_text,
        "rejected": rej_text,
        "reason": "+".join(reasons),
        "rejected_ptbr_hits": rej_ptbr,
        "rejected_ao90_hits": rej_ao90,
        "rejected_truncated": rej_trunc,
    }, "ok_mined"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _run_pool(
    items: list[dict[str, Any]],
    out_path: Path,
    worker_fn: Any,
    *,
    concurrency: int,
    label: str,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    if out_path.exists():
        for row in _load_jsonl(out_path):
            done_ids.add(str(row["task_id"]))
    pending = [it for it in items if str(it["task_id"]) not in done_ids]
    print(f"\n=== [{label}] total={len(items)}, já_feitos={len(done_ids)}, pendentes={len(pending)} ===", flush=True)
    if not pending:
        return {"total": len(items), "already_done": len(done_ids), "kept_new": 0}

    lock = threading.Lock()
    stats: Counter[str] = Counter()
    kept_new = 0
    processed = 0
    t0 = time.perf_counter()

    with out_path.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            futs = [ex.submit(worker_fn, it) for it in pending]
            for fut in as_completed(futs):
                try:
                    rec, status = fut.result()
                except Exception as exc:
                    rec, status = None, f"err:{type(exc).__name__}"
                with lock:
                    processed += 1
                    stats[status] += 1
                    if rec is not None:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        kept_new += 1
                    if processed % 100 == 0 or processed == len(pending):
                        elapsed = max(0.01, time.perf_counter() - t0)
                        print(
                            f"  [{label}] {processed}/{len(pending)} "
                            f"({processed / elapsed:.2f} itens/s, kept={kept_new}, {elapsed:.1f}s) "
                            f"top_status={stats.most_common(4)}",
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
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--sft-prompts", type=Path, default=ROOT / "data/phase4/qwen4_v01/sft_prompts.jsonl")
    ap.add_argument("--dpo-prompts", type=Path, default=ROOT / "data/phase4/qwen4_v01/dpo_prompts.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/phase4/qwen4_v01")
    ap.add_argument("--concurrency", type=int, default=14)
    ap.add_argument("--skip-sft", action="store_true")
    ap.add_argument("--skip-dpo", action="store_true")
    ap.add_argument("--sft-limit", type=int, default=None)
    ap.add_argument("--dpo-limit", type=int, default=None)
    args = ap.parse_args()

    gen = VLLMGenerator(base_url=args.base_url, model=args.model, api_key=args.api_key)
    summary: dict[str, Any] = {"model": args.model, "base_url": args.base_url}

    if not args.skip_sft and args.sft_prompts.exists():
        sft_items = _load_jsonl(args.sft_prompts)
        if args.sft_limit:
            sft_items = sft_items[: args.sft_limit]
        summary["sft"] = _run_pool(
            sft_items,
            args.out_dir / "sft_train.jsonl",
            lambda it: _generate_sft_item(gen, it),
            concurrency=args.concurrency,
            label="SFT",
        )

    if not args.skip_dpo and args.dpo_prompts.exists():
        dpo_items = _load_jsonl(args.dpo_prompts)
        if args.dpo_limit:
            dpo_items = dpo_items[: args.dpo_limit]
        summary["dpo"] = _run_pool(
            dpo_items,
            args.out_dir / "dpo_train.jsonl",
            lambda it: _mine_dpo_item(gen, it),
            concurrency=args.concurrency,
            label="DPO",
        )

    (args.out_dir / "generation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n[CONCLUÍDO] Resumo da geração:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
