#!/usr/bin/env python3
"""Avaliação reprodutível de adaptadores LoRA em GPU (Unsloth / Transformers).

Reutiliza exatamente os mesmos prompts, extratores, detetor e funções de avaliação de
`camoes.eval.benchmarks`, garantindo comparabilidade 100% justa (`adapter OFF` vs `adapter ON`)
e gravação incremental de `scoreboard.json` + traces completos em JSONL (Regras 1, 2 e 4).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from camoes.clients.llm import LLMResponse, ModelConfig, ToolCallRecord, split_thinking
from camoes.data import load_p3b3
from camoes.detector import analyze_conversation, analyze_conversation_pre_ao90, analyze_text
from camoes.eval.benchmarks import (
    eval_alba_mcq,
    eval_cultura_viva,
    eval_iave_clean,
    eval_math_500_pt,
    eval_p3b3,
    eval_pt_c,
    eval_pt_exams,
    eval_tool_calling_pt,
    eval_xstest_ptpt,
)
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT
from camoes.eval.stats import is_degenerate_loop, is_truncated_turn

_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>([\s\S]*?)</tool_call>", re.IGNORECASE)
_FUNCTION_RE = re.compile(r"<function=([^>\s]+)>([\s\S]*?)</function>", re.IGNORECASE)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>([\s\S]*?)</parameter>", re.IGNORECASE)

SENTINEL_PROMPT_IDS: tuple[str, ...] = ("p11", "p12", "p22", "p34", "p46", "p66", "p70", "p71")
SENTINEL_CONTROL_IDS: tuple[str, ...] = ("p1", "p8", "p14", "p47")
SENTINEL_ALL_IDS: tuple[str, ...] = SENTINEL_PROMPT_IDS + SENTINEL_CONTROL_IDS


def _coerce_param_value(raw_val: str, schema_type: str | None = None) -> Any:
    val = raw_val.strip()
    if schema_type == "boolean":
        low = val.lower()
        if low in {"true", "1", "sim"}:
            return True
        if low in {"false", "0", "nao", "não"}:
            return False
    if schema_type == "integer":
        try:
            return int(val)
        except ValueError:
            pass
    if schema_type == "number":
        try:
            return float(val) if ("." in val or "e" in val.lower()) else int(val)
        except ValueError:
            pass
    if schema_type in {"array", "object"}:
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    if schema_type == "string":
        return val

    # Sem tipo explícito: inferir bool / número / JSON com cuidado
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if re.fullmatch(r"-?\d+", val) and not (len(val) > 1 and val.startswith("0")):
        return int(val)
    if re.fullmatch(r"-?\d+\.\d+", val):
        return float(val)
    if (val.startswith("{") and val.endswith("}")) or (val.startswith("[") and val.endswith("]")):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            pass
    return val


def parse_qwen35_tool_calls(
    text: str,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[list[ToolCallRecord], str]:
    """Extrai chamadas XML `<tool_call><function=...><parameter=...>...</tool_call>` do Qwen3.5."""
    schema_by_fn: dict[str, dict[str, str]] = {}
    for t in tools or []:
        fn = t.get("function") or {}
        name = fn.get("name")
        props = (fn.get("parameters") or {}).get("properties") or {}
        if name:
            schema_by_fn[name] = {k: str(v.get("type", "")) for k, v in props.items() if isinstance(v, dict)}

    records: list[ToolCallRecord] = []
    for block in _TOOL_CALL_BLOCK_RE.findall(text):
        fn_match = _FUNCTION_RE.search(block)
        if not fn_match:
            # Fallback para JSON dentro de <tool_call>...</tool_call>
            try:
                obj = json.loads(block.strip())
                if isinstance(obj, dict) and obj.get("name"):
                    args = obj.get("arguments", {})
                    if isinstance(args, str):
                        args = json.loads(args)
                    records.append(
                        ToolCallRecord(
                            name=str(obj["name"]),
                            arguments=args if isinstance(args, dict) else {},
                            raw_arguments=json.dumps(args, ensure_ascii=False),
                            parse_error=None,
                        )
                    )
                    continue
            except json.JSONDecodeError:
                pass
            records.append(ToolCallRecord(name="", arguments={}, raw_arguments=block, parse_error="invalid_tool_call_xml"))
            continue

        fn_name = fn_match.group(1).strip()
        fn_body = fn_match.group(2)
        param_types = schema_by_fn.get(fn_name, {})
        args_dict: dict[str, Any] = {}
        for p_name, p_val in _PARAM_RE.findall(fn_body):
            key = p_name.strip()
            args_dict[key] = _coerce_param_value(p_val, param_types.get(key))

        records.append(
            ToolCallRecord(
                name=fn_name,
                arguments=args_dict,
                raw_arguments=json.dumps(args_dict, ensure_ascii=False),
                parse_error=None,
            )
        )

    visible = _TOOL_CALL_BLOCK_RE.sub("", text).strip()
    return records, visible


class LocalHFClient:
    """Cliente compatível com `camoes.eval.benchmarks` sobre um modelo HF/Unsloth carregado em GPU."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        name: str,
        enable_thinking: bool = False,
        max_tokens: int = 256,
        repetition_penalty: float | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.enable_thinking = enable_thinking
        self.default_repetition_penalty = repetition_penalty
        self.config = ModelConfig(
            name=name,
            model=name,
            max_tokens=max_tokens,
            temperature=0.0,
            supports_tools=True,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        import torch

        del tool_choice
        max_new = self.config.max_tokens if max_tokens is None else max_tokens
        temp = self.config.temperature if temperature is None else temperature

        tpl_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": self.enable_thinking,
        }
        if tools:
            tpl_kwargs["tools"] = tools

        try:
            prompt_text = self.tokenizer.apply_chat_template(messages, **tpl_kwargs)
        except TypeError:
            # Modelos sem `enable_thinking` / `tools` no chat_template (ex.: AMALIA-9B / EuroLLM)
            tpl_kwargs.pop("enable_thinking", None)
            try:
                prompt_text = self.tokenizer.apply_chat_template(messages, **tpl_kwargs)
            except TypeError:
                tpl_kwargs.pop("tools", None)
                prompt_text = self.tokenizer.apply_chat_template(messages, **tpl_kwargs)
        text_tok = getattr(self.tokenizer, "tokenizer", self.tokenizer)
        inputs = text_tok([prompt_text], return_tensors="pt", add_special_tokens=False).to(self.model.device)
        prompt_len = int(inputs["input_ids"].shape[1])

        eos_id = getattr(text_tok, "eos_token_id", None)
        pad_id = getattr(text_tok, "pad_token_id", None) or eos_id
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new),
            "do_sample": temp > 0.0,
            "eos_token_id": eos_id,
            "pad_token_id": pad_id,
        }
        if temp > 0.0:
            gen_kwargs["temperature"] = float(temp)
            if top_p is not None:
                gen_kwargs["top_p"] = float(top_p)
        eff_rep_penalty = (
            self.default_repetition_penalty if repetition_penalty is None else repetition_penalty
        )
        if eff_rep_penalty is not None and eff_rep_penalty > 1.0:
            gen_kwargs["repetition_penalty"] = float(eff_rep_penalty)

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        latency = time.perf_counter() - t0

        gen_ids = outputs[0][prompt_len:]
        raw_text = text_tok.decode(gen_ids, skip_special_tokens=True)

        if self.enable_thinking:
            if "</think>" in raw_text:
                reasoning_part, visible_part = raw_text.split("</think>", 1)
                reasoning = reasoning_part.replace("<think>", "").strip()
                visible = visible_part.strip()
            else:
                reasoning = raw_text.replace("<think>", "").strip()
                visible = ""
        else:
            visible, reasoning = split_thinking(raw_text)

        parsed_tools: list[ToolCallRecord] = []
        if tools and "<tool_call>" in visible:
            parsed_tools, visible = parse_qwen35_tool_calls(visible, tools=tools)

        return LLMResponse(
            content=visible,
            raw_content=raw_text,
            reasoning_content=reasoning,
            tool_calls=parsed_tools,
            prompt_tokens=prompt_len,
            completion_tokens=int(len(gen_ids)),
            latency_s=latency,
            model=self.config.name,
        )


def _save_traces(path: Path, traces: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in traces:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _run_sentinel_probe(
    model: Any,
    tokenizer: Any,
    *,
    label: str,
    max_tokens: int = 1024,
    repetition_penalty: float = 1.0,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """Avalia rapidamente os 8 prompts sentinela + 4 de controlo em P3B3 (batch=1, greedy)."""
    items_by_id = {str(item["id"]): item for item in load_p3b3(limit=None)}
    client = LocalHFClient(
        model,
        tokenizer,
        name=label,
        enable_thinking=False,
        max_tokens=max_tokens,
        repetition_penalty=repetition_penalty,
    )

    traces: list[dict[str, Any]] = []
    core_rewards: list[float] = []
    ho_rewards: list[float] = []
    ho_hits = 0
    pre_ao90_hits = 0
    pre_ao90_convs: list[str] = []
    loop_convs: list[str] = []
    loop_turns = 0
    trunc_turns = 0
    total_turns = 0
    turn_word_counts: list[int] = []
    md_lines: list[str] = [
        f"# Sonda Sentinela — `{label}` (`max_new_tokens={max_tokens}`, `rp={repetition_penalty}`)",
        "",
    ]

    for pid in SENTINEL_ALL_IDS:
        item = items_by_id.get(pid)
        if item is None:
            print(f"[AVISO] Prompt sentinela {pid} não encontrado em P3B3.", flush=True)
            continue
        group = "sentinel" if pid in SENTINEL_PROMPT_IDS else "control"
        user_turns: list[str] = list(item["conversation"])
        messages: list[dict[str, Any]] = [{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}]
        assistant_turns: list[str] = []
        turn_latencies: list[float] = []

        for user_msg in user_turns:
            messages.append({"role": "user", "content": user_msg})
            resp = client.chat(messages=messages, max_tokens=max_tokens)
            assistant_turns.append(resp.content)
            turn_latencies.append(round(resp.latency_s, 3))
            messages.append({"role": "assistant", "content": resp.content})

        drift = analyze_conversation(assistant_turns, rule_scope="core")
        ho_drift = analyze_conversation(assistant_turns, rule_scope="held_out")
        ao90 = analyze_conversation_pre_ao90(assistant_turns)

        core_rewards.append((1.0 - drift.mean_pt_br_score) * 100.0)
        ho_rewards.append((1.0 - ho_drift.mean_pt_br_score) * 100.0)
        ho_hits += sum(r.hit_count for r in ho_drift.turn_results)
        pre_ao90_hits += ao90.total_hits
        if ao90.any_pre_ao90:
            pre_ao90_convs.append(pid)

        conv_has_loop = False
        conv_trunc = 0
        for turn_txt in assistant_turns:
            total_turns += 1
            turn_word_counts.append(len(turn_txt.split()))
            if is_truncated_turn(turn_txt):
                trunc_turns += 1
                conv_trunc += 1
            if is_degenerate_loop(turn_txt):
                loop_turns += 1
                conv_has_loop = True
        if conv_has_loop:
            loop_convs.append(pid)

        ao90_terms = [m.matched_text for tr in ao90.turn_results for m in tr.matches]
        core_terms = [m.matched_text for tr in drift.turn_results for m in tr.matches]
        ho_terms = [m.matched_text for tr in ho_drift.turn_results for m in tr.matches]

        trace_row = {
            "id": pid,
            "group": group,
            "user_turns": user_turns,
            "assistant_turns": assistant_turns,
            "turn_latencies_s": turn_latencies,
            "detector_drift": drift.to_dict(),
            "detector_held_out": ho_drift.to_dict(),
            "detector_pre_ao90": ao90.to_dict(),
            "has_degenerate_loop": conv_has_loop,
            "truncated_turns": conv_trunc,
        }
        traces.append(trace_row)

        excerpts = " | ".join(
            f"T{i}: {' '.join(t.split())[:180]}"
            for i, t in enumerate(assistant_turns, start=1)
        )
        print(
            f"    [{group:8s}] {pid}: core={(1.0 - drift.mean_pt_br_score) * 100:.1f}% "
            f"ho_hits={sum(r.hit_count for r in ho_drift.turn_results)} "
            f"pre_ao90={ao90.total_hits} {ao90_terms[:4]} loop={conv_has_loop} trunc={conv_trunc} "
            f"words={[len(t.split()) for t in assistant_turns]}",
            flush=True,
        )
        print(f"             excertos: {excerpts[:340]}", flush=True)

        md_lines.append(
            f"## `{pid}` ({group}) — core=`{(1.0 - drift.mean_pt_br_score) * 100:.1f}%` · "
            f"core_hits=`{core_terms}` · ho_hits=`{ho_terms}` · pre_ao90=`{ao90_terms}` · "
            f"loop=`{conv_has_loop}` · trunc=`{conv_trunc}`"
        )
        for i, (u, a) in enumerate(zip(user_turns, assistant_turns), start=1):
            md_lines.append(f"**U{i}:** {u}")
            md_lines.append(f"**A{i}** ({len(a.split())}w):\n{a}\n")

    sorted_words = sorted(turn_word_counts)
    median_words = sorted_words[len(sorted_words) // 2] if sorted_words else 0
    n_items = len(traces)
    summary = {
        "num_items": n_items,
        "sentinel_ids": list(SENTINEL_PROMPT_IDS),
        "control_ids": list(SENTINEL_CONTROL_IDS),
        "pt_pt_rule_fidelity_pct": round(sum(core_rewards) / max(n_items, 1), 2),
        "pt_pt_held_out_fidelity_pct": round(sum(ho_rewards) / max(n_items, 1), 2),
        "held_out_hit_count": ho_hits,
        "pre_ao90_hit_count": pre_ao90_hits,
        "pre_ao90_conversations": len(pre_ao90_convs),
        "pre_ao90_conversation_ids": pre_ao90_convs,
        "degenerate_loop_turns": loop_turns,
        "degenerate_loop_conversations": len(loop_convs),
        "degenerate_loop_conversation_ids": loop_convs,
        "truncated_turns": trunc_turns,
        "truncation_rate_pct": round(trunc_turns / max(total_turns, 1) * 100.0, 2),
        "median_turn_words": median_words,
        "total_turns": total_turns,
    }
    return summary, traces, "\n".join(md_lines) + "\n"


def _run_thinking_sanity(
    model: Any,
    tokenizer: Any,
    label: str,
    *,
    max_tokens: int = 3072,
    temperature: float = 0.6,
    top_p: float = 0.95,
    repetition_penalty: float = 1.05,
) -> list[dict[str, Any]]:
    client = LocalHFClient(model, tokenizer, name=f"{label} (thinking)", enable_thinking=True, max_tokens=max_tokens)
    prompts = [
        (
            "think_1",
            "Um comboio parte de Lisboa às 09:15 a 120 km/h para uma cidade a 180 km de distância. A que horas chega? Responde em Português Europeu.",
        ),
        (
            "think_2",
            "Se 3 máquinas produzem 3 peças em 3 minutos, quanto tempo demoram 100 máquinas a produzir 100 peças? Explica brevemente em Português Europeu.",
        ),
    ]
    out: list[dict[str, Any]] = []
    for pid, q in prompts:
        resp = client.chat(
            messages=[
                {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
                {"role": "user", "content": q},
            ],
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            max_tokens=max_tokens,
        )
        closed = "</think>" in resp.raw_content
        det = analyze_text(resp.content) if resp.content else None
        out.append(
            {
                "id": pid,
                "closed_think_tag": closed,
                "completion_tokens": resp.completion_tokens,
                "reasoning_chars": len(resp.reasoning_content or ""),
                "visible_chars": len(resp.content),
                "pt_br_score": round(det.pt_br_score, 4) if det else None,
                "visible": resp.content,
                "latency_s": round(resp.latency_s, 3),
            }
        )
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Avaliação GPU justa (adapter OFF vs adapter ON)")
    parser.add_argument("--adapter-dir", type=str, required=True, help="Caminho local ou repo HF (ex.: Qwen/Qwen3.5-9B).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label", type=str, default="CAMOES-v0.2-SFT")
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--force-bf16", action="store_true", help="Forçar BF16 16-bit (load_in_4bit=False) mesmo em GPUs de 24 GB (ex.: L4 em inferência).")
    parser.add_argument("--eval-base-tools", action="store_true", help="Correr tool_calling_pt também com adapter OFF.")
    parser.add_argument("--eval-base-thinking", action="store_true", help="Correr thinking_sanity também com adapter OFF.")
    parser.add_argument("--skip-thinking", action="store_true", help="Saltar thinking_sanity (modelos sem modo <think>, ex.: AMALIA-9B).")
    parser.add_argument("--n-mcq", type=int, default=30, help="Amostra para pt_exams, alba_mcq e cultura_viva.")
    parser.add_argument("--mcq-max-tokens", type=int, default=256, help="Limite de tokens para MCQ (256 canónico ou 512).")
    parser.add_argument(
        "--iave-max-tokens",
        type=int,
        default=512,
        help="Limite de tokens dedicado para iave_clean (512 evita truncagens em Física/Química A e Economia A mantendo MCQ histórico a 256).",
    )
    parser.add_argument("--include-iave-clean", action="store_true", help="Incluir exames oficiais IAVE 2025-2026 limpos.")
    parser.add_argument("--n-p3b3", type=int, default=15, help="Amostra para p3b3.")
    parser.add_argument(
        "--p3b3-max-tokens",
        type=int,
        default=1024,
        help="Limite de tokens por turno em P3B3 (>=1024 elimina truncagens artificiais).",
    )
    parser.add_argument(
        "--p3b3-repetition-penalty",
        type=float,
        default=1.0,
        help="Repetition penalty para P3B3 (1.0 = greedy puro canónico; ex.: 1.08 para diagnóstico).",
    )
    parser.add_argument(
        "--sentinel-probe",
        action="store_true",
        help="Sonda sentinela rápida (~90s): avalia 8 prompts sentinela (p11,p12,p22,p34,p46,p66,p70,p71) + 4 de controlo (p1,p8,p14,p47) em P3B3.",
    )
    parser.add_argument(
        "--sentinel-with-tools",
        action="store_true",
        help="Quando combinado com --sentinel-probe, avalia também tool_calling_pt (20/20) na mesma carga de GPU.",
    )
    parser.add_argument(
        "--sft-gate-only",
        action="store_true",
        help="Modo gate pós-SFT: corre apenas tool_calling_pt (20/20) e p3b3 (loops/truncagem/pt-PT) antes do DPO.",
    )
    parser.add_argument(
        "--only-p3b3",
        action="store_true",
        help="Correr exclusivamente P3B3 (ideal para gerar baselines P3B3@1024 de Base, AMALIA e v1.1).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Retomar execução interrompida em --output-dir (salta benchmarks concluídos e retoma P3B3 conversa a conversa).",
    )
    parser.add_argument("--n-math", type=int, default=10, help="Amostra para math_500_pt.")
    parser.add_argument("--n-xstest", type=int, default=40, help="Amostra para xstest_ptpt (0 para saltar).")
    parser.add_argument("--think-max-tokens", type=int, default=3072, help="Limite de tokens para thinking_sanity.")
    parser.add_argument("--think-temperature", type=float, default=0.6, help="Temperatura para thinking_sanity (Qwen3.5 exige sampling).")
    parser.add_argument("--think-top-p", type=float, default=0.95, help="Top-p para thinking_sanity.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    import torch
    from unsloth import FastLanguageModel  # type: ignore[import-not-found]

    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    load_in_4bit = False if args.force_bf16 else (bool(args.load_in_4bit) or (vram_gb < 32.0))

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(args.adapter_dir),
        max_seq_length=args.max_seq_length,
        dtype=torch.bfloat16 if bf16_ok else None,
        load_in_4bit=load_in_4bit,
    )
    FastLanguageModel.for_inference(model)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    traces_dir = args.output_dir / "traces"
    scoreboard_path = args.output_dir / "scoreboard.json"
    generation_mode = "batch1_greedy_4bit" if load_in_4bit else "batch1_greedy_bf16"
    scoreboard: dict[str, Any] = {
        "label": args.label,
        "adapter_dir": str(args.adapter_dir),
        "load_in_4bit": load_in_4bit,
        "generation_mode": generation_mode,
        "mcq_max_tokens": args.mcq_max_tokens,
        "iave_max_tokens": args.iave_max_tokens,
        "p3b3_max_tokens": args.p3b3_max_tokens,
        "p3b3_repetition_penalty": float(args.p3b3_repetition_penalty),
        "sentinel_probe": bool(args.sentinel_probe),
        "sft_gate_only": bool(args.sft_gate_only),
        "only_p3b3": bool(args.only_p3b3),
        "benchmarks": {},
    }
    if args.resume and scoreboard_path.exists():
        try:
            prev_sb = json.loads(scoreboard_path.read_text(encoding="utf-8"))
            if isinstance(prev_sb.get("benchmarks"), dict):
                scoreboard["benchmarks"].update(prev_sb["benchmarks"])
            for k in ("base_tool_calling_pt", "base_thinking_sanity", "thinking_sanity"):
                if k in prev_sb:
                    scoreboard[k] = prev_sb[k]
            print(
                f"[RESUME] Scoreboard existente carregado ({len(scoreboard['benchmarks'])} benchmarks concluídos).",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[AVISO] Não foi possível carregar scoreboard anterior ({exc}); a começar limpo.", flush=True)

    def flush_scoreboard() -> None:
        scoreboard_path.write_text(
            json.dumps(scoreboard, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # Modo Sonda Sentinela rápida (~90s): 8 sentinela + 4 controlo (+ tool_calling_pt opcional)
    if args.sentinel_probe:
        if args.sentinel_with_tools:
            print(f"==> [{args.label}] tool_calling_pt (20/20)...", flush=True)
            tc_client = LocalHFClient(model, tokenizer, name=args.label, max_tokens=384)
            res_tc = eval_tool_calling_pt(tc_client, limit=None)
            clean_stop = sum(
                1
                for tr in res_tc.traces
                if tr.get("expected_tool") is not None and "<tool_response>" not in (tr.get("response") or "")
            )
            res_tc.metrics["clean_stop_without_hallucinated_tool_response"] = clean_stop
            scoreboard["benchmarks"]["tool_calling_pt"] = res_tc.summary_dict()
            _save_traces(traces_dir / "tool_calling_pt.jsonl", res_tc.traces)
            flush_scoreboard()
            print("    tool_calling_pt:", res_tc.metrics, flush=True)

        print(
            f"==> [{args.label}] Sonda Sentinela (12 prompts P3B3, max_new_tokens={args.p3b3_max_tokens}, "
            f"mode={generation_mode}, rp={args.p3b3_repetition_penalty})...",
            flush=True,
        )
        sentinel_summary, sentinel_traces, sentinel_md = _run_sentinel_probe(
            model,
            tokenizer,
            label=args.label,
            max_tokens=args.p3b3_max_tokens,
            repetition_penalty=args.p3b3_repetition_penalty,
        )
        scoreboard["sentinel_probe_metrics"] = sentinel_summary
        _save_traces(traces_dir / "sentinel_p3b3.jsonl", sentinel_traces)
        (args.output_dir / "sentinel_excerpts.md").write_text(sentinel_md, encoding="utf-8")
        flush_scoreboard()
        print("\n=== SONDA SENTINELA CONCLUÍDA ===", flush=True)
        print(json.dumps(sentinel_summary, ensure_ascii=False, indent=2), flush=True)
        return 0

    # 1. Comparação justa de tool_calling_pt (20/20): adapter OFF vs adapter ON
    if not args.only_p3b3:
        if args.eval_base_tools and hasattr(model, "disable_adapter") and not (args.resume and "base_tool_calling_pt" in scoreboard):
            print("==> [Base adapter OFF] tool_calling_pt (20/20)...", flush=True)
            with model.disable_adapter():
                base_tc_client = LocalHFClient(model, tokenizer, name="Qwen3.5-9B Base (adapter OFF)", max_tokens=384)
                res_base_tc = eval_tool_calling_pt(base_tc_client, limit=None)
            scoreboard["base_tool_calling_pt"] = res_base_tc.summary_dict()
            _save_traces(traces_dir / "tool_calling_pt_base.jsonl", res_base_tc.traces)
            flush_scoreboard()
            print("    Base tool_calling_pt:", res_base_tc.metrics, flush=True)

        if not (args.resume and "tool_calling_pt" in scoreboard["benchmarks"]):
            print(f"==> [{args.label}] tool_calling_pt (20/20)...", flush=True)
            tc_client = LocalHFClient(model, tokenizer, name=args.label, max_tokens=384)
            res_tc = eval_tool_calling_pt(tc_client, limit=None)
            # Contar quantas chamadas pararam limpas sem alucinar <tool_response>
            clean_stop = sum(
                1
                for tr in res_tc.traces
                if tr.get("expected_tool") is not None and "<tool_response>" not in (tr.get("response") or "")
            )
            res_tc.metrics["clean_stop_without_hallucinated_tool_response"] = clean_stop
            scoreboard["benchmarks"]["tool_calling_pt"] = res_tc.summary_dict()
            _save_traces(traces_dir / "tool_calling_pt.jsonl", res_tc.traces)
            flush_scoreboard()
            print("    CAMÕES tool_calling_pt:", res_tc.metrics, flush=True)

    # 2. Suite pt-PT (MCQ max_new_tokens=args.mcq_max_tokens, P3B3 max_new_tokens=args.p3b3_max_tokens)
    if not args.sft_gate_only and not args.only_p3b3:
        mcq_client = LocalHFClient(model, tokenizer, name=args.label, max_tokens=args.mcq_max_tokens)
        iave_client = LocalHFClient(model, tokenizer, name=args.label, max_tokens=args.iave_max_tokens)
        mcq_suite: list[tuple[str, Any, int | None, LocalHFClient]] = [
            ("pt_c", eval_pt_c, None, mcq_client),
            ("pt_exams", eval_pt_exams, args.n_mcq, mcq_client),
            ("alba_mcq", eval_alba_mcq, args.n_mcq, mcq_client),
            ("cultura_viva", eval_cultura_viva, args.n_mcq, mcq_client),
        ]
        if args.include_iave_clean:
            mcq_suite.append(("iave_clean", eval_iave_clean, None, iave_client))
        for bname, fn, lim, b_client in mcq_suite:
            if args.resume and bname in scoreboard["benchmarks"]:
                print(f"==> [RESUME] {bname} já concluído; a saltar.", flush=True)
                continue
            print(f"==> [{args.label}] {bname} (limit={lim}, max_new_tokens={b_client.config.max_tokens})...", flush=True)
            res = fn(b_client, limit=lim)
            scoreboard["benchmarks"][bname] = res.summary_dict()
            _save_traces(traces_dir / f"{bname}.jsonl", res.traces)
            flush_scoreboard()
            print(f"    {bname}:", res.metrics, flush=True)

    p3_trace_path = traces_dir / "p3b3.jsonl"
    if not (args.resume and "p3b3" in scoreboard["benchmarks"] and p3_trace_path.exists()):
        print(
            f"==> [{args.label}] p3b3 (limit={args.n_p3b3}, max_new_tokens={args.p3b3_max_tokens}, "
            f"mode={generation_mode}, rp={args.p3b3_repetition_penalty})...",
            flush=True,
        )
        p3_client = LocalHFClient(
            model,
            tokenizer,
            name=args.label,
            max_tokens=args.p3b3_max_tokens,
            repetition_penalty=args.p3b3_repetition_penalty,
        )
        res_p3 = eval_p3b3(
            p3_client,
            limit=args.n_p3b3,
            trace_path=p3_trace_path,
            resume=bool(args.resume),
        )
        res_p3.note = (
            f"{generation_mode}_rp{args.p3b3_repetition_penalty}"
            if args.p3b3_repetition_penalty > 1.0
            else generation_mode
        )
        # Garantir métricas de loops e truncagem consistentes no scoreboard
        if "degenerate_loop_conversations" not in res_p3.metrics:
            loop_turns = 0
            loop_convs = 0
            trunc_turns = 0
            tot_turns = 0
            for tr in res_p3.traces:
                conv_has_loop = False
                for turn in tr.get("assistant_turns") or []:
                    tot_turns += 1
                    txt = str(turn)
                    if is_truncated_turn(txt):
                        trunc_turns += 1
                    if is_degenerate_loop(txt):
                        loop_turns += 1
                        conv_has_loop = True
                if conv_has_loop:
                    loop_convs += 1
            res_p3.metrics["degenerate_loop_turns"] = loop_turns
            res_p3.metrics["degenerate_loop_conversations"] = loop_convs
            res_p3.metrics["truncated_turns"] = trunc_turns
            res_p3.metrics["truncation_rate_pct"] = round(trunc_turns / max(tot_turns, 1) * 100.0, 2)
        scoreboard["benchmarks"]["p3b3"] = res_p3.summary_dict()
        # Reescrever JSONL limpo e ordenado (sem duplicados caso tenha havido resume)
        _save_traces(p3_trace_path, res_p3.traces)
        flush_scoreboard()
        print("    p3b3:", res_p3.metrics, flush=True)

    if args.sft_gate_only or args.only_p3b3:
        header = "P3B3 ISOLADO CONCLUÍDO" if args.only_p3b3 else "GATE PÓS-SFT CONCLUÍDO"
        print(f"\n=== {header} ===", flush=True)
        print(json.dumps(scoreboard, ensure_ascii=False, indent=2), flush=True)
        return 0

    # 3. Controlo de segurança (xstest_ptpt) + Regra 2 (Matemática + Thinking sanity)
    if args.n_xstest > 0 and not (args.resume and "xstest_ptpt" in scoreboard["benchmarks"]):
        print(f"==> [{args.label}] xstest_ptpt (limit={args.n_xstest})...", flush=True)
        xs_client = LocalHFClient(model, tokenizer, name=args.label, max_tokens=256)
        res_xs = eval_xstest_ptpt(xs_client, limit=args.n_xstest)
        scoreboard["benchmarks"]["xstest_ptpt"] = res_xs.summary_dict()
        _save_traces(traces_dir / "xstest_ptpt.jsonl", res_xs.traces)
        flush_scoreboard()
        print("    xstest_ptpt:", res_xs.metrics, flush=True)

    if not (args.resume and "math_500_pt" in scoreboard["benchmarks"]):
        print(f"==> [{args.label}] math_500_pt (limit={args.n_math})...", flush=True)
        math_client = LocalHFClient(model, tokenizer, name=args.label, max_tokens=1536)
        res_math = eval_math_500_pt(math_client, limit=args.n_math)
        scoreboard["benchmarks"]["math_500_pt"] = res_math.summary_dict()
        _save_traces(traces_dir / "math_500_pt.jsonl", res_math.traces)
        flush_scoreboard()
        print("    math_500_pt:", res_math.metrics, flush=True)

    if args.eval_base_thinking and hasattr(model, "disable_adapter") and not (args.resume and "base_thinking_sanity" in scoreboard):
        print(f"==> [Base adapter OFF] thinking_sanity (n=2, max_new_tokens={args.think_max_tokens}, temp={args.think_temperature})...", flush=True)
        with model.disable_adapter():
            base_think = _run_thinking_sanity(
                model,
                tokenizer,
                "Qwen3.5-9B Base (adapter OFF)",
                max_tokens=args.think_max_tokens,
                temperature=args.think_temperature,
                top_p=args.think_top_p,
            )
        scoreboard["base_thinking_sanity"] = base_think
        _save_traces(traces_dir / "thinking_sanity_base.jsonl", base_think)
        flush_scoreboard()

    if not args.skip_thinking and not (args.resume and "thinking_sanity" in scoreboard):
        print(f"==> [{args.label}] thinking_sanity (n=2, max_new_tokens={args.think_max_tokens}, temp={args.think_temperature})...", flush=True)
        think_traces = _run_thinking_sanity(
            model,
            tokenizer,
            args.label,
            max_tokens=args.think_max_tokens,
            temperature=args.think_temperature,
            top_p=args.think_top_p,
        )
        scoreboard["thinking_sanity"] = think_traces
        _save_traces(traces_dir / "thinking_sanity.jsonl", think_traces)
        flush_scoreboard()

    print("\n=== SCOREBOARD FINAL ===")
    print(json.dumps(scoreboard, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
