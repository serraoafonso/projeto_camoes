#!/usr/bin/env python3
"""Avaliação dedicada do modo `<think>` (Regra 2 — Projeto CAMÕES).

Compara a integridade do modo de raciocínio nativo (`enable_thinking=True`) do modelo
base (`Qwen/Qwen3.5-9B`) vs `CAMÕES-v1.1-BF16` usando *sampling* recomendado pelo Qwen3.5
(`temperature=0.6`, `top_p=0.95`, `repetition_penalty=1.05`, nunca *greedy* — ver AGENTS.md):
- 12 problemas de `math_500_pt` (precisão matemática + fecho `</think>` + fidelidade pt-PT);
- 12 questões de `pt_exams` (precisão MCQ + fecho `</think>` + fidelidade pt-PT).

Guarda traces JSONL completos e sumário JSON reprodutível (Regras 1, 2 e 4).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from camoes.data import load_math_500_pt, load_pt_exams
from camoes.detector import analyze_text
from camoes.eval.benchmarks import LETTERS, _format_mcq_options
from camoes.eval.extractors import (
    extract_math_answer,
    extract_mcq_letter,
    math_answers_equivalent,
)
from camoes.eval.prompts import (
    DEFAULT_PT_PT_SYSTEM_PROMPT,
    MATH_PROMPT_TEMPLATE,
    MCQ_PROMPT_TEMPLATE,
)


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", s).strip("_").lower()


def _generate_thinking_ollama(
    ollama_model: str,
    messages: list[dict[str, str]],
    *,
    ollama_url: str = "http://localhost:11434",
    max_new_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.95,
    presence_penalty: float = 1.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Chama `/api/chat` nativo do Ollama com `think: true` (preserva `thinking` + `content`)."""
    import urllib.request

    payload = {
        "model": ollama_model,
        "messages": messages,
        "stream": False,
        "think": True,
        "options": {
            "num_ctx": max(8192, int(max_new_tokens) + 1024),
            "num_predict": int(max_new_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "presence_penalty": float(presence_penalty),
            "seed": int(seed),
        },
    }
    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    latency = time.perf_counter() - t0

    msg = data.get("message") or {}
    reasoning = (msg.get("thinking") or "").strip()
    visible = (msg.get("content") or "").strip()

    # Se o modelo emitiu <think> inline em vez de campo separado
    if not reasoning and "<think>" in visible:
        if "</think>" in visible:
            r_part, v_part = visible.split("</think>", 1)
            reasoning = r_part.replace("<think>", "").strip()
            visible = v_part.strip()
        else:
            reasoning = visible.replace("<think>", "").strip()
            visible = ""

    # No Ollama com parser nativo `qwen3.5`, `thinking` preenchido + `content` não vazio
    # implica fecho limpo do bloco `</think>`.
    closed = bool(visible) and (bool(reasoning) or data.get("done_reason") == "stop")
    return {
        "closed_think_tag": closed,
        "reasoning": reasoning,
        "visible": visible,
        "raw_text": f"<think>\n{reasoning}\n</think>\n{visible}" if reasoning else visible,
        "prompt_tokens": int(data.get("prompt_eval_count") or 0),
        "completion_tokens": int(data.get("eval_count") or 0),
        "done_reason": data.get("done_reason"),
        "latency_s": round(latency, 3),
    }


def _generate_thinking(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.95,
    repetition_penalty: float = 1.05,
) -> dict[str, Any]:
    import torch

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    inputs = text_tok([prompt_text], return_tensors="pt", add_special_tokens=False).to(model.device)
    prompt_len = int(inputs["input_ids"].shape[1])

    eos_id = getattr(text_tok, "eos_token_id", None)
    pad_id = getattr(text_tok, "pad_token_id", None) or eos_id

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=True,
            temperature=float(temperature),
            top_p=float(top_p),
            repetition_penalty=float(repetition_penalty),
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )
    latency = time.perf_counter() - t0
    gen_ids = outputs[0][prompt_len:]
    raw_text = text_tok.decode(gen_ids, skip_special_tokens=True)

    closed = "</think>" in raw_text
    if closed:
        reasoning_part, visible_part = raw_text.split("</think>", 1)
        reasoning = reasoning_part.replace("<think>", "").strip()
        visible = visible_part.strip()
    else:
        reasoning = raw_text.replace("<think>", "").strip()
        visible = ""

    return {
        "closed_think_tag": closed,
        "reasoning": reasoning,
        "visible": visible,
        "raw_text": raw_text,
        "prompt_tokens": prompt_len,
        "completion_tokens": int(len(gen_ids)),
        "latency_s": round(latency, 3),
    }


def run_thinking_eval(
    generate_fn: Any,
    *,
    label: str,
    math_limit: int = 12,
    exams_limit: int = 12,
    decoding_meta: dict[str, Any] | None = None,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    traces: list[dict[str, Any]] = []

    # 1. MATH-500 pt-PT em modo <think>
    math_items = load_math_500_pt(limit=math_limit)
    math_ok = 0
    math_closed = 0
    math_pt_scores: list[float] = []

    for idx, item in enumerate(math_items):
        prompt = MATH_PROMPT_TEMPLATE.format(problem=item["problem"])
        gen = generate_fn(
            [
                {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
        )
        pred = extract_math_answer(gen["visible"]) if gen["visible"] else None
        expected = str(item["answer"]).strip()
        is_ok = bool(pred is not None and math_answers_equivalent(pred, expected))
        if is_ok:
            math_ok += 1
        if gen["closed_think_tag"]:
            math_closed += 1
        det = analyze_text(gen["visible"]) if gen["visible"] else None
        pt_fidelity = round((1.0 - det.pt_br_score) * 100.0, 2) if det else None
        if pt_fidelity is not None:
            math_pt_scores.append(pt_fidelity)

        traces.append(
            {
                "suite": "math_500_pt_think",
                "id": item.get("unique_id", f"math_{idx}"),
                "expected": expected,
                "predicted": pred,
                "correct": is_ok,
                "closed_think_tag": gen["closed_think_tag"],
                "pt_pt_fidelity_pct": pt_fidelity,
                "pt_br_hits": [m.matched for m in det.matches] if det else [],
                "reasoning_chars": len(gen["reasoning"]),
                "visible_chars": len(gen["visible"]),
                "completion_tokens": gen["completion_tokens"],
                "latency_s": gen["latency_s"],
                "visible_response": gen["visible"],
                "reasoning_excerpt": gen["reasoning"][:500],
            }
        )
        print(
            f"[{label}] math {idx + 1}/{len(math_items)}: ok={is_ok} closed={gen['closed_think_tag']} "
            f"tokens={gen['completion_tokens']} pt_pt={pt_fidelity}%",
            flush=True,
        )

    # 2. PT-Exams em modo <think>
    exam_items = load_pt_exams(limit=exams_limit)
    exam_ok = 0
    exam_closed = 0
    exam_pt_scores: list[float] = []

    for idx, item in enumerate(exam_items):
        choices = item["choices"]
        valid_letters = LETTERS[: len(choices)]
        ans = item["answer"]
        expected = LETTERS[int(ans)] if isinstance(ans, int) else str(ans).strip().upper()
        prompt = MCQ_PROMPT_TEMPLATE.format(
            question=item["question"],
            options=_format_mcq_options(choices),
        )
        gen = generate_fn(
            [
                {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
        )
        pred = extract_mcq_letter(gen["visible"], valid_letters=valid_letters) if gen["visible"] else None
        is_ok = pred == expected
        if is_ok:
            exam_ok += 1
        if gen["closed_think_tag"]:
            exam_closed += 1
        det = analyze_text(gen["visible"]) if gen["visible"] else None
        pt_fidelity = round((1.0 - det.pt_br_score) * 100.0, 2) if det else None
        if pt_fidelity is not None:
            exam_pt_scores.append(pt_fidelity)

        traces.append(
            {
                "suite": "pt_exams_think",
                "id": item.get("id", f"exam_{idx}"),
                "subject": item.get("subject", "unknown"),
                "expected": expected,
                "predicted": pred,
                "correct": is_ok,
                "closed_think_tag": gen["closed_think_tag"],
                "pt_pt_fidelity_pct": pt_fidelity,
                "pt_br_hits": [m.matched for m in det.matches] if det else [],
                "reasoning_chars": len(gen["reasoning"]),
                "visible_chars": len(gen["visible"]),
                "completion_tokens": gen["completion_tokens"],
                "latency_s": gen["latency_s"],
                "visible_response": gen["visible"],
                "reasoning_excerpt": gen["reasoning"][:500],
            }
        )
        print(
            f"[{label}] exam {idx + 1}/{len(exam_items)}: ok={is_ok} closed={gen['closed_think_tag']} "
            f"tokens={gen['completion_tokens']} pt_pt={pt_fidelity}%",
            flush=True,
        )

    total_n = len(math_items) + len(exam_items)
    total_ok = math_ok + exam_ok
    total_closed = math_closed + exam_closed
    all_pt = math_pt_scores + exam_pt_scores

    summary = {
        "label": label,
        "seed": seed,
        "decoding": decoding_meta or {"enable_thinking": True},
        "overall": {
            "n": total_n,
            "correct": total_ok,
            "accuracy_pct": round(total_ok / total_n * 100.0, 2) if total_n else 0.0,
            "closed_think_count": total_closed,
            "closed_think_pct": round(total_closed / total_n * 100.0, 2) if total_n else 0.0,
            "mean_pt_pt_fidelity_pct": round(sum(all_pt) / len(all_pt), 2) if all_pt else 0.0,
            "mean_completion_tokens": round(
                sum(t["completion_tokens"] for t in traces) / len(traces), 1
            )
            if traces
            else 0.0,
        },
        "math_500_pt_think": {
            "n": len(math_items),
            "correct": math_ok,
            "accuracy_pct": round(math_ok / len(math_items) * 100.0, 2) if math_items else 0.0,
            "closed_think_count": math_closed,
            "closed_think_pct": round(math_closed / len(math_items) * 100.0, 2) if math_items else 0.0,
            "mean_pt_pt_fidelity_pct": round(sum(math_pt_scores) / len(math_pt_scores), 2)
            if math_pt_scores
            else 0.0,
        },
        "pt_exams_think": {
            "n": len(exam_items),
            "correct": exam_ok,
            "accuracy_pct": round(exam_ok / len(exam_items) * 100.0, 2) if exam_items else 0.0,
            "closed_think_count": exam_closed,
            "closed_think_pct": round(exam_closed / len(exam_items) * 100.0, 2) if exam_items else 0.0,
            "mean_pt_pt_fidelity_pct": round(sum(exam_pt_scores) / len(exam_pt_scores), 2)
            if exam_pt_scores
            else 0.0,
        },
    }
    return summary, traces


def main() -> int:
    parser = argparse.ArgumentParser(description="Avaliação dedicada do modo <think> (Regra 2)")
    parser.add_argument("--model-path", type=str, default=None, help="Modelo HF ou caminho local BF16.")
    parser.add_argument("--ollama-model", type=str, default=None, help="Nome do modelo no Ollama local (ex.: camoes-v1.1:q8_0).")
    parser.add_argument("--ollama-url", type=str, default="http://localhost:11434")
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--math-limit", type=int, default=12)
    parser.add_argument("--exams-limit", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--presence-penalty", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if bool(args.model_path) == bool(args.ollama_model):
        raise ValueError("Indica exatamente um de `--model-path` ou `--ollama-model`.")

    if args.ollama_model:
        print(f"A avaliar modelo Ollama em modo <think>: {args.ollama_model}", flush=True)
        decoding_meta = {
            "backend": "ollama",
            "ollama_model": args.ollama_model,
            "enable_thinking": True,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "presence_penalty": args.presence_penalty,
            "max_new_tokens": args.max_new_tokens,
        }

        def _gen(messages: list[dict[str, str]]) -> dict[str, Any]:
            return _generate_thinking_ollama(
                args.ollama_model,
                messages,
                ollama_url=args.ollama_url,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                presence_penalty=args.presence_penalty,
                seed=args.seed,
            )
    else:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        print(f"A carregar modelo BF16: {args.model_path}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False)
        cfg = AutoConfig.from_pretrained(args.model_path, trust_remote_code=False)
        archs = list(getattr(cfg, "architectures", None) or [])
        if any("ConditionalGeneration" in a or "VL" in a for a in archs):
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(
                args.model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                args.model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
        model.eval()
        decoding_meta = {
            "backend": "transformers_bf16",
            "model_path": args.model_path,
            "enable_thinking": True,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
            "max_new_tokens": args.max_new_tokens,
        }

        def _gen(messages: list[dict[str, str]]) -> dict[str, Any]:
            return _generate_thinking(
                model,
                tokenizer,
                messages,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
            )

    summary, traces = run_thinking_eval(
        _gen,
        label=args.label,
        math_limit=args.math_limit,
        exams_limit=args.exams_limit,
        decoding_meta=decoding_meta,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    slug = _slug(args.label)
    summary_path = args.output_dir / f"thinking_eval_{slug}.json"
    traces_path = args.output_dir / f"traces_thinking_{slug}.jsonl"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with traces_path.open("w", encoding="utf-8") as fh:
        for row in traces:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nResumo guardado em {summary_path}:", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
