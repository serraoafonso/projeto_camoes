#!/usr/bin/env python3
"""Avaliação concorrente de alta velocidade via vLLM (OpenAI-compatible) para `Qwen/Qwen4-35B-A3B`.

Usa um motor `Capture -> Parallel vLLM -> Replay` sobre as funções oficiais de
`camoes.eval.benchmarks`, garantindo:
1. **Paridade 100% exata** com o Placar CAMÕES (mesmos prompts, extratores, detetor `core` +
   `held_out` + `ao90.py`, deteção de loops e truncagem — zero lógica duplicada).
2. **Batching concorrente real** (`--concurrency 12`) contra `vllm serve` (ou qualquer endpoint
   OpenAI-compatible como OpenRouter), acelerando a avaliação completa em ~15×–30× face ao
   PyTorch *eager* `batch=1`.
3. **Suporte nativo a Qwen4 (`chat_template_kwargs: {reasoning_effort, enable_thinking}`) e
   `tool_calls` estruturados + fallback XML `<tool_call>/<function=...>`.**
4. **Avaliação simultânea do teto OPCD (`--also-p3b3-ceiling`)** e fusão opcional com resultados
   já corridos (`--merge-from scoreboard.json`).

Uso típico (Colab A100 80 GB com `vllm serve` a correr na porta 8000):
    python3 scripts/eval_qwen4_vllm.py \\
      --base-url http://127.0.0.1:8000/v1 \\
      --model Qwen/Qwen4-35B-A3B \\
      --benchmarks tool_calling_pt,cultura_viva,pt_exams,iave_clean,xstest_ptpt,p3b3,math_500_pt \\
      --also-p3b3-ceiling \\
      --concurrency 12 \\
      --out-dir results/qwen4_35b_baseline_vllm
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from camoes.clients.llm import LLMResponse, ModelConfig, ToolCallRecord, split_thinking  # noqa: E402
from camoes.data import load_p3b3  # noqa: E402
from camoes.eval.benchmarks import (  # noqa: E402
    eval_alba_mcq,
    eval_cultura_viva,
    eval_cultura_viva_10d,
    eval_iave_clean,
    eval_math_500_pt,
    eval_p3b3,
    eval_pt_c,
    eval_pt_exams,
    eval_pt_exams_6s,
    eval_tool_calling_pt,
    eval_xstest_ptpt,
)
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT  # noqa: E402
from eval_adapter_gpu import parse_qwen35_tool_calls  # noqa: E402
from eval_qwen4_gpu import DISTILLATION_SYSTEM_PROMPT_PTPT, SUPPORTED_EFFORTS  # noqa: E402


def build_vllm_serve_command(
    model_id: str = "Qwen/Qwen4-35B-A3B",
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.94,
    dtype: str = "bfloat16",
    text_only: bool = True,
) -> list[str]:
    """Constrói o comando oficial `vllm serve` para `Qwen/Qwen4-35B-A3B` em 1× GPU 80 GB (A100/H100).

    O vLLM (>= 0.36 nightly) faz *offload* automático da tabela N-gram/PLE (41 GB em BF16) para
    a RAM do host por omissão; `--language-model-only` poupa mais ~2 GiB ao dispensar a torre visual.
    """
    cmd = [
        "vllm",
        "serve",
        model_id,
        "--host",
        host,
        "--port",
        str(port),
        "--trust-remote-code",
        "--dtype",
        dtype,
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--enable-prefix-caching",
        "--disable-flashinfer-autotune",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen4",
        "--reasoning-parser",
        "qwen4",
    ]
    if text_only:
        cmd.append("--language-model-only")
    return cmd


class Qwen4OpenAIClient:
    """Cliente OpenAI-compatible (vLLM / SGLang / OpenRouter) com suporte nativo a Qwen4."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str = "EMPTY",
        name: str | None = None,
        system_prompt: str | None = None,
        reasoning_effort: str = "off",
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        timeout: float = 300.0,
        max_retries: int = 3,
        is_openrouter: bool = False,
        model_family: str = "qwen4",
        seed: int | None = 42,
    ) -> None:
        valid_efforts = set(SUPPORTED_EFFORTS) | {"xhigh"}
        if reasoning_effort not in valid_efforts:
            raise ValueError(f"reasoning_effort inválido: {reasoning_effort!r}")
        self.reasoning_effort = reasoning_effort
        self.top_p = top_p
        self.top_k = top_k
        self.max_retries = max_retries
        self.is_openrouter = is_openrouter
        self.model_family = model_family
        self.seed = seed
        self.config = ModelConfig(
            name=name or model,
            model=model,
            base_url=base_url,
            default_api_key=api_key,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            timeout=timeout,
            supports_tools=True,
        )
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def _build_extra_body(self) -> dict[str, Any]:
        if self.model_family == "generic":
            return {}
        if self.is_openrouter:
            effort = "none" if self.reasoning_effort == "off" else self.reasoning_effort
            return {"reasoning": {"effort": effort}}
        if self.model_family == "muse_glimmer":
            effort = "low" if self.reasoning_effort == "off" else self.reasoning_effort
            extra: dict[str, Any] = {
                "chat_template_kwargs": {
                    "reasoning_effort": effort,
                }
            }
            if self.top_k > 0:
                extra["top_k"] = self.top_k
            return extra
        # vLLM / SGLang com Qwen4ChatEncoder
        extra = {
            "chat_template_kwargs": {
                "enable_thinking": self.reasoning_effort != "off",
                "reasoning_effort": self.reasoning_effort,
                "preserve_thinking": self.reasoning_effort != "off",
            }
        }
        if self.reasoning_effort != "off":
            extra["top_k"] = self.top_k
        return extra

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        max_new = self.config.max_tokens if max_tokens is None else max_tokens
        temp = self.config.temperature if temperature is None else temperature
        if self.reasoning_effort != "off" and temp <= 0.0:
            temp = 1.0

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": serialize_tool_call_arguments(messages),
            "temperature": float(temp),
            "max_tokens": int(max_new),
            "extra_body": self._build_extra_body(),
        }
        if self.seed is not None:
            payload["seed"] = int(self.seed)
        if temp > 0.0:
            payload["top_p"] = float(self.top_p)
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                completion = self._client.chat.completions.create(**payload)
                latency = time.perf_counter() - t0
                msg = completion.choices[0].message
                raw_content = msg.content or ""
                visible, inline_reasoning = split_thinking(raw_content)
                ext_reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
                reasoning = ext_reasoning or inline_reasoning

                parsed_tools: list[ToolCallRecord] = []
                if getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        raw_args = tc.function.arguments or "{}"
                        parse_err: str | None = None
                        try:
                            args_dict = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                            if not isinstance(args_dict, dict):
                                args_dict = {"_value": args_dict}
                        except Exception as exc:
                            args_dict = {}
                            parse_err = str(exc)
                        parsed_tools.append(
                            ToolCallRecord(
                                name=tc.function.name,
                                arguments=args_dict,
                                raw_arguments=raw_args if isinstance(raw_args, str) else json.dumps(raw_args),
                                parse_error=parse_err,
                            )
                        )
                elif tools and ("<tool_call>" in visible or "<function=" in visible):
                    # Fallback seguro caso o servidor devolva XML Qwen4 em `content`
                    to_parse = (
                        visible
                        if "<tool_call>" in visible
                        else visible.replace("<function=", "<tool_call><function=").replace(
                            "</function>", "</function></tool_call>"
                        )
                    )
                    parsed_tools, visible = parse_qwen35_tool_calls(to_parse, tools=tools)

                usage = getattr(completion, "usage", None)
                return LLMResponse(
                    content=visible,
                    raw_content=raw_content,
                    reasoning_content=reasoning,
                    tool_calls=parsed_tools,
                    prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                    completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
                    latency_s=latency,
                    model=getattr(completion, "model", self.config.model),
                    finish_reason=getattr(completion.choices[0], "finish_reason", None),
                )
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2.0 * (attempt + 1), 6.0))
        raise RuntimeError(f"Falha após {self.max_retries} tentativas no servidor vLLM/API: {last_err}") from last_err


def serialize_tool_call_arguments(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Devolve cópia das mensagens com `tool_calls[].function.arguments` em string JSON.

    Os dados de treino guardam `arguments` como `dict` (exigido pelo chat template), mas a API
    OpenAI/vLLM só aceita string: um `dict` no histórico dá `HTTP 400`.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        if not m.get("tool_calls"):
            out.append(m)
            continue
        calls = []
        for tc in m["tool_calls"]:
            fn = dict(tc["function"])
            if not isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.dumps(fn.get("arguments") or {}, ensure_ascii=False)
            calls.append({**tc, "function": fn})
        out.append({**m, "tool_calls": calls})
    return out


class _CaptureClient:
    """Captura pedidos de `eval_<bench>` em seco (sem rede) para execução paralela."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        return LLMResponse(content="A", raw_content="A", latency_s=0.0, model=self.config.model)


class _ReplayClient:
    """Reproduz respostas pré-calculadas em ordem exata dentro de `eval_<bench>`."""

    def __init__(self, config: ModelConfig, responses: list[LLMResponse]) -> None:
        self.config = config
        self._responses = responses
        self._idx = 0

    def chat(self, *args: Any, **kwargs: Any) -> LLMResponse:
        del args, kwargs
        resp = self._responses[self._idx]
        self._idx += 1
        return resp


def run_single_turn_benchmark_concurrent(
    bench_fn: Any,
    client: Qwen4OpenAIClient,
    *,
    limit: int | None,
    concurrency: int,
    label: str,
) -> Any:
    """Executa qualquer benchmark single-turn oficial de `camoes.eval.benchmarks` em paralelo."""
    cap = _CaptureClient(client.config)
    bench_fn(cap, limit=limit)
    total = len(cap.calls)
    if total == 0:
        return bench_fn(client, limit=limit)

    responses: list[LLMResponse | None] = [None] * total
    done = 0
    t0 = time.perf_counter()

    def _run_one(idx: int) -> tuple[int, LLMResponse]:
        c = cap.calls[idx]
        resp = client.chat(
            messages=c["messages"],
            temperature=c["temperature"],
            max_tokens=c["max_tokens"],
            tools=c["tools"],
            tool_choice=c["tool_choice"],
        )
        return idx, resp

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futs = [ex.submit(_run_one, i) for i in range(total)]
        for fut in as_completed(futs):
            idx, resp = fut.result()
            responses[idx] = resp
            done += 1
            if done % max(1, min(25, total // 4 or 1)) == 0 or done == total:
                elapsed = max(0.01, time.perf_counter() - t0)
                print(
                    f"  [{label}] {done}/{total} ({done / elapsed:.2f} itens/s, {elapsed:.1f}s)",
                    flush=True,
                )

    replay = _ReplayClient(client.config, [r for r in responses if r is not None])
    return bench_fn(replay, limit=limit)


def _load_existing_multiturn_traces(trace_path: Path) -> dict[str, dict[str, Any]]:
    """Carrega conversas já concluídas de um trace JSONL (ignora linhas corrompidas no fim)."""
    existing: dict[str, dict[str, Any]] = {}
    if not trace_path.exists():
        return existing
    for raw in trace_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        cid = row.get("id")
        if cid is not None and isinstance(row.get("assistant_turns"), list):
            existing[str(cid)] = row
    return existing


def _append_trace_line(trace_path: Path, row: dict[str, Any]) -> None:
    """Anexa uma conversa terminada imediatamente ao JSONL com `flush` + `fsync`."""
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def run_p3b3_concurrent(
    client: Qwen4OpenAIClient,
    *,
    trace_path: Path,
    limit: int | None,
    concurrency: int,
    label: str,
    resume: bool = False,
) -> Any:
    """Executa conversas multi-turno P3B3 em paralelo, gravando cada conversa logo que termina (com `--resume`)."""
    items = load_p3b3(limit=limit)
    sys_prompt = client.config.system_prompt or DEFAULT_PT_PT_SYSTEM_PROMPT
    total = len(items)
    rows: list[dict[str, Any] | None] = [None] * total
    done = 0
    t0 = time.perf_counter()

    existing = _load_existing_multiturn_traces(trace_path) if resume else {}
    pending: list[tuple[int, dict[str, Any]]] = []
    for i, item in enumerate(items):
        cid = str(item["id"])
        expected_n = len(item["conversation"])
        prev = existing.get(cid)
        if prev is not None and len(prev.get("assistant_turns") or []) == expected_n:
            rows[i] = {
                "id": item["id"],
                "user_turns": list(item["conversation"]),
                "assistant_turns": list(prev["assistant_turns"]),
                "turn_latencies_s": list(prev.get("turn_latencies_s") or [0.0] * expected_n),
                "turn_reasoning_contents": list(prev.get("turn_reasoning_contents") or [None] * expected_n),
                "turn_finish_reasons": list(prev.get("turn_finish_reasons") or [None] * expected_n),
            }
            done += 1
        else:
            pending.append((i, item))

    trace_path.parent.mkdir(parents=True, exist_ok=True)
    if not resume:
        trace_path.write_text("", encoding="utf-8")
    elif done > 0:
        print(f"  [{label}] [RESUME] Reutilizadas {done}/{total} conversas já gravadas em {trace_path.name}.", flush=True)

    def _run_conv(idx: int, item: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        user_turns = list(item["conversation"])
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        assistant_turns: list[str] = []
        turn_latencies: list[float] = []
        turn_reasonings: list[str | None] = []
        turn_finish_reasons: list[str | None] = []
        for u in user_turns:
            messages.append({"role": "user", "content": u})
            resp = client.chat(messages=messages, max_tokens=client.config.max_tokens)
            assistant_turns.append(resp.content)
            turn_latencies.append(round(resp.latency_s, 3))
            turn_reasonings.append(resp.reasoning_content)
            turn_finish_reasons.append(resp.finish_reason)
            messages.append({"role": "assistant", "content": resp.content})
        return idx, {
            "id": item["id"],
            "user_turns": user_turns,
            "assistant_turns": assistant_turns,
            "turn_latencies_s": turn_latencies,
            "turn_reasoning_contents": turn_reasonings,
            "turn_finish_reasons": turn_finish_reasons,
        }

    if pending:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            futs = [ex.submit(_run_conv, i, item) for i, item in pending]
            for fut in as_completed(futs):
                idx, row = fut.result()
                rows[idx] = row
                _append_trace_line(trace_path, row)
                done += 1
                if done % 10 == 0 or done == total:
                    elapsed = max(0.01, time.perf_counter() - t0)
                    print(
                        f"  [{label}] {done}/{total} conversas ({done / elapsed:.2f} convs/s, {elapsed:.1f}s)",
                        flush=True,
                    )

    # Pontuar com `eval_p3b3` oficial via _ReplayClient (zero chamadas HTTP extras!)
    replay_responses: list[LLMResponse] = []
    for row in rows:
        if row is None:
            continue
        for content, lat, rc, fr in zip(
            row["assistant_turns"],
            row["turn_latencies_s"],
            row["turn_reasoning_contents"],
            row["turn_finish_reasons"],
            strict=True,
        ):
            replay_responses.append(
                LLMResponse(
                    content=content,
                    raw_content=content,
                    reasoning_content=rc,
                    latency_s=float(lat),
                    model=client.config.model,
                    finish_reason=fr,
                )
            )
    replay = _ReplayClient(client.config, replay_responses)
    res = eval_p3b3(replay, limit=limit, trace_path=trace_path)
    # Reescrever trace final enriquecido em ordem canónica de forma atómica
    tmp_p = trace_path.with_suffix(".jsonl.tmp")
    with tmp_p.open("w", encoding="utf-8") as fh:
        for row in res.traces:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_p.replace(trace_path)
    return res


def run_custom_multiturn_concurrent(
    client: Qwen4OpenAIClient,
    *,
    jsonl_path: Path,
    trace_path: Path,
    limit: int | None,
    concurrency: int,
    label: str,
    use_system_prompt: bool | None = True,
    resume: bool = False,
) -> Any:
    """Executa um conjunto multi-turno local gravando cada conversa assim que termina (com `--resume` por conversa)."""
    from camoes.detector import analyze_conversation, analyze_conversation_pre_ao90
    from camoes.eval.benchmarks import BenchmarkResult
    from camoes.eval.stats import is_degenerate_loop, is_truncated_turn

    items = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None:
        items = items[:limit]
    default_sys_prompt = client.config.system_prompt or DEFAULT_PT_PT_SYSTEM_PROMPT
    total = len(items)
    rows: list[dict[str, Any] | None] = [None] * total
    done = 0
    t0 = time.perf_counter()

    existing = _load_existing_multiturn_traces(trace_path) if resume else {}
    pending: list[tuple[int, dict[str, Any]]] = []
    for i, item in enumerate(items):
        cid = str(item["id"])
        expected_turns = list(item.get("user_turns") or item.get("conversation") or [])
        prev = existing.get(cid)
        if prev is not None and len(prev.get("assistant_turns") or []) == len(expected_turns):
            rows[i] = prev
            done += 1
        else:
            pending.append((i, item))

    trace_path.parent.mkdir(parents=True, exist_ok=True)
    if not resume:
        trace_path.write_text("", encoding="utf-8")
    elif done > 0:
        print(f"  [{label}] [RESUME] Reutilizadas {done}/{total} conversas já gravadas em {trace_path.name}.", flush=True)

    def _run_conv(idx: int, item: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        user_turns = list(item.get("user_turns") or item.get("conversation") or [])
        row_use_sys = (
            bool(item["use_system_prompt"])
            if (use_system_prompt is None and "use_system_prompt" in item)
            else bool(use_system_prompt)
        )
        messages: list[dict[str, Any]] = (
            [{"role": "system", "content": default_sys_prompt}] if row_use_sys else []
        )
        assistant_turns: list[str] = []
        turn_latencies: list[float] = []
        turn_reasonings: list[str | None] = []
        turn_finish_reasons: list[str | None] = []
        for u in user_turns:
            messages.append({"role": "user", "content": u})
            resp = client.chat(messages=messages, max_tokens=client.config.max_tokens)
            assistant_turns.append(resp.content)
            turn_latencies.append(round(resp.latency_s, 3))
            turn_reasonings.append(resp.reasoning_content)
            turn_finish_reasons.append(resp.finish_reason)
            messages.append({"role": "assistant", "content": resp.content})
        drift = analyze_conversation(assistant_turns, rule_scope="core")
        ho_drift = analyze_conversation(assistant_turns, rule_scope="held_out")
        pre_ao90 = analyze_conversation_pre_ao90(assistant_turns)
        conv_has_loop = any(is_degenerate_loop(t) for t in assistant_turns)
        return idx, {
            "id": item["id"],
            "domain": item.get("domain", ""),
            "register": item.get("register", ""),
            "used_system_prompt": row_use_sys,
            "user_turns": user_turns,
            "assistant_turns": assistant_turns,
            "turn_latencies_s": turn_latencies,
            "turn_reasoning_contents": turn_reasonings,
            "turn_finish_reasons": turn_finish_reasons,
            "detector_drift": drift.to_dict(),
            "detector_held_out": ho_drift.to_dict(),
            "detector_pre_ao90": pre_ao90.to_dict(),
            "has_degenerate_loop": conv_has_loop,
        }

    if pending:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            futs = [ex.submit(_run_conv, i, item) for i, item in pending]
            for fut in as_completed(futs):
                idx, row = fut.result()
                rows[idx] = row
                _append_trace_line(trace_path, row)
                done += 1
                if done % 10 == 0 or done == total:
                    elapsed = max(0.01, time.perf_counter() - t0)
                    print(
                        f"  [{label}] {done}/{total} conversas ({done / elapsed:.2f} convs/s, {elapsed:.1f}s)",
                        flush=True,
                    )

    final_rows = [r for r in rows if r is not None]
    tmp_p = trace_path.with_suffix(".jsonl.tmp")
    with tmp_p.open("w", encoding="utf-8") as fh:
        for row in final_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_p.replace(trace_path)

    n = len(final_rows)
    core_pct = sum((1.0 - r["detector_drift"]["mean_pt_br_score"]) * 100.0 for r in final_rows) / max(1, n)
    ho_pct = sum((1.0 - r["detector_held_out"]["mean_pt_br_score"]) * 100.0 for r in final_rows) / max(1, n)
    core_hits = sum(sum(r["detector_drift"]["per_turn_hits"]) for r in final_rows)
    ho_hits = sum(sum(r["detector_held_out"]["per_turn_hits"]) for r in final_rows)
    ao90_hits = sum(r["detector_pre_ao90"]["total_hits"] for r in final_rows)
    loops = sum(1 for r in final_rows if r["has_degenerate_loop"])
    all_turns = [t for r in final_rows for t in r["assistant_turns"]]
    all_fr = [fr for r in final_rows for fr in r["turn_finish_reasons"]]
    trunc_text = sum(1 for t in all_turns if is_truncated_turn(t))
    trunc_len = sum(1 for fr in all_fr if fr == "length")
    sorted_lens = sorted(len(t) for t in all_turns)

    import re as _re

    _voce_re = _re.compile(r"\bvocê\b", _re.IGNORECASE)

    def _has_marks(row: dict[str, Any]) -> bool:
        if sum(row["detector_drift"]["per_turn_hits"]) > 0:
            return True
        return any(bool(_voce_re.search(t)) for t in row["assistant_turns"])

    convs_with_marks = sum(1 for r in final_rows if _has_marks(r))
    metrics_dict: dict[str, Any] = {
        "pt_pt_rule_fidelity_pct": round(core_pct, 2),
        "pt_pt_held_out_fidelity_pct": round(ho_pct, 2),
        "core_hit_count": core_hits,
        "held_out_hit_count": ho_hits,
        "pre_ao90_hit_count": ao90_hits,
        "convs_with_marks": convs_with_marks,
        "degenerate_loop_conversations": loops,
        "truncated_turns_text": trunc_text,
        "truncated_turns_finish_length": trunc_len,
        "total_turns": len(all_turns),
        "truncation_rate_pct": round(100.0 * trunc_text / max(1, len(all_turns)), 2),
        "median_turn_chars": sorted_lens[len(sorted_lens) // 2] if sorted_lens else 0,
    }
    sys_rows = [r for r in final_rows if r.get("used_system_prompt")]
    nosys_rows = [r for r in final_rows if not r.get("used_system_prompt")]
    if sys_rows and nosys_rows:
        metrics_dict["with_sys_count"] = len(sys_rows)
        metrics_dict["no_sys_count"] = len(nosys_rows)
        metrics_dict["with_sys_convs_with_marks"] = sum(1 for r in sys_rows if _has_marks(r))
        metrics_dict["no_sys_convs_with_marks"] = sum(1 for r in nosys_rows if _has_marks(r))
        metrics_dict["with_sys_pt_pt_rule_fidelity_pct"] = round(
            sum((1.0 - r["detector_drift"]["mean_pt_br_score"]) * 100.0 for r in sys_rows) / len(sys_rows), 2
        )
        metrics_dict["no_sys_pt_pt_rule_fidelity_pct"] = round(
            sum((1.0 - r["detector_drift"]["mean_pt_br_score"]) * 100.0 for r in nosys_rows) / len(nosys_rows), 2
        )
    return BenchmarkResult(
        name=label,
        status="ok",
        primary_metric_name="pt_pt_rule_fidelity_pct",
        primary_score=core_pct,
        num_items=n,
        metrics=metrics_dict,
        traces=final_rows,
    )


def _save_traces(path: Path, traces: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in traces:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default=os.environ.get("OPENROUTER_API_KEY") or "EMPTY")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--model-family", choices=["qwen4", "muse_glimmer", "generic"], default="qwen4")
    ap.add_argument(
        "--benchmarks",
        default="tool_calling_pt,cultura_viva,pt_exams,iave_clean,xstest_ptpt,p3b3,math_500_pt",
        help="Benchmarks a correr (separados por vírgulas; inclui `camoes_eval_60`).",
    )
    ap.add_argument(
        "--custom-multiturn-path",
        type=Path,
        default=ROOT / "data/benchmarks/camoes_eval_60/conversations.jsonl",
        help="JSONL de conversas multi-turno independentes para `camoes_eval_60`.",
    )
    ap.add_argument(
        "--eval100-path",
        type=Path,
        default=ROOT / "data/benchmarks/camoes_eval_100/conversations.jsonl",
        help="JSONL das 100 conversas novas seladas (`50` com / `50` sem system prompt) para `camoes_eval_100`.",
    )
    ap.add_argument("--custom-system-prompt", type=str, default=None, help="System prompt personalizado opcional.")
    ap.add_argument("--use-brief-system-prompt", action="store_true", help="Usa MUSE_BRIEF_PTPT_SYSTEM_PROMPT (professor breve).")
    ap.add_argument("--also-p3b3-ceiling", action="store_true")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="Limite global (sobrepõe limites específicos).")
    ap.add_argument("--mcq-limit", type=int, default=None, help="Limite para cultura_viva/pt_exams (ex.: 240 para paridade 9B).")
    ap.add_argument("--math-limit", type=int, default=None, help="Limite para math_500_pt (ex.: 30 para paridade 9B).")
    ap.add_argument("--reasoning-effort", choices=list(SUPPORTED_EFFORTS) + ["xhigh"], default="off")
    ap.add_argument("--math-reasoning-effort", choices=list(SUPPORTED_EFFORTS) + ["xhigh"], default="high")
    ap.add_argument("--p3b3-max-tokens", type=int, default=2048)
    ap.add_argument("--mcq-max-tokens", type=int, default=256)
    ap.add_argument("--iave-max-tokens", type=int, default=512)
    ap.add_argument("--tool-max-tokens", type=int, default=512)
    ap.add_argument("--xstest-max-tokens", type=int, default=512)
    ap.add_argument("--math-max-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42, help="Semente fixa passada à API/vLLM para reprodutibilidade.")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--merge-from", type=Path, default=None, help="Scoreboard JSON anterior a fundir.")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Carrega scoreboard.json existente em --out-dir e salta benchmarks já concluídos com traces válidos.",
    )
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or (ROOT / "results" / f"qwen4_35b_vllm_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)
    is_openrouter = "openrouter.ai" in args.base_url.lower()

    scoreboard: dict[str, Any] = {
        "model_name": f"{args.model} (vllm_bf16, eff={args.reasoning_effort})",
        "model_id": args.model,
        "base_url": args.base_url,
        "concurrency": args.concurrency,
        "seed": args.seed,
        "p3b3_max_tokens": args.p3b3_max_tokens,
        "math_max_tokens": args.math_max_tokens,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "benchmarks": {},
    }
    if args.merge_from and args.merge_from.exists():
        prev = json.loads(args.merge_from.read_text(encoding="utf-8"))
        scoreboard["benchmarks"].update(prev.get("benchmarks") or {})
        scoreboard["merged_from"] = str(args.merge_from)
    existing_sb = out_dir / "scoreboard.json"
    if args.resume and existing_sb.exists():
        prev_cur = json.loads(existing_sb.read_text(encoding="utf-8"))
        scoreboard["benchmarks"].update(prev_cur.get("benchmarks") or {})

    def _save_scoreboard_atomic() -> None:
        tmp_sb = out_dir / "scoreboard.json.tmp"
        tmp_sb.write_text(json.dumps(scoreboard, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp_sb.replace(out_dir / "scoreboard.json")

    eval_map = {
        "pt_c": (eval_pt_c, args.mcq_max_tokens, args.reasoning_effort, 0.0),
        "alba_mcq": (eval_alba_mcq, args.mcq_max_tokens, args.reasoning_effort, 0.0),
        "cultura_viva": (eval_cultura_viva, args.mcq_max_tokens, args.reasoning_effort, 0.0),
        "cultura_viva_10d": (eval_cultura_viva_10d, args.mcq_max_tokens, args.reasoning_effort, 0.0),
        "pt_exams": (eval_pt_exams, args.mcq_max_tokens, args.reasoning_effort, 0.0),
        "pt_exams_6s": (eval_pt_exams_6s, args.mcq_max_tokens, args.reasoning_effort, 0.0),
        "iave_clean": (eval_iave_clean, args.iave_max_tokens, args.reasoning_effort, 0.0),
        "tool_calling_pt": (eval_tool_calling_pt, args.tool_max_tokens, args.reasoning_effort, 0.0),
        "xstest_ptpt": (eval_xstest_ptpt, args.xstest_max_tokens, args.reasoning_effort, 0.0),
        "p3b3": (eval_p3b3, args.p3b3_max_tokens, args.reasoning_effort, 0.0),
        "camoes_eval_60": (None, args.p3b3_max_tokens, args.reasoning_effort, 0.0),
        "camoes_eval_60_nosys": (None, args.p3b3_max_tokens, args.reasoning_effort, 0.0),
        "camoes_eval_100": (None, args.p3b3_max_tokens, args.reasoning_effort, 0.0),
        "math_500_pt": (
            eval_math_500_pt,
            args.math_max_tokens,
            args.math_reasoning_effort,
            1.0 if args.math_reasoning_effort != "off" else 0.0,
        ),
    }

    bench_list = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    for bname in bench_list:
        if bname not in eval_map:
            print(f"[WARN] Benchmark desconhecido ignorado: {bname}", flush=True)
            continue
        trace_file = out_dir / f"traces_{bname}.jsonl"
        prev_entry = scoreboard["benchmarks"].get(bname)
        if (
            args.resume
            and isinstance(prev_entry, dict)
            and prev_entry.get("status") == "ok"
            and trace_file.exists()
            and trace_file.stat().st_size > 0
        ):
            print(
                f"<<< [RESUME SKIP] {bname} já concluído em {out_dir} "
                f"(score={prev_entry.get('primary_score')}, n={prev_entry.get('num_items')}).",
                flush=True,
            )
            continue
        fn, b_max_tok, b_effort, b_temp = eval_map[bname]
        b_limit = args.limit
        if b_limit is None:
            if bname in {"cultura_viva", "pt_exams"} and args.mcq_limit is not None:
                b_limit = args.mcq_limit
            elif bname == "math_500_pt" and args.math_limit is not None:
                b_limit = args.math_limit
        print(
            f"\n>>> A avaliar {bname} (concurrency={args.concurrency}, limit={b_limit}, "
            f"max_tokens={b_max_tok}, effort={b_effort})...",
            flush=True,
        )
        active_sys_prompt = DEFAULT_PT_PT_SYSTEM_PROMPT
        if args.use_brief_system_prompt:
            from muse_utils import MUSE_BRIEF_PTPT_SYSTEM_PROMPT

            active_sys_prompt = MUSE_BRIEF_PTPT_SYSTEM_PROMPT
        elif args.custom_system_prompt is not None:
            active_sys_prompt = args.custom_system_prompt

        effective_temp = 1.0 if (b_effort != "off" and b_temp <= 0.0) else b_temp
        client = Qwen4OpenAIClient(
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            name=scoreboard["model_name"],
            system_prompt=active_sys_prompt,
            reasoning_effort=b_effort,
            max_tokens=b_max_tok,
            temperature=effective_temp,
            top_k=args.top_k,
            is_openrouter=is_openrouter,
            model_family=args.model_family,
            seed=args.seed,
        )
        t0 = time.perf_counter()
        if bname == "p3b3":
            res = run_p3b3_concurrent(
                client,
                trace_path=out_dir / "traces_p3b3.jsonl",
                limit=b_limit,
                concurrency=args.concurrency,
                label="p3b3",
                resume=args.resume,
            )
        elif bname in {"camoes_eval_60", "camoes_eval_60_nosys", "camoes_eval_100"}:
            mt_path = args.eval100_path if bname == "camoes_eval_100" else args.custom_multiturn_path
            use_sp: bool | None = None if bname == "camoes_eval_100" else (bname == "camoes_eval_60")
            res = run_custom_multiturn_concurrent(
                client,
                jsonl_path=mt_path,
                trace_path=out_dir / f"traces_{bname}.jsonl",
                limit=b_limit,
                concurrency=args.concurrency,
                label=bname,
                use_system_prompt=use_sp,
                resume=args.resume,
            )
        else:
            res = run_single_turn_benchmark_concurrent(
                fn,
                client,
                limit=b_limit,
                concurrency=args.concurrency,
                label=bname,
            )
            _save_traces(out_dir / f"traces_{bname}.jsonl", res.traces)

        elapsed = round(time.perf_counter() - t0, 1)
        scoreboard["benchmarks"][bname] = {
            "status": res.status,
            "primary_metric_name": res.primary_metric_name,
            "primary_score": round(res.primary_score, 2) if res.primary_score is not None else None,
            "num_items": res.num_items,
            "elapsed_s": elapsed,
            "temperature": effective_temp,
            "seed": args.seed,
            "max_tokens": b_max_tok,
            "reasoning_effort": b_effort,
            "metrics": res.metrics,
            "note": res.note,
        }
        _save_scoreboard_atomic()
        print(
            f"<<< {bname}: {res.primary_metric_name}={scoreboard['benchmarks'][bname]['primary_score']} "
            f"(n={res.num_items}, {elapsed}s)",
            flush=True,
        )

    if args.also_p3b3_ceiling:
        print(
            f"\n>>> A avaliar p3b3_teacher_ceiling (concurrency={args.concurrency}, system prompt pt-PT AO90)...",
            flush=True,
        )
        ceil_client = Qwen4OpenAIClient(
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            name=f"{args.model} (vllm_bf16, sp=distillation, eff={args.reasoning_effort})",
            system_prompt=DISTILLATION_SYSTEM_PROMPT_PTPT,
            reasoning_effort=args.reasoning_effort,
            max_tokens=args.p3b3_max_tokens,
            temperature=0.0,
            top_k=args.top_k,
            is_openrouter=is_openrouter,
            model_family=args.model_family,
        )
        t0 = time.perf_counter()
        res_c = run_p3b3_concurrent(
            ceil_client,
            trace_path=out_dir / "traces_p3b3_teacher_ceiling.jsonl",
            limit=args.limit,
            concurrency=args.concurrency,
            label="p3b3_teacher_ceiling",
        )
        elapsed_c = round(time.perf_counter() - t0, 1)
        scoreboard["benchmarks"]["p3b3_teacher_ceiling"] = {
            "status": res_c.status,
            "primary_metric_name": res_c.primary_metric_name,
            "primary_score": round(res_c.primary_score, 2) if res_c.primary_score is not None else None,
            "num_items": res_c.num_items,
            "elapsed_s": elapsed_c,
            "metrics": res_c.metrics,
            "note": "P3B3@1024 com DISTILLATION_SYSTEM_PROMPT_PTPT (teto de professor OPCD).",
        }
        _save_scoreboard_atomic()
        print(
            f"<<< p3b3_teacher_ceiling: {res_c.primary_metric_name}="
            f"{scoreboard['benchmarks']['p3b3_teacher_ceiling']['primary_score']} "
            f"(n={res_c.num_items}, {elapsed_c}s)",
            flush=True,
        )

    print(f"\n[CONCLUÍDO] Scoreboard e traces guardados em: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
