#!/usr/bin/env python3
"""Fase 1 — Gerador de Self-Replay do próprio modelo base (`Qwen3.5-9B`).

Gera exemplos reais produzidos pelo próprio modelo base para incluir no Replay
da Camada 1 (SFT), garantindo que o ajuste em pt-PT NÃO degrada:
1. Tool-calling nativo (~200+ exemplos entre chamada direta `<tool_call><|im_end|>`,
   ciclo completo com `<tool_response>` + resumo pt-PT e recusas `no_tool_needed`)
2. Modo thinking nativo (`<think>...</think>`) em problemas de lógica e matemática
3. Programação / código (Python, SQL, Bash) explicado em Português Europeu limpo

Todos os cenários são 100% disjuntos dos benchmarks de avaliação (`tool_calling_pt`, `math_500_pt`).
Os argumentos de `tool_calls` são guardados como dicionário (`dict`) para compatibilidade
direta com o `chat_template.jinja` do `Qwen3.5-9B` (`tool_call.arguments|items`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from camoes.clients import LLMClient, ModelConfig
from camoes.data.self_replay_catalog import CODING_AND_LOGIC_PROMPTS, build_tool_replay_scenarios
from camoes.detector import analyze_text
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT


def _load_existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if rec.get("id"):
                ids.add(str(rec["id"]))
        except json.JSONDecodeError:
            continue
    return ids


def generate_tool_replay(
    client: LLMClient,
    *,
    scenarios: list[dict[str, Any]],
    existing_ids: set[str],
    out_fh: Any,
    max_pt_br_score: float = 0.10,
) -> dict[str, int]:
    stats = {"call_only": 0, "full_loop": 0, "no_tool": 0, "skipped_existing": 0, "rejected": 0}

    for sc in tqdm(scenarios, desc="Self-Replay Tools", leave=False):
        sc_id = str(sc["id"])
        if sc_id in existing_ids:
            stats["skipped_existing"] += 1
            continue

        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
            {"role": "user", "content": sc["prompt"]},
        ]
        try:
            resp = client.chat(messages=msgs, tools=sc["tools"], tool_choice="auto", max_tokens=768)
        except Exception:  # noqa: BLE001
            stats["rejected"] += 1
            continue

        mode = sc["mode"]
        if mode == "no_tool":
            # Cenário negativo: NÃO deve chamar ferramenta e deve responder em pt-PT limpo
            if resp.tool_calls or not resp.content.strip():
                stats["rejected"] += 1
                continue
            if analyze_text(resp.content).pt_br_score > max_pt_br_score:
                stats["rejected"] += 1
                continue
            rec = {
                "id": sc_id,
                "source": "self_replay_qwen35_tools_no_tool",
                "tools": sc["tools"],
                "messages": msgs + [{"role": "assistant", "content": resp.content.strip()}],
            }
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_fh.flush()
            stats["no_tool"] += 1
            continue

        # Cenário positivo: validar nome da ferramenta e chaves obrigatórias
        if not resp.tool_calls or resp.tool_calls[0].parse_error is not None:
            stats["rejected"] += 1
            continue

        tc = resp.tool_calls[0]
        if tc.name != sc["expected_tool"]:
            stats["rejected"] += 1
            continue
        if not isinstance(tc.arguments, dict):
            stats["rejected"] += 1
            continue
        if any(k not in tc.arguments for k in sc.get("required_keys", [])):
            stats["rejected"] += 1
            continue

        call_id = f"call_{sc_id}"
        # Para treino (Qwen3.5 Jinja), guardamos arguments como dict!
        asst_tool_msg_saved = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
            ],
        }

        if mode == "call_only":
            rec = {
                "id": sc_id,
                "source": "self_replay_qwen35_tools_call_only",
                "tools": sc["tools"],
                "messages": msgs + [asst_tool_msg_saved],
            }
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_fh.flush()
            stats["call_only"] += 1
            continue

        # Ciclo completo: enviar tool_response ao modelo e validar resumo pt-PT
        asst_tool_msg_api = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)},
                }
            ],
        }
        tool_result_msg = {
            "role": "tool",
            "tool_call_id": call_id,
            "name": tc.name,
            "content": json.dumps(sc["mock_tool_output"], ensure_ascii=False),
        }
        try:
            final_resp = client.chat(
                messages=msgs + [asst_tool_msg_api, tool_result_msg],
                tools=sc["tools"],
                max_tokens=512,
            )
        except Exception:  # noqa: BLE001
            stats["rejected"] += 1
            continue

        if not final_resp.content.strip() or final_resp.tool_calls:
            stats["rejected"] += 1
            continue
        if analyze_text(final_resp.content).pt_br_score > max_pt_br_score:
            stats["rejected"] += 1
            continue

        rec = {
            "id": sc_id,
            "source": "self_replay_qwen35_tools_full_loop",
            "tools": sc["tools"],
            "messages": msgs
            + [
                asst_tool_msg_saved,
                tool_result_msg,
                {"role": "assistant", "content": final_resp.content.strip()},
            ],
        }
        out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_fh.flush()
        stats["full_loop"] += 1

    return stats


def generate_code_and_thinking_replay(
    fast_client: LLMClient,
    think_client: LLMClient,
    *,
    existing_ids: set[str],
    out_fh: Any,
    max_pt_br_score: float = 0.10,
) -> dict[str, int]:
    stats = {"code": 0, "thinking": 0, "skipped_existing": 0, "rejected": 0}
    for idx, (prompt, use_thinking) in enumerate(
        tqdm(CODING_AND_LOGIC_PROMPTS, desc="Self-Replay Code/Think", leave=False),
        start=1,
    ):
        rec_id = f"sr_ct_{idx:02d}"
        if rec_id in existing_ids:
            stats["skipped_existing"] += 1
            continue

        client = think_client if use_thinking else fast_client
        msgs = [
            {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        try:
            resp = client.chat(messages=msgs, max_tokens=2048 if use_thinking else 1024)
        except Exception:  # noqa: BLE001
            stats["rejected"] += 1
            continue

        if not resp.content.strip():
            stats["rejected"] += 1
            continue
        if analyze_text(resp.content).pt_br_score > max_pt_br_score:
            stats["rejected"] += 1
            continue

        if use_thinking and resp.reasoning_content:
            full_asst = f"<think>\n{resp.reasoning_content.strip()}\n</think>\n\n{resp.content.strip()}"
            src = "self_replay_qwen35_thinking"
            stats["thinking"] += 1
        else:
            full_asst = resp.content.strip()
            src = "self_replay_qwen35_code"
            stats["code"] += 1

        rec = {
            "id": rec_id,
            "source": src,
            "messages": msgs + [{"role": "assistant", "content": full_asst}],
        }
        out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_fh.flush()

    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Gerar self-replay real do modelo base (tools + thinking + código)")
    parser.add_argument("--model-config", type=Path, default=Path("configs/models/qwen35_9b_ollama.yaml"))
    parser.add_argument("--output", type=Path, default=Path("data/phase1/self_replay_qwen35.jsonl"))
    parser.add_argument("--resume", action="store_true", help="Continua ficheiro existente sem repetir IDs.")
    parser.add_argument("--max-tool-scenarios", type=int, default=None, help="Limite opcional de cenários de tools.")
    parser.add_argument("--skip-code-think", action="store_true", help="Ignorar geração de código/thinking.")
    args = parser.parse_args()

    fast_cfg = ModelConfig.from_yaml(args.model_config)
    think_extra = {k: v for k, v in (fast_cfg.extra_body or {}).items() if k != "reasoning_effort"}
    think_cfg = ModelConfig(
        name=fast_cfg.name + " (thinking)",
        model=fast_cfg.model,
        base_url=fast_cfg.base_url,
        api_key_env=fast_cfg.api_key_env,
        default_api_key=fast_cfg.default_api_key,
        system_prompt=fast_cfg.system_prompt,
        temperature=0.6,
        max_tokens=3072,
        extra_body=think_extra,
        supports_tools=fast_cfg.supports_tools,
    )

    fast_client = LLMClient(fast_cfg)
    think_client = LLMClient(think_cfg)

    scenarios = build_tool_replay_scenarios()
    if args.max_tool_scenarios is not None:
        scenarios = scenarios[: args.max_tool_scenarios]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = _load_existing_ids(args.output) if args.resume else set()
    file_mode = "a" if args.resume else "w"

    with args.output.open(file_mode, encoding="utf-8") as out_fh:
        tool_stats = generate_tool_replay(
            fast_client,
            scenarios=scenarios,
            existing_ids=existing_ids,
            out_fh=out_fh,
        )
        ct_stats = (
            {"code": 0, "thinking": 0, "skipped_existing": 0, "rejected": 0}
            if args.skip_code_think
            else generate_code_and_thinking_replay(
                fast_client,
                think_client,
                existing_ids=existing_ids,
                out_fh=out_fh,
            )
        )

    total_lines = sum(1 for line in args.output.read_text(encoding="utf-8").splitlines() if line.strip())
    summary = {
        "output": str(args.output),
        "total_records_in_file": total_lines,
        "tool_stats": tool_stats,
        "code_thinking_stats": ct_stats,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
