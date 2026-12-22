#!/usr/bin/env python3
"""Executor de geração do Ciclo 4 ("Professor com fontes") sobre um `vllm serve` local.

Lê um JSONL de trabalhos (`id`, `modo`, …) e acrescenta um registo por trabalho à saída. É retomável:
trabalhos já escritos não se repetem. Todo o texto gerado vem do Muse (Base ou adaptador próprio).

Modos:
- `cru`: um pedido direto (`messages`, `effort`, `max_tokens`, `tools`); perguntas, consultas e replay.
- `aluno`: conversa inteira sem contexto privilegiado (`system` opcional).
- `v1`: professor calibrado (+ `fontes`); uma resposta por turno.
- `v2`: professor calibrado (+ `fontes`) com rascunho e revisão em cada turno.
- `treino_rev`: o aluno escreve; o professor só dá o seu raciocínio (KL reversa).
- `treino_fwd`: o professor escreve (`revisao` liga a revisão no último turno); o aluno só dá o raciocínio.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

MUSE_EOM_TOKEN_ID = 200007
CHAT_MAX_TOKENS = 4096


class Gerador:
    def __init__(self, client: Any, model: str, *, temperature: float, seed: int, teacher_effort: str) -> None:
        self.client, self.model, self.temperature, self.seed = client, model, temperature, seed
        self.teacher_effort = teacher_effort
        self.tokens = 0
        self.lock = threading.Lock()

    def pede(self, messages: list[dict[str, Any]], *, effort: str = "low", max_tokens: int = CHAT_MAX_TOKENS,
             so_raciocinio: bool = False, tools: list[dict[str, Any]] | None = None,
             temperature: float | None = None) -> dict[str, Any]:
        extra: dict[str, Any] = {"chat_template_kwargs": {"reasoning_effort": effort}}
        if so_raciocinio:
            extra["stop_token_ids"] = [MUSE_EOM_TOKEN_ID]
        kwargs: dict[str, Any] = {"tools": tools} if tools else {}
        for attempt in range(4):
            try:
                completion = self.client.chat.completions.create(
                    model=self.model, messages=messages, max_tokens=max_tokens, seed=self.seed, top_p=0.95,
                    temperature=self.temperature if temperature is None else temperature, extra_body=extra, **kwargs,
                )
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        choice = completion.choices[0]
        with self.lock:
            self.tokens += completion.usage.completion_tokens
        reasoning = getattr(choice.message, "reasoning_content", None) or getattr(choice.message, "reasoning", None)
        calls = [{"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
                 for c in (choice.message.tool_calls or [])]
        return {"texto": (choice.message.content or "").strip(), "raciocinio": (reasoning or "").strip(),
                "fim": choice.finish_reason, "tool_calls": calls}

    def raciocinio(self, messages: list[dict[str, Any]], *, effort: str) -> str:
        """Só o raciocínio que antecede a resposta (pára no fim do bloco `to=self`)."""
        out = self.pede(messages, effort=effort, max_tokens=1200, so_raciocinio=True)
        if not out["raciocinio"]:  # o parser pode não reconhecer um bloco sem fecho; pede-se a resposta inteira
            out = self.pede(messages, effort=effort)
        return out["raciocinio"]

    def executa(self, job: dict[str, Any]) -> dict[str, Any]:
        from muse_utils import (
            MUSE_CALIBRATED_PTPT_SYSTEM_PROMPT,
            MUSE_REVIEW_INSTRUCTION,
            MUSE_SOURCES_INSTRUCTION,
        )

        modo = job["modo"]
        if modo == "cru":
            return self.pede(job["messages"], effort=job.get("effort", "low"), tools=job.get("tools"),
                             max_tokens=job.get("max_tokens", CHAT_MAX_TOKENS), temperature=job.get("temperature"))

        fontes = job.get("fontes") or ""
        professor = MUSE_CALIBRATED_PTPT_SYSTEM_PROMPT + (MUSE_SOURCES_INSTRUCTION + fontes if fontes else "")
        sistema_prof = [{"role": "system", "content": professor}]
        sistema_aluno = [{"role": "system", "content": job["system"]}] if job.get("system") else []
        do_aluno = modo in {"aluno", "treino_rev"}
        historia: list[dict[str, Any]] = []
        turnos: list[dict[str, Any]] = []
        saida: dict[str, Any] = {}
        for i, user in enumerate(job["user_turns"]):
            ultimo = i == len(job["user_turns"]) - 1
            historia.append({"role": "user", "content": user})
            if do_aluno:
                out = self.pede(sistema_aluno + historia, effort="low")
            else:
                out = self.pede(sistema_prof + historia, effort=self.teacher_effort)
                if modo == "v2" or (modo == "treino_fwd" and job.get("revisao") and ultimo):
                    revisao = historia + [{"role": "assistant", "content": out["texto"]},
                                          {"role": "user", "content": MUSE_REVIEW_INSTRUCTION}]
                    final = self.pede(sistema_prof + revisao, effort=self.teacher_effort)
                    final["rascunho"] = out["texto"]
                    out = final
                    if modo == "treino_fwd":
                        saida["teacher_messages"] = sistema_prof + revisao
            turnos.append(out)
            if modo.startswith("treino") and ultimo:
                saida.setdefault("teacher_messages", sistema_prof + list(historia))
                saida["student_messages"] = sistema_aluno + list(historia)
                if modo == "treino_rev":
                    saida["student_reasoning"] = out["raciocinio"]
                    saida["teacher_reasoning"] = self.raciocinio(sistema_prof + historia, effort=self.teacher_effort)
                else:
                    saida["teacher_reasoning"] = out["raciocinio"]
                    saida["student_reasoning"] = self.raciocinio(sistema_aluno + historia, effort="low")
                saida["response_text"] = out["texto"]
            historia.append({"role": "assistant", "content": out["texto"]})
        return {**saida, "turnos": turnos}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--concurrency", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--teacher-effort", default="medium")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import httpx
    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key="x", timeout=900, max_retries=0,
                    http_client=httpx.Client(limits=httpx.Limits(max_connections=args.concurrency + 8), timeout=900))
    jobs = [json.loads(line) for line in args.jobs.read_text(encoding="utf-8").splitlines() if line.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.output.exists():
        kept = []
        for line in args.output.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row["id"] not in done:
                done.add(row["id"])
                kept.append(json.dumps(row, ensure_ascii=False) + "\n")
        args.output.write_text("".join(kept), encoding="utf-8")
    pending = [job for job in jobs if job["id"] not in done]
    gen = Gerador(client, args.model, temperature=args.temperature, seed=args.seed, teacher_effort=args.teacher_effort)
    count, errors, start = len(done), 0, time.time()

    with args.output.open("a", encoding="utf-8") as sink, ThreadPoolExecutor(args.concurrency) as pool:
        lock = threading.Lock()

        def run(job: dict[str, Any]) -> None:
            nonlocal count, errors
            try:
                row = {"id": job["id"], "modo": job["modo"], **gen.executa(job)}
            except Exception as exc:
                with lock:
                    errors += 1
                    print(f"ERRO {job['id']} {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                return
            with lock:
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                sink.flush()
                count += 1
                if count % 20 == 0 or count == len(jobs):
                    print(f"{count}/{len(jobs)} {gen.tokens / (time.time() - start):.0f} tok/s erros={errors}", flush=True)

        list(pool.map(run, pending))
    print(f"FIM {count}/{len(jobs)} erros={errors} tokens={gen.tokens}", flush=True)
    return 0 if count >= len(jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
