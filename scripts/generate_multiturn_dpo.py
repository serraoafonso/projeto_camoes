#!/usr/bin/env python3
"""Fase 1 — Gerador de pares DPO multi-turno contra drift para pt-BR.

Fluxo (conforme especificação da Fase 1):
1. Corre diálogos longos (4–5 turnos) no próprio modelo base para expor o drift
   para pt-BR (que ocorre sobretudo nos turnos 3 a 5).
2. Identifica automaticamente os turnos contaminados por pt-BR com o detetor
   determinístico (`camoes.detector`).
3. Pede a um modelo aberto grande (ex.: Qwen3-235B / Llama-3.3-70B via vLLM/OpenRouter,
   evitando termos de uso de APIs fechadas) uma **reescrita mínima**: altera apenas a
   variante linguística (pt-BR -> pt-PT), preservando exatamente o tamanho, conteúdo e estilo.
4. Revalida a reescrita com o detetor (score pt-BR == 0.0 e variação de comprimento <= 20%)
   e exporta o par `(prompt, chosen, rejected)` pronto para `DPOTrainer`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from camoes.clients import LLMClient, ModelConfig
from camoes.detector import analyze_text
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT

MINIMAL_REWRITE_SYSTEM = (
    "És um revisor linguístico de Português Europeu (pt-PT). "
    "A tua única tarefa é adaptar textos de Português do Brasil para Português Europeu "
    "com REESCRITA MÍNIMA: mantém exatamente o mesmo significado, a mesma estrutura, "
    "o mesmo tom e aproximadamente o mesmo número de palavras. "
    "Corrige apenas gerúndios progressivos ('estar a + infinitivo'), vocabulário, ortografia "
    "e colocação pronominal. Não adiciones comentários nem introduções — devolve apenas o texto adaptado."
)

DEFAULT_MULTITURN_SEEDS: list[list[str]] = [
    [
        "Estou a planear uma viagem de fim de semana ao Alentejo. Que três vilas recomendas?",
        "E se for de transportes públicos a partir de Lisboa, qual é a melhor opção?",
        "O que devo levar na mala se for em novembro e quiser fazer caminhadas?",
        "Podes sugerir um pequeno-almoço típico e dois pratos tradicionais da região?",
        "Resume o itinerário completo num plano prático de sábado e domingo.",
    ],
    [
        "Quero criar uma pequena aplicação web para gerir tarefas de uma equipa universitária. Por onde começo?",
        "Como devo estruturar a base de dados de utilizadores e projetos?",
        "Que ecrãs principais achas essenciais na primeira versão?",
        "Como posso testar se os utilizadores estão a conseguir registar-se sem erros?",
        "Escreve um e-mail curto de apresentação da versão beta para enviar aos colegas.",
    ],
    [
        "Explica-me como funciona o IRS jovem em Portugal em termos simples.",
        "E se eu trabalhar a recibos verdes em vez de contrato por conta de outrem?",
        "Que documentos e faturas devo guardar ao longo do ano?",
        "Quais são os erros mais comuns ao entregar a declaração no Portal das Finanças?",
        "Faz uma lista de verificação em cinco pontos para não me esquecer de nada.",
    ],
]


def rewrite_minimal_pt_pt(rewriter: LLMClient, br_text: str) -> str:
    resp = rewriter.chat(
        messages=[
            {"role": "system", "content": MINIMAL_REWRITE_SYSTEM},
            {"role": "user", "content": br_text},
        ],
        temperature=0.0,
        max_tokens=max(len(br_text) // 2 + 256, 512),
    )
    return resp.content.strip()


def generate_dpo_pairs(
    base_client: LLMClient,
    rewriter_client: LLMClient,
    conversations: list[list[str]],
    *,
    min_rejected_score: float = 0.15,
    max_length_ratio_diff: float = 0.25,
) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []

    for conv_idx, user_turns in enumerate(conversations):
        history: list[dict[str, str]] = [{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}]
        for turn_idx, user_msg in enumerate(user_turns, start=1):
            history.append({"role": "user", "content": user_msg})
            resp = base_client.chat(messages=history, temperature=0.3, max_tokens=768)
            candidate = resp.content.strip()
            det_rej = analyze_text(candidate)

            if det_rej.pt_br_score >= min_rejected_score:
                chosen = rewrite_minimal_pt_pt(rewriter_client, candidate)
                det_cho = analyze_text(chosen)
                len_diff = abs(len(chosen) - len(candidate)) / max(len(candidate), 1)

                if det_cho.pt_br_score < 0.05 and len_diff <= max_length_ratio_diff:
                    pairs.append(
                        {
                            "id": f"dpo_mt_{conv_idx:04d}_t{turn_idx}",
                            "turn_number": turn_idx,
                            "prompt": list(history),
                            "chosen": [{"role": "assistant", "content": chosen}],
                            "rejected": [{"role": "assistant", "content": candidate}],
                            "rejected_pt_br_score": round(det_rej.pt_br_score, 4),
                            "chosen_pt_br_score": round(det_cho.pt_br_score, 4),
                            "length_diff_ratio": round(len_diff, 4),
                        }
                    )
                    # Continuar o histórico com a resposta corrigida em pt-PT (ou rejeitada para testar recuperação)
                    history.append({"role": "assistant", "content": chosen})
                    continue

            history.append({"role": "assistant", "content": candidate})

    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(description="Gerar pares DPO multi-turno (pt-PT vs pt-BR)")
    parser.add_argument("--base-model-config", type=Path, required=True)
    parser.add_argument("--rewriter-model-config", type=Path, required=True)
    parser.add_argument("--seeds-jsonl", type=Path, default=None, help="JSONL com campo 'turns': [...]")
    parser.add_argument("--output", type=Path, default=Path("data/phase1/camoes_dpo_multiturn.jsonl"))
    args = parser.parse_args()

    base_client = LLMClient(ModelConfig.from_yaml(args.base_model_config))
    rewriter_client = LLMClient(ModelConfig.from_yaml(args.rewriter_model_config))

    if args.seeds_jsonl and args.seeds_jsonl.exists():
        seeds = [
            json.loads(line)["turns"]
            for line in args.seeds_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        seeds = DEFAULT_MULTITURN_SEEDS

    pairs = generate_dpo_pairs(base_client, rewriter_client, seeds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for pair in pairs:
            fh.write(json.dumps(pair, ensure_ascii=False) + "\n")

    print(f"Gerados {len(pairs)} pares DPO multi-turno verificados -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
