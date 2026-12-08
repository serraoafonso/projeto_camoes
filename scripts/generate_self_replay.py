#!/usr/bin/env python3
"""Fase 1 — Gerador de Self-Replay do próprio modelo base (`Qwen3.5-9B`).

Gera exemplos reais produzidos pelo próprio modelo base para incluir no Replay
da Camada 1 (SFT), garantindo que o ajuste em pt-PT NÃO degrada:
1. Tool-calling nativo (esquemas JSON, argumentos, resposta da ferramenta e resumo em pt-PT)
2. Modo thinking nativo (`<think>...</think>`) em problemas de lógica e matemática
3. Programação / código (Python, SQL, Bash) explicado em Português Europeu limpo

Todos os cenários são 100% disjuntos dos benchmarks de avaliação (`tool_calling_pt`, `math_500_pt`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from camoes.clients import LLMClient, ModelConfig
from camoes.detector import analyze_text
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT

TOOL_REPLAY_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "sr_tool_01",
        "prompt": "Podes verificar o stock disponível do produto SKU-4021 no armazém de Setúbal?",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "consultar_stock_armazem",
                    "description": "Consulta unidades disponíveis de um artigo num armazém logístico.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "sku": {"type": "string"},
                            "armazem": {"type": "string"},
                        },
                        "required": ["sku", "armazem"],
                    },
                },
            }
        ],
        "mock_tool_output": {"sku": "SKU-4021", "armazem": "Setúbal", "unidades": 42, "reservadas": 5},
    },
    {
        "id": "sr_tool_02",
        "prompt": "Calcula a prestação mensal de um crédito habitação de 180000 euros a 30 anos com taxa anual de 3.5%.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "simular_credito_habitacao",
                    "description": "Calcula a prestação mensal estimada de um empréstimo habitação.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "montante_eur": {"type": "number"},
                            "prazo_anos": {"type": "integer"},
                            "taxa_anual_pct": {"type": "number"},
                        },
                        "required": ["montante_eur", "prazo_anos", "taxa_anual_pct"],
                    },
                },
            }
        ],
        "mock_tool_output": {"prestacao_mensal_eur": 808.28, "total_juros_eur": 110980.80},
    },
    {
        "id": "sr_tool_03",
        "prompt": "Reserva uma sala de reuniões para 6 pessoas na sede de Aveiro no dia 2027-02-10 às 10:00.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "reservar_sala",
                    "description": "Efetua reserva de sala de reuniões num escritório.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "escritorio": {"type": "string"},
                            "data": {"type": "string"},
                            "hora": {"type": "string"},
                            "capacidade": {"type": "integer"},
                        },
                        "required": ["escritorio", "data", "hora", "capacidade"],
                    },
                },
            }
        ],
        "mock_tool_output": {"confirmado": True, "sala": "Sala Ria", "codigo_reserva": "AV-902"},
    },
    {
        "id": "sr_tool_04",
        "prompt": "Lista os últimos 5 commits do repositório camoes na branch main.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "git_listar_commits",
                    "description": "Obtém histórico recente de commits de um repositório Git.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "repositorio": {"type": "string"},
                            "branch": {"type": "string"},
                            "limite": {"type": "integer"},
                        },
                        "required": ["repositorio", "branch"],
                    },
                },
            }
        ],
        "mock_tool_output": {"commits": ["42e6f04 docs: placar Fase 0", "5cb4628 feat: notebook Colab"]},
    },
    {
        "id": "sr_tool_05",
        "prompt": "Verifica o consumo elétrico médio em kWh do contador PT000200012345 nos últimos 30 dias.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "consultar_consumo_energia",
                    "description": "Consulta leituras de eletricidade por código CPE.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "cpe": {"type": "string"},
                            "dias": {"type": "integer"},
                        },
                        "required": ["cpe", "dias"],
                    },
                },
            }
        ],
        "mock_tool_output": {"cpe": "PT000200012345", "media_diaria_kwh": 9.4, "total_30d_kwh": 282.0},
    },
    {
        "id": "sr_tool_06",
        "prompt": "Abre um pedido de suporte técnico de prioridade média para o departamento de redes por causa de falhas no Wi-Fi do piso 3.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "criar_ticket_suporte",
                    "description": "Cria um ticket interno de suporte técnico.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "departamento": {"type": "string"},
                            "assunto": {"type": "string"},
                            "prioridade": {"type": "string", "enum": ["baixa", "media", "alta"]},
                        },
                        "required": ["departamento", "assunto", "prioridade"],
                    },
                },
            }
        ],
        "mock_tool_output": {"ticket_id": "SUP-4418", "estado": "aberto"},
    },
    {
        "id": "sr_tool_07",
        "prompt": "Consulta a disponibilidade de bicicletas partilhadas na estação Marquês de Pombal em Lisboa.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "consultar_estacao_bicicletas",
                    "description": "Obtém bicicletas e docas livres numa estação de bicicletas partilhadas.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "cidade": {"type": "string"},
                            "estacao": {"type": "string"},
                        },
                        "required": ["cidade", "estacao"],
                    },
                },
            }
        ],
        "mock_tool_output": {"bicicletas_eletricas": 7, "bicicletas_classicas": 3, "docas_livres": 8},
    },
    {
        "id": "sr_tool_08",
        "prompt": "Exporta o relatório financeiro do 3.º trimestre de 2026 em formato CSV.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "exportar_relatorio_financeiro",
                    "description": "Gera ficheiro exportável de resultados trimestrais.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "ano": {"type": "integer"},
                            "trimestre": {"type": "integer", "enum": [1, 2, 3, 4]},
                            "formato": {"type": "string", "enum": ["csv", "pdf", "xlsx"]},
                        },
                        "required": ["ano", "trimestre", "formato"],
                    },
                },
            }
        ],
        "mock_tool_output": {"ficheiro": "relatorio_2026_T3.csv", "tamanho_kb": 184},
    },
    {
        "id": "sr_tool_09",
        "prompt": "Qual é a diferença entre uma lista e um tuplo em Python? Não precisas de consultar nenhuma ferramenta.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "consultar_stock_armazem",
                    "description": "Consulta stock de artigos.",
                    "parameters": {
                        "type": "object",
                        "properties": {"sku": {"type": "string"}},
                        "required": ["sku"],
                    },
                },
            }
        ],
        "mock_tool_output": None,
    },
    {
        "id": "sr_tool_10",
        "prompt": "Resume em dois parágrafos a importância do Tratado de Tordesilhas.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "criar_ticket_suporte",
                    "description": "Cria um ticket de suporte técnico.",
                    "parameters": {
                        "type": "object",
                        "properties": {"assunto": {"type": "string"}},
                        "required": ["assunto"],
                    },
                },
            }
        ],
        "mock_tool_output": None,
    },
]

CODING_AND_LOGIC_PROMPTS: list[tuple[str, bool]] = [
    # (prompt, use_thinking)
    ("Escreve uma função em Python com tipagem estática que valide um número de telemóvel português (+351 ou 9 dígitos começados por 9) e explica o código em Português Europeu.", False),
    ("Escreve uma consulta SQL (PostgreSQL) que calcule o total de faturação mensal por cliente nos últimos 12 meses, ordenando dos maiores para os menores clientes, e explica cada cláusula em pt-PT.", False),
    ("Implementa em Python um algoritmo de pesquisa binária iterativa com testes unitários em pytest e explica a complexidade temporal em pt-PT.", False),
    ("Cria um decorador em Python que faça retry com backoff exponencial até 3 tentativas para chamadas HTTP falhadas e explica o funcionamento em pt-PT.", False),
    ("Escreve um comando de shell/awk para contar as 10 rotas HTTP mais frequentes num ficheiro `access.log` e explica cada parte do pipeline em pt-PT.", False),
    ("Explica como evitar SQL injection em FastAPI com SQLAlchemy usando um exemplo prático em Python e Português Europeu.", False),
    ("Um comboio parte de Lisboa às 08:15 a 140 km/h e outro parte do Porto (a 315 km de distância) às 08:45 em sentido contrário a 160 km/h. A que horas se cruzam? Resolve passo a passo em pt-PT.", True),
    ("Numa turma de 32 alunos, 18 falam inglês, 14 falam francês e 6 não falam nenhuma das duas línguas. Quantos alunos falam ambas as línguas? Explica o raciocínio em pt-PT.", True),
    ("Uma loja aplica primeiro um desconto de 20% num computador portátil de 1200 € e depois adiciona 23% de IVA sobre o preço com desconto. Qual é o preço final? Resolve passo a passo em pt-PT.", True),
    ("Três torneiras enchem um depósito em 4h, 6h e 12h respetivamente. Em quanto tempo enchem o depósito se estiverem abertas em simultâneo? Explica passo a passo em pt-PT.", True),
]


def generate_tool_replay(client: LLMClient) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for sc in tqdm(TOOL_REPLAY_SCENARIOS, desc="Self-Replay Tools", leave=False):
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
            {"role": "user", "content": sc["prompt"]},
        ]
        resp = client.chat(messages=msgs, tools=sc["tools"], tool_choice="auto", max_tokens=1024)

        if sc["mock_tool_output"] is None:
            # Cenário negativo: NÃO deve chamar ferramenta
            if resp.tool_calls or not resp.content.strip():
                continue
            if analyze_text(resp.content).pt_br_score > 0.10:
                continue
            records.append(
                {
                    "id": sc["id"],
                    "source": "self_replay_qwen35_tools",
                    "tools": sc["tools"],
                    "messages": msgs + [{"role": "assistant", "content": resp.content}],
                }
            )
            continue

        if not resp.tool_calls or resp.tool_calls[0].parse_error is not None:
            continue

        tc = resp.tool_calls[0]
        call_id = f"call_{sc['id']}"
        asst_tool_msg = {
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
        follow_msgs = msgs + [asst_tool_msg, tool_result_msg]
        final_resp = client.chat(messages=follow_msgs, tools=sc["tools"], max_tokens=512)
        if not final_resp.content.strip():
            continue
        if analyze_text(final_resp.content).pt_br_score > 0.10:
            continue

        records.append(
            {
                "id": sc["id"],
                "source": "self_replay_qwen35_tools",
                "tools": sc["tools"],
                "messages": follow_msgs + [{"role": "assistant", "content": final_resp.content}],
            }
        )
    return records


def generate_code_and_thinking_replay(
    fast_client: LLMClient,
    think_client: LLMClient,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, (prompt, use_thinking) in enumerate(tqdm(CODING_AND_LOGIC_PROMPTS, desc="Self-Replay Code/Think", leave=False), start=1):
        client = think_client if use_thinking else fast_client
        msgs = [
            {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        resp = client.chat(messages=msgs, max_tokens=2048 if use_thinking else 1024)
        if not resp.content.strip():
            continue
        if analyze_text(resp.content).pt_br_score > 0.10:
            continue

        # Preservar bloco <think>...</think> quando use_thinking=True
        if use_thinking and resp.reasoning_content:
            full_asst = f"<think>\n{resp.reasoning_content.strip()}\n</think>\n\n{resp.content.strip()}"
            src = "self_replay_qwen35_thinking"
        else:
            full_asst = resp.content.strip()
            src = "self_replay_qwen35_code"

        records.append(
            {
                "id": f"sr_ct_{idx:02d}",
                "source": src,
                "messages": msgs + [{"role": "assistant", "content": full_asst}],
            }
        )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Gerar self-replay real do modelo base (tools + thinking + código)")
    parser.add_argument("--model-config", type=Path, default=Path("configs/models/qwen35_9b_ollama.yaml"))
    parser.add_argument("--output", type=Path, default=Path("data/phase1/self_replay_qwen35.jsonl"))
    args = parser.parse_args()

    fast_cfg = ModelConfig.from_yaml(args.model_config)
    # Para o cliente com thinking ativo, removemos reasoning_effort="none" e usamos temperatura recomendada (0.6)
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

    tool_recs = generate_tool_replay(fast_client)
    ct_recs = generate_code_and_thinking_replay(fast_client, think_client)
    all_recs = tool_recs + ct_recs

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for rec in all_recs:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"Self-replay gerado com sucesso: {len(all_recs)} exemplos "
        f"(tools={len(tool_recs)}, code/thinking={len(ct_recs)}) -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
