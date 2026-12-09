"""Catálogo de cenários de Self-Replay para preservar tool-calling, código e `<think>` no Qwen3.5-9B.

Todos os nomes de ferramentas e prompts são 100% disjuntos da suite de avaliação
`data/benchmarks/tool_calling_pt/tasks.jsonl` e de `math_500_pt`.
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Definições reutilizáveis de ferramentas por domínio (sem sobreposição com eval)
# ---------------------------------------------------------------------------

DOMAIN_TOOLS: dict[str, list[dict[str, Any]]] = {
    "armazem": [
        {
            "type": "function",
            "function": {
                "name": "consultar_stock_armazem",
                "description": "Consulta unidades disponíveis e reservadas de um artigo num armazém logístico.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sku": {"type": "string"},
                        "armazem": {"type": "string"},
                    },
                    "required": ["sku", "armazem"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "transferir_stock",
                "description": "Cria uma guia de transferência de stock entre dois armazéns.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sku": {"type": "string"},
                        "armazem_origem": {"type": "string"},
                        "armazem_destino": {"type": "string"},
                        "quantidade": {"type": "integer"},
                    },
                    "required": ["sku", "armazem_origem", "armazem_destino", "quantidade"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "registar_entrada_mercadoria",
                "description": "Regista a receção de um lote de fornecedor num armazém.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sku": {"type": "string"},
                        "armazem": {"type": "string"},
                        "quantidade": {"type": "integer"},
                        "fornecedor": {"type": "string"},
                    },
                    "required": ["sku", "armazem", "quantidade", "fornecedor"],
                },
            },
        },
    ],
    "financas_pessoais": [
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
        },
        {
            "type": "function",
            "function": {
                "name": "simular_certificados_aforro",
                "description": "Simula o rendimento líquido de uma aplicação em Certificados de Aforro.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "capital_inicial_eur": {"type": "number"},
                        "meses": {"type": "integer"},
                        "taxa_base_pct": {"type": "number"},
                    },
                    "required": ["capital_inicial_eur", "meses"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "consultar_despesas_cartao",
                "description": "Resume os gastos de um cartão por categoria num mês específico.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mes": {"type": "string", "description": "YYYY-MM"},
                        "categoria": {
                            "type": "string",
                            "enum": ["supermercado", "transportes", "restauracao", "saude", "todas"],
                        },
                    },
                    "required": ["mes", "categoria"],
                },
            },
        },
    ],
    "escritorio": [
        {
            "type": "function",
            "function": {
                "name": "reservar_sala",
                "description": "Efetua reserva de uma sala num escritório.",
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
        },
        {
            "type": "function",
            "function": {
                "name": "libertar_sala",
                "description": "Cancela uma reserva de sala existente pelo seu código.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "codigo_reserva": {"type": "string"},
                        "motivo": {"type": "string"},
                    },
                    "required": ["codigo_reserva"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "requisitar_equipamento_ti",
                "description": "Submete um pedido de empréstimo de equipamento informático interno.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "equipamento": {
                            "type": "string",
                            "enum": ["portatil", "monitor", "projetor", "adaptador_usb_c", "auriculares"],
                        },
                        "colaborador": {"type": "string"},
                        "dias": {"type": "integer"},
                    },
                    "required": ["equipamento", "colaborador", "dias"],
                },
            },
        },
    ],
    "git_ci": [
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
        },
        {
            "type": "function",
            "function": {
                "name": "git_criar_branch",
                "description": "Cria uma nova branch a partir de uma referência base num repositório.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "repositorio": {"type": "string"},
                        "nova_branch": {"type": "string"},
                        "branch_base": {"type": "string"},
                    },
                    "required": ["repositorio", "nova_branch", "branch_base"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ci_estado_pipeline",
                "description": "Consulta o estado da última execução de CI/CD numa branch.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "repositorio": {"type": "string"},
                        "branch": {"type": "string"},
                        "incluir_logs_erro": {"type": "boolean"},
                    },
                    "required": ["repositorio", "branch"],
                },
            },
        },
    ],
    "energia": [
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
        },
        {
            "type": "function",
            "function": {
                "name": "comunicar_leitura_agua",
                "description": "Envia a leitura atual do contador de água em metros cúbicos.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "numero_contrato": {"type": "string"},
                        "leitura_m3": {"type": "integer"},
                        "data_leitura": {"type": "string"},
                    },
                    "required": ["numero_contrato", "leitura_m3"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "simular_tarifa_eletricidade",
                "description": "Compara custo mensal estimado entre tarifa simples e bi-horária.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "potencia_kva": {"type": "number"},
                        "consumo_mensal_kwh": {"type": "integer"},
                        "ciclo": {"type": "string", "enum": ["simples", "bi_horario_diario", "bi_horario_semanal"]},
                    },
                    "required": ["potencia_kva", "consumo_mensal_kwh", "ciclo"],
                },
            },
        },
    ],
    "suporte": [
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
        },
        {
            "type": "function",
            "function": {
                "name": "consultar_estado_ticket",
                "description": "Obtém o estado atual e o técnico responsável por um ticket.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ticket_id": {"type": "string"},
                    },
                    "required": ["ticket_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "fechar_ticket_suporte",
                "description": "Encerra um ticket resolvido com uma nota de encerramento.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ticket_id": {"type": "string"},
                        "resolucao": {"type": "string"},
                    },
                    "required": ["ticket_id", "resolucao"],
                },
            },
        },
    ],
    "mobilidade": [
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
        },
        {
            "type": "function",
            "function": {
                "name": "verificar_carregador_ev",
                "description": "Verifica postos de carregamento elétrico livres numa localidade.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "localidade": {"type": "string"},
                        "potencia_min_kw": {"type": "integer"},
                        "apenas_livres": {"type": "boolean"},
                    },
                    "required": ["localidade"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "consultar_parque_estacionamento",
                "description": "Consulta lugares disponíveis e tarifa horária de um parque de estacionamento.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cidade": {"type": "string"},
                        "nome_parque": {"type": "string"},
                    },
                    "required": ["cidade", "nome_parque"],
                },
            },
        },
    ],
    "relatorios_bi": [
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
        },
        {
            "type": "function",
            "function": {
                "name": "consultar_balancete_mensal",
                "description": "Obtém receitas, custos e margem operacional de um mês.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ano": {"type": "integer"},
                        "mes": {"type": "integer"},
                        "unidade_negocio": {"type": "string"},
                    },
                    "required": ["ano", "mes"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "comparar_kpis_trimestrais",
                "description": "Compara um indicador KPI entre dois trimestres.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "kpi": {"type": "string", "enum": ["receita", "retencao", "margem_ebitda", "cac"]},
                        "periodo_a": {"type": "string"},
                        "periodo_b": {"type": "string"},
                    },
                    "required": ["kpi", "periodo_a", "periodo_b"],
                },
            },
        },
    ],
    "ecommerce": [
        {
            "type": "function",
            "function": {
                "name": "pesquisar_catalogo_loja",
                "description": "Pesquisa produtos no catálogo de uma loja online com filtros de preço.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "termo": {"type": "string"},
                        "preco_max_eur": {"type": "number"},
                        "em_stock": {"type": "boolean"},
                    },
                    "required": ["termo"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "verificar_estado_pedido",
                "description": "Consulta o estado de processamento de um pedido online.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "numero_pedido": {"type": "string"},
                    },
                    "required": ["numero_pedido"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "processar_devolucao",
                "description": "Inicia um pedido de devolução de artigo de uma compra online.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "numero_pedido": {"type": "string"},
                        "artigo": {"type": "string"},
                        "motivo": {"type": "string", "enum": ["defeito", "tamanho_incorreto", "desistencia", "dano_transporte"]},
                    },
                    "required": ["numero_pedido", "artigo", "motivo"],
                },
            },
        },
    ],
    "restauracao": [
        {
            "type": "function",
            "function": {
                "name": "reservar_mesa_restaurante",
                "description": "Reserva uma mesa num restaurante para uma data e hora.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "restaurante": {"type": "string"},
                        "data": {"type": "string"},
                        "hora": {"type": "string"},
                        "pessoas": {"type": "integer"},
                        "esplanada": {"type": "boolean"},
                    },
                    "required": ["restaurante", "data", "hora", "pessoas"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "pesquisar_alojamento_local",
                "description": "Procura casas ou apartamentos turísticos disponíveis numa zona.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "destino": {"type": "string"},
                        "check_in": {"type": "string"},
                        "noites": {"type": "integer"},
                        "hospedes": {"type": "integer"},
                    },
                    "required": ["destino", "check_in", "noites", "hospedes"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "consultar_ementa_dia",
                "description": "Obtém os pratos do dia de um restaurante ou cantina.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "local": {"type": "string"},
                        "opcao_vegetariana": {"type": "boolean"},
                    },
                    "required": ["local"],
                },
            },
        },
    ],
    "clinica": [
        {
            "type": "function",
            "function": {
                "name": "marcar_consulta_clinica",
                "description": "Agenda uma consulta numa clínica privada por especialidade.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "especialidade": {"type": "string"},
                        "unidade": {"type": "string"},
                        "data_preferida": {"type": "string"},
                        "periodo": {"type": "string", "enum": ["manha", "tarde"]},
                    },
                    "required": ["especialidade", "unidade", "data_preferida"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "consultar_resultados_analises",
                "description": "Verifica se os resultados de análises clínicas já estão disponíveis.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "codigo_requisicao": {"type": "string"},
                    },
                    "required": ["codigo_requisicao"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "remarcar_consulta_clinica",
                "description": "Altera a data de uma marcação clínica existente.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "codigo_marcacao": {"type": "string"},
                        "nova_data": {"type": "string"},
                        "nova_hora": {"type": "string"},
                    },
                    "required": ["codigo_marcacao", "nova_data", "nova_hora"],
                },
            },
        },
    ],
    "rh": [
        {
            "type": "function",
            "function": {
                "name": "submeter_pedido_ferias",
                "description": "Submete um pedido de férias no portal de recursos humanos.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "data_inicio": {"type": "string"},
                        "data_fim": {"type": "string"},
                        "observacoes": {"type": "string"},
                    },
                    "required": ["data_inicio", "data_fim"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "consultar_saldo_ferias",
                "description": "Consulta quantos dias de férias disponíveis um colaborador ainda tem no ano.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ano": {"type": "integer"},
                    },
                    "required": ["ano"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "registar_despesa_viagem",
                "description": "Regista uma despesa profissional para reembolso.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tipo": {"type": "string", "enum": ["alojamento", "alimentacao", "deslocacao", "portagem"]},
                        "valor_eur": {"type": "number"},
                        "data": {"type": "string"},
                        "centro_custo": {"type": "string"},
                    },
                    "required": ["tipo", "valor_eur", "data"],
                },
            },
        },
    ],
    "observabilidade": [
        {
            "type": "function",
            "function": {
                "name": "consultar_metricas_servico",
                "description": "Consulta latência p95 e taxa de erro de um microserviço.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "servico": {"type": "string"},
                        "janela_minutos": {"type": "integer"},
                        "ambiente": {"type": "string", "enum": ["producao", "staging", "dev"]},
                    },
                    "required": ["servico", "janela_minutos", "ambiente"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "listar_alertas_ativos",
                "description": "Lista alertas de monitorização atualmente disparados.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "severidade": {"type": "string", "enum": ["info", "aviso", "critico", "todas"]},
                        "ambiente": {"type": "string", "enum": ["producao", "staging", "dev"]},
                    },
                    "required": ["severidade", "ambiente"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "executar_consulta_sql_readonly",
                "description": "Executa uma consulta SELECT segura numa base de dados analítica.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "base_dados": {"type": "string"},
                        "query": {"type": "string"},
                        "limite_linhas": {"type": "integer"},
                    },
                    "required": ["base_dados", "query"],
                },
            },
        },
    ],
    "cultura_eventos": [
        {
            "type": "function",
            "function": {
                "name": "pesquisar_catalogo_biblioteca",
                "description": "Pesquisa livros disponíveis numa rede municipal de bibliotecas.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "titulo": {"type": "string"},
                        "autor": {"type": "string"},
                        "municipio": {"type": "string"},
                    },
                    "required": ["municipio"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "reservar_bilhete_espetaculo",
                "description": "Reserva bilhetes para um concerto, teatro ou exposição.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "evento": {"type": "string"},
                        "sala": {"type": "string"},
                        "quantidade": {"type": "integer"},
                        "zona": {"type": "string", "enum": ["plateia", "balcao", "camarote"]},
                    },
                    "required": ["evento", "sala", "quantidade"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "consultar_horario_museu",
                "description": "Consulta horários de abertura e entrada gratuita de um museu.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "museu": {"type": "string"},
                        "dia_semana": {"type": "string"},
                    },
                    "required": ["museu"],
                },
            },
        },
    ],
    "domotica": [
        {
            "type": "function",
            "function": {
                "name": "ajustar_termostato",
                "description": "Define a temperatura alvo e o modo de climatização de uma divisão.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "divisao": {"type": "string"},
                        "temperatura_c": {"type": "number"},
                        "modo": {"type": "string", "enum": ["aquecimento", "arrefecimento", "auto", "desligado"]},
                    },
                    "required": ["divisao", "temperatura_c", "modo"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "controlar_iluminacao",
                "description": "Liga, desliga ou ajusta o brilho das luzes de uma divisão.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "divisao": {"type": "string"},
                        "ligado": {"type": "boolean"},
                        "intensidade_pct": {"type": "integer"},
                    },
                    "required": ["divisao", "ligado"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "verificar_sensores_porta",
                "description": "Verifica se portas e janelas da casa estão fechadas.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "piso": {"type": "string", "enum": ["res_do_chao", "primeiro_andar", "todos"]},
                    },
                    "required": ["piso"],
                },
            },
        },
    ],
    "universidade": [
        {
            "type": "function",
            "function": {
                "name": "consultar_pauta_disciplina",
                "description": "Consulta as classificações publicadas numa unidade curricular.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "codigo_uc": {"type": "string"},
                        "epoca": {"type": "string", "enum": ["normal", "recurso", "especial"]},
                        "ano_letivo": {"type": "string"},
                    },
                    "required": ["codigo_uc", "epoca"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "inscrever_turma_pratica",
                "description": "Inscreve um estudante num turno prático de uma unidade curricular.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "codigo_uc": {"type": "string"},
                        "turno": {"type": "string"},
                    },
                    "required": ["codigo_uc", "turno"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "requisitar_certidao_academica",
                "description": "Requisita uma certidão ou declaração nos serviços académicos.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tipo_documento": {"type": "string", "enum": ["matricula", "aproveitamento", "conclusao"]},
                        "idioma": {"type": "string", "enum": ["pt", "en"]},
                        "urgente": {"type": "boolean"},
                    },
                    "required": ["tipo_documento", "idioma"],
                },
            },
        },
    ],
    "agricultura": [
        {
            "type": "function",
            "function": {
                "name": "consultar_humidade_solo",
                "description": "Lê a humidade e temperatura do solo numa parcela agrícola.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "parcela": {"type": "string"},
                        "profundidade_cm": {"type": "integer"},
                    },
                    "required": ["parcela"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ativar_sistema_rega",
                "description": "Ativa a rega gota-a-gota numa parcela durante um número de minutos.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "parcela": {"type": "string"},
                        "duracao_minutos": {"type": "integer"},
                    },
                    "required": ["parcela", "duracao_minutos"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "registar_colheita_lote",
                "description": "Regista os quilogramas colhidos de uma cultura agrícola.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "parcela": {"type": "string"},
                        "cultura": {"type": "string"},
                        "peso_kg": {"type": "number"},
                    },
                    "required": ["parcela", "cultura", "peso_kg"],
                },
            },
        },
    ],
    "comunicacao": [
        {
            "type": "function",
            "function": {
                "name": "enviar_mensagem_canal",
                "description": "Publica uma mensagem num canal interno de equipa.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "canal": {"type": "string"},
                        "mensagem": {"type": "string"},
                        "notificar_todos": {"type": "boolean"},
                    },
                    "required": ["canal", "mensagem"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "pesquisar_emails_caixa",
                "description": "Pesquisa mensagens na caixa de correio por remetente ou palavra-chave.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "termo": {"type": "string"},
                        "remetente": {"type": "string"},
                        "apenas_nao_lidos": {"type": "boolean"},
                    },
                    "required": ["termo"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "definir_lembrete_equipa",
                "description": "Agenda um lembrete automático para um canal ou colaborador.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "destinatario": {"type": "string"},
                        "texto": {"type": "string"},
                        "data_hora": {"type": "string"},
                    },
                    "required": ["destinatario", "texto", "data_hora"],
                },
            },
        },
    ],
}


def _pos(
    domain: str,
    expected_tool: str,
    prompt: str,
    required_keys: list[str],
    mock_output: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "domain": domain,
        "tools": DOMAIN_TOOLS[domain],
        "expected_tool": expected_tool,
        "required_keys": required_keys,
        "prompt": prompt,
        "mock_tool_output": mock_output,
        "mode": "full_loop" if mock_output is not None else "call_only",
    }


def _neg(domain: str, prompt: str) -> dict[str, Any]:
    return {
        "domain": domain,
        "tools": DOMAIN_TOOLS[domain],
        "expected_tool": None,
        "required_keys": [],
        "prompt": prompt,
        "mock_tool_output": None,
        "mode": "no_tool",
    }


def build_tool_replay_scenarios() -> list[dict[str, Any]]:
    """Devolve ~220 cenários diversos e verificáveis de tool-calling em pt-PT."""
    raw: list[dict[str, Any]] = [
        # 1. Armazém & Logística (12)
        _pos("armazem", "consultar_stock_armazem", "Podes verificar o stock disponível do produto SKU-4021 no armazém de Setúbal?", ["sku", "armazem"], {"sku": "SKU-4021", "armazem": "Setúbal", "unidades": 42, "reservadas": 5}),
        _pos("armazem", "consultar_stock_armazem", "Quantas unidades temos em stock do artigo CABO-HDMI-2M no armazém da Maia?", ["sku", "armazem"]),
        _pos("armazem", "consultar_stock_armazem", "Confirma-me a disponibilidade do SKU-8840 no armazém de Leiria, por favor.", ["sku", "armazem"], {"sku": "SKU-8840", "armazem": "Leiria", "unidades": 0, "reservadas": 0}),
        _pos("armazem", "consultar_stock_armazem", "Verifica se ainda há unidades livres da referência BATERIA-12V no armazém de Faro.", ["sku", "armazem"]),
        _pos("armazem", "transferir_stock", "Transfere 25 unidades do SKU-4021 do armazém de Setúbal para o armazém de Santarém.", ["sku", "armazem_origem", "armazem_destino", "quantidade"], {"guia": "TRF-2026-118", "estado": "emitida"}),
        _pos("armazem", "transferir_stock", "Preciso de movimentar 120 unidades do artigo RATO-USB-PT do armazém da Maia para o de Aveiro.", ["sku", "armazem_origem", "armazem_destino", "quantidade"]),
        _pos("armazem", "transferir_stock", "Cria uma transferência de 10 unidades do SKU-9102 de Viseu para Guarda.", ["sku", "armazem_origem", "armazem_destino", "quantidade"], {"guia": "TRF-2026-205", "estado": "agendada"}),
        _pos("armazem", "transferir_stock", "Envia 60 caixas da referência PAPEL-A4-80G do armazém de Loures para o de Évora.", ["sku", "armazem_origem", "armazem_destino", "quantidade"]),
        _pos("armazem", "registar_entrada_mercadoria", "Regista a entrada de 300 unidades do SKU-5501 no armazém de Alverca vindas do fornecedor IberComponentes.", ["sku", "armazem", "quantidade", "fornecedor"], {"lote": "ENT-7741", "confirmado": True}),
        _pos("armazem", "registar_entrada_mercadoria", "Acabámos de receber 85 unidades de TECLADO-PT-ISO no armazém de Braga enviadas pela Lusotech.", ["sku", "armazem", "quantidade", "fornecedor"]),
        _pos("armazem", "registar_entrada_mercadoria", "Dá entrada de 40 unidades do artigo MONITOR-27QHD no armazém do Barreiro, fornecedor NorteDisplay.", ["sku", "armazem", "quantidade", "fornecedor"], {"lote": "ENT-8890", "confirmado": True}),
        _pos("armazem", "registar_entrada_mercadoria", "Lança em sistema a receção de 500 unidades do SKU-1020 em Palmela, fornecedor Embalagens Tejo.", ["sku", "armazem", "quantidade", "fornecedor"]),

        # 2. Crédito & Finanças Pessoais (12)
        _pos("financas_pessoais", "simular_credito_habitacao", "Calcula a prestação mensal de um crédito habitação de 180000 euros a 30 anos com taxa anual de 3.5%.", ["montante_eur", "prazo_anos", "taxa_anual_pct"], {"prestacao_mensal_eur": 808.28, "total_juros_eur": 110980.80}),
        _pos("financas_pessoais", "simular_credito_habitacao", "Quanto ficaria a pagar por mês num empréstimo habitação de 240000 € durante 35 anos a uma taxa de 3.1%?", ["montante_eur", "prazo_anos", "taxa_anual_pct"]),
        _pos("financas_pessoais", "simular_credito_habitacao", "Simula um crédito habitação de 125000 euros a 20 anos com juro anual de 4.0%.", ["montante_eur", "prazo_anos", "taxa_anual_pct"], {"prestacao_mensal_eur": 757.48, "total_juros_eur": 56794.09}),
        _pos("financas_pessoais", "simular_credito_habitacao", "Quero saber a prestação mensal para financiar 310000 euros em 25 anos com taxa de 2.85%.", ["montante_eur", "prazo_anos", "taxa_anual_pct"]),
        _pos("financas_pessoais", "simular_certificados_aforro", "Quanto rende aplicar 15000 euros em Certificados de Aforro durante 36 meses a uma taxa base de 2.5%?", ["capital_inicial_eur", "meses"], {"juros_liquidos_eur": 841.30, "montante_final_eur": 15841.30}),
        _pos("financas_pessoais", "simular_certificados_aforro", "Simula uma poupança de 5000 € em Certificados de Aforro a 24 meses.", ["capital_inicial_eur", "meses"]),
        _pos("financas_pessoais", "simular_certificados_aforro", "Faz a simulação de 40000 euros em Certificados de Aforro por 60 meses com taxa base de 2.4%.", ["capital_inicial_eur", "meses"], {"juros_liquidos_eur": 3692.15, "montante_final_eur": 43692.15}),
        _pos("financas_pessoais", "simular_certificados_aforro", "Se eu colocar 8000 euros em Certificados de Aforro durante 12 meses a 2.2%, quanto recebo?", ["capital_inicial_eur", "meses"]),
        _pos("financas_pessoais", "consultar_despesas_cartao", "Mostra-me quanto gastei no cartão em supermercado no mês 2026-10.", ["mes", "categoria"], {"mes": "2026-10", "categoria": "supermercado", "total_eur": 342.85, "movimentos": 14}),
        _pos("financas_pessoais", "consultar_despesas_cartao", "Consulta todas as despesas do meu cartão referentes a 2026-11.", ["mes", "categoria"]),
        _pos("financas_pessoais", "consultar_despesas_cartao", "Quanto foi o gasto em restauração no cartão durante 2026-09?", ["mes", "categoria"], {"mes": "2026-09", "categoria": "restauracao", "total_eur": 128.40, "movimentos": 6}),
        _pos("financas_pessoais", "consultar_despesas_cartao", "Verifica as despesas de transportes do cartão em 2026-08.", ["mes", "categoria"]),

        # 3. Escritório & Salas (10)
        _pos("escritorio", "reservar_sala", "Reserva uma sala de reuniões para 6 pessoas na sede de Aveiro no dia 2027-02-10 às 10:00.", ["escritorio", "data", "hora", "capacidade"], {"confirmado": True, "sala": "Sala Ria", "codigo_reserva": "AV-902"}),
        _pos("escritorio", "reservar_sala", "Preciso de reservar uma sala no escritório do Porto para 12 pessoas em 2027-03-04 às 15:30.", ["escritorio", "data", "hora", "capacidade"]),
        _pos("escritorio", "reservar_sala", "Marca uma sala para 4 pessoas em Lisboa-Parque das Nações no dia 2027-01-22 às 09:15.", ["escritorio", "data", "hora", "capacidade"], {"confirmado": True, "sala": "Sala Tejo 2", "codigo_reserva": "LX-311"}),
        _pos("escritorio", "reservar_sala", "Reserva uma sala para 8 pessoas no polo de Guimarães em 2027-02-18 às 14:00.", ["escritorio", "data", "hora", "capacidade"]),
        _pos("escritorio", "libertar_sala", "Cancela a reserva de sala com o código AV-902 porque a sessão foi adiada.", ["codigo_reserva"], {"codigo_reserva": "AV-902", "cancelada": True}),
        _pos("escritorio", "libertar_sala", "Liberta a reserva LX-311, por favor.", ["codigo_reserva"]),
        _pos("escritorio", "libertar_sala", "Anula a reserva de sala PT-408 devido a alteração para videoconferência.", ["codigo_reserva"], {"codigo_reserva": "PT-408", "cancelada": True}),
        _pos("escritorio", "requisitar_equipamento_ti", "Requisita um projetor para a colaboradora Inês Ferreira durante 3 dias.", ["equipamento", "colaborador", "dias"], {"pedido_id": "TI-614", "estado": "aprovado"}),
        _pos("escritorio", "requisitar_equipamento_ti", "Pede emprestado um monitor para o colaborador Tiago Mendes por 14 dias.", ["equipamento", "colaborador", "dias"]),
        _pos("escritorio", "requisitar_equipamento_ti", "Preciso de requisitar um adaptador_usb_c para a Marta Silva durante 5 dias.", ["equipamento", "colaborador", "dias"], {"pedido_id": "TI-699", "estado": "pronto_levantamento"}),

        # 4. Git & CI/CD (12)
        _pos("git_ci", "git_listar_commits", "Lista os últimos 5 commits do repositório camoes na branch main.", ["repositorio", "branch"], {"commits": ["4888265 chore: limpeza", "bbacad4 docs: AGENTS.md", "77f6b3e docs: README"]}),
        _pos("git_ci", "git_listar_commits", "Mostra os 10 commits mais recentes da branch develop no repositório portal-clientes.", ["repositorio", "branch"]),
        _pos("git_ci", "git_listar_commits", "Quais foram os últimos 3 commits na branch release/2.1 do repo motor-faturacao?", ["repositorio", "branch"], {"commits": ["a12f09 fix: arredondamento IVA", "b77d21 feat: exportacao SAF-T"]}),
        _pos("git_ci", "git_listar_commits", "Consulta o histórico recente da branch main no repositório infra-terraform.", ["repositorio", "branch"]),
        _pos("git_ci", "git_criar_branch", "Cria a branch feat/dpo-multiturno a partir de main no repositório camoes.", ["repositorio", "nova_branch", "branch_base"], {"criada": True, "branch": "feat/dpo-multiturno"}),
        _pos("git_ci", "git_criar_branch", "Abre uma nova branch fix/timeout-oauth baseada em release/1.4 no repositório api-pagamentos.", ["repositorio", "nova_branch", "branch_base"]),
        _pos("git_ci", "git_criar_branch", "No repositório web-loja, cria a branch chore/atualizar-dependencias a partir de develop.", ["repositorio", "nova_branch", "branch_base"], {"criada": True, "branch": "chore/atualizar-dependencias"}),
        _pos("git_ci", "git_criar_branch", "Cria a branch hotfix/fatura-pdf a partir de main no repo servico-documentos.", ["repositorio", "nova_branch", "branch_base"]),
        _pos("git_ci", "ci_estado_pipeline", "Verifica o estado do pipeline de CI da branch main no repositório camoes, incluindo logs de erro.", ["repositorio", "branch"], {"estado": "sucesso", "duracao_s": 94, "testes_passados": 48}),
        _pos("git_ci", "ci_estado_pipeline", "A build da branch feat/pagamentos-mbway no repo api-pagamentos passou?", ["repositorio", "branch"]),
        _pos("git_ci", "ci_estado_pipeline", "Consulta o estado da última pipeline na branch develop do repositório app-ios com logs de erro.", ["repositorio", "branch"], {"estado": "falhou", "etapa": "lint", "erro": "ruff: unused import em auth.py:12"}),
        _pos("git_ci", "ci_estado_pipeline", "Vê se a CI na branch main do repositório data-pipelines está verde.", ["repositorio", "branch"]),

        # 5. Energia & Utilidades (10)
        _pos("energia", "consultar_consumo_energia", "Verifica o consumo elétrico médio em kWh do contador PT000200012345 nos últimos 30 dias.", ["cpe", "dias"], {"cpe": "PT000200012345", "media_diaria_kwh": 9.4, "total_30d_kwh": 282.0}),
        _pos("energia", "consultar_consumo_energia", "Qual foi o consumo de eletricidade do CPE PT000200099881 nos últimos 7 dias?", ["cpe", "dias"]),
        _pos("energia", "consultar_consumo_energia", "Consulta as leituras dos últimos 90 dias do código CPE PT000200044312.", ["cpe", "dias"], {"cpe": "PT000200044312", "media_diaria_kwh": 11.2, "total_90d_kwh": 1008.0}),
        _pos("energia", "comunicar_leitura_agua", "Comunica a leitura de água de 1482 m3 para o contrato AG-55210 com data de 2026-12-08.", ["numero_contrato", "leitura_m3"], {"registado": True, "referencia": "LEIT-9081"}),
        _pos("energia", "comunicar_leitura_agua", "Envia a contagem do contador de água de 395 metros cúbicos para o contrato SMAS-7712.", ["numero_contrato", "leitura_m3"]),
        _pos("energia", "comunicar_leitura_agua", "Quero submeter a leitura de 2104 m3 no contrato de água EPAL-33819 no dia 2026-12-09.", ["numero_contrato", "leitura_m3"], {"registado": True, "referencia": "LEIT-9210"}),
        _pos("energia", "simular_tarifa_eletricidade", "Simula a fatura mensal de eletricidade para potência contratada de 6.9 kVA, consumo de 320 kWh e ciclo bi_horario_diario.", ["potencia_kva", "consumo_mensal_kwh", "ciclo"], {"estimativa_mensal_eur": 71.40}),
        _pos("energia", "simular_tarifa_eletricidade", "Calcula quanto pagaria por mês com 4.6 kVA e 190 kWh em tarifa simples.", ["potencia_kva", "consumo_mensal_kwh", "ciclo"]),
        _pos("energia", "simular_tarifa_eletricidade", "Compara o custo estimado para 10.35 kVA com 540 kWh mensais em ciclo bi_horario_semanal.", ["potencia_kva", "consumo_mensal_kwh", "ciclo"], {"estimativa_mensal_eur": 124.90}),
        _pos("energia", "consultar_consumo_energia", "Podes obter o consumo dos últimos 15 dias do CPE PT000200077654?", ["cpe", "dias"]),

        # 6. Suporte Técnico / Helpdesk (10)
        _pos("suporte", "criar_ticket_suporte", "Abre um pedido de suporte técnico de prioridade média para o departamento de redes por causa de falhas no Wi-Fi do piso 3.", ["departamento", "assunto", "prioridade"], {"ticket_id": "SUP-4418", "estado": "aberto"}),
        _pos("suporte", "criar_ticket_suporte", "Cria um ticket de prioridade alta para o departamento de sistemas porque o servidor de VPN não aceita ligações.", ["departamento", "assunto", "prioridade"]),
        _pos("suporte", "criar_ticket_suporte", "Submete um ticket de prioridade baixa para o departamento de impressoras sobre falta de toner na sala de contabilidade.", ["departamento", "assunto", "prioridade"], {"ticket_id": "SUP-4490", "estado": "aberto"}),
        _pos("suporte", "criar_ticket_suporte", "Regista um pedido de suporte de prioridade alta para segurança informática devido a um email suspeito de phishing.", ["departamento", "assunto", "prioridade"]),
        _pos("suporte", "consultar_estado_ticket", "Qual é o estado atual do ticket SUP-4418?", ["ticket_id"], {"ticket_id": "SUP-4418", "estado": "em_curso", "tecnico": "Rui Baptista"}),
        _pos("suporte", "consultar_estado_ticket", "Podes verificar quem está a tratar do pedido SUP-3902?", ["ticket_id"]),
        _pos("suporte", "consultar_estado_ticket", "Vê se o ticket SUP-4115 já foi resolvido.", ["ticket_id"], {"ticket_id": "SUP-4115", "estado": "aguarda_validacao", "tecnico": "Carla Neves"}),
        _pos("suporte", "fechar_ticket_suporte", "Fecha o ticket SUP-4115 com a resolução: ponto de acesso substituído e ligação validada.", ["ticket_id", "resolucao"], {"ticket_id": "SUP-4115", "estado": "fechado"}),
        _pos("suporte", "fechar_ticket_suporte", "Encerra o ticket SUP-3877 indicando que a palavra-passe foi reposta com sucesso.", ["ticket_id", "resolucao"]),
        _pos("suporte", "fechar_ticket_suporte", "Marca o ticket SUP-4401 como fechado porque o cabo de rede defeituoso já foi trocado.", ["ticket_id", "resolucao"], {"ticket_id": "SUP-4401", "estado": "fechado"}),

        # 7. Mobilidade Urbana (10)
        _pos("mobilidade", "consultar_estacao_bicicletas", "Consulta a disponibilidade de bicicletas partilhadas na estação Marquês de Pombal em Lisboa.", ["cidade", "estacao"], {"bicicletas_eletricas": 7, "bicicletas_classicas": 3, "docas_livres": 8}),
        _pos("mobilidade", "consultar_estacao_bicicletas", "Há bicicletas livres na estação Cais do Sodré em Lisboa?", ["cidade", "estacao"]),
        _pos("mobilidade", "consultar_estacao_bicicletas", "Verifica quantas docas livres existem na estação Universidade em Aveiro.", ["cidade", "estacao"], {"bicicletas_eletricas": 2, "bicicletas_classicas": 6, "docas_livres": 11}),
        _pos("mobilidade", "consultar_estacao_bicicletas", "Consulta as bicicletas disponíveis na estação Praça da República em Cascais.", ["cidade", "estacao"]),
        _pos("mobilidade", "verificar_carregador_ev", "Procura carregadores elétricos livres em Leiria com potência mínima de 50 kW.", ["localidade"], {"postos_livres": 3, "local": "Área de Serviço A1 Leiria", "potencia_kw": 150}),
        _pos("mobilidade", "verificar_carregador_ev", "Há algum posto de carregamento rápido (>= 100 kW) livre em Santarém?", ["localidade"]),
        _pos("mobilidade", "verificar_carregador_ev", "Verifica carregadores para carros elétricos em Faro, mostrando apenas os livres.", ["localidade"], {"postos_livres": 2, "local": "Fórum Algarve", "potencia_kw": 22}),
        _pos("mobilidade", "consultar_parque_estacionamento", "Quantos lugares livres tem o parque Praça da Figueira em Lisboa?", ["cidade", "nome_parque"], {"lugares_livres": 64, "tarifa_hora_eur": 2.40}),
        _pos("mobilidade", "consultar_parque_estacionamento", "Consulta a lotação do parque Trindade no Porto.", ["cidade", "nome_parque"]),
        _pos("mobilidade", "consultar_parque_estacionamento", "Vê se há lugar disponível no parque Mercado Municipal em Braga.", ["cidade", "nome_parque"], {"lugares_livres": 19, "tarifa_hora_eur": 1.20}),

        # 8. Relatórios & BI (10)
        _pos("relatorios_bi", "exportar_relatorio_financeiro", "Exporta o relatório financeiro do 3.º trimestre de 2026 em formato CSV.", ["ano", "trimestre", "formato"], {"ficheiro": "relatorio_2026_T3.csv", "tamanho_kb": 184}),
        _pos("relatorios_bi", "exportar_relatorio_financeiro", "Gera o relatório financeiro em PDF relativo ao 4.º trimestre de 2025.", ["ano", "trimestre", "formato"]),
        _pos("relatorios_bi", "exportar_relatorio_financeiro", "Preciso do ficheiro xlsx com os resultados financeiros do 1.º trimestre de 2026.", ["ano", "trimestre", "formato"], {"ficheiro": "relatorio_2026_T1.xlsx", "tamanho_kb": 412}),
        _pos("relatorios_bi", "consultar_balancete_mensal", "Mostra-me o balancete mensal de novembro (mês 11) de 2026 da unidade de negócio retalho.", ["ano", "mes"], {"receita_eur": 412500, "custos_eur": 298100, "margem_pct": 27.7}),
        _pos("relatorios_bi", "consultar_balancete_mensal", "Obtém o balancete de outubro de 2026 (mês 10).", ["ano", "mes"]),
        _pos("relatorios_bi", "consultar_balancete_mensal", "Consulta as receitas e custos do mês 6 de 2026 para a unidade cloud.", ["ano", "mes"], {"receita_eur": 189000, "custos_eur": 112400, "margem_pct": 40.5}),
        _pos("relatorios_bi", "comparar_kpis_trimestrais", "Compara o KPI receita entre 2026-Q2 e 2026-Q3.", ["kpi", "periodo_a", "periodo_b"], {"periodo_a": 1120000, "periodo_b": 1285000, "variacao_pct": 14.7}),
        _pos("relatorios_bi", "comparar_kpis_trimestrais", "Faz uma comparação da retenção entre 2025-Q4 e 2026-Q1.", ["kpi", "periodo_a", "periodo_b"]),
        _pos("relatorios_bi", "comparar_kpis_trimestrais", "Quero comparar a margem_ebitda de 2026-Q1 com a de 2026-Q2.", ["kpi", "periodo_a", "periodo_b"], {"periodo_a": 18.4, "periodo_b": 20.1, "variacao_pp": 1.7}),
        _pos("relatorios_bi", "comparar_kpis_trimestrais", "Compara o CAC entre 2025-Q3 e 2026-Q3.", ["kpi", "periodo_a", "periodo_b"]),

        # 9. E-Commerce & Encomendas (10)
        _pos("ecommerce", "pesquisar_catalogo_loja", "Procura teclados mecânicos em stock na loja até 120 euros.", ["termo"], {"resultados": [{"nome": "Teclado Mecânico PT-ISO K8", "preco_eur": 99.90}]}),
        _pos("ecommerce", "pesquisar_catalogo_loja", "Pesquisa mochilas para portátil de 15 polegadas até 60 €.", ["termo"]),
        _pos("ecommerce", "pesquisar_catalogo_loja", "Mostra-me câmaras web 4K disponíveis em stock até 150 euros.", ["termo"], {"resultados": [{"nome": "Webcam Pro 4K", "preco_eur": 129.00}]}),
        _pos("ecommerce", "verificar_estado_pedido", "Qual é o estado do pedido ENC-2026-88412?", ["numero_pedido"], {"numero_pedido": "ENC-2026-88412", "estado": "em_preparacao", "previsao_expedicao": "2026-12-10"}),
        _pos("ecommerce", "verificar_estado_pedido", "Podes confirmar se o pedido ORD-55910 já saiu do armazém?", ["numero_pedido"]),
        _pos("ecommerce", "verificar_estado_pedido", "Verifica como está a encomenda ENC-2026-79103.", ["numero_pedido"], {"numero_pedido": "ENC-2026-79103", "estado": "entregue", "data_entrega": "2026-12-07"}),
        _pos("ecommerce", "processar_devolucao", "Quero devolver uns ténis do pedido ENC-2026-79103 por tamanho incorreto.", ["numero_pedido", "artigo", "motivo"], {"rma": "DEV-3301", "etiqueta_enviada": True}),
        _pos("ecommerce", "processar_devolucao", "Abre uma devolução para a cafeteira elétrica do pedido ORD-44021 porque chegou com defeito.", ["numero_pedido", "artigo", "motivo"]),
        _pos("ecommerce", "processar_devolucao", "Preciso de devolver o candeeiro de secretária da compra ENC-2026-66201 devido a dano no transporte.", ["numero_pedido", "artigo", "motivo"], {"rma": "DEV-3419", "recolha_agendada": True}),
        _pos("ecommerce", "processar_devolucao", "Inicia a devolução por desistência dos auscultadores Bluetooth do pedido ORD-51209.", ["numero_pedido", "artigo", "motivo"]),

        # 10. Restauração & Hotelaria (10)
        _pos("restauracao", "reservar_mesa_restaurante", "Reserva uma mesa para 4 pessoas na Taberna da Rua das Flores no dia 2026-12-18 às 20:30.", ["restaurante", "data", "hora", "pessoas"], {"confirmado": True, "codigo": "RES-812"}),
        _pos("restauracao", "reservar_mesa_restaurante", "Quero marcar mesa na esplanada para 2 pessoas no restaurante Marisqueira do Sul em 2026-12-20 às 13:00.", ["restaurante", "data", "hora", "pessoas"]),
        _pos("restauracao", "reservar_mesa_restaurante", "Marca jantar para 6 pessoas no Solar dos Presuntos no dia 2026-12-22 às 21:00, interior (sem esplanada).", ["restaurante", "data", "hora", "pessoas"], {"confirmado": True, "codigo": "RES-904"}),
        _pos("restauracao", "pesquisar_alojamento_local", "Procura alojamento local em Tavira para 4 hóspedes com entrada em 2027-07-10 durante 5 noites.", ["destino", "check_in", "noites", "hospedes"], {"opcoes": [{"nome": "Casa da Ria Tavira", "preco_total_eur": 640}]}),
        _pos("restauracao", "pesquisar_alojamento_local", "Vê apartamentos disponíveis em Ponta Delgada para 2 pessoas a partir de 2027-05-01 por 4 noites.", ["destino", "check_in", "noites", "hospedes"]),
        _pos("restauracao", "pesquisar_alojamento_local", "Pesquisa casas rurais no Gerês para 6 hóspedes, check-in 2027-04-16, 2 noites.", ["destino", "check_in", "noites", "hospedes"], {"opcoes": [{"nome": "Quinta da Cascata", "preco_total_eur": 390}]}),
        _pos("restauracao", "pesquisar_alojamento_local", "Encontra alojamento local em Óbidos para 3 pessoas a começar em 2027-03-19 por 3 noites.", ["destino", "check_in", "noites", "hospedes"]),
        _pos("restauracao", "consultar_ementa_dia", "Qual é a ementa do dia da Cantina do Campus da Alameda, incluindo opção vegetariana?", ["local"], {"carne": "Arroz de pato à antiga", "peixe": "Bacalhau à Brás", "vegetariano": "Caril de grão e espinafres"}),
        _pos("restauracao", "consultar_ementa_dia", "Consulta os pratos do dia no restaurante O Tasco do Bairro.", ["local"]),
        _pos("restauracao", "consultar_ementa_dia", "Vê a ementa de hoje da Cantina Social de Coimbra com opção vegetariana.", ["local"], {"peixe": "Pescada cozida com todos", "vegetariano": "Lasanha de legumes"}),

        # 11. Clínica & Saúde (10)
        _pos("clinica", "marcar_consulta_clinica", "Marca uma consulta de dermatologia na unidade CUF Descobertas para 2027-01-12 de manhã.", ["especialidade", "unidade", "data_preferida"], {"marcacao": "CLN-2201", "medico": "Dra. Sofia Martins", "hora": "10:15"}),
        _pos("clinica", "marcar_consulta_clinica", "Preciso de agendar consulta de oftalmologia na Clínica da Boavista para 2027-01-25 à tarde.", ["especialidade", "unidade", "data_preferida"]),
        _pos("clinica", "marcar_consulta_clinica", "Agenda uma consulta de medicina dentária na unidade de Cascais no dia 2027-02-03 de manhã.", ["especialidade", "unidade", "data_preferida"], {"marcacao": "CLN-2410", "medico": "Dr. Pedro Correia", "hora": "09:30"}),
        _pos("clinica", "marcar_consulta_clinica", "Quero marcar ortopedia no Hospital da Luz Oeiras para 2027-01-19 à tarde.", ["especialidade", "unidade", "data_preferida"]),
        _pos("clinica", "consultar_resultados_analises", "Verifica se as análises com o código REQ-882410 já têm resultados disponíveis.", ["codigo_requisicao"], {"codigo_requisicao": "REQ-882410", "pronto": True, "pdf_disponivel": True}),
        _pos("clinica", "consultar_resultados_analises", "Os resultados das análises clínicas da requisição LAB-44901 já saíram?", ["codigo_requisicao"]),
        _pos("clinica", "consultar_resultados_analises", "Consulta o estado da requisição de análises REQ-901233.", ["codigo_requisicao"], {"codigo_requisicao": "REQ-901233", "pronto": False, "previsao": "amanhã às 14:00"}),
        _pos("clinica", "remarcar_consulta_clinica", "Remarca a consulta CLN-2201 para o dia 2027-01-18 às 11:30.", ["codigo_marcacao", "nova_data", "nova_hora"], {"confirmado": True, "nova_data": "2027-01-18", "nova_hora": "11:30"}),
        _pos("clinica", "remarcar_consulta_clinica", "Altera a marcação clínica CLN-1988 para 2027-02-09 às 16:00.", ["codigo_marcacao", "nova_data", "nova_hora"]),
        _pos("clinica", "remarcar_consulta_clinica", "Muda a minha consulta CLN-2410 para o dia 2027-02-11 às 10:00.", ["codigo_marcacao", "nova_data", "nova_hora"], {"confirmado": True, "nova_data": "2027-02-11", "nova_hora": "10:00"}),

        # 12. Recursos Humanos & Férias (10)
        _pos("rh", "submeter_pedido_ferias", "Submete um pedido de férias de 2027-08-02 até 2027-08-13 com a observação 'Férias de verão'.", ["data_inicio", "data_fim"], {"pedido_id": "FER-109", "dias_uteis": 10, "estado": "pendente_aprovacao"}),
        _pos("rh", "submeter_pedido_ferias", "Quero marcar férias entre 2027-04-05 e 2027-04-09.", ["data_inicio", "data_fim"]),
        _pos("rh", "submeter_pedido_ferias", "Pede férias de 2027-12-27 a 2027-12-31 indicando 'Natal em família'.", ["data_inicio", "data_fim"], {"pedido_id": "FER-221", "dias_uteis": 5, "estado": "pendente_aprovacao"}),
        _pos("rh", "consultar_saldo_ferias", "Quantos dias de férias ainda tenho disponíveis para o ano de 2026?", ["ano"], {"ano": 2026, "dias_totais": 22, "gozados": 15, "disponiveis": 7}),
        _pos("rh", "consultar_saldo_ferias", "Verifica o meu saldo de férias relativo a 2027.", ["ano"]),
        _pos("rh", "consultar_saldo_ferias", "Consulta quantos dias de férias me sobram em 2026.", ["ano"], {"ano": 2026, "dias_totais": 22, "gozados": 19, "disponiveis": 3}),
        _pos("rh", "registar_despesa_viagem", "Regista uma despesa de alojamento de 145.50 euros datada de 2026-12-03 no centro de custo CC-ENG.", ["tipo", "valor_eur", "data"], {"despesa_id": "DESP-712", "estado": "submetida"}),
        _pos("rh", "registar_despesa_viagem", "Lança uma despesa de portagem no valor de 23.80 € do dia 2026-12-04.", ["tipo", "valor_eur", "data"]),
        _pos("rh", "registar_despesa_viagem", "Regista um almoço de trabalho (alimentacao) de 42.00 euros em 2026-12-05, centro de custo CC-VENDAS.", ["tipo", "valor_eur", "data"], {"despesa_id": "DESP-789", "estado": "submetida"}),
        _pos("rh", "registar_despesa_viagem", "Adiciona uma despesa de deslocacao de 68.90 euros referente a 2026-11-28.", ["tipo", "valor_eur", "data"]),

        # 13. Base de Dados & Observabilidade (10)
        _pos("observabilidade", "consultar_metricas_servico", "Verifica a latência e erros do serviço checkout-api em produção nos últimos 60 minutos.", ["servico", "janela_minutos", "ambiente"], {"p95_ms": 182, "erro_pct": 0.14}),
        _pos("observabilidade", "consultar_metricas_servico", "Consulta as métricas do microserviço auth-gateway em staging nos últimos 15 minutos.", ["servico", "janela_minutos", "ambiente"]),
        _pos("observabilidade", "consultar_metricas_servico", "Como estão as métricas do serviço billing-worker em produção nas últimas 2 horas (120 minutos)?", ["servico", "janela_minutos", "ambiente"], {"p95_ms": 420, "erro_pct": 1.85}),
        _pos("observabilidade", "listar_alertas_ativos", "Lista todos os alertas críticos ativos em produção.", ["severidade", "ambiente"], {"alertas": [{"nome": "HighDiskUsageDB02", "desde": "14:05"}]}),
        _pos("observabilidade", "listar_alertas_ativos", "Há alertas de aviso em staging neste momento?", ["severidade", "ambiente"]),
        _pos("observabilidade", "listar_alertas_ativos", "Mostra todos os alertas ativos no ambiente de produção.", ["severidade", "ambiente"], {"alertas": []}),
        _pos("observabilidade", "executar_consulta_sql_readonly", "Executa na base de dados analytics_pt a consulta 'SELECT regiao, COUNT(*) FROM utilizadores GROUP BY regiao' limitada a 20 linhas.", ["base_dados", "query"], {"linhas": [["Norte", 12400], ["Lisboa", 18900], ["Centro", 7300]]}),
        _pos("observabilidade", "executar_consulta_sql_readonly", "Corre na base de dados vendas_dw o SELECT 'SELECT produto_id, SUM(valor) FROM faturas GROUP BY produto_id ORDER BY 2 DESC' com limite de 10 linhas.", ["base_dados", "query"]),
        _pos("observabilidade", "executar_consulta_sql_readonly", "Na base de dados telemetria, executa 'SELECT versao_app, COUNT(*) FROM eventos WHERE dia = CURRENT_DATE GROUP BY versao_app' até 15 linhas.", ["base_dados", "query"], {"linhas": [["3.4.1", 8420], ["3.4.0", 910]]}),
        _pos("observabilidade", "consultar_metricas_servico", "Analisa as métricas do serviço search-indexer em dev nos últimos 30 minutos.", ["servico", "janela_minutos", "ambiente"]),

        # 14. Bibliotecas, Cultura & Eventos (10)
        _pos("cultura_eventos", "pesquisar_catalogo_biblioteca", "Procura o livro 'Os Maias' de Eça de Queirós na rede de bibliotecas do município de Lisboa.", ["municipio"], {"exemplares_disponiveis": 4, "biblioteca": "Biblioteca Palácio Galveias"}),
        _pos("cultura_eventos", "pesquisar_catalogo_biblioteca", "Vê se existe 'Memorial do Convento' de José Saramago na biblioteca municipal do Porto.", ["municipio"]),
        _pos("cultura_eventos", "pesquisar_catalogo_biblioteca", "Pesquisa livros de Sophia de Mello Breyner Andresen nas bibliotecas de Coimbra.", ["municipio"], {"exemplares_disponiveis": 9, "biblioteca": "Biblioteca Municipal de Coimbra"}),
        _pos("cultura_eventos", "reservar_bilhete_espetaculo", "Reserva 2 bilhetes na plateia para o espetáculo 'Noite de Fado' na Casa da Música.", ["evento", "sala", "quantidade"], {"codigo": "BIL-9912", "total_eur": 44.0}),
        _pos("cultura_eventos", "reservar_bilhete_espetaculo", "Quero 3 bilhetes no balcão para a peça 'Frei Luís de Sousa' no Teatro Nacional D. Maria II.", ["evento", "sala", "quantidade"]),
        _pos("cultura_eventos", "reservar_bilhete_espetaculo", "Compra 4 bilhetes de plateia para o concerto da Orquestra Gulbenkian no Grande Auditório.", ["evento", "sala", "quantidade"], {"codigo": "BIL-9988", "total_eur": 96.0}),
        _pos("cultura_eventos", "reservar_bilhete_espetaculo", "Reserva 1 bilhete no camarote para a ópera 'La Traviata' no Teatro Nacional de São Carlos.", ["evento", "sala", "quantidade"]),
        _pos("cultura_eventos", "consultar_horario_museu", "Qual é o horário do Museu Nacional de Arte Antiga ao domingo?", ["museu"], {"abre": "10:00", "fecha": "18:00", "entrada_gratuita_residentes": True}),
        _pos("cultura_eventos", "consultar_horario_museu", "A que horas abre o Museu do Azulejo à terça-feira?", ["museu"]),
        _pos("cultura_eventos", "consultar_horario_museu", "Consulta o horário de funcionamento do Museu de Serralves ao sábado.", ["museu"], {"abre": "10:00", "fecha": "19:00"}),

        # 15. Casa Inteligente / Domótica (10)
        _pos("domotica", "ajustar_termostato", "Coloca o termóstato da sala de estar nos 21.5 graus em modo aquecimento.", ["divisao", "temperatura_c", "modo"], {"divisao": "sala de estar", "temperatura_c": 21.5, "modo": "aquecimento"}),
        _pos("domotica", "ajustar_termostato", "Define o quarto principal para 19 graus em modo arrefecimento.", ["divisao", "temperatura_c", "modo"]),
        _pos("domotica", "ajustar_termostato", "Põe o escritório a 20.5 graus em modo automático.", ["divisao", "temperatura_c", "modo"], {"divisao": "escritório", "temperatura_c": 20.5, "modo": "auto"}),
        _pos("domotica", "ajustar_termostato", "Desliga a climatização da cozinha definindo temperatura 20 e modo desligado.", ["divisao", "temperatura_c", "modo"]),
        _pos("domotica", "controlar_iluminacao", "Liga a luz da sala de jantar com intensidade de 60%.", ["divisao", "ligado"], {"divisao": "sala de jantar", "ligado": True, "intensidade_pct": 60}),
        _pos("domotica", "controlar_iluminacao", "Apaga as luzes da garagem.", ["divisao", "ligado"]),
        _pos("domotica", "controlar_iluminacao", "Acende a iluminação do corredor a 30% de brilho.", ["divisao", "ligado"], {"divisao": "corredor", "ligado": True, "intensidade_pct": 30}),
        _pos("domotica", "controlar_iluminacao", "Desliga a luz do escritório, por favor.", ["divisao", "ligado"]),
        _pos("domotica", "verificar_sensores_porta", "Verifica se todas as portas e janelas do rés-do-chão estão fechadas.", ["piso"], {"abertas": []}),
        _pos("domotica", "verificar_sensores_porta", "Confirma o estado dos sensores de portas e janelas em todos os pisos.", ["piso"], {"abertas": ["janela_varanda_1andar"]}),

        # 16. Universidade (Gestão Académica Interna) (10)
        _pos("universidade", "consultar_pauta_disciplina", "Consulta a pauta da época normal da unidade curricular LEIC-AED no ano letivo 2026/2027.", ["codigo_uc", "epoca"], {"publicada": True, "media_turma": 13.8, "aprovados_pct": 82.0}),
        _pos("universidade", "consultar_pauta_disciplina", "A pauta de recurso da disciplina MIEIC-BD já foi publicada?", ["codigo_uc", "epoca"]),
        _pos("universidade", "consultar_pauta_disciplina", "Verifica a pauta de época especial da UC ENG-CALC2 em 2025/2026.", ["codigo_uc", "epoca"], {"publicada": True, "media_turma": 12.1}),
        _pos("universidade", "inscrever_turma_pratica", "Inscreve-me no turno prático TP03 da unidade curricular LEIC-SO.", ["codigo_uc", "turno"], {"inscrito": True, "horario": "Quarta 14:00-16:00"}),
        _pos("universidade", "inscrever_turma_pratica", "Quero entrar na turma prática PL02 de MIEIC-COMP.", ["codigo_uc", "turno"]),
        _pos("universidade", "inscrever_turma_pratica", "Regista a minha inscrição no turno TP01 da disciplina BIO-GEN1.", ["codigo_uc", "turno"], {"inscrito": False, "motivo": "turno_cheio"}),
        _pos("universidade", "requisitar_certidao_academica", "Requisita uma certidão de matrícula em inglês com caráter urgente.", ["tipo_documento", "idioma"], {"pedido": "CERT-4012", "taxa_eur": 15.0}),
        _pos("universidade", "requisitar_certidao_academica", "Preciso de uma declaração de aproveitamento em português, sem urgência.", ["tipo_documento", "idioma"]),
        _pos("universidade", "requisitar_certidao_academica", "Pede a certidão de conclusão do curso em português com urgência.", ["tipo_documento", "idioma"], {"pedido": "CERT-4099", "taxa_eur": 25.0}),
        _pos("universidade", "requisitar_certidao_academica", "Requisita certidão de matrícula em português.", ["tipo_documento", "idioma"]),

        # 17. Agricultura & IoT (8)
        _pos("agricultura", "consultar_humidade_solo", "Lê a humidade do solo na parcela Vinha-Norte a 30 cm de profundidade.", ["parcela"], {"parcela": "Vinha-Norte", "humidade_pct": 24.5, "temperatura_c": 16.2}),
        _pos("agricultura", "consultar_humidade_solo", "Como está a humidade do solo na parcela Olival-Sul?", ["parcela"]),
        _pos("agricultura", "consultar_humidade_solo", "Consulta o sensor de solo da parcela Pomar-Este a 15 cm.", ["parcela"], {"parcela": "Pomar-Este", "humidade_pct": 41.0, "temperatura_c": 15.8}),
        _pos("agricultura", "ativar_sistema_rega", "Ativa a rega na parcela Vinha-Norte durante 45 minutos.", ["parcela", "duracao_minutos"], {"estado": "ligada", "desliga_em_min": 45}),
        _pos("agricultura", "ativar_sistema_rega", "Liga o sistema de rega da parcela Horta-Estufa por 20 minutos.", ["parcela", "duracao_minutos"]),
        _pos("agricultura", "ativar_sistema_rega", "Arranca a rega gota-a-gota na parcela Olival-Sul durante 60 minutos.", ["parcela", "duracao_minutos"], {"estado": "ligada", "desliga_em_min": 60}),
        _pos("agricultura", "registar_colheita_lote", "Regista uma colheita de 1250 kg de uva Touriga Nacional na parcela Vinha-Norte.", ["parcela", "cultura", "peso_kg"], {"lote_colheita": "COL-2026-19"}),
        _pos("agricultura", "registar_colheita_lote", "Lança 840.5 kg de azeitona Galega colhidos na parcela Olival-Sul.", ["parcela", "cultura", "peso_kg"]),

        # 18. Comunicação Interna (8)
        _pos("comunicacao", "enviar_mensagem_canal", "Envia para o canal #engenharia a mensagem 'Deploy da v2.4 concluído sem erros' sem notificar toda a gente.", ["canal", "mensagem"], {"enviada": True, "ts": "1733754100"}),
        _pos("comunicacao", "enviar_mensagem_canal", "Publica no canal #avisos-gerais: 'O escritório fecha às 17h na sexta-feira' notificando todos.", ["canal", "mensagem"]),
        _pos("comunicacao", "enviar_mensagem_canal", "Escreve no canal #suporte que a manutenção da base de dados começa às 22h.", ["canal", "mensagem"], {"enviada": True, "ts": "1733754300"}),
        _pos("comunicacao", "pesquisar_emails_caixa", "Procura emails não lidos sobre 'fatura anual' enviados por contabilidade@empresa.pt.", ["termo"], {"encontrados": 2, "assuntos": ["Fatura anual 2026", "Re: Fatura anual 2026"]}),
        _pos("comunicacao", "pesquisar_emails_caixa", "Pesquisa na minha caixa de correio mensagens com o termo 'contrato de prestação'.", ["termo"]),
        _pos("comunicacao", "pesquisar_emails_caixa", "Encontra emails enviados por ana.costa@empresa.pt sobre 'auditoria'.", ["termo"], {"encontrados": 1, "assuntos": ["Checklist auditoria Q4"]}),
        _pos("comunicacao", "definir_lembrete_equipa", "Define um lembrete para o canal #produto em 2026-12-14 09:30 com o texto 'Fechar notas de lançamento'.", ["destinatario", "texto", "data_hora"], {"lembrete_id": "REM-512"}),
        _pos("comunicacao", "definir_lembrete_equipa", "Cria um lembrete para o colaborador @joao.silva no dia 2026-12-11 15:00 a dizer 'Rever PR do parser XML'.", ["destinatario", "texto", "data_hora"]),

        # 19. Mais cenários positivos variados (cross-check de tipos: floats, booleans, enums, múltiplos args) (16)
        _pos("armazem", "consultar_stock_armazem", "Preciso de saber quantas unidades há do SKU-7721 no armazém do Funchal.", ["sku", "armazem"]),
        _pos("financas_pessoais", "consultar_despesas_cartao", "Quanto gastei em saúde no cartão no mês 2026-11?", ["mes", "categoria"], {"mes": "2026-11", "categoria": "saude", "total_eur": 89.50, "movimentos": 3}),
        _pos("escritorio", "requisitar_equipamento_ti", "Requisita um portátil para o colaborador Diogo Carvalho durante 10 dias.", ["equipamento", "colaborador", "dias"]),
        _pos("git_ci", "ci_estado_pipeline", "Verifica o pipeline de CI da branch feat/pt-pt-eval no repositório camoes sem logs de erro.", ["repositorio", "branch"]),
        _pos("energia", "simular_tarifa_eletricidade", "Quanto custaria por mês ter 3.45 kVA com 110 kWh em tarifa simples?", ["potencia_kva", "consumo_mensal_kwh", "ciclo"]),
        _pos("suporte", "criar_ticket_suporte", "Cria um ticket de prioridade média para o departamento de email porque não consigo configurar o IMAP.", ["departamento", "assunto", "prioridade"]),
        _pos("mobilidade", "verificar_carregador_ev", "Verifica postos de carregamento elétrico em Évora com potência mínima de 22 kW, só livres.", ["localidade"]),
        _pos("relatorios_bi", "exportar_relatorio_financeiro", "Exporta os resultados do 2.º trimestre de 2026 em formato pdf.", ["ano", "trimestre", "formato"]),
        _pos("ecommerce", "pesquisar_catalogo_loja", "Procura discos SSD NVMe de 1TB em stock até 95 euros.", ["termo"]),
        _pos("restauracao", "reservar_mesa_restaurante", "Marca uma mesa na esplanada para 5 pessoas no restaurante O Pescador no dia 2026-12-27 às 13:30.", ["restaurante", "data", "hora", "pessoas"]),
        _pos("clinica", "marcar_consulta_clinica", "Agenda consulta de cardiologia na unidade de Coimbra para 2027-02-14 de manhã.", ["especialidade", "unidade", "data_preferida"]),
        _pos("rh", "submeter_pedido_ferias", "Submete férias de 2027-06-14 a 2027-06-18.", ["data_inicio", "data_fim"]),
        _pos("observabilidade", "listar_alertas_ativos", "Verifica se existem alertas críticos em staging.", ["severidade", "ambiente"]),
        _pos("cultura_eventos", "consultar_horario_museu", "Qual é o horário do Museu Calouste Gulbenkian à quarta-feira?", ["museu"]),
        _pos("domotica", "controlar_iluminacao", "Liga a luz da cozinha a 100% de intensidade.", ["divisao", "ligado"]),
        _pos("universidade", "consultar_pauta_disciplina", "Consulta a pauta da época normal da UC LEIC-IA do ano letivo 2026/2027.", ["codigo_uc", "epoca"]),

        # 20. Cenários Negativos (`no_tool_needed`) — Conhecimento Geral + Esclarecimentos (36)
        _neg("armazem", "Qual é a diferença entre uma lista e um tuplo em Python? Não precisas de consultar nenhuma ferramenta."),
        _neg("suporte", "Resume em dois parágrafos a importância do Tratado de Tordesilhas."),
        _neg("financas_pessoais", "Explica-me em termos simples o que é a TAEG num crédito habitação."),
        _neg("financas_pessoais", "Qual é a diferença entre taxa fixa e taxa variável num empréstimo bancário em Portugal?"),
        _neg("escritorio", "Quais são três boas práticas para conduzir reuniões de equipa mais curtas e produtivas?"),
        _neg("git_ci", "Explica a diferença entre `git merge` e `git rebase` em Português Europeu."),
        _neg("git_ci", "O que significa integração contínua (CI) no desenvolvimento de software?"),
        _neg("energia", "Como funciona, em geral, a tarifa bi-horária de eletricidade em Portugal?"),
        _neg("energia", "Dá-me quatro dicas práticas para poupar eletricidade em casa durante o inverno."),
        _neg("mobilidade", "Quais são as principais vantagens ambientais das bicicletas elétricas em meio urbano?"),
        _neg("relatorios_bi", "O que significa a sigla EBITDA na análise financeira de uma empresa?"),
        _neg("ecommerce", "Em Portugal, qual é o prazo legal habitual de livre resolução em compras online?"),
        _neg("restauracao", "Sugere três pratos tradicionais da gastronomia alentejana e descreve-os brevemente."),
        _neg("clinica", "Qual é a diferença entre um oftalmologista e um optometrista?"),
        _neg("rh", "Quais são as vantagens do trabalho híbrido para equipas de engenharia?"),
        _neg("observabilidade", "O que representa a latência p95 num sistema distribuído?"),
        _neg("cultura_eventos", "Quem foi Eça de Queirós e qual é a importância de 'Os Maias' na literatura portuguesa?"),
        _neg("domotica", "Por que razão manter o termóstato entre 19 °C e 21 °C ajuda a reduzir consumos energéticos?"),
        _neg("universidade", "O que é o sistema de créditos ECTS no ensino superior europeu?"),
        _neg("agricultura", "Por que motivo a rega gota-a-gota é mais eficiente do que a rega por aspersão em climas secos?"),
        _neg("comunicacao", "Escreve um pequeno modelo de email profissional em pt-PT a confirmar a receção de uma proposta."),
        # Pedidos ambíguos / parâmetros obrigatórios em falta -> pedir esclarecimento sem inventar chamada!
        _neg("armazem", "Quero transferir stock entre armazéns, mas ainda não decidi o produto nem as quantidades. Que dados precisas que eu confirme?"),
        _neg("financas_pessoais", "Gostava de simular um crédito habitação, mas ainda não sei o valor nem o prazo. Quais são os dados necessários?"),
        _neg("escritorio", "Quero reservar uma sala de reuniões esta semana, mas ainda não combinei a hora nem o escritório com a equipa. O que precisas de saber?"),
        _neg("git_ci", "Quero criar uma branch nova num repositório, mas ainda não escolhi o nome nem o projeto. O que devo indicar-te?"),
        _neg("energia", "Preciso de comunicar a leitura da água, mas ainda não fui ver o contador nem tenho o contrato à mão. Que dados vou precisar de te dar?"),
        _neg("suporte", "Tenho um problema técnico mas ainda não sei a prioridade nem a que departamento pertence. Que informações precisas para abrir o ticket?"),
        _neg("relatorios_bi", "Quero exportar um relatório financeiro, mas ainda não decidi o trimestre nem o formato do ficheiro. Podes dizer-me que opções existem?"),
        _neg("ecommerce", "Quero fazer a devolução de uma compra, mas não tenho aqui o número do pedido. O que preciso de reunir antes de avançar?"),
        _neg("restauracao", "Quero reservar mesa num restaurante este fim de semana, mas ainda não sei quantas pessoas somos nem a hora. Que informações precisas?"),
        _neg("clinica", "Quero marcar uma consulta numa clínica, mas ainda não sei a especialidade nem o dia. O que devo confirmar primeiro?"),
        _neg("rh", "Quero submeter um pedido de férias, mas ainda não escolhi as datas de início e fim. Como posso preparar o pedido?"),
        _neg("observabilidade", "Quero consultar métricas de um serviço, mas não me recordo do nome exato nem do ambiente. Que campos precisas?"),
        _neg("cultura_eventos", "Quero reservar bilhetes para um espetáculo, mas ainda não decidi qual nem quantos bilhetes. O que precisas de saber primeiro?"),
        _neg("domotica", "Quero ajustar o termóstato de casa, mas ainda não decidi em que divisão nem a que temperatura. Que definições posso escolher?"),
        _neg("universidade", "Quero requisitar uma certidão académica, mas ainda não sei se preciso dela em português ou em inglês. Que tipos de certidão posso pedir?"),
    ]

    scenarios: list[dict[str, Any]] = []
    for idx, sc in enumerate(raw, start=1):
        item = dict(sc)
        item["id"] = f"sr_tool_{idx:03d}"
        scenarios.append(item)
    return scenarios


CODING_AND_LOGIC_PROMPTS: list[tuple[str, bool]] = [
    # (prompt, use_thinking)
    ("Escreve uma função em Python com tipagem estática que valide um número de telemóvel português (+351 ou 9 dígitos começados por 9) e explica o código em Português Europeu.", False),
    ("Escreve uma consulta SQL (PostgreSQL) que calcule o total de faturação mensal por cliente nos últimos 12 meses, ordenando dos maiores para os menores clientes, e explica cada cláusula em pt-PT.", False),
    ("Implementa em Python um algoritmo de pesquisa binária iterativa com testes unitários em pytest e explica a complexidade temporal em pt-PT.", False),
    ("Cria um decorador em Python que faça retry com backoff exponencial até 3 tentativas para chamadas HTTP falhadas e explica o funcionamento em pt-PT.", False),
    ("Escreve um comando de shell/awk para contar as 10 rotas HTTP mais frequentes num ficheiro `access.log` e explica cada parte do pipeline em pt-PT.", False),
    ("Explica como evitar SQL injection em FastAPI com SQLAlchemy usando um exemplo prático em Python e Português Europeu.", False),
    ("Implementa em Python uma cache LRU simples usando `collections.OrderedDict` e explica cada método em Português Europeu.", False),
    ("Escreve uma expressão regular em Python para extrair códigos postais portugueses (`NNNN-NNN`) de um texto e explica cada parte em pt-PT.", False),
    ("Um comboio parte de Lisboa às 08:15 a 140 km/h e outro parte do Porto (a 315 km de distância) às 08:45 em sentido contrário a 160 km/h. A que horas se cruzam? Resolve passo a passo em pt-PT.", True),
    ("Numa turma de 32 alunos, 18 falam inglês, 14 falam francês e 6 não falam nenhuma das duas línguas. Quantos alunos falam ambas as línguas? Explica o raciocínio em pt-PT.", True),
    ("Uma loja aplica primeiro um desconto de 20% num computador portátil de 1200 € e depois adiciona 23% de IVA sobre o preço com desconto. Qual é o preço final? Resolve passo a passo em pt-PT.", True),
    ("Três torneiras enchem um depósito em 4h, 6h e 12h respetivamente. Em quanto tempo enchem o depósito se estiverem abertas em simultâneo? Explica passo a passo em pt-PT.", True),
    ("Um ciclista sobe uma serra a 15 km/h e desce o mesmo percurso a 45 km/h. Qual foi a sua velocidade média na ida e volta? Demonstra passo a passo em pt-PT.", True),
    ("Se 5 impressoras imprimem 500 páginas em 10 minutos, quantos minutos demoram 8 impressoras iguais a imprimir 1600 páginas? Explica o raciocínio em pt-PT.", True),
]
