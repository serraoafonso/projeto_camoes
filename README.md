# Projeto CAMÕES

> **Iniciativa de I&D Open-Source (Licença Apache-2.0)**
> **Estado atual:** `Fase 2 em curso — Ciclo Piloto 2 (CAMÕES-v0.2-SFT) concluído (tool_calling_pt recuperado para 100%)`
> **Meta Principal:** Construir um modelo aberto **CAMÕES (~9B)** com fidelidade de Português Europeu (pt-PT) ao nível do **AMALIA-9B** preservando raciocínio, matemática e *tool-calling* do modelo base — deixando uma **receita aberta** e um **benchmark limpo** reutilizáveis para qualquer modelo futuro (alvo: abril de 2027).

---

## A Tese

Tal como o **AMALIA-9B** parte de um modelo base aberto (`EuroLLM-9B`), o **Projeto CAMÕES** parte de um modelo base aberto mais recente e capaz (**`Qwen/Qwen3.5-9B`**, com *thinking* e *tool-calling* nativos) e foca o pós-treino cirúrgico (SFT leve + DPO multi-turno + GRPO opcional) no que realmente falta: **Português Europeu (pt-PT) natural e consistente em diálogos multi-turno**, sem degradar a inteligência nem as capacidades de agente do modelo base.

Nos nossos placares mostramos sempre **as duas referências**:
1. **Ganho direto face ao próprio modelo base (`Qwen3.5-9B` Base → `CAMÕES`)** — para transparência total sobre o que vem do nosso treino vs o que vem do modelo base.
2. **Comparação direta com o `AMALIA-9B`** — a referência nacional aberta que disponibilizou os datasets e benchmarks que tornam este trabalho possível.

---

## Onde Estamos Agora (Roadmap)

| Fase | Estado | Resumo & Evidência |
| :--- | :---: | :--- |
| **Fase 0 — A Bússola** | **Concluída** | Detetor determinístico de pt-BR (0/70 falsos positivos), Placar Unificado (8+ benchmarks) e seleção do modelo base vencedor (`Qwen3.5-9B` vs `Gemma 4 E4B` vs `Granite 4.2 8B`). Ver [docs/PHASE0_INITIAL_RESULTS.md](docs/PHASE0_INITIAL_RESULTS.md). |
| **Fase 1 — Laboratório de Dados** | **Concluída (v1)** | Mistura SFT descontaminada (`6 774` exemplos verificados contra `130 812` *13-grams*, 18% Replay técnico Math/SWE + *self-replay* nativo do `Qwen3.5-9B`), sementes DPO multi-turno (`20` conversas) e notebook Colab GPU. |
| **Fase 2 — Ciclo Piloto 1 (`v0.1-SFT`)** | **Concluída** | Primeiro treino piloto em 4-bit QLoRA (`1 600` exemplos, `120` passos, 30 min em L4, ~3 CUs). Validou fortes ganhos em pt-PT (`P3B3` 73,3% → **93,3%** conversas limpas) e detetou uma queda em `tool_calling_pt` (`100% → 75%`) via Regra 2. Ver [docs/PHASE2_CYCLE1_RESULTS.md](docs/PHASE2_CYCLE1_RESULTS.md). |
| **Fase 2 — Ciclo Piloto 2 (`v0.2-SFT`)** | **Concluída** | *Self-replay* de *tool-calling* expandido para **227 exemplos (`10,7%`)**, bug do `chat_template.jinja` corrigido, treino em 4-bit L4 (`2 121` ex., `95` passos, `1,35` épocas, `lr=5e-5`, `22m26s`). **`tool_calling_pt` recuperou para `100%` (`20/20`, `16/16` paragens limpas)**, `p3b3` subiu para **`99,20%`** (`0%` drift nos turnos 2–4) e `pt_c` para **`74,29%`**. Ver [docs/PHASE2_CYCLE2_RESULTS.md](docs/PHASE2_CYCLE2_RESULTS.md). |
| **Fase 2 — Camada 2 (DPO Multi-Turno)** | **Próximo passo** | Gerar pares `chosen/rejected` discriminativos pt-PT vs pt-BR e multi-turno sobre a `v0.2-SFT` para subir `alba_mcq` (`63,3% → 80%+`), `pt_c` (`74,3% → 85%+`) e `p3b3` (`>99,5%`) mantendo `tool_calling_pt = 100%`. |
| **Fase 2 — Camada 3 (GRPO Opcional)** | **Opcional** | Só entra se SFT + DPO não chegarem; sempre com controlo KL/naturalidade para prevenir *reward hacking*, e validado fora do treino por juízes LLM + humanos. |
| **Fase 3 — Treino Final BF16 & Lançamento** | **Pendente** | Treino final em precisão total **BF16 LoRA (16-bit)** em A100 (sem 4-bit), exames limpos IAVE 2024–2026, teste de segurança `xstest_ptpt`, **2 juízes LLM + leitura humana cega (~100 conversas)** e publicação aberta (`safetensors` 16-bit + GGUFs `Q8_0`/`Q4_K_M`). |

---

## Placar Atual (`CAMÕES-v0.2-SFT` — Piloto 4-bit)

> Nota: `CAMÕES-v0.2-SFT` é um **ciclo piloto de validação de receita** (2 121 exemplos, 4-bit QLoRA em L4). O modelo final `CAMÕES-v1.0` será treinado em **BF16 (16-bit)** em A100 após validar SFT + DPO nos ciclos piloto.

| Benchmark | Amostra | AMALIA-9B | Qwen3.5-9B Base | CAMÕES-v0.1-SFT | **`CAMÕES-v0.2-SFT`** | Δ vs Base | Δ vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pt_exams` (Exames Nacionais PT) | `n=30` | 63,33% | 80,00% *(4-bit: 66,7%)* | 83,33% | **83,33%** | **+3,33 pp** | **+20,00 pp** |
| `alba_mcq` (Linguística pt-PT) | `n=30` | 60,00% | 70,00% | **80,00%** | **63,33%** | -6,67 pp | **+3,33 pp** |
| `cultura_viva` (Cultura Portuguesa) | `n=30` | 56,67% | 56,67% | **66,67%** | **63,33%** | **+6,66 pp** | **+6,66 pp** |
| `pt_c` (pt-PT vs pt-BR) | **70/70** | 67,14% | 65,71% *(4-bit: 72,9%)* | 72,86% | **74,29%** | **+8,58 pp** | **+7,15 pp** |
| `p3b3` fidelidade pt-PT (regras) | `n=15` | **99,44%** | 95,40% | 98,26% | **99,20%** | **+3,80 pp** | -0,24 pp |
| `p3b3` conversas 100% limpas | `n=15` | **93,33%** (14/15) | 73,33% (11/15) | **93,33%** (14/15) | **93,33%** (14/15) | **+20,00 pp** | **0,00 pp** |
| `math_500_pt` (Regra 2 — Matemática) | `n=5` / `n=10` | 100,00% (`n=5`) | 100,00% (`n=5`) | 100,00% (`n=5`) | **100,00%** (`n=5`) / **80,00%** (`n=10`, 100% pt-PT) | 0,00 pp | 0,00 pp |
| `tool_calling_pt` (Regra 2 — Agentes) | **20/20** | 20,00% | **100,00%** *(L4 OFF)* | 75,00% *(15/20)* | **100,00%** *(20/20, 16/16 limpas)* | **0,00 pp** | **+80,00 pp** |

- **O que a `v0.2` resolveu por completo:** `tool_calling_pt` voltou a **`100,0%` (`20/20`)** com **`16/16` paragens limpas** (`</tool_call><|im_end|>`, zero alucinação de `<tool_response>`) e **`100%` pt-PT**; no `P3B3`, a fidelidade subiu para **`99,20%`** (apenas `1` deslize — `banheiro` — em 42 turnos, com **`0,0%` pt-BR nos turnos 2, 3 e 4**); `pt_c` atingiu novo máximo (**`74,29%`**) e `pt_exams` manteve **`83,33%`**.
- **O que fica para a Camada 2 (DPO):** com SFT mais leve (`1,35` épocas, `lr=5e-5`), `alba_mcq` desceu de `80%` → `63,33%` (ainda acima do AMALIA) por aceitar opções candidatas com marcas pt-BR subtis (*carteira de motorista*, *tava*, *pra gente*) — exatamente o que pares discriminativos `chosen/rejected` de DPO corrigem sem degradar *tool-calling*.

Relatórios detalhados: [docs/PHASE0_INITIAL_RESULTS.md](docs/PHASE0_INITIAL_RESULTS.md) · [docs/PHASE2_CYCLE1_RESULTS.md](docs/PHASE2_CYCLE1_RESULTS.md) · [docs/PHASE2_CYCLE2_RESULTS.md](docs/PHASE2_CYCLE2_RESULTS.md).

---

## O que Já Está Construído no Código

- **Detetor determinístico de pt-BR por regras (`camoes.detector`)** — custo 0€, 100% reprodutível, deteta gerúndios progressivos, léxico pt-BR, ortografia brasileira e sintaxe/pronomes ignorando código e blocos `<think>`.
- **Placar Unificado (`camoes.eval`)** — liga-se diretamente aos benchmarks públicos do AMALIA no Hugging Face e aos testes "10x" do CAMÕES, gravando traces JSONL, `scoreboard.json` e relatórios Markdown lado-a-lado:
  - `pt_c` (`amalia-llm/pt_text_completion`), `alba_mcq` (`amalia-llm/alba_mcq`), `cultura_viva` (`amalia-llm/cultura-viva-pt-mcq`), `pt_exams` (`amalia-llm/pt_exams`), `iave_clean` (`data/benchmarks/iave_2024_2026/`), `p3b3` (`amalia-llm/P3B3`), `math_500_pt` (`amalia-llm/math-500-ptpt`), `tool_calling_pt` (`data/benchmarks/tool_calling_pt/tasks.jsonl`) e hook local para `tuguesice`.
- **Descontaminador de *13-grams* (`camoes decontaminate`)** — garante zero fuga entre dados de treino e benchmarks.
- **Laboratório de Dados (`scripts/build_phase1_datasets.py`, `scripts/generate_self_replay.py`, `scripts/generate_multiturn_dpo.py`)** — constrói misturas SFT limpas com Replay técnico e *self-replay* do modelo base, além de pares DPO multi-turno.
- **Pipeline de Treino por Camadas (`scripts/train_layer1_sft.py`, `scripts/train_layer2_dpo.py`, `scripts/train_layer3_grpo.py`, `notebooks/camoes_colab_gpu.ipynb`)** — compatível com `Unsloth + TRL` em Colab/RunPod/Deucalion preservando *chat template*, `<think>` e *tool-calling*.
- **Controlo Humano e Ingestão IAVE (`scripts/export_human_review.py`, `scripts/ingest_iave_pdf.py`)** — exportação de conversas para leitura humana cega e extração de exames nacionais oficiais 2024–2026 a partir de PDFs.

---

## Arranque Rápido

```bash
# 1. Instalar em modo editável
pip install -e ".[dev]"

# 2. Correr testes unitários
pytest

# 3. Testar o detetor determinístico de pt-BR (custo 0€)
camoes detect "Estou fazendo o café da manhã e vou te enviar pelo celular."
camoes detect "Estou a preparar o pequeno-almoço e vou enviar-te pelo telemóvel."

# 4. Listar benchmarks do placar
camoes benchmarks

# 5. Avaliar um modelo local via Ollama (ex.: AMALIA ou Qwen3.5-9B)
camoes eval -m configs/models/qwen35_9b_ollama.yaml -b pt_c,p3b3,tool_calling_pt -n 5

# 6. Comparar execuções lado-a-lado
camoes compare results/<run_a> results/<run_b>
```

---

## Estrutura do Repositório

```text
├── configs/
│   ├── models/               # Perfis YAML dos modelos (Ollama, vLLM, OpenRouter)
│   └── train/                # Hiperparâmetros das Camadas 1 (SFT), 2 (DPO) e 3 (GRPO)
├── data/
│   └── benchmarks/
│       ├── iave_2024_2026/   # Exames Nacionais IAVE 2024–2026 (conjunto limpo)
│       ├── tool_calling_pt/  # Suite "10x" de Tool-Calling em pt-PT (20 tarefas)
│       └── tuguesice/        # Instruções de integração Tuguesice-PT / CLARIN-PT-LDB
├── docs/
│   ├── PHASE0_PLAYBOOK.md        # Guia operacional da Fase 0
│   ├── PHASE0_INITIAL_RESULTS.md # Placar oficial Fase 0 (escolha do modelo base)
│   ├── PHASE2_CYCLE1_RESULTS.md  # Placar oficial Fase 2 Ciclo 1 (CAMÕES-v0.1-SFT + Regra 2)
│   └── PHASE2_CYCLE2_RESULTS.md  # Placar oficial Fase 2 Ciclo 2 (CAMÕES-v0.2-SFT: tool_calling 100%)
├── notebooks/
│   └── camoes_colab_gpu.ipynb    # Notebook pronto para Google Colab GPU (L4/A100)
├── scripts/                  # Construção de datasets, self-replay, treino SFT/DPO/GRPO, IAVE e revisão humana
├── src/camoes/
│   ├── cli.py                # CLI `camoes`
│   ├── clients/              # Cliente unificado OpenAI-compatible (Ollama/OpenRouter/vLLM)
│   ├── data/                 # Loaders Hugging Face, Fase 1 lab e descontaminação 13-grams
│   ├── detector/             # Detetor determinístico pt-BR + recompensa GRPO
│   └── eval/                 # Benchmarks, extratores, juiz LLM e orquestrador
└── tests/                    # Testes unitários (`pytest`)
```

---

## As 4 Regras de Ouro

1. **Nada conta sem número no placar.**
2. **A inteligência não pode cair** — se matemática, *thinking* ou *tool-calling* piorarem, essa versão não avança (como aconteceu na validação da `v0.1` em `tool_calling_pt`, que bloqueou o avanço direto e gerou o plano da `v0.2`).
3. **Humanos leem antes de publicar** — métricas automáticas (incluindo detetores por regras) podem ser enganadas; toda a release passa por **juízes LLM distintos + leitura humana cega (~100 conversas)**.
4. **Tudo fica registado** — dados, configurações, prompts e resultados para a receita ser 100% reprodutível.

---

## Como Contribuir (100% Opcional)

Este é um projeto aberto e de participação voluntária/modular — consulta [CONTRIBUTING.md](CONTRIBUTING.md) para tarefas independentes (revisão humana de conversas, ingestão de exames IAVE 2024–2026, criação de mais tarefas de *tool-calling* pt-PT ou experiências de SFT/DPO).
