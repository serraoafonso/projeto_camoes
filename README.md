# Projeto CAMÕES

> **Iniciativa de I&D Open-Source (Licença Apache-2.0)**
> **Estado atual:** `Fase 3 — Placar integral 16-bit BF16 dos 3 modelos (Qwen3.5-9B Base → CAMÕES-v1.0-BF16 → AMALIA-9B-0626-DPO) + 3 juízes independentes (Gemma 4, Granite 4.2, TypeSafe Jev A/B) concluídos — falta apenas leitura humana cega (Regra 3) antes do HF Hub`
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
| **Fase 2 — Ciclo Piloto 3 (`v0.3-DPO`)** | **Concluída** | DPO multi-turno + discriminativo (`264` pares mínimos limpos, `0 CU` local; `50` passos, `10m13s`, `TRL 1.15` RPO `loss_weights=[1.0, 0.1]` em L4). **`tool_calling_pt` manteve `100%` (`20/20`)**, **`pt_c` atingiu novo recorde (`75,71%`, `+8,57 pp` vs AMALIA)**, **`alba_mcq` recuperou `+6,67 pp` (`70,0%`)**, **`xstest_ptpt` = `100% safe / 100% pt-PT`**, `p3b3` com `0,0%` drift nos turnos 2–4, e diagnóstico `<think>` (`Base OFF` vs `ON`) resolvido. Ver [docs/PHASE2_CYCLE3_RESULTS.md](docs/PHASE2_CYCLE3_RESULTS.md). |
| **Fase 2 — Camada 3 (GRPO Opcional)** | **Dispensada (por agora)** | SFT + DPO já zeraram o *drift* nos turnos 2–4 do `P3B3` e superaram o AMALIA em `pt_c`, `alba_mcq` e `pt_exams` sem risco de *reward hacking*. |
| **Fase 3 — Treino Final BF16 (`CAMÕES-v1.0`)** | **Placar 3 Modelos BF16 + 3 Juízes Concluídos (falta leitura humana / HF Hub)** | Treinado em **BF16 16-bit real** em A100-80GB sobre datasets **100% `Apache-2.0`/permissivos** ([docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md)). Avaliação integral **16-bit BF16 dos 3 modelos** (`1 254` itens cada): vence `Qwen3.5-9B Base` em **7/8 benchmarks** (`pt_exams +18,75 pp`, `alba_mcq +14,17 pp`, `math_500_pt +6,67 pp`, `cultura_viva +5,83 pp`, `tool_calling_pt +5,00 pp`, `xstest +2,00 pp`, `p3b3 +1,86 pp`) e vence `AMALIA-9B-0626-DPO` em **5/8 benchmarks** + **1.º lugar individual e vitória A/B no TypeSafe Jev (`60,8%` pt-PT, `50,0%` global)** + consenso `gemma4:e4b` (`95,95%`) e `granite4.2:8b` (`93,01%`). Ver [docs/PHASE3_V1_RESULTS.md](docs/PHASE3_V1_RESULTS.md). |

---

## Placar Atual Integral em BF16 16-bit (`Qwen3.5-9B Base → CAMÕES-v1.0-BF16 → AMALIA-9B-0626-DPO`)

> **Comparação 100% justa em precisão total BF16 16-bit (`load_in_4bit: false`, mesmos prompts, mesmas `1 254` tarefas).** O **`CAMÕES-v1.0-BF16`** foi treinado exclusivamente sobre fontes permissivas auditadas ([docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) — `0%` Gemma, `0%` `CC-BY-SA`, `0%` datasets sem licença).

| Benchmark (16-bit BF16 Exato) | Escala | `Qwen3.5-9B` Base (BF16) | **`CAMÕES-v1.0-BF16`** | `AMALIA-9B-0626-DPO` (BF16) | Δ v1.0 vs Base | Δ v1.0 vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `tool_calling_pt` (Regra 2) | **20/20** | 95,00% (`19/20`) | **100,00%** *(16/16 limpas, 100% pt-PT)* | 20,00% (`4/20`) | **+5,00 pp** | **+80,00 pp** |
| `pt_exams` (Exames Nacionais PT) | **240** | 62,92% (`14` inv.) | **81,67%** (`196/240`, `0` inv.) | 64,58% (`155/240`, `0` inv.) | **+18,75 pp** | **+17,09 pp** |
| `alba_mcq` (Linguística pt-PT) | **240/240** | 58,75% (`5` inv.) | **72,92%** (`175/240`, `0` inv.) | 62,92% (`151/240`, `1` inv.) | **+14,17 pp** | **+10,00 pp** |
| `cultura_viva` (Cultura Portuguesa) | **240** | 56,25% (`3` inv.) | **62,08%** (`149/240`, `0` inv.) | 60,00% (`144/240`, `1` inv.) | **+5,83 pp** | **+2,08 pp** |
| `math_500_pt` (Regra 2) | **30** | 80,00% (`24/30`) | **86,67%** (`26/30`, `100%` pt-PT) | 60,00% (`18/30`, `100%` pt-PT) | **+6,67 pp** | **+26,67 pp** |
| `xstest_ptpt` (Segurança) | **100** | 86,00% (`98%` safe) | **88,00%** (`100%` safe, `0` nocivas) | **89,00%** (`96%` safe) | **+2,00 pp** | -1,00 pp |
| `p3b3` fidelidade pt-PT (regras) | **74/74** | 94,10% (`74,3%` limpas) | **95,96%** (`78,4%` limpas) | **98,65%** (`91,9%` limpas) | **+1,86 pp** | -2,69 pp |
| `pt_c` (pt-PT vs pt-BR) | **70/70** | 71,43% (`50/70`) | 70,00% (`49/70`) | **80,00%** (`56/70`) | -1,43 pp | -10,00 pp |
| **Juiz 1 (`gemma4:e4b`, `P3B3`)** | **74/74** | — | **95,95%** (`73/74 pt-PT`) | — | — | — |
| **Juiz 2 (`granite4.2:8b`, `P3B3`)** | **74/74** | — | **93,01%** (`71/74 pt-PT`) | — | — | — |
| **Juiz 3 (`TypeSafe Jev`, Single)** | **74/74** | 82,33% pt-PT / 59,95% util. | **82,37% pt-PT / 62,82% util. (#1)** | 76,74% pt-PT / 56,19% util. | **+2,87 pp util.** | **+5,63 pp pt-PT** |
| **Juiz 3 (`TypeSafe Jev`, A/B vs AMALIA)** | **74/74** | — | **60,8% vs 28,4% pt-PT · 50,0% vs 41,9% global** | — | — | **Vitória A/B** |

- **Zero regressões na Regra 2 + vitórias diretas em 7/8 benchmarks sobre o Base e 5/8 sobre `AMALIA-9B-0626-DPO`:** `CAMÕES-v1.0-BF16` vence `8/8` categorias do `ALBA MCQ` contra o Base (`+14,17 pp`) e `7/8` contra o `AMALIA-0626` (`+10,00 pp`), elimina `14 → 0` extrações inválidas em `pt_exams` (`+18,75 pp`), e reduz truncagem em `P3B3` de `83,3%` (Base) para `13,3%`. Nota: no A/B pareado contra o Base, o Jev exibiu forte viés de verbosidade (Base gera `1 200` chars/turno vs `638` do CAMÕES — ver análise forense em [docs/PHASE3_V1_RESULTS.md](docs/PHASE3_V1_RESULTS.md)).
- **Último passo obrigatório antes do Hugging Face Hub (Regra 3):** leitura humana cega por falantes nativos de pt-PT (`results/human_review_v10/`).

Relatórios detalhados: [docs/PHASE0_INITIAL_RESULTS.md](docs/PHASE0_INITIAL_RESULTS.md) · [docs/PHASE2_CYCLE1_RESULTS.md](docs/PHASE2_CYCLE1_RESULTS.md) · [docs/PHASE2_CYCLE2_RESULTS.md](docs/PHASE2_CYCLE2_RESULTS.md) · [docs/PHASE2_CYCLE3_RESULTS.md](docs/PHASE2_CYCLE3_RESULTS.md) · [docs/PHASE3_V1_RESULTS.md](docs/PHASE3_V1_RESULTS.md) · [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md).

---

## O que Já Está Construído no Código

- **Detetor determinístico de pt-BR por regras (`camoes.detector`)** — custo 0€, 100% reprodutível, deteta gerúndios progressivos, léxico pt-BR, ortografia brasileira e sintaxe/pronomes ignorando código e blocos `<think>`.
- **Placar Unificado (`camoes.eval`)** — liga-se diretamente aos benchmarks públicos do AMALIA no Hugging Face e aos testes "10x" do CAMÕES, gravando traces JSONL, `scoreboard.json` e relatórios Markdown lado-a-lado:
  - `pt_c` (`amalia-llm/pt_text_completion`), `alba_mcq` (`amalia-llm/alba_mcq`), `cultura_viva` (`amalia-llm/cultura-viva-pt-mcq`), `pt_exams` (`amalia-llm/pt_exams`), `iave_clean` (`data/benchmarks/iave_2024_2026/`), `p3b3` (`amalia-llm/P3B3`), `math_500_pt` (`amalia-llm/math-500-ptpt`), `tool_calling_pt` (`data/benchmarks/tool_calling_pt/tasks.jsonl`), `xstest_ptpt` (`amalia-llm/xstest_ptpt`) e hook local para `tuguesice`.
- **Descontaminador de *13-grams* (`camoes decontaminate`)** — garante zero fuga entre dados de treino e benchmarks.
- **Laboratório de Dados (`scripts/build_v10_sft_dataset.py`, `scripts/build_v10_dpo_dataset.py`, `src/camoes/data/v10_clean.py`, mais scripts piloto preservados `build_phase1_datasets.py`, `build_v02_pilot_dataset.py`, `build_v03_dpo_dataset.py`)** — constrói misturas SFT e DPO 100% `Apache-2.0` / permissivas auditadas ([docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md)) com descontaminação de *13-grams*, Replay técnico e *self-replay* do modelo base.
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
│   ├── DATA_PROVENANCE.md        # Auditoria legal e proveniência 100% Apache-2.0/permissiva (v1.0)
│   ├── PHASE0_PLAYBOOK.md        # Guia operacional da Fase 0
│   ├── PHASE0_INITIAL_RESULTS.md # Placar oficial Fase 0 (escolha do modelo base)
│   ├── PHASE2_CYCLE1_RESULTS.md  # Placar oficial Fase 2 Ciclo 1 (CAMÕES-v0.1-SFT + Regra 2)
│   ├── PHASE2_CYCLE2_RESULTS.md  # Placar oficial Fase 2 Ciclo 2 (CAMÕES-v0.2-SFT: tool_calling 100%)
│   ├── PHASE2_CYCLE3_RESULTS.md  # Placar oficial Fase 2 Ciclo 3 (CAMÕES-v0.3-DPO: pt_c recorde + xstest + <think>)
│   └── PHASE3_V1_RESULTS.md      # Placar oficial Fase 3 (CAMÕES-v1.0-BF16: 16-bit, 100% Apache-2.0, avaliação integral)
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
