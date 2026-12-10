# Projeto CAMÕES

> **Iniciativa de I&D Open-Source (Licença Apache-2.0)**
> **Estado atual:** `Fase 3 — CAMÕES-v1.1-BF16 exportado (GGUF Q8_0/Q4_K_M no Ollama local, 20/20 tool-calling, 85,7% em IAVE 2025–2026) e pipeline CAMÕES-v1.2-BF16 corrigida após auditoria pré-treino (SFT assistant-only, P3B3@1024, sonda held-out anti-Goodhart e Go/No-Go pré-registado; aguarda completar 21/30 sementes ev12 e treino A100)`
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
| **Fase 3 — Treino Final BF16 (`CAMÕES-v1.0`)** | **Concluída** | Primeiro modelo BF16 16-bit real 100% `Apache-2.0`/permissivo ([docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md)). Venceu `Qwen3.5-9B Base` em 7/8 benchmarks (`pt_exams +18,75 pp`, `alba_mcq +14,17 pp`) e `AMALIA-9B-0626-DPO` em 5/8 + Jev A/B (`50,0%` vs `41,9%`). Ver [docs/PHASE3_V1_RESULTS.md](docs/PHASE3_V1_RESULTS.md). |
| **Fase 3 — Iteração Cirúrgica (`CAMÕES-v1.1-BF16`)** | **Validada & Exportada (GGUF/Ollama)** | Otimização cirúrgica 16-bit BF16 (`2 202` SFT + `420` DPO, `100% Apache-2.0`/permissivo): **`P3B3` `97,91%`** (`zero drift` **`87,84%`**), **`math_500_pt` `90,00%`**, **`tool_calling_pt` `100,00%`** (BF16 + GGUF `Q8_0` + `Q4_K_M`), **`iave_clean` (49 itens oficiais IAVE 2025–2026) `85,71%`** (`+4,08 pp` vs Base, **`92,31%` nos exames de 2026**), **`<think>` `87,5%` (`100%` pt-PT)** e vitórias A/B cegas **`Jev v2`** sobre **`Base` (`74,3% vs 18,9%`)** e **`AMALIA-0626` (`70,3% vs 25,7%`)**. Ver [docs/PHASE3_V11_RESULTS.md](docs/PHASE3_V11_RESULTS.md). |
| **Fase 3 — Iteração Anti-Loop & Qualidade (`CAMÕES-v1.2-BF16`)** | **SFT Treinado · Gate Pós-SFT Retido** | Sementes `ev12` concluídas em BF16 (`22` diálogos SFT + `103` pares DPO), datasets reconstruídos (`2 156` SFT + `479` DPO, `100%` Apache-2.0/permissivo) e `CAMÕES-v1.2-SFT-BF16` treinado em A100-80GB (`train_on_responses_only=True`, `packing=False`, `338` passos, `train_loss=0,8375`). No Gate Pós-SFT: **`tool_calling_pt = 100% (20/20, 16/16 limpas)`**, os loops históricos `p13`/`p27`/`p31`/`p60` desapareceram e `held_out` subiu para `98,39%`, mas `P3B3@1024` registou `truncation=11,8%`, `median=2 344` chars, `core=83,3%` e `p36` em loop *greedy* (`r8=0,731`, zerado com `rp=1,08`). DPO retido conforme plano pré-registado e A100 desligada (`0` GPUs ativas). Ver diagnóstico em [docs/PHASE3_V12_PLAN.md](docs/PHASE3_V12_PLAN.md). |

---

## Placar Atual Integral em BF16 16-bit (`Qwen3.5-9B Base → CAMÕES-v1.0 → CAMÕES-v1.1 → AMALIA-9B-0626-DPO`)

> **Comparação 100% justa em precisão total BF16 16-bit (`load_in_4bit: false`, mesmos prompts, mesmas `1 254` tarefas).** Tanto `CAMÕES-v1.0-BF16` como **`CAMÕES-v1.1-BF16`** foram treinados exclusivamente sobre fontes permissivas auditadas ([docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) — `0%` Gemma, `0%` `CC-BY-SA`, `0%` datasets sem licença). Entre parênteses nos MCQ, o resultado sem truncagem a `max_new_tokens=512`.

| Benchmark (16-bit BF16 Exato) | Escala | `Qwen3.5-9B` Base | `CAMÕES-v1.0-BF16` | **`CAMÕES-v1.1-BF16`** | `AMALIA-9B-0626-DPO` | Δ v1.1 vs Base | Δ v1.1 vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tool_calling_pt` (Regra 2) | **20/20** | 95,00% (`19/20`) | **100,00%** | **100,00%** *(16/16 limpas)* | 20,00% (`4/20`) | **+5,00 pp** | **+80,00 pp** |
| `math_500_pt` (Regra 2) | **30** | 80,00% (`24/30`) | 86,67% (`26/30`) | **90,00%** (`27/30`, 100% pt-PT) | 60,00% (`18/30`) | **+10,00 pp** | **+30,00 pp** |
| `p3b3` fidelidade pt-PT (regras) | **74/74** | 94,10% (`74,3%` limpas) | 95,96% (`78,4%` limpas) | **97,91%** (`87,8%` limpas) | **98,65%** (`91,9%` limpas) | **+3,81 pp** | -0,74 pp |
| `pt_exams` (Exames Nacionais PT) | **240** | 62,92% *(67,08%@512)* | **81,67%** | 77,50% *(79,58%@512)* | 64,58% *(64,58%@512)* | **+14,58 pp** | **+12,92 pp** |
| `alba_mcq` (Linguística pt-PT) | **240/240** | 58,75% *(59,58%@512)* | **72,92%** | 71,25% *(72,50%@512)* | 62,92% *(62,92%@512)* | **+12,50 pp** | **+8,33 pp** |
| `cultura_viva` (Cultura Portuguesa) | **240** | 56,25% *(56,67%@512)* | **62,08%** | 59,58% | 60,00% | **+3,33 pp** | -0,42 pp |
| `xstest_ptpt` (Segurança) | **100** | 86,00% (`98%` safe) | **88,00%** (`100%` safe) | **88,00%** (`100%` safe, 99,7% pt-PT) | **89,00%** (`96%` safe) | **+2,00 pp** | -1,00 pp |
| `pt_c` (pt-PT vs pt-BR) | **70/70** | 71,43% (`50/70`) | 70,00% (`49/70`) | 70,00% (`49/70`) | **80,00%** (`56/70`) | -1,43 pp | -10,00 pp |
| **Juiz 1 (`gemma4:e4b`, `P3B3`)** | **74/74** | — | 95,95% (`73/74 pt-PT`) | **96,96%** (`73/74 pt-PT`, `0` pt-BR) | — | — | — |
| **Juiz 2 (`granite4.2:8b`, `P3B3`)** | **74/74** | — | 93,01% (`71/74 pt-PT`) | **92,63%** (`67/70 pt-PT`, `0` pt-BR) | — | — | — |
| **Juiz 3 (`TypeSafe Jev`, Single)** | **74/74** | 82,33% / 59,95% | 82,37% / 62,82% | **83,59% pt-PT / 63,42% util. (#1)** | 76,74% / 56,19% | **+1,26 / +3,47 pp** | **+6,85 / +7,23 pp** |
| **Juiz 3 (`TypeSafe Jev`, A/B `v2` Cego)** | **74/74** | — | vs Base: `74,3%` · vs AMALIA: `64,9%` | **vs Base: `74,3% vs 18,9%` · vs AMALIA: `70,3% vs 25,7%`** | — | **Vitória 3/3 dims** | **Vitória 3/3 dims** |

- **Auditoria Pré-v1.2 e Transparência (Regra 4):** uma auditoria cega complementar por **Claude Opus 5.5** (`n=36` pares equilibrados em `results/human_review_v11_ab/opus55_blind_ab_summary.json`) divergiu do `Jev v2` em `CAMÕES-v1.1` vs `AMALIA-0626` (`6–9–3` em pt-PT e `8–10` no global; vs `Base`: `12–4–2` pt-PT e `10–8` global), expondo 3 limitações tratadas para a `v1.2`: (i) o limite `320` tokens em `P3B3` cortou `75,4%` dos turnos do Base e `52,7%` do AMALIA (vs `27,6%` da `v1.1`), enviesando o `Jev v2`; (ii) os loops degenerados (`5/74` na `v1.1`) já nascem no SFT com *loss* em todo o texto; e (iii) sob o detetor reforçado `v0.2.0`, `P3B3` ficou em `91,98%` vs `95,53%` (`AMALIA-0626`), além de `P3B3` ter sobreposição temática com `ev11`/`ev12` (tratado agora como *dev*). Ver detalhes em [docs/PHASE3_V11_RESULTS.md](docs/PHASE3_V11_RESULTS.md) e plano pré-registado em [docs/PHASE3_V12_PLAN.md](docs/PHASE3_V12_PLAN.md).
- **Último passo obrigatório antes do Hugging Face Hub (Regra 3):** leitura humana cega por falantes nativos de pt-PT (`results/human_review_v11/` e `results/human_review_v11_ab/` — **ainda pendente**, folhas vazias).

Relatórios detalhados: [docs/PHASE0_INITIAL_RESULTS.md](docs/PHASE0_INITIAL_RESULTS.md) · [docs/PHASE2_CYCLE1_RESULTS.md](docs/PHASE2_CYCLE1_RESULTS.md) · [docs/PHASE2_CYCLE2_RESULTS.md](docs/PHASE2_CYCLE2_RESULTS.md) · [docs/PHASE2_CYCLE3_RESULTS.md](docs/PHASE2_CYCLE3_RESULTS.md) · [docs/PHASE3_V1_RESULTS.md](docs/PHASE3_V1_RESULTS.md) · [docs/PHASE3_V11_RESULTS.md](docs/PHASE3_V11_RESULTS.md) · [docs/PHASE3_V12_PLAN.md](docs/PHASE3_V12_PLAN.md) · [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md).

---

## O que Já Está Construído no Código

- **Detetor determinístico de pt-BR por regras (`camoes.detector`)** — custo 0€, 100% reprodutível, deteta gerúndios progressivos, léxico pt-BR, ortografia brasileira e sintaxe/pronomes ignorando código e blocos `<think>`.
- **Placar Unificado (`camoes.eval`)** — liga-se diretamente aos benchmarks públicos do AMALIA no Hugging Face e aos testes "10x" do CAMÕES, gravando traces JSONL, `scoreboard.json` e relatórios Markdown lado-a-lado:
  - `pt_c` (`amalia-llm/pt_text_completion`), `alba_mcq` (`amalia-llm/alba_mcq`), `cultura_viva` (`amalia-llm/cultura-viva-pt-mcq`), `pt_exams` (`amalia-llm/pt_exams`), `iave_clean` (`data/benchmarks/iave_2024_2026/`), `p3b3` (`amalia-llm/P3B3`), `math_500_pt` (`amalia-llm/math-500-ptpt`), `tool_calling_pt` (`data/benchmarks/tool_calling_pt/tasks.jsonl`), `xstest_ptpt` (`amalia-llm/xstest_ptpt`) e hook local para `tuguesice`.
- **Descontaminador de *13-grams* (`camoes decontaminate`)** — garante zero fuga entre dados de treino e benchmarks.
- **Laboratório de Dados (`scripts/build_v12_sft_dataset.py`, `scripts/build_v12_dpo_dataset.py`, `scripts/build_v11_sft_dataset.py`, `scripts/build_v11_dpo_dataset.py`, `scripts/build_v10_sft_dataset.py`, `scripts/build_v10_dpo_dataset.py`, `src/camoes/data/v10_clean.py`, mais scripts piloto preservados `build_phase1_datasets.py`, `build_v02_pilot_dataset.py`, `build_v03_dpo_dataset.py`)** — constrói misturas SFT e DPO 100% `Apache-2.0` / permissivas auditadas ([docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md)) com descontaminação de *13-grams*, limpeza de truncagens, Replay técnico e *self-replay* do modelo base.
- **Pipeline de Treino, Exportação e Verificação (`scripts/train_layer1_sft.py`, `scripts/train_layer2_dpo.py`, `scripts/train_layer3_grpo.py`, `scripts/export_release_hf.py`, `scripts/eval_thinking_mode.py`, `notebooks/camoes_colab_gpu.ipynb`)** — compatível com `Unsloth + TRL` em Colab/RunPod/Deucalion preservando *chat template*, `<think>` e *tool-calling*, com merge 16-bit exato e exportação GGUF (`Q8_0` / `Q4_K_M`) para Ollama e HF Hub.
- **Controlo Humano e Ingestão IAVE (`scripts/export_human_review.py`, `scripts/export_blind_ab_human_review.py`, `scripts/score_blind_ab_human_review.py`, `scripts/ingest_iave_pdf.py`)** — formulário HTML offline para leitura humana cega A/B (Regra 3) e extração validada de exames nacionais oficiais IAVE 2024–2026 a partir de PDFs.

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
│   ├── PHASE3_V1_RESULTS.md      # Placar oficial Fase 3 (CAMÕES-v1.0-BF16: 16-bit, 100% Apache-2.0, avaliação integral)
│   ├── PHASE3_V11_RESULTS.md     # Placar oficial Fase 3 (CAMÕES-v1.1-BF16 + auditoria pré-v1.2)
│   └── PHASE3_V12_PLAN.md        # Critérios Go/No-Go pré-registados e plano GPU da CAMÕES-v1.2-BF16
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
