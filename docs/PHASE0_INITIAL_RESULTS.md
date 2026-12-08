# Relatório Consolidado da Fase 0 — A Bússola

**Data:** 2026-12-08  
**Hardware:** Apple M5 (24 GB) via Ollama local (`temperature=0.0`, prompts padronizados, detetor determinístico `v0.1.0`).  
**Regra de Ouro 1 & 4:** Todos os modelos — incluindo a reavaliação do `AMALIA-9B` — correram exatamente com o mesmo código, prompts e detetor (nunca copiando números do paper).

---

## 1. Placar Alargado — Frente-a-Frente Principal (`AMALIA-9B` vs `Qwen3.5-9B`)

| Benchmark | Amostra | AMALIA-9B (baseline) | **Qwen3.5-9B** (só prompt) | Diferença |
| :--- | :---: | ---: | ---: | ---: |
| `pt_exams` (Exames Nacionais) | `n=30` | 63,33% | **80,00%** | **+16,67 pp** |
| `alba_mcq` (Linguística pt-PT) | `n=30` | 60,00% | **70,00%** | **+10,00 pp** |
| `cultura_viva` (Cultura PT) | `n=30` | 56,67% | **56,67%** | empate técnico |
| `pt_c` (Completação pt-PT vs pt-BR) | **70/70 (completo)** | **67,14%** | 65,71% | -1,43 pp (1 item) |
| `tool_calling_pt` (Agentes / JSON) | **20/20 (completo)** | 20,00% *(0/16 tools)* | **95,00%** *(19/20)* | **+75,00 pp** |
| `p3b3` fidelidade pt-PT (regras) | `n=15` | **99,44%** | **95,40%** | -4,04 pp |
| `p3b3` conversas 100% limpas | `n=15` | **93,33%** (14/15) | **73,33%** (11/15) | -20,00 pp |

### Diagnóstico Cirúrgico do *Drift* no `Qwen3.5-9B` (`p3b3`, `n=15`)

- **0** erros de gerúndio progressivo, **0** erros de ortografia brasileira e **0** erros de colocação pronominal.
- Apenas **9 deslizes lexicais** em ~50 turnos de conversa, concentrados em vocabulário quotidiano:
  - `geladeira` (3×) -> *frigorífico*
  - `suco` (2×) -> *sumo*
  - `banheiros` (2×) -> *casas de banho*
  - `pro` (1×) -> *para o*
  - `xícara` (1×) -> *chávena*
- No `AMALIA-9B` (`n=15`), apenas 1 ocorrência (`shampoo`, 1×).

---

## 2. Triagem dos 4 Candidatos Avaliados (Piloto + Benchmarks Completos)

| Benchmark | AMALIA-9B | **Qwen3.5-9B** | Gemma 4 E4B | IBM Granite 4.2 8B |
| :--- | ---: | ---: | ---: | ---: |
| `pt_c` (**70/70**) | **67,14%** | **65,71%** | 51,43% | 60,0% *(piloto `n=5`)* |
| `tool_calling_pt` (**20/20**) | 20,00% | **95,00%** | **100,00%** | 100,0% *(piloto `n=5`)* |
| `p3b3` fidelidade (`n=3` comum) | **97,20%** | **94,14%** | 89,11% | 68,61% |
| `cultura_viva` (`n=5` piloto) | 40,0% | **80,0%** | 20,0% | — |
| `math_500_pt` (`n=5` piloto) | 100,0% | **100,0%** | 80,0% | 100,0% *(3× mais lento)* |

### Decisão de Candidato Base

- **Escolhido (Modelo Base Principal): `Qwen/Qwen3.5-9B`** (já configurado em `configs/train/layer1_sft.yaml`).
  - Supera o AMALIA em exames nacionais (`+16,7 pp`), linguística (`+10 pp`) e *tool-calling* (`+75 pp`), empatando em cultura portuguesa sem qualquer treino.
  - A lacuna de pt-PT é estritamente **lexical multi-turno** (`95,4%` -> alvo `>=99%`, `73,3%` -> alvo `>=93%` conversas limpas), ideal para ajuste cirúrgico por camadas (SFT leve + DPO multi-turno + GRPO).
- **Descartados como base principal**:
  - `Gemma 4 E4B`: excelente em *tool-calling* (`100%`) e velocidade, mas apenas `51,43%` em `pt_c` (70/70) e fraco em cultura PT.
  - `IBM Granite 4.2 8B`: forte drift desde o turno 1 (`68,61%` em `p3b3`, `0%` conversas limpas) e ~3× mais lento.

---

## 3. Alvos Congelados para a Fase 2 (Modelo CAMÕES ~9B)

| Frente | Baseline AMALIA-9B | Baseline Qwen3.5-9B (prompt) | **Alvo CAMÕES v1** |
| :--- | :---: | :---: | :---: |
| `p3b3` fidelidade pt-PT (regras) | 99,44% | 95,40% | **>= 98,5%** (zero-drift >= 90%) |
| `pt_c` (70/70) | 67,14% | 65,71% | **>= 85,0%** |
| `alba_mcq` | 60,00% | 70,00% | **>= 72,0%** (não regredir) |
| `cultura_viva` | 56,67% | 56,67% | **>= 65,0%** |
| `pt_exams` | 63,33% | 80,00% | **>= 80,0%** (Regra 2: zero regressão) |
| `tool_calling_pt` (20/20) | 20,00% | 95,00% | **>= 95,0%** (Regra 2: zero regressão) |

---

## 4. Artefactos Prontos para Arranque GPU (Fase 1 & Fase 2)

- **Dataset SFT limpo e descontaminado (`data/phase1/camoes_sft_clean.jsonl`)**: **12 325 exemplos** (`10 476` pt-PT limpos + `1 849` Replay técnico = **15,0%**), filtrados contra 130 812 *13-grams* (57 exemplos contaminados e 54 pt-BR removidos).
- **Sementes DPO multi-turno**: `data/seeds/multiturn_dpo_seeds.jsonl` (20 conversas de 5 turnos em domínios portugueses).
- **Notebook Colab A100 1-clique**: `notebooks/camoes_colab_gpu.ipynb` (Go/No-Go `Unsloth + TRL`, Fase 1, Camada 1 SFT, Camada 2 DPO, Camada 3 GRPO com `--colab-unassign`).

---

## 5. Validação GPU Go / No-Go no Google Colab (CONCLUÍDO — **GO**)

Executado via Colab MCP numa **NVIDIA L4 (22,03 GB VRAM, BF16 nativo)** com `Unsloth 2026.12.5` + `Transformers 5.17.0` + `Torch 2.14.1+cu130`:

- **Estado:** **GO**
- **Modelo:** `Qwen/Qwen3.5-9B` (`Fast Qwen3_5 patching`, `29 097 984` parâmetros LoRA treináveis = `0,31%`)
- **Passos SFT no dataset real da Fase 1:** 3 passos concluídos em **28,66 s** (`train_loss = 1,6075`)
- **Pico de VRAM:** **10,74 GB** / 22,03 GB (4-bit QLoRA na L4; em A100 40/80 GB corre em BF16 LoRA)
- **Geração pt-PT pós-passo:** `sample_pt_br_score = 0,0` (usou *frigorífico*, *pequeno-almoço*, *apanhar o comboio*, *aspetos*)

