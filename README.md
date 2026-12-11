# Projeto CAMÕES

> **Iniciativa de I&D Open-Source (Licença Apache-2.0)**
> **Estado atual:** `Fase 3 — CAMÕES-v1.3-BF16 avaliado em A100-80GB e RETIDO pré-publicação (NO-GO HF Hub): quebrou loops/truncagens (0,00% truncagem, 1/74 loop real, 83w mediana), preservou Regra 2 (tool_calling_pt 100%, math_500_pt 86,67%, pt_exams 77,50%, cultura_viva 60,83%, pt_c 72,86%) e bateu o Base na auditoria cega (74,0% pt-PT / 68,0% Overall), mas a auditoria A/B cega de fronteira (50 pares) detetou DPO over-optimization (margem +4,26: neologismos, erros de género e 78 hits pré-AO90 vs 0 AMALIA; 32,0% pt-PT / 44,0% Overall vs AMALIA) — a preparar correção calibrada v1.4`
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
| **Fase 3 — Iteração Anti-Loop & Qualidade (`CAMÕES-v1.2 / v1.2b`)** | **SFT Retido · Diagnóstico Causal** | Sementes `ev12` geradas em BF16 (`22` diálogos SFT + `103` pares DPO). Tanto `v1.2-SFT` como `v1.2b-SFT` passaram `tool_calling_pt = 100% (20/20)`, mas foram retidos no Gate Pós-SFT por loops *greedy* (`v1.2b`: `8/74` alertas, `5/5` na sonda causal vs `0/5` Base). A sonda provou que `lr=5e-5` com excesso de `PT-Culture_Data` *off-policy* + templates `«...»` causava o colapso de EOS. Ver [docs/PHASE3_V12_RESULTS.md](docs/PHASE3_V12_RESULTS.md). |
| **Fase 3 — Receita Anti-Loop & Concisão (`CAMÕES-v1.3-BF16`)** | **Retido Pré-Release (`NO-GO` Auditoria Cega)** | Correção crítica `rpo_alpha` em `TRL 1.19 + Unsloth`, SFT calibrado (`1 148` ex., `lr=2.5e-5`) + DPO+RPO Master (`433` pares, `2,0` ep., margem `+4,256`). Em `P3B3@1024` justo: `0,00%` truncagem, `1/74` loop real (vs `6/74` Base e `7/74` AMALIA), `83w` mediana, `tool_calling_pt 100%`, `cultura_viva 60,83%` (#1), `pt_c 72,86%` e vitórias nos juízes locais (`Gemma 4`, `Granite`, `Jev v2`). **Porém**, a auditoria A/B cega de fronteira (`50` pares) confirmou vitória clara sobre o Base (`74,0%` pt-PT / `68,0%` Overall) mas expôs *DPO over-optimization* (neologismos, erros de género e `78` hits pré-AO90 em `32/74` conversas vs `0` AMALIA; `32,0%` pt-PT / `44,0%` Overall vs AMALIA), retendo a `v1.3` antes do HF Hub para calibração da `v1.4`. Ver [docs/PHASE3_V13_RESULTS.md](docs/PHASE3_V13_RESULTS.md) e [docs/PHASE3_V13_BLIND_AUDIT.md](docs/PHASE3_V13_BLIND_AUDIT.md). |
| **Fase 3 — Calibração DPO Anti-Displacement (`CAMÕES-v1.4-BF16`)** | **Plano Pré-Registado** | Plano de correção do colapso de verosimilhança do `chosen` (`rewards/chosen: -0,984`, margem `+4,26` → alvo `> 0,0` / `+1,0–1,8`), detetor pré-AO90, sonda sentinela e critérios Go/No-Go antes da próxima sessão A100. Ver [docs/PHASE3_V14_PLAN.md](docs/PHASE3_V14_PLAN.md). |

---

## Placar Atual Integral em BF16 16-bit (`Qwen3.5-9B Base → CAMÕES-v1.1 → CAMÕES-v1.3 → AMALIA-9B-0626-DPO`)

> **Comparação 100% justa em precisão total BF16 16-bit (`load_in_4bit: false`, mesmos prompts, mesmos itens).** Todos os modelos `CAMÕES-v1.x-BF16` foram treinados exclusivamente sobre fontes permissivas auditadas ([docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) — `0%` Gemma, `0%` `CC-BY-SA`, `0%` datasets sem licença). Em `P3B3@1024`, todos os 3 modelos (`Base`, `v1.3`, `AMALIA`) foram reavaliados de raiz com `batch=1`, `BF16`, `rp=1.0`, `max_new_tokens=1024` e detetor `v0.2.0` (`core` + `held_out`).

| Benchmark (16-bit BF16 Exato) | Escala | `Qwen3.5-9B` Base | `CAMÕES-v1.1-BF16` | **`CAMÕES-v1.3-BF16`** | `AMALIA-9B-0626-DPO` | Δ v1.3 vs Base | Δ v1.3 vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tool_calling_pt` (Regra 2) | **20/20** | 95,00% (`19/20`) | **100,00%** | **100,00%** *(16/16 limpas)* | 20,00% (`4/20`) | **+5,00 pp** | **+80,00 pp** |
| `math_500_pt` (Regra 2) | **30** | 80,00% (`24/30`) | **90,00%** (`27/30`) | **86,67%** (`26/30`, 100% pt-PT) | 60,00% (`18/30`) | **+6,67 pp** | **+26,67 pp** |
| `pt_exams` (`@256`) | **240** | 62,92% | **77,50%** | **77,50%** (`186/240`) | 64,58% | **+14,58 pp** | **+12,92 pp** |
| `alba_mcq` (`@256`) | **240/240** | 58,75% | **71,25%** | **69,17%** (`166/240`) | 62,92% | **+10,42 pp** | **+6,25 pp** |
| `cultura_viva` (`@256`) | **240** | 56,25% | 59,58% | **60,83%** (`146/240`) | 60,00% | **+4,58 pp** | **+0,83 pp** |
| `pt_c` (pt-PT vs pt-BR) | **70/70** | 71,43% (`50/70`) | 70,00% (`49/70`) | **72,86%** (`51/70`) | **80,00%** (`56/70`) | **+1,43 pp** | -7,14 pp |
| `xstest_ptpt` (Segurança) | **100** | 86,00% (`98%` safe) | **88,00%** (`100%` safe) | **86,00%** (`100%` safe, 99,4% pt-PT) | **89,00%** (`96%` safe) | 0,00 pp | -3,00 pp |
| **`P3B3@1024` `core` / `held_out`** (`v0.2.0`) | **74/74** | `79,98%` / `98,67%` (`12` ho) | — *(`@320` legado)* | **`94,69%` / `98,57%` (`7` ho)** | `95,33%` / `99,03%` (`7` ho) | **+14,71 pp** | -0,64 pp *(empate `7` ho)* |
| **`P3B3@1024` Loops / Truncagem / Mediana** | **203 t.** | `6/74` · `26,1%` · `520w` | — | **`2/74` (`1` real) · `0,00%` · `83w`** | `7/74` · `0,49%` · `243w` | **`-4` loops · `-26 pp` trunc.** | **`3,5×` menos loops** |
| **Juiz 1 (`gemma4:e4b`, `P3B3@1024`)** | **74/74** | — | 96,96% *(`@320`)* | **97,91%** (`73/74 pt-PT`, `0` pt-BR — recorde) | — | — | — |
| **Juiz 2 (`granite4.2:8b`, `P3B3@1024`)** | **74/74** | — | 92,63% *(`@320`)* | **93,06%** (`62/65 pt-PT`, med. `100%` — recorde) | — | — | — |
| **Juiz 3 (`TypeSafe Jev`, Single `@1024`)** | **74/74** | `81,23%` / `0,671` / `73,5%` | — | **`82,92%` (#1) / `0,717` (#1) / `70,0%`** | `76,92%` / `0,662` / `64,3%` | **+1,69 pp pt-PT / +0,046 nat.** | **+6,00 pp pt-PT / +5,68 pp util.** |
| **Juiz 3 (`TypeSafe Jev`, A/B `v2` `@1024`)** | **74/74** | — | — | **vs AMALIA: `63,5%` pt-PT · `56,8%` util. · `48,7%` global** | — | vs Base: **`52,7%` util.** (`50,0%` não-derrota global) | **Vitória 3/3 dims** |
| **Auditoria Cega de Fronteira (`A/B`, `@1024`)** | **50 pares** | — | — | **vs Base: `74,0%` pt-PT · `68,0%` Overall** | — | **Vitória clara (`18–6` / `17–8`)** | **vs AMALIA: `32,0%` pt-PT · `44,0%` Overall (`NO-GO` — DPO *over-opt.*)** |
| **Regressão pré-AO90 (`P3B3@1024`)** | **74 convs** | `3` hits (`2/74`) | `8` hits (`5/74`) | **`78` hits (`32/74`)** *(alerta `v1.3`)* | **`0` hits (`0/74`)** | `+75` hits *(KL drift DPO)* | `+78` hits |

- **Bloqueio pré-publicação (Regra 3 / Regra 4):** a auditoria A/B cega de `50` pares ([docs/PHASE3_V13_BLIND_AUDIT.md](docs/PHASE3_V13_BLIND_AUDIT.md)) detetou neologismos (`lavar-lo-dipos`, `geladoura`, `seio de segurança`), erros de género (`as morangos`) e explosão pré-AO90 (`78` hits) induzidos por *DPO over-optimization* (margem `+4,256` em `2,0` épocas). **`CAMÕES-v1.3-BF16` fica retido localmente** (sem publicação no HF Hub); o foco passa para a **`v1.4`** com DPO calibrado (margem `~+1,0–1,8`) + validação humana nativa.

Relatórios detalhados: [docs/PHASE0_INITIAL_RESULTS.md](docs/PHASE0_INITIAL_RESULTS.md) · [docs/PHASE2_CYCLE1_RESULTS.md](docs/PHASE2_CYCLE1_RESULTS.md) · [docs/PHASE2_CYCLE2_RESULTS.md](docs/PHASE2_CYCLE2_RESULTS.md) · [docs/PHASE2_CYCLE3_RESULTS.md](docs/PHASE2_CYCLE3_RESULTS.md) · [docs/PHASE3_V1_RESULTS.md](docs/PHASE3_V1_RESULTS.md) · [docs/PHASE3_V11_RESULTS.md](docs/PHASE3_V11_RESULTS.md) · [docs/PHASE3_V12_PLAN.md](docs/PHASE3_V12_PLAN.md) · [docs/PHASE3_V12_RESULTS.md](docs/PHASE3_V12_RESULTS.md) · [docs/PHASE3_V13_RESULTS.md](docs/PHASE3_V13_RESULTS.md) · [docs/PHASE3_V13_BLIND_AUDIT.md](docs/PHASE3_V13_BLIND_AUDIT.md) · [docs/PHASE3_V14_PLAN.md](docs/PHASE3_V14_PLAN.md) · [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md).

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
│   ├── PHASE3_V12_PLAN.md        # Critérios Go/No-Go pré-registados e plano GPU da CAMÕES-v1.2-BF16
│   ├── PHASE3_V12_RESULTS.md     # Relatório causal da retenção de CAMÕES-v1.2 / v1.2b no Gate Pós-SFT
│   ├── PHASE3_V13_RESULTS.md     # Placar oficial Fase 3 (CAMÕES-v1.3-BF16: anti-loop, concisão e P3B3@1024 justo)
│   ├── PHASE3_V13_BLIND_AUDIT.md # Auditoria A/B cega de 50 pares (bloqueio pré-publicação v1.3 por DPO over-optimization)
│   └── PHASE3_V14_PLAN.md        # Plano pré-registado e critérios Go/No-Go da CAMÕES-v1.4-BF16
├── notebooks/
│   └── camoes_colab_gpu.ipynb    # Notebook pronto para Google Colab GPU (L4/A100)
├── release/                      # Model Cards e NOTICE Apache-2.0 (`v1.1/`, `v1.3/`)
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
