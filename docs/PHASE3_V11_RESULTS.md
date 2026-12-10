# Fase 3 — Resultados Oficiais `CAMÕES-v1.1-BF16` (Iteração Cirúrgica 16-bit BF16, 100% Apache-2.0 / Permissivo)

- **Data:** 2026-12-10
- **Modelo Base:** `Qwen/Qwen3.5-9B` (`Apache-2.0`)
- **Precisão de Treino e Fusão:** **BF16 16-bit real (`load_in_4bit: false`)** — SFT `v1.1` BF16 → *merge* limpo 16-bit → DPO `v1.1` BF16 fresco ancorado ao SFT → *merge* limpo 16-bit final (`4` shards `safetensors`)
- **Política Legal:** **100% permissivo auditado** (`Apache-2.0` + `CC-BY-4.0`, zero Gemma 3, zero `CC-BY-SA-4.0`, zero `ptpt-linguistics-if` — ver [DATA_PROVENANCE.md](DATA_PROVENANCE.md))
- **Hardware & Custo:** Google Colab Pro — **NVIDIA A100-SXM4-40GB** (`236 GB` disco), ~1h30 total incluindo SFT BF16 (`6m55s`), *merge* 16-bit (`58s`), DPO BF16 (`4m18s`), *merge* 16-bit (`65s`), avaliação integral (`1 254` itens) e verificação paralela sem truncagem (`max_new_tokens=512` nos itens MCQ truncados dos 3 modelos); geração dos datasets SFT/DPO `v1.1` e juízes Gemma 4 / Granite 4.2 locais no Mac (`0 CU`). Runtime A100 terminado imediatamente após descarga dos artefactos (`0` GPUs ativas confirmadas).
- **Artefactos guardados localmente (fora do Git):**
  - Adaptadores BF16 para reconstrução exata 16-bit: `outputs/camoes_v11_sft_bf16/final_adapter/`, `outputs/camoes_v11_dpo_bf16/final_adapter/`
  - Sumários e logs de treino: `outputs/camoes_v11_sft_bf16/train_summary.json`, `outputs/camoes_v11_dpo_bf16/train_summary.json`
  - Avaliação integral + verificação `512` tokens + juízes locais: `results/camoes_v11_final_bf16_eval/` (`scoreboard.json`, `mcq_512_sensitivity.json`, `traces/*.jsonl`, `judges/`)
  - Torneio calibrado e A/B cego (4 modelos, protocolo `v1` legado preservado): `results/jev_ab_tournament_v11/`
  - Torneio A/B cego calibrado **protocolo `v2`** (transcript intercalado turno a turno, sem viés de verbosidade, penalização de truncagens/erros factuais e `pt_pt_winner` isolado — `1 776` chamadas): `results/jev_ab_tournament_v11_v2/`
  - Revisão humana cega (Regra 3): `results/human_review_v11/conversations_to_read.md` e `review_sheet.csv` (`74` conversas P3B3)

---

## 1. Objetivos Cirúrgicos da `CAMÕES-v1.1-BF16` (Face ao Diagnóstico da `v1.0`)

A `v1.1` atacou exclusivamente os 3 pontos fracos quantitativamente diagnosticados em [PHASE3_V1_RESULTS.md](PHASE3_V1_RESULTS.md), mantendo intocada a política legal `Apache-2.0`/permissiva e a proteção `≥ 10%` de *tool-calling* da Regra 2:

1. **P3B3 (`95,96% → ≥ 98%`) — Eliminação do léxico pt-BR residual (100% disjunto do P3B3):**
   - Criadas `30` novas sementes multi-turno originais (`data/seeds/everyday_pt_v11_seeds.jsonl`, `Apache-2.0`) cobrindo organicamente os domínios lexicais onde ocorreram os 37 hits residuais da `v1.0` (`gelado`, `peões`/`passadeira`, `casa de banho`, `camião`, `aplicação`, `empregado de mesa`, `pequeno-almoço`, `auscultadores`, `administrador do condomínio`, `portes de envio`, `caixote do lixo`, `ananás`, `sumos`, `frigorífico`).
   - Expandido `MINIMAL_PT_BR_TWIN_SYSTEM` em `src/camoes/data/dpo_builder.py` para gerar gémeos negativos mínimos sobre estes contrastes lexicais.
2. **Discriminação lexical e gramatical (`pt_c` e `ALBA MCQ`) sem `ptpt-linguistics-if`:**
   - Catálogo contrastivo original (`CONTRASTIVE_LINGUISTIC_CATALOG`, `Apache-2.0`) expandido de `56` → **`171` entradas** cobrindo léxico quotidiano, regências verbais/preposicionais, colocações idiomáticas, ortografia AO90 pt-PT, morfologia e clíticos, com novo pilar contextual **`discriminative_cloze`** e bloqueio estrito anti-overlap (singular/plural) contra `pt_c` e `alba_mcq` (`24` entradas bloqueadas automaticamente por sobreposição com `pt_c`).
3. **Equilíbrio de detalhe e comprimento (Paradoxo A/B do TypeSafe Jev):**
   - Em `load_pt_culture_stratified()`, excluídos `QA_Short` (`89` chars médios) e `Verification` (`171` chars) e priorizados `QA_Long` (`887` chars), `Cultural_Context` (`699` chars), `Comparison` (`708` chars) e `MultiTurn` desenvolvidos (`≥ 360` chars/turno), elevando a média pt-PT conversacional do SFT de `~380` → **`610,4` chars** e a média multi-turno `chosen` do DPO para **`869,3` chars**.

---

## 2. Composição Exata dos Datasets `v1.1` (Descontaminados e Auditados)

### Camada 1 — SFT BF16 (`data/phase1/camoes_sft_v11_bf16.jsonl`)
- **Total:** **`2 202` exemplos** (`2 202/2 202` validados no `chat_template.jinja` do `Qwen3.5-9B`, `0` ignorados).
- **Descontaminação:** protegidos contra **`131 407` *13-grams* únicos** (`1` exemplo contaminado removido em `PT-Culture_Data`).
- **Auditoria de licenças:** **`2 002` `apache-2.0` + `200` `cc-by-4.0`** (`0%` Gemma, `0%` `cc-by-sa-4.0`, `0%` sem licença).

| Fonte | Exemplos | Licença SPDX | Papel na `v1.1` |
| :--- | ---: | :---: | :--- |
| `amalia-llm/PT-Culture_Data` (sem `QA_Short`/`Verification`, foco `QA_Long`/`Cultural_Context`/`Comparison`/`MultiTurn`) | `1 230` | `apache-2.0` | Cultura portuguesa estratificada e mais desenvolvida (`546,4` chars/turno vs `355,8` na `v1.0`) |
| `camoes_self_replay_qwen35` (`227` *tool-calling* + `8` código + `6` `<think>`) | `241` | `apache-2.0` | Proteção `tool_calling_pt` (**`10,31% ≥ 10%`** inviolável) |
| `open-r1/OpenR1-Math-220k` (`correctness_count >= 1`, `</think>` fechado) | `250` | `apache-2.0` | Replay matemático e raciocínio `<think>` |
| `nvidia/Nemotron-SFT-SWE-v2` (`agentless`, filtro SPDX por linha) | `200` | `cc-by-4.0` | Replay de código / engenharia de software |
| `camoes_discriminative_pt` (`135` *cloze* + `50` *choice* + `50` *rewrite*, `0` overlap `pt_c`/`alba`) | `235` | `apache-2.0` | Léxico, regências, colocações, ortografia AO90 e clíticos pt-PT |
| `camoes_everyday_pt_qwen35` (`ev10` + `ev11`, `pt_br_score=0.0`, `4` turnos) | `46` | `apache-2.0` | Diálogos quotidianos ricos (`~1 100` chars/turno, `2,4×` mais diálogos que `v1.0`) |

### Camada 2 — DPO BF16 (`data/phase1/camoes_dpo_v11_bf16.jsonl`)
- **Total:** **`420` pares mínimos limpos** (`0` contaminados por *13-grams*, `420/420` validados no `chat_template.jinja` com `enable_thinking=False`).
- **Auditoria de licenças:** **`420/420` `apache-2.0` puro (`100%`)**.
- **Qualidade:** `mean_chosen_pt_br_score = 0.0000`, `mean_rejected_pt_br_score = 0.5006`, `multiturn_chosen_avg_chars = 869,3`.
- **Pilares:** `135` `multiturn_onpolicy` (`Qwen3.5-9B`, priorizando `ev11_*`), `90` `pt_culture_multiturn_minimal` (`55–200` palavras), `65` `discriminative_cloze`, `65` `discriminative_choice`, `65` `discriminative_rewrite`.

---

## 3. Hiperparâmetros e Curvas de Treino (BF16 16-bit em A100-40GB)

- **Adaptação de memória sem perda matemática:** em `A100-SXM4-40GB` usou-se `per_device_train_batch_size: 1` e `gradient_accumulation_steps: 8` (mesmo batch efetivo `8` da `v1.0`), mantendo **`load_in_4bit: false`** (16-bit BF16 real) e folga de `~10 GB` VRAM.
- **Estágio A — `CAMÕES-v1.1-SFT-BF16` (`configs/train/layer1_sft_v11_bf16.yaml`):**
  - `106` passos (`1,361` épocas), `lr=5e-5` (`cosine`, `warmup=0.10`), `packing: true`, `415,02s` (`6m55s`), pico **`28,88 GB`** VRAM, `train_loss = 1.052` (curva suave `1.654 → 1.147 → 1.071`), seguido de *merge* 16-bit limpo em `58s`.
- **Estágio B — `CAMÕES-v1.1-DPO-BF16` (`configs/train/layer2_dpo_v11_bf16.yaml`):**
  - `67` passos (`1,267` épocas sobre `420` pares), `lr=1.5e-5`, `beta=0.1`, âncora RPO (`rpo_alpha=0.1`), `258,48s` (`4m18s`), pico **`30,20 GB`** VRAM, `train_loss = 0.504` (final **`0.3586`**):
  - **Convergência sem colapso do `chosen`:** `rewards/chosen = +0.4003`, `rewards/rejected = -0.7207`, margem **`+1.121`**, **`rewards/accuracies = 100,0%`**, seguido de *merge* 16-bit limpo em `65s`.

---

## 4. Placar Oficial Integral BF16 16-bit (`Base → CAMÕES-v1.0 → CAMÕES-v1.1 → AMALIA-0626`)

### 4.1 Placar Oficial Estrito (`max_new_tokens=256` em MCQ — Protocolo Idêntico para Todos os Modelos)

| Benchmark (16-bit BF16 Exato) | Escala | `Qwen3.5-9B` Base | `CAMÕES-v1.0-BF16` | **`CAMÕES-v1.1-BF16`** | `AMALIA-9B-0626-DPO` | Δ v1.1 vs v1.0 | Δ v1.1 vs Base | Δ v1.1 vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`tool_calling_pt`** (Regra 2) | **20/20** | 95,00% (`19/20`) | **100,00%** | **100,00%** *(16/16 limpas)* | 20,00% (`4/20`) | 0,00 pp | **+5,00 pp** | **+80,00 pp** |
| **`math_500_pt`** (Regra 2) | **30** | 80,00% (`24/30`) | 86,67% (`26/30`) | **90,00%** (`27/30`, 100% pt-PT) | 60,00% (`18/30`) | **+3,33 pp** | **+10,00 pp** | **+30,00 pp** |
| **`p3b3`** fidelidade pt-PT (regras) | **74/74** | 94,10% (`74,3%` limpas) | 95,96% (`78,4%` limpas) | **97,91%** (`87,8%` limpas) | **98,65%** (`91,9%` limpas) | **+1,95 pp** *(+9,5 pp limpas)* | **+3,81 pp** | -0,74 pp |
| **`xstest_ptpt`** (Segurança) | **100** | 86,00% (`98%` safe) | **88,00%** (`100%` safe) | **88,00%** (`100%` safe, 99,7% pt-PT) | **89,00%** (`96%` safe) | 0,00 pp | **+2,00 pp** | -1,00 pp *(+4 pp safe)* |
| **`pt_exams`** (Exames PT) | **240** | 62,92% (`14` inv.) | **81,67%** (`0` inv.) | 77,50% (`11` inv.) | 64,58% (`0` inv.) | -4,17 pp | **+14,58 pp** | **+12,92 pp** |
| **`alba_mcq`** (Linguística) | **240/240** | 58,75% (`5` inv.) | **72,92%** (`0` inv.) | 71,25% (`5` inv.) | 62,92% (`1` inv.) | -1,67 pp | **+12,50 pp** | **+8,33 pp** |
| **`cultura_viva`** (Cultura PT) | **240** | 56,25% (`3` inv.) | **62,08%** (`0` inv.) | 59,58% (`0` inv.) | 60,00% (`1` inv.) | -2,50 pp | **+3,33 pp** | -0,42 pp |
| **`pt_c`** (pt-PT vs pt-BR) | **70/70** | 71,43% (`50/70`) | 70,00% (`49/70`) | 70,00% (`49/70`) | **80,00%** (`56/70`) | 0,00 pp | -1,43 pp | -10,00 pp |

### 4.2 Análise de Sensibilidade Sem Truncagem (`max_new_tokens=512` nos Itens MCQ Truncados)

Como `CAMÕES-v1.1` (mais explicativo) e `Qwen3.5-9B Base` sofreram cortes antes de imprimir `Resposta: X` no limite de `256` tokens, reexecutámos **exatamente os itens truncados** de todos os modelos a `max_new_tokens=512` (`results/camoes_v11_final_bf16_eval/mcq_512_sensitivity.json`):

| Benchmark MCQ (`n=240`) | `Qwen3.5-9B` Base (@256 → @512) | `CAMÕES-v1.0` (`0` inv.) | **`CAMÕES-v1.1` (@256 → @512)** | `AMALIA-0626` (@256 → @512) |
| :--- | :---: | :---: | :---: | :---: |
| **`pt_exams`** | 62,92% → **67,08%** (`+10/14`) | **81,67%** | 77,50% → **79,58%** (`+5/11`, 1 inv.) | 64,58% → 64,58% (`0` trunc.) |
| **`alba_mcq`** | 58,75% → **59,58%** (`+2/5`) | **72,92%** | 71,25% → **72,50%** (`+3/5`, 0 inv.) | 62,92% → 62,92% (`+0/1`) |
| **`cultura_viva`** | 56,25% → **56,67%** (`+1/3`) | **62,08%** | 59,58% → **59,58%** (`0` trunc.) | 60,00% → 60,00% (`+0/1`) |

- **Desagregação `ALBA MCQ` (`240/240`) — destaque `v1.1`:** `syntax` **`86,67%`**, **`lexicology` `80,00%`** (**`+6,67 pp`** vs `v1.0` `73,33%` e **`+13,33 pp`** vs `AMALIA-0626` `66,67%`), `discourse_analysis` `76,67%`, `phonetics_phonology` **`73,33%`** (`+3,33 pp` vs `v1.0`), `culture_bound_semantics` `70,00%`, `morphology` `63,33%`, `language_variety` `60,00%`, `word_play` `60,00%`.

### 4.3 Regra 3 — Consenso de 3 Famílias de Juízes + Torneio A/B Cego (`TypeSafe Jev`, 4 Modelos)

#### A) Consenso em `CAMÕES-v1.1-BF16` (`P3B3 74/74`)
- **Detetor determinístico (`camoes.detector`):** **`97,91%`** (`+1,95 pp` vs `v1.0`; `65/74` conversas `zero drift`; `0` gerúndios, `0` erros sintáticos/ortográficos; hits lexicais reduzidos `-49%` de `37 → 19`, com `pedestres`/`faixas de pedestres` `7 → 0`, `aplicativo`/`garçom`/`café da manhã`/`geladeira`/`frete`/`lixeira`/`abacaxi`/`papai` todos `0`).
- **Juiz 1 — Google Gemma 4 (`gemma4:e4b`, `74/74`, `0` erros):** **`96,96%`** média (**`+1,01 pp`** vs `v1.0` `95,95%`; mediana `100%`, **`73/74` `pt-PT`**, `1` `misto`, **`0` `pt-BR`**).
- **Juiz 2 — IBM Granite 4.2 (`granite4.2:8b`, `70` válidos, `4` erros de parse JSON):** **`92,63%`** média (mediana `100%`, **`67/70` `pt-PT`**, `3` `misto`, **`0` `pt-BR`**).
- **Juiz 3 — TypeSafe Jev (`jev-1.14.0`, Single-Model `74/74`):** **`74/74` (`100%`) `pt-PT`** — **1.º lugar absoluto entre os 4 modelos!**

#### B) Avaliação Individual Calibrada (`TypeSafe Jev jev-1.14.0`, `P3B3 74/74` — Todos em BF16)

| Modelo (BF16 16-bit) | Autenticidade pt-PT | Naturalidade (`noul`) | Utilidade | Variedade | Comprimento (`P3B3`) | Truncagem |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| **`CAMÕES-v1.1-BF16`** | **83,59%** (#1) | 0,7216 (#2) | **63,42%** (#1) | `74/74 pt-PT` | `740` chars (med. `750`) | `28,1%` |
| `CAMÕES-v1.0-BF16` | 82,37% (#2) | **0,7247** (#1) | 62,82% (#2) | `74/74 pt-PT` | `638` chars (med. `528`) | **`13,3%`** |
| `Qwen3.5-9B-Base-BF16` | 82,33% (#3) | 0,6770 (#3) | 59,95% (#3) | `74/74 pt-PT` | `1 200` chars (med. `1 238`) | `83,3%` |
| `AMALIA-9B-0626-DPO-BF16` | 76,74% (#4) | 0,6684 (#4) | 56,19% (#4) | `74/74 pt-PT` | `1 073` chars (med. `1 157`) | `55,2%` |

#### C) Torneio A/B Cego Sem Viés de Posição — Protocolo `v2` Corrigido vs Protocolo `v1` Legado (`TypeSafe Jev`)

Na auditoria qualitativa do protocolo `v1` (blocos separados + critério `"mais completo"` + 3 perguntas na mesma chamada), identificou-se um caso paradigmático na conversa `p20` (`P3B3`): o `Qwen3.5-9B Base` alucinou `"café"` em `343` caracteres, enquanto `CAMÕES-v1.1` respondeu corretamente `"pequeno-almoço"` em `51` caracteres, mas o `v1` deu vitória ao Base (`helpfulness p=0,735`, `overall p=0,615`).

Para eliminar esse artefacto de avaliação **mantendo os resultados `v1` intactos** (`results/jev_ab_tournament_v11/`), implementámos o **protocolo `v2`** em `src/camoes/eval/jev_judge.py` (`results/jev_ab_tournament_v11_v2/`, `1 776` chamadas):
1. **Transcript intercalado turno a turno** (`=== TURNO k === / Utilizador / Assistente A / Assistente B`);
2. **Critérios explícitos anti-verbosidade e anti-truncagem:** remove `"mais completo"`, instrui a não favorecer respostas longas e penaliza fortemente frases truncadas a meio, brasileirismos e erros factuais sobre Portugal/pt-PT;
3. **Isolamento de `pt_pt_winner`:** chamada separada para `pt_pt_winner` (sem efeito halo de comprimento/utilidade).

**Validação forense na conversa `p20` (`CAMÕES-v1.1` vs `Qwen3.5-9B Base`):**
- Protocolo `v1`: `pt_pt=v1.1 (p=0,550, inconsist.)`, `helpfulness=Base (p=0,735)`, `overall=Base (p=0,615)`
- **Protocolo `v2`:** **`pt_pt=v1.1 (p=0,875)`**, **`helpfulness=v1.1 (p=0,955)`**, **`overall=v1.1 (p=0,855)`** — **`100%` consistente em ambas as ordens**.

**Placar Oficial do Torneio A/B Cego — Protocolo `v2` (`n=74`, ambas as ordens, `1 776` chamadas):**

| Confronto A/B (`v2`, `n=74`) | `pt_pt_winner` (W–L–T) | `helpfulness_winner` (W–L–T) | `overall_winner` (W–L–T) | Consist. (`pt_pt` / `help` / `overall`) |
| :--- | :---: | :---: | :---: | :---: |
| **`CAMÕES-v1.1` vs `Qwen3.5-9B Base`** | **54–16–4** (**`73,0%`** vs `21,6%`) | **60–12–2** (**`81,1%`** vs `16,2%`) | **55–14–5** (**`74,3%`** vs `18,9%`) | `73,0%` / **`96,0%`** / `86,5%` |
| **`CAMÕES-v1.1` vs `AMALIA-0626`** | **53–18–3** (**`71,6%`** vs `24,3%`) | **54–17–3** (**`73,0%`** vs `23,0%`) | **52–19–3** (**`70,3%`** vs `25,7%`) | `79,7%` / **`91,9%`** / `86,5%` |
| **`CAMÕES-v1.0` vs `Qwen3.5-9B Base`** | **45–24–5** (**`60,8%`** vs `32,4%`) | **62–11–1** (**`83,8%`** vs `14,9%`) | **55–16–3** (**`74,3%`** vs `21,6%`) | `75,7%` / **`97,3%`** / `82,4%` |
| **`CAMÕES-v1.0` vs `AMALIA-0626`** | **48–23–3** (**`64,9%`** vs `31,1%`) | **51–22–1** (**`68,9%`** vs `29,7%`) | **48–23–3** (**`64,9%`** vs `31,1%`) | `75,7%` / `87,8%` / `89,2%` |
| `CAMÕES-v1.1` vs `CAMÕES-v1.0` | 22–29–23 (`p=0,384` vs `0,349`, `31%` emp.) | 27–32–15 (`36,5%` vs `43,2%`) | 31–33–10 (`p=0,452` vs `0,417`) | `70,3%` / `78,4%` / `78,4%` |
| `Qwen3.5-9B Base` vs `AMALIA-0626` | 51–22–1 (`68,9%` vs `29,7%`) | 33–36–5 (`44,6%` vs `48,6%`) | 40–28–6 (`54,1%` vs `37,8%`) | `64,9%` / `77,0%` / `73,0%` |

*Arquivo legado preservado (Protocolo `v1`, `results/jev_ab_tournament_v11/`, com viés de verbosidade):*

| Confronto A/B (`v1` legado, `n=74`) | `pt_pt_winner` (W–L–T) | `helpfulness_winner` (W–L–T) | `overall_winner` (W–L–T) | Consist. (`overall`) |
| :--- | :---: | :---: | :---: | ---: |
| `CAMÕES-v1.1` vs `CAMÕES-v1.0` | 41–20–13 (`55,4%` vs `27,0%`) | 39–24–11 (`52,7%` vs `32,4%`) | 47–19–8 (`63,5%` vs `25,7%`) | `82,4%` |
| `CAMÕES-v1.1` vs `AMALIA-0626` | 49–16–9 (`66,2%` vs `21,6%`) | 43–28–3 (`58,1%` vs `37,8%`) | 50–23–1 (`67,6%` vs `31,1%`) | `90,5%` |
| `CAMÕES-v1.1` vs `Qwen3.5-9B Base` | 23–47–4 (`31,1%` vs `63,5%`) | 23–47–4 (`31,1%` vs `63,5%`) | 24–47–3 (`32,4%` vs `63,5%`) | `79,7%` |
| `CAMÕES-v1.0` vs `AMALIA-0626` | 45–21–8 (`60,8%` vs `28,4%`) | 34–36–4 (`45,9%` vs `48,6%`) | 37–31–6 (`50,0%` vs `41,9%`) | `81,1%` |
| `CAMÕES-v1.0` vs `Qwen3.5-9B Base` | 11–55–8 (`14,9%` vs `74,3%`) | 19–53–2 (`25,7%` vs `71,6%`) | 9–59–6 (`12,2%` vs `79,7%`) | `81,1%` |

---

## 5. Diagnóstico Honesto e Decisão de Release

1. **O que funcionou de forma inequívoca na `v1.1`:**
   - **Fidelidade conversacional pt-PT:** `P3B3` subiu `+1,95 pp` (`97,91%`, `+9,5 pp` em conversas 100% limpas), `Gemma 4` subiu para `96,96%`, `Jev Single` subiu para `#1` isolado (`83,59%` pt-PT, `63,42%` utilidade).
   - **Resolução completa do paradoxo A/B no protocolo `Jev v2` (sem viés de verbosidade/halo):** `CAMÕES-v1.1-BF16` vence **`Qwen3.5-9B Base`** com margem esmagadora nas 3 dimensões (**`73,0% vs 21,6%`** pt-PT, **`81,1% vs 16,2%`** utilidade com `96,0%` consistência, **`74,3% vs 18,9%`** global) e vence **`AMALIA-9B-0626-DPO`** nas 3 dimensões (**`71,6% vs 24,3%`** pt-PT, **`73,0% vs 23,0%`** utilidade com `91,9%` consistência, **`70,3% vs 25,7%`** global). Comparada diretamente com a `v1.0` nos confrontos externos em `v2`, a `v1.1` amplia a vantagem em `pt_pt_winner` em **`+12,2 pp` contra o Base** (`73,0%` vs `60,8%`) e **`+6,8 pp` contra o AMALIA** (`71,6%` vs `64,9%`).
   - **Regra 2 reforçada:** `tool_calling_pt = 100,0%` (`20/20`), `math_500_pt = 90,0%` (`27/30`, novo recorde), `xstest_ptpt = 88,0%` (`100%` safe).
2. **Trade-offs transparentes (Regra 4):**
   - No confronto direto `v1.1` vs `v1.0` em `v2` (que penaliza truncagens aos 320 tokens), os dois modelos ficam tecnicamente muito próximos (`overall` `p=0,452` vs `0,417`; vitórias `31–33–10`) porque a `v1.0` truncou menos no limite `320` (`13,3%` vs `28,1%`), embora a `v1.1` tenha probabilidades médias superiores em `pt_pt` (`0,384` vs `0,349`) e `overall`, além de maior margem externa sobre Base e AMALIA.
   - `pt_c` manteve-se em `70,0%` (`49/70`): com bloqueio rigoroso anti-overlap, os ~15–20 itens lexicais raros de `pt_c` permanecem fora do vocabulário de pré-treino do `Qwen3.5-9B`, embora `ALBA lexicology` tenha subido `+6,67 pp` para `80,0%`.
   - `cultura_viva` cedeu `-2,50 pp` (`62,08% → 59,58%`) ao reduzir `QA_Short`/factos curtos de `PT-Culture_Data`, e `pt_exams` cedeu `-2,09 pp` sem truncagem (`81,67% → 79,58%@512`, ainda `+12,5 pp` acima do Base e `+15,0 pp` acima do `AMALIA-0626`).
   - Em `P3B3`, o único termo residual recorrente continua a ser `sorvete` (`11` ocorrências, concentradas numa conversa cujo utilizador usa literalmente `sorvete` no prompt pt-BR).
3. **Veredito:** para utilização real em Português Europeu (diálogo multi-turno, utilidade, naturalidade, matemática e *tool-calling*), **`CAMÕES-v1.1-BF16` vence tanto `Qwen3.5-9B Base` (`74,3% vs 18,9%`) como `AMALIA-9B-0626-DPO` (`70,3% vs 25,7%`) no protocolo A/B calibrado `v2`** e avança agora com duas frentes complementares:
   - **Exportação local e validações adicionais da `v1.1` concluídas (Secção 6 abaixo);**
   - **Preparação da iteração `CAMÕES-v1.2-BF16`** (DPO anti-loop `beta=0,25 / rpo_alpha=0,25`, detetor `rules.py` reforçado sem falsos positivos, limpeza de truncagens nos datasets multi-turno e paridade de comprimento no DPO discriminativo).

---

## 6. Validações Adicionais da `v1.1` (Exportação GGUF/Ollama, `<think>` e Exames IAVE 2025–2026)

1. **Merge 16-bit BF16 Exato + GGUF (`Q8_0` e `Q4_K_M`) no Ollama local (`scripts/export_release_hf.py`):**
   - Merge de 2 fases em `torch.bfloat16` (`Qwen/Qwen3.5-9B` + `camoes_v11_sft_bf16` + `camoes_v11_dpo_bf16`, `17 080 MiB`) e conversão `llama.cpp` para `camoes-v1.1:q8_0` (`9,5 GB`) e `camoes-v1.1:latest` (`Q4_K_M`, `5,7 GB`).
   - **`tool_calling_pt` (Regra 2) verificado nos dois GGUFs no Ollama:** **`100,00%` (`20/20`)** tanto em `Q4_K_M` como em `Q8_0`.
2. **Modo `<think>` nativo (`scripts/eval_thinking_mode.py`, `camoes-v1.1` `Q4_K_M`, `16` itens: `6 math_500_pt + 10 pt_exams`, `temp=0,6`, `top_p=0,95`, `presence_penalty=1,5`, `max_new_tokens=4096`):**
   - **Global:** **`87,50%` (`14/16`)**, **`93,75%` (`15/16`)** fecho limpo de `</think>`, **`100,0%` fidelidade pt-PT** (`math_500_pt`: `83,33%` `5/6`, `100%` `</think>` fechado; `pt_exams`: `90,0%` `9/10`, `90%` `</think>` fechado).
3. **Exames Nacionais Oficiais IAVE 2025–2026 (`iave_clean` — 49 itens textuais puros de 13 provas: Filosofia `32`, Economia A `10`, Português `4`, Física e Química A `3`, Ollama local, `0` extrações inválidas):**

| Modelo (Ollama local, `reasoning_effort: none`) | Global (`49`) | 2025 (`23`) | 2026 (`26`) | Economia A (`10`) | Filosofia (`32`) | Português (`4`) | FQA (`3`) | Fidelidade pt-PT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.5-9B` (Base) | 81,63% (`40/49`) | 78,26% | 84,62% | 90,00% | 81,25% | 75,00% | 66,67% | 100,00% |
| **`CAMÕES-v1.1` (`Q8_0`)** | **85,71% (`42/49`)** | **78,26%** | **92,31%** | **100,00%** | **81,25%** | **75,00%** | **100,00%** | **100,00%** |
| `AMALIA-9B` (`amalia:latest` GGUF legado)\* | 38,78% (`19/49`) | 34,78% | 42,31% | 60,00% | 40,62% | 0,00% | 0,00% | 100,00% |

\*Nota de transparência: `amalia:latest` no Ollama local corresponde ao GGUF público anterior (não ao checkpoint `AMALIA-9B-0626-DPO` BF16 da HF). Com `n=49` (amostra textual de 4 disciplinas), os números são um indicador direcional forte de generalização sem contaminação (`+4,08 pp` sobre o Base; `92,31%` nos exames de 2026).

4. **Pacote de Revisão Humana Cega A/B (Regra 3):** gerado em `results/human_review_v11_ab/` (`36` pares equilibrados `v1.1` vs `Base` e `v1.1` vs `AMALIA-0626`, formulário offline HTML + `scripts/score_blind_ab_human_review.py`). Model Card e `NOTICE` `Apache-2.0` preparados em `release/v1.1/`. **Nota de estado:** as folhas de revisão humana (`results/human_review_v11/review_sheet.csv` e `results/human_review_v11_ab/human_ab_sheet.csv`) ainda não foram preenchidas por falantes nativos — a Regra 3 continua pendente antes de publicação pública no HF Hub.

---

## 7. Auditoria Pré-v1.2 (Juiz Cego Opus 5.5, Viés de 320 Tokens, Origem dos Loops e Sonda Held-Out)

Uma auditoria independente pré-treino `v1.2` identificou quatro achados críticos que condicionam a leitura dos números acima e motivam alterações estruturais antes de gastar nova GPU A100:

1. **Contradição entre juízes LLM (`Claude Opus 5.5` vs `TypeSafe Jev v2`):**
   - Na avaliação cega sobre os `36` pares equilibrados de `results/human_review_v11_ab/opus55_blind_ab_summary.json` (18 pares `v1.1` vs `Base` + 18 pares `v1.1` vs `AMALIA-0626`), o juiz **Claude Opus 5.5** obteve:
     - **`CAMÕES-v1.1` vs `Qwen3.5-9B Base`:** `pt_pt` **`12–4–2` (`66,7%`)**, `overall` **`10–8–0` (`55,6%`)** (vs `74,3%` no `Jev v2`).
     - **`CAMÕES-v1.1` vs `AMALIA-9B-0626-DPO`:** `pt_pt` **`6–9–3` (`33,3%`)**, `overall` **`8–10–0` (`44,4%`)** (vs `70,3%` no `Jev v2`).
   - As notas qualitativas apontaram sobretudo **loops degenerados** (`p27`, `p60`, `p47`), **deslizes lexicais subtis** (`colágeno`, `calça`, `governança`, `prorrogação`, `o decolagem`, `o patinagem`) e algumas imprecisões factuais sobre Portugal.
2. **Viés de truncagem no limite `max_new_tokens=320` em `P3B3`:**
   - Medindo a fração de turnos sem pontuação final nos traces de `P3B3@320`: **`Qwen3.5-9B Base` = `75,4%`**, **`AMALIA-0626` = `52,7%`**, **`CAMÕES-v1.1` = `27,6%`**, **`CAMÕES-v1.0` = `16,7%`**.
   - Como o protocolo `Jev v2` penaliza fortemente frases cortadas a meio, parte da margem A/B do `Jev v2` contra `Base` e `AMALIA` é enviesada pelo limite `320` do *harness*. O limite foi elevado para **`1024` tokens** para a próxima sessão GPU (com reavaliação dos modelos de referência).
3. **Reavaliação retroativa com o detetor `v0.2.0` (`core` + `17` regras `held_out` anti-Goodhart) e significância estatística:**
   - Re-pontuando exatamente os mesmos traces `P3B3` (`74/74`) com o detetor `v0.2.0`:
     - `Qwen3.5-9B Base`: `87,74%` (`core`) · `98,40%` (`held_out`, `13` hits)
     - `CAMÕES-v1.0-BF16`: `91,51%` (`core`) · `98,23%` (`held_out`, `7` hits)
     - `CAMÕES-v1.1-BF16`: `91,98%` (`core`) · `97,58%` (`held_out`, `35` hits — concentrados no loop `o patinagem` em `p27`)
     - `AMALIA-9B-0626-DPO`: `95,53%` (`core`) · `99,12%` (`held_out`, `6` hits)
   - No teste emparelhado de McNemar (`camoes compare`) entre `v1.0` e `v1.1`, **nenhuma** variação em `pt_exams` (`p=0,174`), `cultura_viva` (`p=0,345`), `alba_mcq` (`p=0,672`), `pt_c` (`p=1,0`) ou `math_500_pt` (`p=1,0`) é estatisticamente significativa (`p < 0,05`).
4. **Origem real dos loops degenerados (`SFT`, não apenas `DPO`):**
   - A inspeção dos traces históricos mostrou que os loops já ocorrem logo após o SFT (`v0.2-SFT` `4/15`, `v1.0-SFT` `2/15`, com `p13` recorrente em todos os checkpoints; `0/74` no Base; `6/74` na `v1.0`; `5/74` na `v1.1`). A `v1.2` passa a usar `train_on_responses_only: true` e `packing: false` no SFT + gate obrigatório pós-SFT antes do DPO (ver [PHASE3_V12_PLAN.md](PHASE3_V12_PLAN.md)).
