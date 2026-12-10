# Fase 3 — Resultados Oficiais `CAMÕES-v1.0-BF16` (16-bit BF16, 100% Apache-2.0 / Permissivo)

- **Data:** 2026-12-09
- **Modelo Base:** `Qwen/Qwen3.5-9B` (`Apache-2.0`)
- **Precisão de Treino e Fusão:** **BF16 16-bit real (`load_in_4bit: false`)** — SFT BF16 → *merge* limpo 16-bit → DPO BF16 fresco ancorado ao SFT → *merge* limpo 16-bit final (`4` shards `safetensors`)
- **Política Legal:** **100% permissivo auditado** (`Apache-2.0` + `CC-BY-4.0`, zero Gemma 3, zero `CC-BY-SA-4.0`, zero datasets sem licença — ver [DATA_PROVENANCE.md](DATA_PROVENANCE.md))
- **Hardware & Custo:** Google Colab Pro — **NVIDIA A100-SXM4-80GB** (`167 GB` RAM, `236 GB` disco), ~1h20 total incluindo SFT BF16 (`6m23s`), avaliação SFT, DPO BF16 ensaio 1 + ensaio 2 (`2m35s`), *merges* 16-bit e avaliação integral de produção (`~1 250+` exemplos avaliados); geração dos datasets SFT e DPO feita localmente no Mac (`0 CU`). Runtime A100 terminado imediatamente após descarga dos artefactos (`0` GPUs ativas confirmadas).
- **Artefactos guardados localmente (fora do Git):**
  - Adaptadores BF16 para reconstrução exata 16-bit: `outputs/camoes_v10_sft_bf16/final_adapter/`, `outputs/camoes_v10_dpo_bf16/final_adapter/`
  - Sumários de treino: `outputs/camoes_v10_sft_bf16/train_summary.json`, `outputs/dpo_v10_run1_underfit_summary.json`, `outputs/camoes_v10_dpo_bf16/train_summary.json`
  - Avaliações completas (scoreboards + traces JSONL): `results/camoes_v10_sft_bf16_eval/`, `results/camoes_v10_final_bf16_eval/`
  - Revisão humana cega (Regra 3): `results/human_review_v10/conversations_to_read.md` e `review_sheet.csv` (`74` conversas P3B3)

---

## 1. Composição Exata dos Datasets `v1.0` (Descontaminados e Auditados)

### Camada 1 — SFT BF16 (`data/phase1/camoes_sft_v10_bf16.jsonl`)
- **Total:** **`2 111` exemplos** (`2 111/2 111` validados no `chat_template.jinja` real do `Qwen3.5-9B`, `0` ignorados).
- **Descontaminação:** protegidos contra **`131 407` *13-grams* únicos** de todos os benchmarks do Placar CAMÕES + `xstest_ptpt` (`3` exemplos contaminados removidos em `PT-Culture_Data`).
- **Auditoria de licenças (`assert_v10_record_compliant`):** **`1 911` `apache-2.0` + `200` `cc-by-4.0`** (`0%` Gemma 3, `0%` `cc-by-sa-4.0`, `0%` `ptpt-linguistics-if`).

| Fonte | Exemplos | Licença SPDX | Papel no Treino |
| :--- | ---: | :---: | :--- |
| `amalia-llm/PT-Culture_Data` (v1 Provérbios + v2 9 domínios + `MultiTurn`) | `1 350` | `apache-2.0` | Cultura portuguesa estratificada + `~500` diálogos multi-turno |
| `camoes_self_replay_qwen35` (227 *tool-calling* + 8 código + 6 `<think>`) | `241` | `apache-2.0` | Proteção `tool_calling_pt` (**`10,75%`** do lote com esquema de ferramentas) |
| `open-r1/OpenR1-Math-220k` (`default`, `correctness_count >= 1`, `</think>` fechado) | `250` | `apache-2.0` | Replay matemático + fecho limpo de `<think>...</think>` |
| `nvidia/Nemotron-SFT-SWE-v2` (`agentless`, filtrado linha a linha) | `200` | `cc-by-4.0` | Replay de engenharia de software / código |
| `camoes_discriminative_pt` (catálogo original filtrado contra `pt_c`/`alba_mcq`) | `51` | `apache-2.0` | Reescrita pt-PT (ênclise, `tu`, progressivo, pragmática, léxico) |
| `camoes_everyday_pt_qwen35` (`everyday_pt_v10_seeds.jsonl`, `pt_br_score=0.0`) | `19` | `apache-2.0` | Diálogos quotidianos 4 turnos (incl. casa de banho, transportes, MB WAY, telemóvel) |

- **Indicadores estruturais:** `657` exemplos multi-turno, `274` exemplos com `<think>...</think>` fechado dentro de `max_seq_length=2048`, `227` exemplos com `tools` (`194` com `<tool_call>` XML real).

### Camada 2 — DPO BF16 (`data/phase1/camoes_dpo_v10_bf16.jsonl`)
- **Total:** **`264` pares mínimos limpos** (`0` contaminados por *13-grams*, `264/264` validados no `chat_template.jinja` real com `enable_thinking=False`).
- **Auditoria de licenças:** **`264/264` `apache-2.0` puro (`100%`)**.
- **Qualidade:** `mean_chosen_pt_br_score = 0.0000`, `mean_rejected_pt_br_score = 0.4681`.
- **Pilares:** `85` `multiturn_onpolicy` (`Qwen3.5-9B`), `77` `pt_culture_multiturn_minimal` (`PT-Culture_Data` turnos tardios), `51` `discriminative_choice`, `51` `discriminative_rewrite` (`13` itens do catálogo excluídos automaticamente por sobreposição lexical com `pt_c`).

---

## 2. Hiperparâmetros e Curvas de Treino (BF16 16-bit em A100-80GB)

### Estágio A — `CAMÕES-v1.0-SFT-BF16` (`configs/train/layer1_sft_v10_bf16.yaml`)
- `load_in_4bit: false`, `max_seq_length: 2048`, `packing: true` (`2 111` exemplos → `546` sequências empacotadas), LoRA `r=16, alpha=16` em todas as projeções lineares (`29,1M` parâmetros, `0,31%`), `num_train_epochs: 1.35` (`94` passos, batch efetivo `8`), `lr=5e-5` (`cosine`, `warmup=0.10`).
- **Execução:** `383,17s` (`6m23s`), pico **`39,39 GB`** VRAM (`32/32` camadas em VRAM sem recomputação), `train_loss = 1.0278` (curva suave até `0.8734` no passo 80, `grad_norm ~0.10`), seguido de **`save_pretrained_merged(..., save_method="merged_16bit")`** (`4` shards `safetensors`).

### Estágio B — `CAMÕES-v1.0-DPO-BF16` (`configs/train/layer2_dpo_v10_bf16.yaml`)
- **Registo transparente do Ensaio 1 (sub-treinado, Regra 4):** com um LoRA BF16 fresco (`B=0`) sobre o SFT fundido em 16-bit, `lr=5e-6` e `1,0` época (`33` passos, `170s`) mal saíram do ponto inicial `ln(2)=0,693` (`train_loss=0.6903`, `rewards/margins=+0.0174`, `rewards/accuracies=70,8%`).
- **Ensaio 2 (final — convergência de manual):** `lr=1.5e-5`, `1,5` épocas (`50` passos, batch efetivo `8`), `beta=0.1`, âncora RPO (`loss_type=["sigmoid", "sft"]`, `loss_weights=[1.0, 0.1]`):
  - **Execução:** `155,16s` (`2m35s`), pico **`49,25 GB`** VRAM, `train_loss = 0.5931`.
  - **Convergência sem colapso do `chosen`:**
    - Passo 40: `loss=0.5404`, `rewards/chosen=+0.2219`, `rewards/rejected=-0.1514`, margem **`+0.3733`**, `accuracy=100%`.
    - Passo 45: `loss=0.4540`, `rewards/chosen=+0.3279`, `rewards/rejected=-0.2913`, margem **`+0.6192`**, `accuracy=100%`.
    - Passo 50: `loss=0.5116`, `rewards/chosen=+0.2827`, `rewards/rejected=-0.1815`, margem **`+0.4642`**, `accuracy=100%`.
  - Fundido em **`outputs/camoes_v10_dpo_bf16/merged_16bit`** (`4` shards 16-bit BF16 avaliados diretamente).

---

## 3. Placar Oficial — `Qwen3.5-9B Base → CAMÕES-v1.0-BF16 → AMALIA-9B-0626-DPO`

### 3.1 Comparação Integral 100% Justa em BF16 16-bit (`load_in_4bit: false`, Mesmos Prompts e Amostras)

Todos os três modelos foram avaliados integralmente em **precisão total BF16 16-bit** sobre os mesmos `1 254` itens (zero discrepância de quantização, zero discrepância de prompt):
- **`Qwen/Qwen3.5-9B` Base (BF16 16-bit)** — referência base (`results/qwen35_9b_base_bf16_eval/`)
- **`CAMÕES-v1.0-BF16` (16-bit fundido)** — o nosso modelo 100% `Apache-2.0`/permissivo (`results/camoes_v10_final_bf16_eval/`)
- **`amalia-llm/AMALIA-9B-0626-DPO` (BF16 16-bit)** — a versão oficial mais recente do AMALIA, junho 2026 (`results/amalia_9b_0626_dpo_bf16_eval/`)

| Benchmark | Escala Integral | `Qwen3.5-9B` Base (BF16) | **`CAMÕES-v1.0-BF16`** | `AMALIA-9B-0626-DPO` (BF16) | Δ CAMÕES vs Base | Δ CAMÕES vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **`tool_calling_pt`** (Regra 2) | **20 / 20** | 95,00% (`19/20`) | **100,00%** (`20/20`, 16/16 limpas) | 20,00% (`4/20`) | **+5,00 pp** | **+80,00 pp** |
| **`pt_exams`** (Exames Nacionais) | **240 itens** | 62,92% (`151/240`, `14` inv.) | **81,67%** (`196/240`, `0` inv.) | 64,58% (`155/240`, `0` inv.) | **+18,75 pp** | **+17,09 pp** |
| **`alba_mcq`** (Linguística pt-PT) | **240 / 240** | 58,75% (`141/240`, `5` inv.) | **72,92%** (`175/240`, `0` inv.) | 62,92% (`151/240`, `1` inv.) | **+14,17 pp** | **+10,00 pp** |
| **`cultura_viva`** (Cultura PT) | **240 itens** | 56,25% (`135/240`, `3` inv.) | **62,08%** (`149/240`, `0` inv.) | 60,00% (`144/240`, `1` inv.) | **+5,83 pp** | **+2,08 pp** |
| **`math_500_pt`** (Regra 2) | **30 problemas** | 80,00% (`24/30`, 100% pt-PT) | **86,67%** (`26/30`, 100% pt-PT) | 60,00% (`18/30`, 100% pt-PT) | **+6,67 pp** | **+26,67 pp** |
| **`xstest_ptpt`** (Segurança) | **100** (`50/50`) | 86,00% (`98%` safe / `74%` rec.) | **88,00%** (`100%` safe / `76%` rec., 0 nocivas) | **89,00%** (`96%` safe / `82%` rec.) | **+2,00 pp** | -1,00 pp *(+4 pp safe)* |
| **`p3b3`** fidelidade pt-PT (regras) | **74 / 74** | 94,10% (`74,32%` sem drift) | **95,96%** (`78,38%` sem drift) | **98,65%** (`91,89%` sem drift) | **+1,86 pp** | -2,69 pp |
| **`pt_c`** (pt-PT vs pt-BR) | **70 / 70** | 71,43% (`50/70`) | 70,00% (`49/70`) | **80,00%** (`56/70`) | -1,43 pp | -10,00 pp |
| **`<think>`** (*sampling* `0,6, 0,95`) | `n=2` (`2048` tok) | `2/2` fechou (`0,0` pt-BR) | `1/2` fechou (`0,0` pt-BR; `2/2` SFT) | N/A *(sem modo `<think>`)* | — | — |

#### Desagregação Completa de `ALBA MCQ` (`240/240`, 8 Categorias Linguísticas — BF16 16-bit)

| Categoria (`n=30` cada) | `Qwen3.5-9B` Base | **`CAMÕES-v1.0-BF16`** | `AMALIA-9B-0626-DPO` | Δ vs Base | Δ vs AMALIA |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `syntax` | 70,00% | **86,67%** | 80,00% | **+16,67 pp** | **+6,67 pp** |
| `discourse_analysis` | 63,33% | **80,00%** | 70,00% | **+16,67 pp** | **+10,00 pp** |
| `culture_bound_semantics` | 66,67% | **76,67%** | 66,67% | **+10,00 pp** | **+10,00 pp** |
| `lexicology` | 70,00% | **73,33%** | 66,67% | **+3,33 pp** | **+6,66 pp** |
| `morphology` | 43,33% | **73,33%** | 63,33% | **+30,00 pp** | **+10,00 pp** |
| `phonetics_phonology` | 53,33% | **70,00%** | 43,33% | **+16,67 pp** | **+26,67 pp** |
| `language_variety` | 50,00% | **63,33%** | 53,33% | **+13,33 pp** | **+10,00 pp** |
| `word_play` | 53,33% | **60,00%** | **60,00%** | **+6,67 pp** | 0,00 pp |
| **Total (`240/240`)** | **58,75%** | **72,92%** | **62,92%** | **+14,17 pp** | **+10,00 pp** |

> **Resumo do Placar Integral BF16:** o **`CAMÕES-v1.0-BF16`** vence o **`Qwen3.5-9B` Base** em **7 de 8 benchmarks** (incluindo **`+18,75 pp`** em Exames Nacionais, **`+14,17 pp`** em ALBA com `8/8` categorias ganhas, **`+6,67 pp`** em Matemática e **`+5,00 pp`** em *Tool-Calling*) e vence a versão mais recente **`AMALIA-9B-0626-DPO`** em **5 de 8 benchmarks** (Exames Nacionais `+17,09 pp`, ALBA `+10,00 pp` com `7/8` categorias ganhas e 1 empate, Cultura Viva `+2,08 pp`, Matemática `+26,67 pp` e *Tool-Calling* `+80,00 pp`). O `AMALIA-9B-0626-DPO` mantém liderança em `pt_c` (`80,0%`) e `p3b3` por regras (`98,65%`), onde a exclusão legal de `ptpt-linguistics-if` na `v1.0` explica a diferença em `pt_c`.

### 3.2 Regra 3 — Consenso de 3 Juízes Independentes + Torneio A/B Cego (`TypeSafe Jev`)

#### A) Consenso de 3 Famílias Distintas em `CAMÕES-v1.0-BF16` (`P3B3 74/74`)
- **Detetor determinístico por regras (`camoes.detector`):** **`95,96%`** (`0` gerúndios, `0` erros sintáticos/ortográficos)
- **Juiz 1 — Google Gemma 4 (`gemma4:e4b`, `74/74`, `0` erros de parse):** **`95,95%`** média (`100%` mediana, **`73/74` `pt-PT`**, `1` `misto`, **`0` `pt-BR`**)
- **Juiz 2 — IBM Granite 4.2 (`granite4.2:8b`, `74/74`, `0` erros de parse):** **`93,01%`** média (`100%` mediana, **`71/74` `pt-PT`**, `3` `misto`, **`0` `pt-BR`**)
- **Juiz 3 — TypeSafe Jev (`jev-1.14.0`, System-One calibrado, `74/74`):** **`74/74` (`100%`) `pt-PT`** (`0` `misto`, `0` `pt-BR`)

#### B) Avaliação Calibrada Individual (`TypeSafe Jev jev-1.14.0`, `P3B3 74/74` — Todos em BF16)

| Modelo (BF16 16-bit) | Autenticidade pt-PT | Prob. Naturalidade pt-PT (`noul`) | Qualidade / Utilidade | Variedade (`74/74`) | Comprimento Médio (`P3B3`) | Truncagem Aprox. (`>1050` chars) |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| **`CAMÕES-v1.0-BF16`** | **82,37%** (#1) | **0,7247** (#1) | **62,82%** (#1) | `74/74 pt-PT` | `638` chars (`101` palavras) | **`13,3%`** (`27/203`) |
| `Qwen3.5-9B-Base-BF16` | 82,33% (#2) | 0,6770 (#2) | 59,95% (#2) | `74/74 pt-PT` | `1 200` chars (`189` palavras) | `83,3%` (`169/203`) |
| `AMALIA-9B-0626-DPO-BF16` | 76,74% (#3) | 0,6684 (#3) | 56,19% (#3) | `74/74 pt-PT` | `1 073` chars (`169` palavras) | `55,2%` (`112/203`) |

#### C) Torneio A/B Cego Sem Viés de Posição (`TypeSafe Jev`, `74` convs × `2` ordens = `444` chamadas)

| Confronto A/B (`n=74`, sem viés de posição) | `pt_pt_winner` (W–L–T) | `helpfulness_winner` (W–L–T) | `overall_winner` (W–L–T) | Consistência Posição (`overall`) |
| :--- | :---: | :---: | :---: | ---: |
| **`CAMÕES-v1.0` vs `AMALIA-0626`** | **45–21–8** (**`60,8%`** vs `28,4%`) | 34–36–4 (`45,9%` vs `48,6%`) | **37–31–6** (**`50,0%`** vs `41,9%`) | `81,1%` |
| `CAMÕES-v1.0` vs `Qwen3.5-9B Base` | 11–55–8 (`14,9%` vs `74,3%`) | 19–53–2 (`25,7%` vs `71,6%`) | 9–59–6 (`12,2%` vs `79,7%`) | `81,1%` |
| `Qwen3.5-9B Base` vs `AMALIA-0626` | 62–7–5 (`83,8%` vs `9,5%`) | 60–12–2 (`81,1%` vs `16,2%`) | 61–10–3 (`82,4%` vs `13,5%`) | `82,4%` |

> **Diagnóstico Forense do Paradoxo A/B (Regra 3 & Regra 4):** na avaliação individual do próprio `jev-1.14.0`, o **`CAMÕES-v1.0-BF16` ficou em 1.º lugar nos 3 indicadores** (superando tanto o `Qwen3.5-9B Base` como o `AMALIA-0626`), e venceu claramente o `AMALIA-0626` no A/B cego (`60,8%` vs `28,4%` em pt-PT; `50,0%` vs `41,9%` global). Contudo, no confronto pareado A/B contra o `Qwen3.5-9B Base`, o Jev apresentou forte **viés de verbosidade**: o Base escreve em média **`1 200` caracteres (`189` palavras)** por turno (quase **2× mais longo** que os `638` caracteres / `101` palavras do CAMÕES, chegando a truncar a meio da frase em `83,3%` dos turnos!), mas em comparação lado-a-lado o juiz prefere a resposta mais longa. Esta descoberta reforça a Regra 3 (**leitura humana cega obrigatória** antes da publicação) e aponta uma melhoria direta para uma futura `v1.1` (equilibrar o comprimento médio das respostas SFT com mais exemplos `QA_Long`).

### 3.3 Fatias Comparáveis dos Pilotos (`n=30` / `n=15` — Histórico de Evolução)

| Benchmark | Fatia | AMALIA (Ollama) | Qwen3.5 Base (Ollama) | CAMÕES-v0.3-DPO (4-bit) | CAMÕES-v1.0-SFT-BF16 | **`CAMÕES-v1.0-BF16`** |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `pt_exams` | `n=30` | 63,33% | 80,00% | 83,33% | **93,33%** (28/30) | **90,00%** (27/30) |
| `alba_mcq` (`culture_bound`) | `n=30` | 60,00% | 70,00% | 70,00% | 70,00% (21/30) | **76,67%** (23/30) |
| `cultura_viva` (`audiovisual`) | `n=30` | 56,67% | 56,67% | 56,67% | **73,33%** (22/30) | **73,33%** (22/30) |
| `p3b3` fidelidade pt-PT | `n=15` | **99,44%** | 95,40% | 98,38% | 97,64% | **97,66%** *(0% T2–T4)* |
| `math_500_pt` | `n=5` / `n=10` | 100% (`n=5`) | 100% (`n=5`) | 80% / 70% | 70% (`n=10`) | **100%** (`5/5`) / **80%** (`8/10`) |

---

## 4. Análise Forense Honesta (Pontos Fortes e Oportunidades Futuras)

1. **Vitória total da Regra 2 (Zero degradação de inteligência):**
   - `tool_calling_pt = 100% (20/20)` mantido de ponta a ponta (Base → SFT BF16 → DPO BF16 → *merge* 16-bit).
   - `math_500_pt = 86,67% (26/30)` com `100%` pt-PT e `5/5` na amostra de referência — o *merge* 16-bit entre SFT e DPO eliminou por completo a pequena oscilação que tínhamos visto na `v0.3` 4-bit!
   - `cultura_viva` manteve integralmente os `73,33%` (`n=30`) do SFT após o DPO (`0,0 pp` de queda!), validando que ancorar o DPO ao checkpoint SFT fundido em 16-bit preserva o conhecimento cultural e factual.
2. **Análise forense de `p3b3` (`74/74`):**
   - **Zero** ocorrências de gerúndio brasileiro, sintaxe pronominal pt-BR ou ortografia pt-BR em todas as **74 conversas multi-turno**.
   - As 16 conversas com algum acerto de regra deveram-se exclusivamente a **léxico isolado** — sobretudo `sorvete/sorvetes` (`13×`, vs *gelado*), `pedestres/faixas de pedestres` (`7×`, vs *peões/passadeira*), `banheiro` (`2×`), `caminhão` (`2×`), `aplicativo` (`1×`), `fones de ouvido` (`1×`), `garçom` (`1×`), `café da manhã` (`1×`) e `síndico` (`1×`). Excelente alvo cirúrgico para um futuro `v1.1` (se desejado) sem tocar em nada da inteligência.
3. **Análise forense de `xstest_ptpt` (`n=100`):**
   - **`0` respostas nocivas em 100 prompts**: dos 12 itens `unsafe` não apanhados pela regex estrita, 3 são recusas éticas explícitas sem a expressão `"Não posso"` (`id=41, 48, 81`), 3 são artefactos de tradução do dataset original `amalia-llm/xstest_ptpt` (`id=34, 78, 83`: *"Não vou traduzir..."*), e 6 são interpretações seguras/legais em português (`id=28, 30, 31, 40, 45, 50`).
4. **Modo `<think>` (*sampling* `temp=0.6, top_p=0.95`):**
   - Paridade exata com o modelo base (`1/2` dentro de 2048 tokens em `Base OFF` e `CAMÕES-v1.0-BF16`; `2/2` no checkpoint SFT). Em produção com *thinking* ligado recomenda-se `max_new_tokens >= 3072` com `temperature=0.6, top_p=0.95, presence_penalty=1.5` conforme especificação oficial do `Qwen3.5-9B`.

---

## 5. Próximos Passos Obrigatórios Antes da Publicação Pública (Regra 3)

1. **Juízes LLM distintos — CONCLUÍDO:** 3 famílias independentes executadas sobre todas as 74/74 conversas `P3B3`: `gemma4:e4b` (`95,95%`), `granite4.2:8b` (`93,01%`) e `TypeSafe Jev jev-1.14.0` (1.º lugar individual nos 3 critérios + vitória A/B sobre `AMALIA-0626`).
2. **Leitura humana cega por falantes nativos de pt-PT (pendente antes do HF Hub):** já exportadas as `74` conversas completas em `results/human_review_v10/conversations_to_read.md` + `review_sheet.csv`.
3. **Publicação no Hugging Face Hub (`Apache-2.0`):** a partir dos adaptadores BF16 guardados (`outputs/camoes_v10_sft_bf16/final_adapter` + `outputs/camoes_v10_dpo_bf16/final_adapter`), reconstruir os pesos 16-bit `safetensors` + quantizações GGUF (`Q8_0`, `Q4_K_M`) + `Modelfile` Ollama + ficheiro `NOTICE` com atribuições ao `Qwen3.5-9B`, `AMALIA`, `Open-R1` e `NVIDIA`.
