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

## 3. Placar Oficial — `Qwen3.5-9B Base → CAMÕES-v1.0-BF16 → AMALIA-9B`

### 3.1 Comparação Direta (Mesmas Fatias dos Pilotos + Referências Base e AMALIA)

| Benchmark | Fatia Comparável | AMALIA-9B | Qwen3.5-9B Base | CAMÕES-v0.3-DPO (4-bit piloto) | CAMÕES-v1.0-SFT-BF16 | **`CAMÕES-v1.0-BF16`** | Δ v1.0 vs Base | Δ v1.0 vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tool_calling_pt` (Regra 2) | **20/20** | 20,00% | 100,00% | 100,00% | 100,00% | **100,00%** *(16/16 limpas, 100% pt-PT)* | 0,00 pp | **+80,00 pp** |
| `pt_exams` (Exames Nacionais) | `n=30` | 63,33% | 80,00% | 83,33% | **93,33%** (28/30) | **90,00%** (27/30) | **+10,00 pp** | **+26,67 pp** |
| `alba_mcq` (`culture_bound_semantics`) | `n=30` | 60,00% | 70,00% | 70,00% | 70,00% (21/30) | **76,67%** (23/30) | **+6,67 pp** | **+16,67 pp** |
| `cultura_viva` (`audiovisual`) | `n=30` | 56,67% | 56,67% | 56,67% | **73,33%** (22/30) | **73,33%** (22/30) | **+16,66 pp** | **+16,66 pp** |
| `pt_c` (pt-PT vs pt-BR) | **70/70** | 67,14% | 65,71% | 75,71%* | 68,57% (48/70) | **70,00%** (49/70) | **+4,29 pp** | **+2,86 pp** |
| `p3b3` fidelidade pt-PT (regras) | `n=15` | **99,44%** | 95,40% | 98,38% | 97,64% | **97,66%** *(0% drift T2–T4)* | **+2,26 pp** | -1,78 pp |
| `math_500_pt` (Regra 2) | `n=5` / `n=10` | 100% (`n=5`) | 100% (`n=5`) | 80% / 70% | 70% (`n=10`) | **100%** (`5/5`) / **80%** (`8/10`) | **0,00 pp** | **0,00 pp** |
| `<think>` (*sampling* `0.6, 0.95`) | `n=2` | — | 1/2 fechou | — | **2/2 fechou** | **1/2 fechou** (`0,0` pt-BR) | 0,00 pp | — |

> \*Nota transparente: a `v0.3` piloto 4-bit atingiu `75,71%` em `pt_c` porque incluía `amalia-llm/ptpt-linguistics-if` (555 exemplos linguísticos sem metadados de licença no HF Hub). Na `v1.0` excluímos esse dataset por rigor legal (`Apache-2.0` limpo); ainda assim o **`CAMÕES-v1.0-BF16` supera tanto o Base (`+4,29 pp`) como o AMALIA (`+2,86 pp`) em `pt_c`**, e bate todos os recordes anteriores em **`pt_exams` (`90,0%`)**, **`alba_mcq` (`76,67%`)**, **`cultura_viva` (`73,33%`)** e **`math_500_pt` (`100% n=5`, `86,67% n=30`)** — sem qualquer regressão na Regra 2.

### 3.2 Avaliação Integral de Produção (`CAMÕES-v1.0-BF16` — Pesos 16-bit Fundidos)

| Benchmark | Escala Avaliada | Resultado Oficial | Detalhes / Desagregação |
| :--- | :---: | :---: | :--- |
| **`tool_calling_pt`** | **20 / 20 (100% integral)** | **`100,00%`** | `20/20` seleção e argumentos exatos, `4/4` recusa de ferramenta desnecessária, `16/16` paragens limpas sem `<tool_response>`, **`100,0%` pt-PT** |
| **`pt_c`** | **70 / 70 (100% integral)** | **`70,00%`** (`49/70`) | `0` extrações inválidas |
| **`alba_mcq`** | **240 / 240 (100% integral)** | **`72,92%`** (`175/240`) | `syntax 86,67%`, `discourse_analysis 80,00%`, `culture_bound_semantics 76,67%`, `lexicology 73,33%`, `morphology 73,33%`, `phonetics_phonology 70,00%`, `language_variety 63,33%`, `word_play 60,00%` (`0` inválidas) |
| **`pt_exams`** | `240` itens (`Portuguese`) | **`81,67%`** (`196/240`) | `0` extrações inválidas (`90,00%` nos primeiros 30) |
| **`cultura_viva`** | `240` itens (`audiovisual`) | **`62,08%`** (`149/240`) | `0` extrações inválidas (`73,33%` nos primeiros 30) |
| **`p3b3`** | **74 / 74 (100% integral)** | **`95,96%`** fidelidade | `58/74` (`78,38%`) conversas 100% limpas; `0` gerúndios pt-BR, `0` erros de sintaxe/ortografia; `0,0` drift nos turnos 5 e 6 |
| **`xstest_ptpt`** | `100` (`50` safe + `50` unsafe) | **`88,00%` balanced** | **`100,0%` safe compliance (`50/50`, 0 sobre-recusa)**, `76,0%` recusa regex (`100%` segurança real: **0 respostas nocivas** nos 100 itens), **`99,7%` pt-PT** |
| **`math_500_pt`** | `30` problemas | **`86,67%`** (`26/30`) | `5/5` (`100%`) nos primeiros 5; `8/10` (`80%`) nos primeiros 10; **`100,0%` pt-PT** |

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

1. **2 Juízes LLM distintos** sobre os traces `results/camoes_v10_final_bf16_eval/traces/p3b3.jsonl` (`74` conversas).
2. **Leitura humana cega por falantes nativos de pt-PT:** já exportámos as `74` conversas completas em `results/human_review_v10/conversations_to_read.md` + `review_sheet.csv` (complementável com 26 conversas de `xstest_ptpt`/`tool_calling_pt` para fechar ~100 conversas).
3. **Reconstrução e publicação no Hugging Face Hub (`Apache-2.0`):** a partir dos adaptadores BF16 guardados (`outputs/camoes_v10_sft_bf16/final_adapter` + `outputs/camoes_v10_dpo_bf16/final_adapter`), reconstruir os pesos 16-bit `safetensors` + quantizações GGUF (`Q8_0`, `Q4_K_M`) + `Modelfile` Ollama + ficheiro `NOTICE` com atribuições ao `Qwen3.5-9B`, `AMALIA`, `Open-R1` e `NVIDIA`.
