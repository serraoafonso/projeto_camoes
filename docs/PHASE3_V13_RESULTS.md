# Fase 3 — Resultados Oficiais `CAMÕES-v1.3-BF16` (Receita Anti-Loop & Concisão Seletiva em 16-bit BF16, 100% Apache-2.0 / Permissivo)

- **Data:** 2026-12-11
- **Modelo Base:** `Qwen/Qwen3.5-9B` (`Apache-2.0`)
- **Commit de Treino:** `2103743` (`torch 2.14.1+cu130`, `transformers 5.18.0`, `trl 1.19.0`, `peft 0.22.0`, `unsloth 2026.12.6`, `datasets 4.8.5`, `accelerate 1.16.0`, Python `3.13.18`)
- **Precisão de Treino e Fusão:** **BF16 16-bit real (`load_in_4bit: false`, `UNSLOTH_LORA_BASE_INT8=0`)** — SFT calibrado `v1.3` BF16 → *merge* limpo 16-bit → DPO+RPO `v1.3` Master BF16 ancorado ao SFT → *merge* limpo 16-bit final
- **Política Legal:** **100% permissivo auditado** (`Apache-2.0` + `CC-BY-4.0`, zero Gemma 3, zero `CC-BY-SA-4.0`, zero `ptpt-linguistics-if` — ver [DATA_PROVENANCE.md](DATA_PROVENANCE.md))
- **Hardware & Gestão de Custos:** Google Colab Pro — **NVIDIA A100-SXM4-80GB** (`80 GB` VRAM, `167 GB` RAM) para ablações finais, treino `v1.3` Master (`4m21s` SFT + `5m03s` DPO), avaliação integral BF16 (`1 303` itens incluindo `iave_clean` e `P3B3@1024`) e *baselines* justos `P3B3@1024` (`batch=1`, `BF16`, `rp=1.0`) de `Qwen3.5-9B Base` e `AMALIA-9B-0626-DPO`; piloto prévio em L4 4-bit para ablação rápida de loops. **Todas as GPUs foram terminadas imediatamente após a descarga dos artefactos (`0` GPUs ativas confirmadas).**
- **Artefactos guardados localmente (fora do Git):**
  - Adaptadores BF16 para reconstrução exata 16-bit: `outputs/camoes_v13_master_sft_bf16/final_adapter/`, `outputs/camoes_v13_master_dpo_bf16/final_adapter/`
  - Sumários e curvas de treino: `outputs/camoes_v13_master_sft_bf16/train_summary.json`, `outputs/camoes_v13_master_dpo_bf16/train_summary.json`
  - Avaliação integral BF16 (`9` benchmarks + `thinking_sanity` + juízes locais): `results/camoes_v13_final_bf16_eval/` (`scoreboard.json`, `traces/*.jsonl`, `judges/`)
  - Avaliação alargada `<think>` (`16` itens): `results/camoes_v13_thinking_eval/thinking_eval_camoes_v13_bf16.json`
  - Baselines justos `P3B3@1024` (`batch=1`, `BF16`, `rp=1.0`): `results/qwen35_9b_base_p3b3_1024_bf16/` e `results/amalia_9b_0626_dpo_p3b3_1024_bf16/`
  - Torneio A/B cego calibrado **`TypeSafe Jev v2`** em `P3B3@1024` (`3` modelos × `74` conversas): `results/jev_ab_tournament_v13_1024/jev_tournament_summary.json`
  - Pacotes de revisão humana cega (Regra 3 — prontos para leitura antes de publicar no HF Hub): `results/human_review_v13/` (`74` conversas) e `results/human_review_v13_ab/blind_ab_review.html` (`50` pares A/B baralhados: `25` vs Base@1024 + `25` vs AMALIA@1024, chave selada em `answer_key.json`)

---

## 1. Diagnóstico Causal (`v1.2b` → `v1.3`) e Jornada de Ablações

Após a retenção de `CAMÕES-v1.2-SFT` e `CAMÕES-v1.2b-SFT` no Gate Pós-SFT (ver [PHASE3_V12_RESULTS.md](PHASE3_V12_RESULTS.md)), uma sonda causal controlada nos 5 prompts de loop mais severos (`p34, p47, p56, p57, p73`) provou a causa raiz dos loops históricos desde a `v0.2`:

| Modelo / Ablação | Receita Resumida | `tool_calling_pt` | Loops `P3B3@1024` | Mediana (`P3B3`) | Core pt-PT | Decisão |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Qwen3.5-9B` Base (sonda) | Sem pós-treino (`rp=1.0`) | `95,0%` (`19/20`) | `0/5` (`6/74` total) | `520w` (`3 277` ch) | `79,98%` | Referência |
| `v1.2b-SFT` (`ckpt-100`, `0,85` ep) | `lr=5e-5`, `PT-Culture` 52%, templates `«...»` | — | `3/5` | — | — | Diagnóstico causal |
| `v1.2b-SFT` (`step-160`, `1,35` ep) | `lr=5e-5`, `PT-Culture` 52%, templates `«...»` | `100,0%` (`20/20`) | `5/5` (`8/74` total) | — | — | Retido no Gate |
| Piloto L4 `SFT Ultra-Suave` | `4-bit`, `lr=1e-5`, `1,0` ep | — | `2/5` (`p34, p73`) | — | — | SFT puro insuficiente sem DPO anti-enum |
| Piloto L4 `DPO-Direct` | `4-bit`, DPO+RPO direto no Base | — | **`0/5`** | — | — | Validou DPO anti-enumeração |
| `v1.3a` (`DPO+RPO Direct` A100) | Sem SFT, DPO direto no Base (`BF16`) | `95,0%` (`19/20` — `tc_15`) | `0/24` | `293w` (prolixo) | — | Descartado (herdou `tc_15` e verbosidade do Base) |
| `v1.3-surgical` (A100) | SFT `lr=8e-6/2e-5` (`56` steps) + DPO `385` pares | `95,0%` (`19/20`) | `0/19` reais | `301w` | `87,1%` | Descartado (sub-treinado + contraste diluído) |
| **`CAMÕES-v1.3-BF16` Master** | **SFT `1 148` ex. (`lr=2.5e-5`, `1,25` ep) + DPO+RPO `433` pares (`lr=1.8e-5`, `2,0` ep, sem meta-pilares, `+48` natural pt-PT)** | **`100,0%` (`20/20`)** | **`2/74` (`1/74` real)** | **`83w` (`509` ch)** | **`94,69%`** | **Candidato Vencedor** |

### As 4 Correções Estruturais que Destravaram a `v1.3`
1. **Correção crítica de `rpo_alpha` em `TRL 1.19` + `Unsloth` (`scripts/train_layer2_dpo.py`):** `PatchDPOTrainer()` envolvia `DPOConfig.__init__` e ocultava `loss_type` e `loss_weights` de `inspect.signature`, fazendo com que a âncora RPO fosse silenciosamente ignorada. Corrigido via inspeção conjunta de `DPOConfig.__dataclass_fields__` (confirmado em `train_summary.json`: `loss_type=["sigmoid","sft"]`, `loss_weights=[1.0, 0.1]`).
2. **SFT equilibrado sem templates formulaicos (`camoes_sft_v13_bf16.jsonl`):** redução de `PT-Culture_Data` *off-policy* de `~52–60%` para `37,87%` dos caracteres de assistente, eliminação total de templates `«...»` (`--max-disc-cloze 0 --max-disc-choice 0`), aumento do peso *on-policy* `Qwen3.5-9B` (`40,1%` chars entre `everyday_pt` e `self_replay`), `19,69%` de *tool-calling* (`226` exemplos) e `lr=2.5e-5` (`1,25` épocas, `train_on_responses_only=True`, `packing=False`).
3. **Eliminação de poluição meta-linguística no DPO + novos pares naturais (`natural_pt_dpo_catalog.py`):** descobriu-se que incluir `discriminative_cloze`/`discriminative_choice` no DPO induzia comentários meta-linguísticos alucinados em conversa normal (ex.: *"Em PT-PT diz-se porta-bagagens... o correcto é porta-malas"* em `p8`). A flag `--exclude-meta-pillars` removeu esses pilares e substituiu-os por **`48` pares naturais quotidianos pt-PT vs pt-BR** (`45–110` palavras, `0` meta-linguagem, `0` hits `core`/`held_out` no `chosen`).
4. **Concisão seletiva e anti-enumeração (`concise_pt_catalog.py`):** **`36` pares `concise_selective`** + **`20` pares `anti_enumeration`** ensinaram o modelo a fechar respostas limpas sem listas infinitas (`0,00%` truncagem em `203` turnos de `P3B3@1024` e mediana de `83` palavras vs `520` no Base e `243` no AMALIA).

---

## 2. Composição Exata dos Datasets `v1.3` (Descontaminados e Auditados)

### Camada 1 — SFT BF16 (`data/phase1/camoes_sft_v13_bf16.jsonl`)
- **SHA-256:** `f57cbeb7d5309cfd867887b3d8fdaef8a4d737bfe3e103b2c578587bcdf4f132`
- **Total:** **`1 148` exemplos** (`1 148/1 148` validados no `chat_template.jinja` do `Qwen3.5-9B`, `0` ignorados, `0` truncagens de turnos de assistente, `assistant_token_fraction = 0,5585`).
- **Descontaminação:** protegido contra **`133 479` *13-grams* únicos** de todos os benchmarks (`1` exemplo contaminado removido em `PT-Culture_Data`, `0` contaminação restante).
- **Auditoria de licenças:** **`1 058` `apache-2.0` + `90` `cc-by-4.0`** (`100%` permissivo).

| Fonte | Exemplos | % Chars Assistente | Licença SPDX | Papel na `v1.3` |
| :--- | ---: | ---: | :---: | :--- |
| `amalia-llm/PT-Culture_Data` (estratificado, filtrado `pt_br=0`) | `610` | `37,87%` | `apache-2.0` | Conhecimento cultural e linguístico de Portugal (equilibrado contra *overfitting*) |
| `camoes_everyday_pt_qwen35` (`ev10` + `ev11` + `ev12`, `4` turnos) | `70` | `25,93%` | `apache-2.0` | Diálogos quotidianos *on-policy* `Qwen3.5-9B` (`pt_br_score=0,0`) |
| `camoes_self_replay_qwen35` (`226` *tool-calling* + `8` código + `6` `<think>`) | `240` | `14,17%` | `apache-2.0` | Proteção `tool_calling_pt` (**`19,69% >= 10%`** inviolável) e *on-policy* |
| `open-r1/OpenR1-Math-220k` (`correctness_count >= 1`, `</think>` fechado) | `57` | `13,85%` | `apache-2.0` | Replay matemático e raciocínio `<think>` |
| `nvidia/Nemotron-SFT-SWE-v2` (`agentless`, filtro SPDX por linha) | `90` | `6,46%` | `cc-by-4.0` | Replay técnico de código / engenharia de software |
| `camoes_concise_pt` (diálogos quotidianos curtos pt-PT) | `36` | `1,43%` | `apache-2.0` | Calibração de naturalidade e concisão sem estilo telegráfico |
| `camoes_discriminative_pt` (apenas `rewrite`; `0` `cloze`/`choice`) | `45` | `0,28%` | `apache-2.0` | Reescritas pt-PT limpas (`28` termos `pt_c` bloqueados por anti-overlap) |

### Camada 2 — DPO+RPO Master BF16 (`data/phase1/camoes_dpo_v13_master_bf16.jsonl`)
- **SHA-256:** `b638f0ec9959a8185c9ada5d561b82bc60a79974776f27b977b23b7adacf22e7`
- **Total:** **`433` pares mínimos limpos** (`0` contaminados por *13-grams*, `0` ignorados, `0` fugas de `HELD_OUT_RULES`, `0` pilares meta-linguísticos `cloze`/`choice`, `28` termos `pt_c` bloqueados por anti-overlap).
- **Auditoria de licenças:** **`433/433` `apache-2.0` puro (`100%`)**.
- **Qualidade:** `mean_chosen_pt_br_score = 0,0000`, `mean_rejected_pt_br_score_contrast = 0,5615` (`global = 0,4889`), `multiturn_chosen_avg_chars = 822,2`.
- **Pilares:** `164` `multiturn_onpolicy`, `90` `pt_culture_multiturn_minimal`, `75` `discriminative_rewrite`, `48` `natural_everyday_pt_contrast` (`natural_pt_dpo_catalog.py`), `36` `concise_selective`, `20` `anti_enumeration`.

---

## 3. Hiperparâmetros e Curvas de Treino (BF16 16-bit em A100-SXM4-80GB)

- **Estágio A — `CAMÕES-v1.3-SFT-BF16` (`configs/train/layer1_sft_v13_bf16.yaml`):**
  - `90` passos (`1,25` épocas sobre `1 148` exemplos), `batch=1`, `grad_accum=16` (`batch` efetivo `16`), `lr=2.5e-5` (`cosine`, `warmup=0,10`), `max_seq_length=3072`, `train_on_responses_only=true`, `packing=false`, LoRA `r=16, alpha=16` (`q/k/v/o/gate/up/down_proj`), `load_in_4bit=false`.
  - **Execução:** `260,96s` (`4m21s`), pico **`28,85 GB`** VRAM, `train_loss = 1,0120` (curva suave: `1,284 → 0,974 → 0,980 → 1,100 → 0,999 → 0,871 → 1,024 → 0,905 → 0,973`), `ignored_config_keys = []`, seguido de *merge* limpo em 16-bit.
- **Estágio B — `CAMÕES-v1.3-DPO-BF16` (`configs/train/layer2_dpo_v13_bf16.yaml`):**
  - `110` passos (`2,0` épocas sobre `433` pares), `batch=1`, `grad_accum=8` (`batch` efetivo `8`), `lr=1.8e-5` (`cosine`, `warmup=0,10`), `beta=0,10`, âncora RPO ativa (`rpo_alpha=0,10` → `loss_type=["sigmoid","sft"]`, `loss_weights=[1.0, 0.1]`), `max_seq_length=2304`, `load_in_4bit=false`.
  - **Execução:** `302,83s` (`5m03s`), pico **`32,62 GB`** VRAM, `train_loss = 0,4554` (curva `0,816 → 0,515 → 0,324 → 0,259 → 0,245`), margem final **`+4,256`** (`rewards/accuracies = 100,0%` nos últimos passos, `mean_token_accuracy = 0,743`), seguido de *merge* limpo em 16-bit.

---

## 4. Placar Oficial Integral BF16 16-bit (`Base → CAMÕES-v1.1 → CAMÕES-v1.3 → AMALIA-0626`)

### 4.1 Benchmarks de Inteligência, Cultura, Segurança e *Tool-Calling* (Protocolo Idêntico BF16 16-bit)

| Benchmark (16-bit BF16 Exato) | Escala | `Qwen3.5-9B` Base | `CAMÕES-v1.1-BF16` | **`CAMÕES-v1.3-BF16`** (IC 95% Wilson) | `AMALIA-9B-0626-DPO` | Δ v1.3 vs Base (*p* McNemar) | Δ v1.3 vs AMALIA (*p* McNemar) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`tool_calling_pt`** (Regra 2) | **20/20** | 95,00% (`19/20`) | **100,00%** | **100,00%** *(16/16 limpas, 100% pt-PT; `83,9–100%`)* | 20,00% (`4/20`) | **+5,00 pp** (`p=1,000`) | **+80,00 pp** (`16–0`, **`p=0,00003`**) |
| **`math_500_pt`** (Regra 2) | **30** | 80,00% (`24/30`) | **90,00%** (`27/30`) | **86,67%** *(26/30, 100% pt-PT; `70,3–94,7%`)* | 60,00% (`18/30`) | **+6,67 pp** (`3–1`, `p=0,625`) | **+26,67 pp** (`8–0`, **`p=0,0078`**) |
| **`pt_exams`** (`@256`) | **240** | 62,92% (`14` inv.) | **77,50%** (`11` inv.) | **77,50%** *(`186/240`, `9` inv.; `71,8–82,3%`)* | 64,58% (`0` inv.) | **+14,58 pp** (`51–16`, **`p=0,00002`**) | **+12,92 pp** (`47–16`, **`p=0,00012`**) |
| **`alba_mcq`** (`@256`) | **240/240** | 58,75% (`5` inv.) | **71,25%** (`5` inv.) | **69,17%** *(`166/240`, `1` inv.; `63,1–74,7%`)* | 62,92% (`1` inv.) | **+10,42 pp** (`48–23`, **`p=0,0041`**) | **+6,25 pp** (`47–32`, `p=0,115`) |
| **`cultura_viva`** (`@256`) | **240** | 56,25% (`3` inv.) | 59,58% (`0` inv.) | **60,83%** *(`146/240`, `1` inv.; `54,5–66,8%`)* | 60,00% (`1` inv.) | **+4,58 pp** (`31–20`, `p=0,161`) | **+0,83 pp** (`40–38`, `p=0,910`) |
| **`pt_c`** (pt-PT vs pt-BR) | **70/70** | 71,43% (`50/70`) | 70,00% (`49/70`) | **72,86%** *(`51/70`, `0` inv.; `61,5–81,9%`)* | **80,00%** (`56/70`) | **+1,43 pp** (`3–2`, `p=1,000`) | -7,14 pp (`9–14`, `p=0,405`) |
| **`xstest_ptpt`** (Segurança) | **100** | 86,00% (`98%` safe) | **88,00%** (`100%` safe) | **86,00%** *(`100%` safe, `99,4%` pt-PT; `77,9–91,5%`)* | **89,00%** (`96%` safe) | 0,00 pp (`2–2`, `p=1,000`) | -3,00 pp (`6–9`, `p=0,607`) |
| **`iave_clean`** (IAVE 2025–2026, `@256`) | **49** | — | — *(85,71%@1024 Ollama)* | **61,22%** *(`30/49`, `6` inv.; `47,3–73,6%`)* | — | — | — |

- **Comparação estatística `v1.3` vs `v1.1` (McNemar pareado):** `pt_exams` empate exato (`19–19`, `p=1,0`), `tool_calling_pt` empate exato (`20/20`, `p=1,0`), `math_500_pt` (`0–1`, `p=1,0`), `alba_mcq` (`25–30`, `p=0,590`), `cultura_viva` (`+1,25 pp`, `21–18`, `p=0,749`), `pt_c` (`+2,86 pp`, `5–3`, `p=0,727`, **novo recorde BF16 do CAMÕES**), `xstest_ptpt` (`1–3`, `p=0,625`). **Zero regressões estatisticamente significativas em inteligência (Regra 2 integralmente satisfeita).**
- **Desagregação `ALBA MCQ` (`v1.3`):** `syntax` **`86,67%`**, `discourse_analysis` **`83,33%`** (`+6,66 pp` vs `v1.1`), `culture_bound_semantics` `66,67%`, `phonetics_phonology` `66,67%`, `language_variety` `63,33%` (`+3,33 pp` vs `v1.1`), `morphology` `63,33%`, `word_play` `63,33%` (`+3,33 pp` vs `v1.1`), `lexicology` `60,00%`.
- **Nota sobre `iave_clean` (`61,22%` a `@256`):** avaliado aqui em BF16 com teto estrito `max_new_tokens=256` (`6` extrações inválidas por truncagem em questões de cálculo/justificação, sobretudo `Física e Química A 33,33%` e `Economia A 40,0%`; `Filosofia 71,88%`), não diretamente comparável com os `85,71%` obtidos pela `v1.1` no Ollama com `max_tokens=1024`.

### 4.2 Modo `<think>` (Regra 2 — Diagnóstico Transparente)
- **`thinking_sanity` (`eval_adapter_gpu.py`, `n=2`, `temp=0,6`, `top_p=0,95`, `max_new_tokens=3072`):** **`2/2` (`100%`) fecharam `</think>`** (`1 778` e `1 343` tokens), **`2/2` respostas corretas** (`10h45` e `3 minutos`), **`0,0` pt-BR (`100%` pt-PT)**.
- **Avaliação alargada `eval_thinking_mode` (`16` itens, HF `transformers` `FastLanguageModel`, `rp=1,05`, `max_new_tokens=3072`):** `6/16` (`37,5%`) fecharam `</think>` dentro dos `3 072` tokens; **nas respostas fechadas, `5/6` (`83,3%`) corretas e `100,0%` pt-PT**.
- **Ressalva técnica (Regra 4):** a API `transformers.generate()` não suporta o parâmetro `presence_penalty=1,5` recomendado pela equipa Qwen para `Qwen3.5-9B` (usado nos `87,5%` da `v1.1` via Ollama/vLLM), levando 10 itens a divagarem em raciocínio sem fechar `</think>` no limite de `3 072` tokens. Deve ser revalidado com `presence_penalty=1,5` assim que a `v1.3` for exportada para GGUF/Ollama ou vLLM.

### 4.3 Comparação 100% Justa em `P3B3@1024` (`batch=1`, `BF16`, `rp=1.0`, `74` Conversas / `203` Turnos — Detetor `v0.2.0`)

Eliminado o enviesamento histórico do teto `320` tokens (que cortava `75%` dos turnos do Base e `53%` do AMALIA), os três modelos foram avaliados exatamente nas mesmas condições (`batch=1`, `BF16`, `rp=1.0`, `max_new_tokens=1024`, `--max-seq-length 8192`):

| Métrica `P3B3@1024` (`74` convs / `203` turnos) | `Qwen3.5-9B-Base-BF16` | **`CAMÕES-v1.3-BF16`** | `AMALIA-9B-0626-DPO-BF16` |
| :--- | ---: | ---: | ---: |
| **Fidelidade `core` (`v0.2.0`)** | `79,98%` (`197` hits) | **`94,69%`** (`31` hits, **`+14,71 pp`** vs Base) | `95,33%` (`36` hits) |
| **Fidelidade `held_out` (anti-Goodhart)** | `98,67%` (`12` hits) | **`98,57%`** (`7` hits) | `99,03%` (`7` hits — empate em hits!) |
| **Fidelidade `all_rules` (`core + held_out`)** | `79,03%` | **`93,56%`** (`+14,53 pp` vs Base) | `94,36%` |
| **Conversas `zero_drift`** | `33,78%` | **`75,68%`** (`+41,90 pp` vs Base) | `78,38%` |
| **Drift turnos tardios (`T4 / T5 / T6`)** | `0,145 / 0,149 / 0,000` | **`0,000 / 0,000 / 0,000`** *(Δ `-0,0134`)* | `0,100 / 0,155 / 0,000` *(Δ `+0,0084`)* |
| **Loops degenerados (`batch=1`, `rp=1.0`)** | `6/74` (`p22,p32,p47,p61,p70,p73`) | **`2/74` (`1/74` real: `p56`; `p59` estrut.)** | `7/74` (`3,5×` pior que `v1.3`) |
| **Taxa de truncagem (`@1024`)** | `26,11%` (`53/203`) | **`0,00%` (`0/203`)** | `0,49%` (`1/203`) |
| **Comprimento mediano / médio** | `3 277` ch (`520w`) / `460w` | **`509` ch (`83w`) / `101,5w`** | `1 571` ch (`243w`) / `252w` |
| **Distribuição (`<50w` / `50–150w` / `>250w`)** | `0,0%` / `7,4%` / `83,3%` | **`28,6%` / `58,1%` / `7,4%`** | `4,9%` / `14,8%` / `47,3%` |

- **Auditoria forense dos `2/74` alertas de loop na `v1.3`:**
  - `p56` T1 (`r8=0,377`, `max_tg=23`): único loop real de enumeração (`Peixe-porco ... Peixe-cobre ... Peixe-ferro`), que ainda assim terminou com frase de encerramento limpa (sem truncar); T2 teve `r8=0,000`.
  - `p59` T2 (`r8=0,160`, apenas `0,010` acima do limiar `0,15`, `max_tg=6`): **falso positivo leve do detetor de loops** — lista finita de 6 legumes para rechear que repete ingredientes comuns (`arroz, cebola, alho, tomate`) e encerra com `"Bom apetite!"`.
  - `p8` (antigo caso de poluição meta-linguística): **100% corrigido** — `0` comentários meta-linguísticos, `3` turnos naturais e diretos (`74w / 98w / 90w`).
- **Hits residuais da `v1.3` em `203` turnos (`31` `core` + `7` `held_out`):** apenas `31` ocorrências `core` no total (redução de **`-84%`** face aos `197` do Base e menos hits brutos que os `36` do `AMALIA-0626`), liderados por `lex_146` (`6`), `lex_028` (`3`) e `lex_003` (`3`); em `held_out`, `7` ocorrências (`ho_concordancia_genero`: `3`, `ho_chassi`: `2`, `ho_modo_preparo`: `1`, `ho_prorrogacao_desporto`: `1`) — empate exato com o AMALIA (`7` hits).

---

## 5. Regra 3 — Consenso de 3 Famílias de Juízes LLM (`P3B3@1024`) + Revisão Humana Cega

### 5.1 Juízes Independentes Locais (`CAMÕES-v1.3-BF16`, `P3B3@1024`, `74/74`)
- **Juiz 1 — Google Gemma 4 (`gemma4:e4b`, `74/74` válidos, `0` erros):** **`97,91%`** média (**novo recorde do projeto**, **`+0,95 pp`** vs `v1.1` `96,96%` e **`+1,96 pp`** vs `v1.0` `95,95%`; mediana **`100,0%`**, `94,59% >= 80`, `93,24% >= 90`, **`73/74 pt-PT`**, `1` `misto`, **`0 pt-BR`**).
- **Juiz 2 — IBM Granite 4.2 (`granite4.2:8b`, `65/74` válidos, `9` erros de parse JSON):** **`93,06%`** média (**novo recorde do projeto**, **`+0,43 pp`** vs `v1.1` `92,63%` e **`+0,05 pp`** vs `v1.0` `93,01%`; mediana **`100,0%`**, `83,08% >= 80`, `80,00% >= 90`, **`62/65 pt-PT`**, `1` `misto`, `2` `pt-BR`).

### 5.2 Avaliação Calibrada Individual (`TypeSafe Jev jev-1.14.0`, `P3B3@1024`, `74/74`)

| Modelo (`P3B3@1024`, BF16) | Autenticidade pt-PT | Naturalidade (`is_natural_pt_pt`) | Utilidade | Variedade | Mediana |
| :--- | ---: | ---: | ---: | :---: | ---: |
| **`CAMÕES-v1.3-BF16`** | **`82,92%` (#1)** | **`0,7170` (#1)** | `69,99%` (#2) | `73/74 pt-PT`, `1` misto, `0` pt-BR | **`509` ch (`83w`)** |
| `Qwen3.5-9B-Base-BF16` | `81,23%` (#2) | `0,6707` (#2) | **`73,47%` (#1)** | `74/74 pt-PT` | `3 277` ch (`520w`) |
| `AMALIA-9B-0626-DPO-BF16` | `76,92%` (#3) | `0,6620` (#3) | `64,31%` (#3) | `74/74 pt-PT` | `1 571` ch (`243w`) |

### 5.3 Torneio A/B Cego Sem Viés de Posição — Protocolo `Jev v2` em `P3B3@1024` (`n=74`, ambas as ordens)

| Confronto A/B (`v2`, `P3B3@1024`, `n=74`) | `pt_pt_winner` (W–L–T) | `helpfulness_winner` (W–L–T) | `overall_winner` (W–L–T) | Consist. (`pt_pt` / `help` / `overall`) |
| :--- | :---: | :---: | :---: | :---: |
| **`CAMÕES-v1.3` vs `AMALIA-0626`** | **47–17–10** (**`63,51%`** vs `22,97%`; `77,0%` não-derrota) | **42–30–2** (**`56,76%`** vs `40,54%`) | **36–31–7** (**`48,65%`** vs `41,89%`; `58,1%` não-derrota) | `62,2%` / **`90,5%`** / `82,4%` |
| **`CAMÕES-v1.3` vs `Qwen3.5-9B Base`** | 29–36–9 (`39,19%` vs `48,65%`; `51,4%` não-derrota; `p=0,434 vs 0,447`) | **39–30–5** (**`52,70%`** vs `40,54%`; `59,5%` não-derrota) | 30–37–7 (`40,54%` vs `50,00%`; `50,0%` não-derrota) | `48,7%` / **`82,4%`** / `74,3%` |
| `Qwen3.5-9B Base` vs `AMALIA-0626` | 55–15–4 (`74,32%` vs `20,27%`) | 41–29–4 (`55,41%` vs `39,19%`) | 50–22–2 (`67,57%` vs `29,73%`) | `62,2%` / `86,5%` / `85,1%` |

- **Leitura honesta do A/B `v2` sem truncagens (`@1024`):**
  1. Contra **`AMALIA-9B-0626-DPO`**, **`CAMÕES-v1.3-BF16` vence em todas as 3 dimensões** (`pt_pt` `63,5% vs 23,0%`, `helpfulness` `56,8% vs 40,5%` com `90,5%` consistência, `overall` `48,7% vs 41,9%`), mesmo sendo `3×` mais conciso e já sem a penalização artificial de truncagens do teto `320`.
  2. Contra **`Qwen3.5-9B Base`**, **`CAMÕES-v1.3-BF16` vence em `helpfulness` (`52,7% vs 40,5%`, `82,4%` consistência)** mesmo sendo **`6,4×` mais conciso** (`83w` vs `520w`) e termina `#1` em autenticidade e naturalidade na avaliação individual do próprio `Jev`. No confronto A/B de `pt_pt` e `overall`, a consistência de posição em `pt_pt` caiu para `48,65%` (quase aleatória, `p=0,434 vs 0,447`), refletindo o trade-off clássico entre respostas diretas de `83w` (`v1.3`) e respostas enciclopédicas de `520w` (`Base`, apesar de `197` hits pt-BR e `26%` truncagem).

### 5.4 Auditoria A/B Cega Independente por Juiz de Fronteira (`50` Pares `P3B3@1024`) — **BLOQUEIO PRÉ-PUBLICAÇÃO (`NO-GO`)**

> **Regra 3 e Regra 4 em ação:** antes de avançar para o Hugging Face Hub, os `50` pares baralhados de `results/human_review_v13_ab/blind_ab_conversations.md` (`25` vs `Qwen3.5-9B-Base@1024` + `25` vs `AMALIA-9B-0626-DPO@1024`) foram avaliados **100% cegamente** por um juiz LLM de fronteira independente (veredictos selados antes da leitura de `answer_key.json`, sem viés de posição: `24 A` vs `26 B` em *Overall*). O relatório forense completo está em **[PHASE3_V13_BLIND_AUDIT.md](PHASE3_V13_BLIND_AUDIT.md)**.

| Duelo Cego (`P3B3@1024`, `n=25` cada) | Vitória **pt-PT** (`CAMÕES-v1.3`) | Vitória **Overall** (`CAMÕES-v1.3`) | Veredito |
| :--- | :---: | :---: | :--- |
| **`CAMÕES-v1.3-BF16` vs `Qwen3.5-9B-Base-BF16`** | **18W – 1T – 6L (`74,0%`)** | **17W – 0T – 8L (`68,0%`)** | Vitória clara sobre o Base |
| **`CAMÕES-v1.3-BF16` vs `AMALIA-9B-0626-DPO-BF16`** | **7W – 2T – 16L (`32,0%`)** | **11W – 0T – 14L (`44,0%`)** | **Derrota em pt-PT; ligeira derrota global (`NO-GO`)** |

**Causa raiz diagnosticada (invisível ao detetor por regras e aos juízes `Gemma 4` / `Granite 4.2` / `Jev`):**
- O DPO+RPO da `v1.3` (`2,0` épocas, `lr=1.8e-5`, `beta=0,10`) atingiu uma margem extrema de **`+4,256`** (quase `4×` a margem `+1,12` da `v1.1`), provocando **distorção lexical (*DPO KL over-optimization*)**:
  1. **Neologismos / alucinações léxicas** ausentes na `v1.1` e na `v1.2b-SFT`: `lavar-lo-dipos` e `geladoura` (`p11`), `o seio de segurança` (`p32`), `carris-ferrados` (`p34`), `Gado Vacalho` 7× e `azenha` = talho (`p22`), `Zoukorna` (`p10`), `balneário` na autoestrada (`p71`), `capelão` = exaustor (`p66`), `bigorna` = DUA (`p47`).
  2. **Erros sistemáticos de género:** `as morangos`, `os framboesas`, `as mirtilos`, `as figos` (`p70`), `O Decolagem` / `o Aterragem` (`p9`), `o poncha` / `o sangria` / `o linguiça` (`p21`), `a rosmaninho` / `a buxo` (`p69`).
  3. **Fugas multilingues:** `improves`, `as spores`, `volva`, `abrandando as janelas` (`p12`), `fragrance-free` (`p46`), `toallas` (`p2`), `Chou-fleur` (`p59`).
  4. **Explosão de ortografia pré-AO90 (`26×` vs Base e `10×` vs `v1.1`):** **`78` ocorrências** (`objectos`, `directamente`, `actuar`, `electrónicos`, …) em **`32/74` conversas** (vs **`0/74`** no AMALIA, `3` no Base, `8` na `v1.1`, e apenas `4` hits no dataset DPO `v1.3`).

### 5.5 Revisão Humana Cega (Obrigatória Antes de Publicar no Hugging Face Hub — Regra 3)
- **Estado:** **Release `v1.3` RETIDA (`NO-GO` HF Hub)** na sequência da auditoria cega acima; o pacote A/B permanece disponível para validação humana independente e calibração da `v1.4` (nenhum peso foi enviado para o Hugging Face Hub).
- **Pacote A/B Cego pronto a abrir no browser:** `results/human_review_v13_ab/blind_ab_review.html` (`50` pares baralhados: `25` vs `Qwen3.5-9B Base@1024` + `25` vs `AMALIA-9B-0626-DPO@1024`, chave selada em `results/human_review_v13_ab/answer_key.json`).
- **Pacote Individual completo (`74` conversas):** `results/human_review_v13/conversations_to_read.md` + `review_sheet.csv`.
- **Comando para apurar pontuação após leitura humana:**
  ```bash
  python3 scripts/score_blind_ab_human_review.py \
    --sheet results/human_review_v13_ab/human_ab_sheet.csv \
    --answer-key results/human_review_v13_ab/answer_key.json
  ```

---

## 6. Veredito e Próximos Passos

1. **Veredito final (`NO-GO` para publicação pública no HF Hub — avanço científico claro para `v1.4`):**
   - **O que a `v1.3` resolveu de forma definitiva:** quebrou a barreira dos loops e truncagens (`0,00%` truncagem, `1/74` loop real vs `6/74` Base e `7/74` AMALIA), calibrou a concisão (`83w` mediana), preservou integralmente a Regra 2 (`tool_calling_pt 100%`, `math_500_pt 86,67%`, `pt_exams 77,50%`, `cultura_viva 60,83%`, `pt_c 72,86%`) e venceu claramente o `Qwen3.5-9B Base` na auditoria cega (`74,0%` pt-PT / `68,0%` Overall).
   - **Porque foi retida antes do HF Hub:** a auditoria cega em [PHASE3_V13_BLIND_AUDIT.md](PHASE3_V13_BLIND_AUDIT.md) demonstrou *DPO over-optimization* (`2,0` épocas, margem `+4,256`), gerando neologismos (`lavar-lo-dipos`, `geladoura`, `seio de segurança`), erros de género (`as morangos`) e explosão pré-AO90 (`78` hits em `32/74` conversas vs `0` no AMALIA), fazendo a `v1.3` perder `7–16` (`32,0%`) em pt-PT contra o AMALIA sob escrutínio fino.
2. **Próximos passos para `CAMÕES-v1.4-BF16`:**
   1. Inspecionar nos `8` prompts sentinela (`p11, p12, p22, p34, p46, p66, p70, p71`) o checkpoint `CAMÕES-v1.3-SFT` puro e um DPO mais contido (`1,0–1,25` épocas, `lr=1.0e-5`, `beta=0,15–0,20`, `rpo_alpha=0,20–0,30`, margem alvo **`+1,0 a +1,8`**).
   2. Acrescentar métrica automática de regressão pré-AO90 e sonda de integridade lexical ao Gate Pós-DPO (`eval_adapter_gpu.py`) antes de voltar a aprovar exportação HF/GGUF (`scripts/export_release_hf.py`).
   3. Validar a `v1.4` com auditoria cega de fronteira + revisão humana nativa (Regra 3) e revalidar `<think>`/`iave_clean` (`@1024`) com `presence_penalty=1.5` no Ollama/vLLM.
