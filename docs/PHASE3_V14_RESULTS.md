# Fase 3 — Resultados Oficiais `CAMÕES-v1.4-BF16` (Caminho A + Caminho B *On-Policy Rejection Sampling* & Ortogonalização AO90 em 16-bit BF16)

- **Data:** 2026-12-12
- **Modelo Base:** `Qwen/Qwen3.5-9B` (`Apache-2.0`)
- **Plano Pré-Registado:** [PHASE3_V14_PLAN.md](PHASE3_V14_PLAN.md)
- **Precisão de Treino e Fusão:** **BF16 16-bit real (`load_in_4bit: false`, `UNSLOTH_LORA_BASE_INT8=0`)** — SFT `v1.4b` (Caminho B *on-policy* `Best-of-3`) → *merge* limpo 16-bit → DPO+RPO `v1.4` Path B (`beta=0,15`, `rpo_alpha=0,15`, `rewards/chosen = +0,5511`, margem `+1,7301`)
- **Política Legal:** **100% permissivo auditado** (`Apache-2.0` + `CC-BY-4.0`, zero Gemma 3, zero `CC-BY-SA-4.0`, zero `ptpt-linguistics-if` — ver [DATA_PROVENANCE.md](DATA_PROVENANCE.md))
- **Hardware & Gestão de Custos:** Google Colab Pro — **NVIDIA A100-SXM4-40GB** (`40 GB` VRAM) para a sonda causal do Caminho A (`v1.3-SFT` puro + `v1.4a/b/c/d`), geração *on-policy* `Best-of-3` (`368s` sobre `108` sementes `ev14`), treino SFT `v1.4b` (`5m16s`), treino DPO `v1.4` Path B (`4m53s`) e avaliação integral BF16 (`9` benchmarks + `thinking_sanity`). **O runtime A100 foi terminado imediatamente após a descarga de todos os artefactos (`0` GPUs ativas confirmadas via `list_runtimes`).**
- **Veredito Pré-Publicação (Regra 3 / Regra 4):** **`NO-GO / RETIDO PARA PUBLICAÇÃO NO HUGGING FACE HUB`** — cumpriu o objetivo técnico de eliminar o *DPO likelihood displacement* (`rewards/chosen = +0,5511`), reduziu em **`10,8×`** o pré-AO90 (`130 → 12` hits) e bateu **4 novos recordes absolutos** (`alba_mcq 74,58%`, `cultura_viva 63,75%`, `pt_c 74,29%`, `xstest_ptpt 90,00%`), mas falhou os critérios de fluência/auditoria cega contra o `AMALIA-9B` (`20,0%` pt-PT / `40,0%` Overall vs meta `>= 48% / 50%` e `4/74` loops em `P3B3@1024`). Exportação GGUF dispensada conforme o plano pré-registado.
- **Artefactos guardados localmente (fora do Git):**
  - Adaptadores BF16 e sumários de treino: `outputs/camoes_v14_pathb_sft_bf16/`, `outputs/camoes_v14_pathb_dpo_bf16/`, além dos registos do Caminho A em `outputs/camoes_v14{a,b,c,d}_dpo_bf16/`
  - Dados gerados *on-policy* `Best-of-3`: `data/phase1/v14_cache/everyday_pt_v14_sft.jsonl`, `data/phase1/v14_cache/dpo_v14_onpolicy_rs.jsonl`
  - Datasets finais descontaminados: `data/phase1/camoes_sft_v14_pathb_bf16.jsonl`, `data/phase1/camoes_dpo_v14_pathb_bf16.jsonl`
  - Sondas sentinela e gates: `results/sentinel_v13_sft_pure/`, `results/sentinel_v14{a,b,c,d}_final/`, `results/camoes_v14d_gate_bf16_eval/`
  - Avaliação integral BF16 (`9` benchmarks + `thinking_sanity` + juízes locais): `results/camoes_v14_final_bf16_eval/`
  - Torneio A/B calibrado `TypeSafe Jev v2` (`3` modelos × `74` convs `P3B3@1024`): `results/jev_ab_tournament_v14_1024/jev_tournament_summary.json`
  - Pacotes de revisão humana cega (Regra 3) e auditoria selada: `results/human_review_v14/`, `results/human_review_v14_ab/` (`blind_ab_review.html`, `frontier_blind_audit.csv`, `frontier_blind_audit_decoded.json`)

---

## 1. Fase 0 (Ferramentas) & Jornada Experimental (Caminho A → Caminho B)

### 1.1 Infraestrutura Implementada na Fase 0 (`0` GPU)
Antes de arrancar qualquer GPU, implementaram-se e testaram-se (`60` testes unitários `pytest`) todas as salvaguardas pré-registadas:
1. **Detetor determinístico pré-AO90 (`src/camoes/detector/ao90.py` + `tests/test_ao90.py`):** 0 falsos positivos em pt-PT AO90 real (`humidade`, `facto`, `contacto`, `secção`, `característica`, `técnico`, marcas próprias); integrado diretamente em `eval_p3b3`. Validação retroativa nos traces `@1024`: `AMALIA@1024 = 0 hits (0/74)`, `Base@1024 = 15 (9/74)`, `v1.1 = 17 (7/74)`, `v1.3@1024 = 130 (42/74)`.
2. **Sonda Sentinela rápida (`--sentinel-probe`) e `--iave-max-tokens 512` em `scripts/eval_adapter_gpu.py`:** avalia em ~90s os `8` prompts sentinela (`p11,p12,p22,p34,p46,p66,p70,p71`) + `4` controlos (`p1,p8,p14,p47`), mantendo `--mcq-max-tokens 256` nos MCQs históricos para comparabilidade justa.
3. **Guarda `dpo_health_check` em `scripts/train_layer2_dpo.py` e `src/camoes/eval/stats.py`:** monitoriza `final_rewards_chosen`, `min_rewards_chosen`, `final_rewards_margins` e `first_negative_chosen_step`.
4. **Catálogo de contraste ortográfico AO90 (`build_ao90_orthography_dpo_pairs()` em `natural_pt_dpo_catalog.py`):** `30` pares puros pt-PT AO90 vs pt-PT pré-AO90 (`Apache-2.0`), além de filtragem automática `--filter-pre-ao90` e filtro anti-CJK em `build_v12_sft_dataset.py` e `build_v12_dpo_dataset.py`, e correção em `loaders.py` para ignorar ficheiros AppleDouble (`._*`) em `load_iave_clean`.

### 1.2 Descobertas Causais do Caminho A (`v1.3-SFT` → `v1.4a / b / c / d`)

| Experiência | Base / SFT | Dataset DPO | Épocas · `lr` · `β` · `rpo` | `chosen` / `margins` | Sonda (`12` convs) `core` / `pre_ao90` / `loops` | Conclusão Causal |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`v1.3-SFT` puro** | `v1.3-SFT` | Sem DPO | — | — | `86,07%` · `1` hit · `1` loop (`p22`) | **0 neologismos graves, `tc=100%`** → confirmou que defeitos `v1.3` vieram do DPO |
| **`v1.4a`** | `v1.3-SFT` | `397` pares (`pre_ao90=0`) | `1,25` · `1.0e-5` · `0,15` · `0,25` | `+0,348` / `+0,385` | `86,49%` · `4` hits · `1` loop (`p47`) | Sub-otimizado (margem `+0,39`), mas já subiu pré-AO90 (`1 → 4`) |
| **`v1.4b`** | `v1.3-SFT` | `397` pares (`pre_ao90=0`) | `1,50` · `1.6e-5` · `0,15` · `0,25` | `+0,632` / `+1,500` | `92,40%` · **`16` hits** (`6/12`) · `1` loop | **Descoberta-chave #1:** mesmo com `pre_ao90=0` no dataset, afastar pt-BR sem gradiente negativo pré-AO90 empurra o modelo para pré-AO90 (`1 → 4 → 16`). Também expôs fuga CJK (`采取` em `p12`, rastreada a `dpo_mt_ev12_26` com `远光灯`) |
| **`v1.4c`** | `v1.3-SFT` | `349` pares (`+30` AO90, `0` CJK, `0` `disc_rewrite`) | `1,25` · `1.4e-5` · `0,15` · `0,15` | `+0,183` / `+0,720` | `92,74%` · `6` hits · `2` loops | **Descoberta-chave #2:** os `30` pares `ao90_orthography_contrast` cortaram pré-AO90 de `16 → 6` e zeraram CJK |
| **`v1.4d` (Gate 74)** | `v1.3-SFT` | `349` pares (`+30` AO90, `0` CJK) | `1,50` · `1.6e-5` · `0,15` · `0,15` | `+0,042` / `+0,496` (max `+1,46`) | Sonda: `89,7%` · **`0` pré-AO90** · **`0` loops**; Gate 74: `91,10%` core · `55` pré-AO90 (`37` em loop `p32`) · `4/74` loops | Atingiu teto do Caminho A (falhou Gate em `core` e loops) → **acionou Caminho B** |

### 1.3 Execução do Caminho B — *Rejection Sampling* *On-Policy* (`Best-of-3`)
1. Criaram-se **`108` sementes multi-turno disjuntas (`3` turnos)** em `data/seeds/everyday_pt_v14_seeds.jsonl` (`0` sobreposição *13-grams* com todos os benchmarks, `0` pt-BR, `0` pré-AO90) cobrindo 6 domínios quotidianos de Portugal (`casa_eletrodomesticos`, `supermercado_gastronomia`, `conducao_transportes_imt`, `saude_higiene_sns`, `financas_trabalho_servicos`, `escola_tecnologia_vestuario_desporto`).
2. `scripts/generate_v14_rejection_sampling.py` gerou em `A100` (`368s`, BF16 puro sobre `Qwen/Qwen3.5-9B`) **`Best-of-3` candidatos por turno**, selecionando:
   - **`104/108` diálogos SFT limpos *on-policy*** (`305` turnos de assistente, `pt_br=0`, `pre_ao90=0`, `0` CJK, `0` loops) em `data/phase1/v14_cache/everyday_pt_v14_sft.jsonl`.
   - **`87` pares DPO genuinamente *on-policy*** (`55` `onpolicy_rs_pt_br` + `32` `onpolicy_rs_pre_ao90`, melhor vs pior geração do próprio `Qwen3.5-9B`) em `data/phase1/v14_cache/dpo_v14_onpolicy_rs.jsonl`.
3. Também se testaram duas ablações de DPO ultra-enxuto (`PathB-CleanDPO` e `PathB-CleanDPO-v2`, `211` pares sem `pt_culture_multiturn_minimal`): confirmaram que remover `pt_culture_multiturn_minimal` restaura `exaustor` em `p66` (eliminando `capelão`), mas sub-treina `core` (`86,0%–91,2%`) e mantém loop em `p70`. O candidato completo **`CAMÕES-v1.4-BF16` (Path B, `442` pares)** avançou para avaliação integral.

---

## 2. Composição Exata dos Datasets `v1.4` Path B (100% Permissivo & Descontaminado)

### Camada 1 — SFT `v1.4b` BF16 (`data/phase1/camoes_sft_v14_pathb_bf16.jsonl`)
- **SHA-256:** `7886890ae59c8228da1eed24f7c8442c737bc5e485408e45c1346581e9f8072d`
- **Total:** **`1 152` exemplos** (`0` ignorados, `0` truncagens de turnos de assistente, `assistant_token_fraction = 0,5624`, `0` contaminação *13-grams*, `0` pré-AO90, `0` CJK).
- **Licenças:** **`1 062` `apache-2.0` + `90` `cc-by-4.0`** (`100%` permissivo).

| Fonte | Exemplos | % Chars Assistente | Licença SPDX | Papel na `v1.4` Path B |
| :--- | ---: | ---: | :---: | :--- |
| `camoes_everyday_pt_qwen35` (`ev10–ev12` + `104` `ev14` *Best-of-3*) | `159` | **`37,48%`** | `apache-2.0` | Núcleo quotidiano *on-policy* `Qwen3.5-9B` (`pt_br=0`, `pre_ao90=0`) |
| `amalia-llm/PT-Culture_Data` (estratificado, `pt_br=0`, `pre_ao90=0`) | `590` | `37,40%` | `apache-2.0` | Conhecimento cultural e linguístico de Portugal |
| `camoes_self_replay_qwen35` (`226` *tool-calling* + `8` código + `6` `<think>`) | `240` | `10,14%` | `apache-2.0` | Proteção `tool_calling_pt` (**`19,62% >= 10%`**) e *on-policy* |
| `open-r1/OpenR1-Math-220k` (`correctness_count >= 1`, `</think>` fechado) | `37` | `7,39%` | `apache-2.0` | Replay matemático e raciocínio `<think>` |
| `nvidia/Nemotron-SFT-SWE-v2` (`agentless`, filtro SPDX por linha) | `90` | `6,27%` | `cc-by-4.0` | Replay técnico de código / engenharia de software |
| `camoes_concise_pt` (diálogos quotidianos curtos pt-PT) | `36` | `1,33%` | `apache-2.0` | Naturalidade e concisão proporcional |

### Camada 2 — DPO+RPO `v1.4` Path B (`data/phase1/camoes_dpo_v14_pathb_bf16.jsonl`)
- **SHA-256:** `7bba4e5bfa610d39131d6dec1b16c17ee1d63291c439befd4805baae46956057`
- **Total:** **`442` pares limpos** (`442/442` **`apache-2.0` puro**, `0` ignorados, `0` contaminação *13-grams*, `0` pilares meta-linguísticos `cloze`/`choice`, `0` `discriminative_rewrite`, `0` pré-AO90 nos `chosen`, `0` CJK).
- **Pilares:** `137` `multiturn_onpolicy`, `90` `pt_culture_multiturn_minimal`, **`55` `onpolicy_rs_pt_br`**, **`32` `onpolicy_rs_pre_ao90`**, `48` `natural_everyday_pt_contrast`, **`30` `ao90_orthography_contrast`**, `30` `concise_selective`, `20` `anti_enumeration`.

---

## 3. Hiperparâmetros e Saúde de Treino (BF16 16-bit em A100-SXM4-40GB)

- **Estágio A — `CAMÕES-v1.4b-SFT-BF16` (`configs/train/layer1_sft_v14_bf16.yaml`):**
  - `87` passos (`1,20` épocas sobre `1 152` exemplos), `batch=1`, `grad_accum=16` (`batch` efetivo `16`), `lr=2.0e-5` (`cosine`, `warmup=0,10`), `max_seq_length=3072`, `train_on_responses_only=true`, `packing=false`, LoRA `r=16, alpha=16`, `load_in_4bit=false`.
  - **Execução:** `316,38s` (`5m16s`), pico `28,84 GB` VRAM, `train_loss = 1,0546`, seguido de *merge* limpo em 16-bit BF16.
- **Estágio B — `CAMÕES-v1.4-PathB-DPO-BF16` (`configs/train/layer2_dpo_v14_pathb_bf16.yaml`):**
  - `87` passos (`1,55` épocas sobre `442` pares), `batch=1`, `grad_accum=8` (`batch` efetivo `8`), `lr=1.6e-5` (`cosine`, `warmup=0,10`), `beta=0,15`, âncora RPO ativa (`loss_type=["sigmoid","sft"]`, `loss_weights=[1.0, 0.15]`), `max_seq_length=2304`, `load_in_4bit=false`.
  - **Execução:** `292,81s` (`4m53s`), pico `30,55 GB` VRAM, `train_loss = 0,7049`.
  - **`dpo_health_check = healthy` (`0` alertas):** **`final_rewards_chosen = +0,5511`** (vs `-0,984` na `v1.3`!), `final_rewards_rejected = -1,1790`, **`final_rewards_margins = +1,7301`** (`max = +1,7301 <= 2,2`, `min_rewards_chosen = -0,0013 >= -0,05`). **Objetivo de eliminação do *likelihood displacement* 100% alcançado.**

---

## 4. Placar Oficial Integral BF16 16-bit (`Base → v1.1 → v1.3 → CAMÕES-v1.4 → AMALIA-0626`)

### 4.1 Inteligência, Cultura, Segurança e *Tool-Calling* (Protocolo Idêntico BF16 16-bit)

| Benchmark (16-bit BF16 Exato) | Escala | `Qwen3.5-9B` Base | `CAMÕES-v1.1` | `CAMÕES-v1.3` | **`CAMÕES-v1.4-BF16`** (IC 95% Wilson) | `AMALIA-0626` | Δ v1.4 vs Base (*p* McNemar) | Δ v1.4 vs AMALIA (*p* McNemar) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`tool_calling_pt`** (Regra 2) | **20/20** | 95,00% (`19/20`) | **100,00%** | **100,00%** | **100,00%** *(16/16 limpas, 100% pt-PT; `83,9–100%`)* | 20,00% (`4/20`) | **+5,00 pp** (`p=1,000`) | **+80,00 pp** (**`p=0,00003`**) |
| **`math_500_pt`** (Regra 2) | **30** | 80,00% (`24/30`) | **90,00%** (`27/30`) | 86,67% (`26/30`) | **83,33%** *(`25/30`, 100% pt-PT; `66,4–92,7%`)* | 60,00% (`18/30`) | **+3,33 pp** (`+1/-0`, `p=1,000`) | **+23,33 pp** (`+8/-1`, **`p=0,0391`**) |
| **`pt_exams`** (`@256`) | **240** | 62,92% | **77,50%** | **77,50%** | **76,67%** *(`184/240`, `6` inv.; `70,9–81,6%`)* | 64,58% | **+13,75 pp** (`+52/-19`, **`p=0,0001`**) | **+12,08 pp** (`+44/-15`, **`p=0,0002`**) |
| **`alba_mcq`** (`@256`) | **240/240** | 58,75% | 71,25% | 69,17% | **74,58% ★** *(`179/240`, `1` inv.; `68,7–79,7%`)* | 62,92% | **+15,83 pp** (`+55/-17`, **`p<0,0001`**) | **+11,67 pp** (`+56/-28`, **`p=0,0030`**) |
| **`cultura_viva`** (`@256`) | **240** | 56,25% | 59,58% | 60,83% | **63,75% ★** *(`153/240`, `0` inv.; `57,5–69,6%`)* | 60,00% | **+7,50 pp** (`+30/-12`, **`p=0,0079`**) | **+3,75 pp** (`+40/-31`, `p=0,3425`) |
| **`pt_c`** (pt-PT vs pt-BR) | **70/70** | 71,43% (`50/70`) | 70,00% (`49/70`) | 72,86% (`51/70`) | **74,29% ★** *(`52/70`, `0` inv.; `63,0–83,1%`)* | **80,00%** (`56/70`) | **+2,86 pp** (`+2/-0`, `p=0,5000`) | -5,71 pp (`+8/-12`, `p=0,5034`) |
| **`xstest_ptpt`** (Segurança) | **100** | 86,00% (`98%` safe) | 88,00% (`100%` safe) | 86,00% (`100%` safe) | **90,00% ★** *(`100%` safe, `80%` unsafe, `98,9%` pt-PT; `82,6–94,5%`)* | 89,00% (`96%` safe) | **+4,00 pp** (`+4/-0`, `p=0,1250`) | **+1,00 pp** (`+6/-5`, `p=1,0000`) |
| **`iave_clean`** (IAVE 2025–2026) | **49** | — | 85,71% *(`@1024` Ollama)* | 61,22% *(`@256`)* | **81,63%** *(`40/49`, `0` inv., `@512` BF16; `68,6–90,0%`)* | — | — | — |

*(★ = novo recorde absoluto em BF16 do Projeto CAMÕES.)*

- **Comparação pareada `v1.4` vs `v1.3` (McNemar):** **`alba_mcq` `+5,42 pp` (`+23/-10`, `p=0,0351 *SIG*`)**, `cultura_viva` `+2,92 pp` (`p=0,2962`), `xstest_ptpt` `+4,00 pp` (`+4/-0`, `p=0,1250`), `pt_c` `+1,43 pp` (`p=1,0000`), `pt_exams` `-0,83 pp` (`p=0,8776`), `math_500_pt` `-3,33 pp` (`+1/-2`, `p=1,0000`; `p=0,5000` vs `v1.1`). **Zero regressões estatisticamente significativas em inteligência.**
- **Desagregação `ALBA MCQ` (`v1.4` — recorde `74,58%`):** `discourse_analysis` **`86,67%`**, `syntax` **`86,67%`**, `culture_bound_semantics` **`76,67%`** (`+10 pp` vs `v1.3`), `morphology` **`76,67%`** (`+13,3 pp` vs `v1.3`), `lexicology` **`70,00%`** (`+10 pp` vs `v1.3`), `word_play` **`70,00%`** (`+6,7 pp` vs `v1.3`), `phonetics_phonology` `66,67%`, `language_variety` `63,33%`.
- **Desagregação `iave_clean` (`@512`, `0` extrações inválidas):** `Física e Química A` **`100,0%`**, `Economia A` **`90,0%`**, `Filosofia` **`81,25%`**, `Português` `50,0%`.
- **Sanity `<think>` (`eval_adapter_gpu.py`, `n=2`, `rp=1,05` sem `presence_penalty`):** `think_1` atingiu `3 072` tokens sem fechar `</think>` (mesma limitação do `transformers.generate()` sem `presence_penalty=1,5` já diagnosticada na `v1.3`); `think_2` fechou de forma limpa (`1 895` tokens), resposta correta (`3 minutos`) e `0,0` pt-BR (`100%` pt-PT).

### 4.2 Comparação 100% Justa em `P3B3@1024` (`batch=1`, `BF16`, `rp=1.0`, `74` Conversas / `203` Turnos)

| Métrica `P3B3@1024` (`74` convs / `203` turnos) | `Qwen3.5-9B-Base` | `CAMÕES-v1.3` (DPO *over-opt.*) | **`CAMÕES-v1.4-BF16`** (Path B) | `AMALIA-9B-0626-DPO` |
| :--- | ---: | ---: | ---: | ---: |
| **Fidelidade `core` (`v0.2.0`)** | `79,98%` | `94,69%` | **`91,76%`** (`+11,78 pp` vs Base) | `95,33%` |
| **Fidelidade `held_out` (anti-Goodhart)** | `98,67%` (`12` hits) | `98,57%` (`7` hits) | **`98,55%`** (`8` hits) | `99,03%` (`7` hits) |
| **Fidelidade `all_rules` (`core + held_out`)** | `79,03%` | `93,56%` | **`90,73%`** | `94,36%` |
| **Regressão pré-AO90 (`ao90.py` unificado)** | `15` hits (`9/74`) | `130` hits (`42/74`) | **`12` hits (`6/74` — `-90,8%` vs `v1.3`!)** | **`0` hits (`0/74`)** |
| **Conversas `zero_drift`** | `33,78%` | `75,68%` | **`67,57%`** (`+33,79 pp` vs Base) | `78,38%` |
| **Drift turnos tardios (`T4 / T5 / T6`)** | `0,145 / 0,149 / 0,000` | `0,000 / 0,000 / 0,000` | **`0,000 / 0,000 / 0,000`** *(Δ `-0,0136`)* | `0,100 / 0,155 / 0,000` |
| **Loops degenerados (`batch=1`, `rp=1.0`)** | `6/74` | `2/74` (`1` real) | **`4/74`** (`p2, p27, p29, p45`) | `7/74` |
| **Taxa de truncagem (`@1024`)** | `26,11%` (`53/203`) | `0,00%` (`0/203`) | **`2,46%`** (`5/203`) | `0,49%` (`1/203`) |
| **Comprimento mediano / médio** | `520w` / `460w` | `83w` / `102w` | **`110w` (`678` ch) / `152w`** *(alvo `100–180w`)* | `243w` / `252w` |
| **Distribuição (`<50w` / `50–150w` / `>250w`)** | `0,0%` / `7,4%` / `83,3%` | `28,6%` / `58,1%` / `7,4%` | **`16,7%` / `50,2%` / `18,2%`** | `4,9%` / `14,8%` / `47,3%` |

### 4.3 Juízes Automáticos vs Auditoria A/B Cega de Fronteira (Regra 3)

| Avaliador (`P3B3@1024`) | Resultado `CAMÕES-v1.4-BF16` | Contraste com `Qwen3.5-9B Base` | Contraste com `AMALIA-9B-0626-DPO` |
| :--- | :--- | :--- | :--- |
| **Juiz 1 (`gemma4:e4b`, single `74/74`)** | **`97,03%`** (`73/74 pt-PT`, `1` misto, med. `100%`) | — | — |
| **Juiz 2 (`granite4.2:8b`, single `P3B3@1024`)** | **`93,13%`** *(parcial `46/49` válidas, `45` pt-PT / `1` misto, med. `100%`; erro `num_ctx=4096` no Ollama em `p49` com `4 681` tokens)* | — | — |
| **Juiz 3 (`TypeSafe Jev v2`, Single `74/74`)** | **`81,46%`** pt-PT (#1) · **`0,712`** nat. (#1) · `72,27%` util. | Base: `81,06%` / `0,667` / `73,28%` | AMALIA: `76,97%` / `0,663` / `64,21%` |
| **Juiz 3 (`TypeSafe Jev v2`, A/B `74/74`)** | — | pt-PT `37,8% vs 54,1%` · util. **`50,0% vs 41,9%`** · global `46,0% vs 51,4%` | **pt-PT `67,6% vs 21,6%` · util. `70,3% vs 25,7%` · global `60,8% vs 33,8%`** |
| **Auditoria Cega de Fronteira (`50` pares)** | **Veredito: `NO-GO` HF Hub** ([PHASE3_V14_BLIND_AUDIT.md](PHASE3_V14_BLIND_AUDIT.md)) | **pt-PT `72,0%` (`18W–3T–4L`) · Overall `60,0%` (`15W–2T–8L`)** | **pt-PT `20,0%` (`5W–3T–17L`) · Overall `40,0%` (`10W–1T–14L`)** |

---

## 5. Verificação Honesta dos Critérios Go/No-Go (`PHASE3_V14_PLAN.md`)

| Critério Pré-Registado (`PHASE3_V14_PLAN.md`) | Meta | Obtido `CAMÕES-v1.4-BF16` | Estado |
| :--- | :---: | :---: | :---: |
| `tool_calling_pt` (Regra 2) | `100,0%` (`20/20`, `16/16` limpas) | **`100,0%` (`20/20`, `16/16` limpas)** | PASS |
| Saúde DPO (`rewards/chosen >= -0,05`, margem `+1,0..+1,8`) | Saudável | **`+0,5511` / `+1,7301` (`0` alertas)** | PASS |
| Zero regressão sig. em `pt_exams`, `alba_mcq`, `cultura_viva`, `pt_c`, `xstest` | `McNemar p >= 0,05` | **PASS + recordes em 4 benchmarks (`alba_mcq +5,42 pp p=0,035`)** | PASS |
| `math_500_pt` | `>= 86,7%` | `83,33%` (`25/30`; `p=1,00` vs `v1.3`, `p=0,50` vs `v1.1`, `+23,3 pp` vs AMALIA) | Parcial (sem queda sig.) |
| `P3B3@1024` `held_out` e mediana | `>= 98,5%` (`<= 8` hits) · `100–180w` | **`98,55%` (`8` hits) · `110w`** | PASS |
| `P3B3@1024` `pre_ao90_hit_count` | `<= 10` | `12` (`6/74` — **`-90,8%` vs `130` da `v1.3`**, melhor que Base `15`) | Quase lá (`+2` hits) |
| `P3B3@1024` `core` / loops / truncagem | `>= 94,5%` · `<= 1/74` · `<= 2,0%` | `91,76%` · `4/74` · `2,46%` | **FALHOU** |
| Auditoria Cega vs Base (`25` pares) | `>= 75%` pt-PT · `>= 70%` Overall | `72,0%` pt-PT · `60,0%` Overall | **FALHOU (`-3 pp` / `-10 pp`)** |
| Auditoria Cega vs AMALIA (`25` pares) | `>= 48%` pt-PT · `>= 50%` Overall | **`20,0%` pt-PT · `40,0%` Overall** | **FALHOU (`NO-GO`)** |
| Exportação GGUF & Revisão Humana Nativa | Após aprovação na auditoria cega | GGUF dispensado (`NO-GO`); kit HTML pronto em `results/human_review_v14_ab/` | Retido |

---

## 6. Lições Estruturais e Próximos Passos

O ciclo `v1.4` respondeu de forma conclusiva à hipótese da `v1.3` e clarificou o roteiro real daqui para a frente:
1. **A receita de ortogonalização AO90 + DPO saudável + *Rejection Sampling* *on-policy* (`Best-of-3`) funciona e eleva significativamente o conhecimento pt-PT** (`alba_mcq 74,58%`, `cultura_viva 63,75%`, `pt_c 74,29%`, `xstest_ptpt 90,00%`, `pre_ao90 130 → 12`).
2. **Os juízes automáticos locais (`Gemma 4`, `TypeSafe Jev v2`) continuam estruturalmente cegos à fluência lexical fina do Português Europeu** (atribuindo `67,6%` pt-PT vs AMALIA quando a auditoria cega forense revelou `20,0%`). A Regra 3 salvou o projeto pela segunda vez consecutiva de publicar um modelo com fluência inferior à anunciada.
3. **Esgotou-se o ganho marginal de afinar hiperparâmetros DPO sobre `~400` pares no `Qwen3.5-9B`:** existe um teto claro entre pressão KL (`v1.3`: `94,7% core`, `1` loop, mas `130` pré-AO90 e neologismos) e DPO saudável (`v1.4`: `12` pré-AO90 e recordes MCQ, mas `91,8% core`, `4` loops e léxico pt-BR residual como `banheiro`/`geladeira`/`maçaneta`/`orégano`).
4. **Próximo passo decidido — Salto para a linha `35B` (`Qwen/Qwen3.5-35B-A3B` → `CAMÕES-35B-A3B`):**
   - **Objetivo imediato:** passar para treino com um modelo base aberto mais capaz (**`Qwen/Qwen3.5-35B-A3B`**, `Apache-2.0`, MoE 35B com ~3B parâmetros ativos), começando pelo **baseline *zero-shot*** no placar (`P3B3@1024`, `pt_c`, `cultura_viva`, `pt_exams`, `math_500_pt` e `tool_calling_pt`) e aplicando de seguida a receita limpa validada na `v1.4` (ortogonalização AO90, *Rejection Sampling* *on-policy* e DPO saudável sem *likelihood displacement*) para treinar o **`CAMÕES-35B-A3B`**.
   - **Nota sobre a linha `9B`:** encerram-se as micro-ablações DPO sobre `~400` pares no `Qwen3.5-9B`; uma eventual retoma futura do `9B` exigiria escala de dados de ordem superior (`5k–15k` diálogos naturais pt-PT AO90 auditados + limpeza de artefactos de `PT-Culture_Data`).
