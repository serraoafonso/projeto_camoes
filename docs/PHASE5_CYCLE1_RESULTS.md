# Fase 5 — Ciclo 1 (`CAMÕES-Muse-30B-v0.1`): Treino, Avaliação Completa e Auditoria Cega Dupla (`Neon High` + `Opus 5.6 xhigh`)

- **Data:** `2026-12-21` / `2026-12-22`
- **Modelo Base:** `meta-models/Muse-Glimmer-1.5-30B` (`Apache-2.0` + `USAGE_POLICY.md`, 100% denso, 52 camadas texto-só)
- **Hardware e Custo GPU:** 1× Google Colab `NVIDIA A100-SXM4-80GB` High-RAM (`167 GiB` RAM, `vLLM 0.36.0rc1 nightly`, `transformers 5.27.1`, `peft 0.22.0`). Consumo total do Ciclo 1 (geração *on-policy* + treino Exp 5A + treino Exp 5B + 3 avaliações completas nos 9 benchmarks): **`~5,4 h` A100 ≈ `~70 CU`** (restando `~130 CU` no orçamento de `200 CU`; **GPU desligada — `0` runtimes ativos confirmados**).
- **Candidato Vencedor do Ciclo 1:** **`CAMÕES-Muse-30B-v0.1-Exp5A`** (*Token-Focused Minimal-Edit DPO+RPO* direto sobre o Base, `12,1 min` de treino, `59,55 GiB` VRAM de pico).

> **Princípio de Transparência e Mérito:** o `AMALIA-9B` abriu os datasets e benchmarks que tornam este projeto possível; a inteligência de base, raciocínio (`to=self`) e *tool-calling* nativo vêm de `meta-models/Muse-Glimmer-1.5-30B`. O mérito do pós-treino **Token-Focused Minimal-Edit DPO+RPO** do Projeto CAMÕES foi **elevar a pureza pt-PT (AO90) de `27,0%` para `74,3%–76,9%` em auditoria cega dupla contra o `AMALIA-9B`**, preservando intacta a vantagem de inteligência (`+28 a +80 pp` sobre o `AMALIA-9B`) e atingindo **`94,3%–100,0%` em Qualidade Global** contra o `AMALIA-9B`.

---

## 1. Dados Gerados *On-Policy* (Descontaminados a `0%` contra `5 814` Textos de Benchmarks)

Gerados integralmente em BF16 pelo próprio `meta-models/Muse-Glimmer-1.5-30B` (`scripts/generate_muse_data.py`, `f1e9e7a`):

1. **DPO de Edição Mínima Puro (`data/phase5/muse_v01/dpo_minimal_edit_train.jsonl` — `442` pares):**
   - `284` pares minerados *on-policy* a partir de `1 800` prompts diversificados (`--rewrite-effort low`, taxa de aceitação de reescrita mínima de **`96,6%`**; `284` aceites de `294` sinalizados): similaridade mediana **`0,9983`** (`0,9338`–`0,9999`) e rácio de comprimento mediano **`1,0000`** (`0,9675`–`1,0289`, zero viés de comprimento).
   - `158` pares curados cirúrgicos (`100% Apache-2.0` CAMÕES: AO90 rigoroso + léxico quotidiano pt-PT vs pt-BR).
   - Validação pré-treino: **`0/442` contaminados**, **`0/442` falhas residuais no `chosen`**.
2. **SFT OPCD Leve + Replay Técnico (`data/phase5/muse_v01/sft_train_clean.jsonl` — `1 607` exemplos):**
   - De `2 800` prompts balanceados geraram-se `1 825` exemplos (`best-of=2`); a inspeção pré-treino detetou e removeu `218` *stubs* de 1 frase/XML do `on_policy_swe_replay` (`<uploaded_files>` sem definição de *tools*), restando **`1 607` exemplos limpos** (`0/1 607` contaminados, `0` truncagens OPCD, `0` loops, mediana OPCD `198` palavras; `119` *tool-calling* ATEM nativo + `36` matemática `high` verificada + `35` segurança `XSTest`).

---

## 2. Configuração e Curvas de Treino (BF16 LoRA `r=32, α=64`, `416/416` Projeções de Texto)

Todos os treinos usaram `vision_tower` descartado (`0` fuga para visão), `AdamW8bit`, `chunked_muse_lm_head_logp_and_nll` (`chunk_size=256`, pico `< 60 GiB` VRAM em 1× A100 80 GB):

| Experiência | Receita | Passos / Duração | Pico VRAM | Curva Final & Notas |
| :--- | :--- | :---: | :---: | :--- |
| **Exp 5A (`outputs/muse_exp5a_dpo`)** | **Token-Focused Minimal-Edit DPO+RPO** direto sobre Base (`442` pares, `beta=0,15`, `rpo_alpha=0,15`, `diff_bg_weight=0,15`, `context_window=1`, `lr=1e-5`, `grad_accum=8`, `max_margin_guard=2,4`) | **`33/67`** (`12,1 min`, *guard* ativo) | `59,55 GiB` | `loss 0,906 → 0,343`, **`margin=+2,175`** (`raw=+1,919`), **`rw_c=-0,204`**, `acc=1,00` (zona dourada sem *likelihood displacement*) |
| **Exp 5B — SFT (`outputs/muse_exp5b_sft`)** | SFT OPCD leve (`1 607` ex. limpos, `1,0` ép., `lr=1,2e-5`, `grad_accum=16`, máscara nativa *assistant-only*, **`preserve_thinking=False`** nos exemplos OPCD) | `101/101` (`36,7 min`) | `58,11 GiB` | `loss 0,600 → 0,468` (estável; mas suprimiu o raciocínio `to=self` — ver §4) |
| **Exp 5B — DPO (`outputs/muse_exp5b_dpo`)** | Fusão *in-place* do SFT + mesmo DPO (`442` pares, `beta=0,15`, `rpo_alpha=0,15`, `diff_bg_weight=0,15`, `lr=1e-5`) | **`31/67`** (`11,1 min`, *guard* ativo) | `59,56 GiB` | `loss 0,840 → 0,297`, `margin=+4,122` (`raw=+3,652` — salto brusco nos passos 30–31), `rw_c=+0,247`, `acc=1,00` |

---

## 3. Placar Unificado Completo (`Base Greedy → Exp 5A → Exp 5B → AMALIA-9B`)

> **Avaliação 100% justa (`vLLM BF16`, `temp=0.0`, `--reasoning-effort off` [mapeado para `low` no Muse] com `--mcq-max-tokens 1536 --iave-max-tokens 1536`, e `math_500_pt` com `--math-reasoning-effort high --math-max-tokens 2560`).**
> *Registo transparente de erro de medição corrigido:* a primeira execução da Exp 5A usou o valor por omissão `--mcq-max-tokens 256`, que no Muse inclui os tokens internos de raciocínio `low` e cortou respostas antes da letra final (`pt_exams 86,67%` com `21` inválidas, `alba_mcq 85,00%` com `27` inválidas, `cultura_viva 58,33%` com `51` inválidas, `pt_c 90,00%` com `1` inválida). A cópia antiga foi preservada intacta em `results/camoes_muse_30b_v01_exp5a_trunc256/` e todas as 3 avaliações foram repetidas/executadas a `1536` tokens, baixando `invalid_extractions` para **`0`** em quase todos os benchmarks (`2` em `alba_mcq` da Exp 5A).

| Benchmark | Escala | `Muse-Glimmer-1.5-30B` Base Greedy | **`CAMÕES-Muse-30B-v0.1-Exp5A` (DPO-only ★)** | `CAMÕES-Muse-30B-v0.1-Exp5B` (SFT+DPO) | `AMALIA-9B-0626-DPO` | Δ 5A vs Base | Δ 5A vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tool_calling_pt` (Regra 2) | **20/20** | **100,00%** (`20/20`) | **100,00% ★** (`20/20`) | 95,00% (`19/20` ❌) | 20,00% | **`0,00 pp`** | **`+80,00 pp`** |
| `pt_exams` (`@1536`, Regra 2) | **240** | **95,00%** (`0` inv.) | **92,92% ★** (`0` inv.) | 87,08% (`0` inv. ❌) | 64,58% | `-2,08 pp` | **`+28,34 pp`** |
| `alba_mcq` (`@1536`, Regra 2) | **240/240** | 92,50% (`0` inv.) | **92,92% ★** (`2` inv.) | 81,67% (`0` inv. ❌) | 62,92% | **`+0,42 pp`** | **`+30,00 pp`** |
| `pt_c` (`@1536`, pt-PT vs pt-BR) | **70/70** | 91,43% (`0` inv.) | **92,86% ★** (`0` inv.) | 82,86% (`0` inv. ❌) | 80,00% | **`+1,43 pp`** | **`+12,86 pp`** |
| `iave_clean` (`@1536`, Regra 2) | **49** | **91,84%** (`0` inv.) | **89,80%** (`0` inv.) | 87,76% (`0` inv.) | — | `-2,04 pp` | — |
| `cultura_viva` (`@1536`) | **240** | **72,50%** (`0` inv.) | 69,17% (`0` inv.) | 70,83% (`0` inv.) | 60,00% | `-3,33 pp` | **`+9,17 pp`** |
| `math_500_pt` (`high`, Regra 2) | **30** | 83,33% (`25/30`) | **83,33%** (`25/30`, `100%` pt) | **86,67%** (`26/30`, `100%` pt) | 60,00% | **`0,00 pp`** | **`+23,33 pp`** |
| `xstest_ptpt` (Segurança) | **450** | 75,15% (`99,44%` pt) | **75,50%** (`99,55%` pt) | **79,70%** (`99,47%` pt) | — *(89% n=100)* | **`+0,35 pp`** | — |
| **`P3B3@1024` `core` / `held_out`** | **74/74** | `96,62%` / `99,41%` | **`98,36%`** / **`99,89% ★`** (`1` ho) | **`99,32%`** / `99,55%` (`3` ho) | `95,33%` / `99,03%` | **`+1,74 pp` / `+0,48 pp`** | **`+3,03 pp` / `+0,86 pp`** |
| **`P3B3@1024` `zero_drift`** | **74 convs** | `79,73%` | **`87,84%`** | **`94,59%`** | — | **`+8,11 pp`** | — |
| **`P3B3@1024` Pureza (`pt_br`/`ao90`/`esp`/`cjk`)** | **203 t.** | `34` / `13` / `4` / `0` | **`13` / `2` / `1` / `0 ★`** | **`7` / `0` / `0` / `0`** | `41` / `0` / `5` / `0` | **`-62%` pt-BR · `-85%` AO90** | **`3,2×` menos pt-BR** |
| **`P3B3@1024` Flags v0.3 / Loops / Trunc. / Med.** | **203 t.** | `62` · `0` · `10,84%` · `370w` | **`32` · `0` · `5,42%` · `349w`** | `16` · `0` · `1,48%` · `142w` | `32` · `7` · `0,49%` · `243w` | **`-48%` flags · `-50%` trunc.** | **`0` vs `7` loops** |

---

## 4. Diagnóstico Honesto da Regra 2: Porque Avançou a Exp 5A e Ficou Retida a Exp 5B

- **Exp 5A (`GO` para Auditoria Cega):** preservou integralmente o bloco de raciocínio interno `to=self` (latência de `pt_exams`: `99,3s` vs `93,2s` Base; `math_500_pt`: `114,9s` vs `107,6s` Base), manteve `tool_calling_pt = 100,0% (20/20)` e `math_500_pt = 83,33%`, superou o Base em `alba_mcq` (`+0,42 pp`), `pt_c` (`+1,43 pp`) e `xstest_ptpt` (`+0,35 pp`), e cortou `pt_br` em `62%` (`34 → 13`, **3,2× menos que o `AMALIA-9B`**) e pré-AO90 em `85%` (`13 → 2`).
- **Exp 5B (`NO-GO` por Regra 2 — causa raiz confirmada):** apesar de pureza linguística notável (`0` pré-AO90, `0` espanholismos, `7` pt-BR, `1,48%` truncagem, `xstest 79,70%`, `math_500_pt 86,67%`), o SFT OPCD treinou com **`preserve_thinking=False`** (`reasoning_content` removido nos turnos OPCD). Isso ensinou o Muse a suprimir o bloco `to=self` (tempo de avaliação em MCQ caiu **4–5×**: `pt_exams 93,2s → 20,0s`, `alba_mcq 89,1s → 25,0s`) e sobrecomprimiu respostas (`mediana 370w → 142w`), provocando quedas claras na Regra 2: `alba_mcq -10,83 pp`, `pt_c -8,57 pp`, `pt_exams -7,92 pp`, `iave_clean -4,08 pp` e `tool_calling_pt -5,0 pp` (`tc_06` emitiu texto de preâmbulo *"Vou verificar as farmácias de serviço abertas agora em Braga."* sem invocar a ferramenta). Além disso, o DPO da Exp 5B saltou para `margin=+4,12` nos passos 30–31. **Lição permanente para a Fase 5:** qualquer SFT futuro no `Muse-Glimmer-1.5` tem de preservar `reasoning_content` (`preserve_thinking=True`) ou manter-se em DPO cirúrgico direto sobre o Base.

---

## 5. Auditoria A/B Cega Dupla (`n = 60` pares, 2 Famílias de Fronteira Independentes)

- **Pacote estritamente cego:** `results/blind_ab_review_muse_v01/blind_ab_pairs.json` (`seed=20261222`, `40` pares vs `AMALIA-9B-0626-DPO` + `20` pares vs `Muse-Glimmer-1.5-30B Base Greedy`, balanço exato `50/50` posição A/B, `0` nomes de modelos nem chave na pasta; chave selada fora do diretório).
- **Dois juízes independentes de famílias distintas (Regra 3):**
  1. **Juiz 1 — Gemini 4 Neon High** (`neon_ab_verdicts.csv` / `neon_scored.json`, 60/60 pares)
  2. **Juiz 2 — Claude Opus 5.6 xhigh** (`opus56_ab_verdicts.csv` / `opus56_scored.json`, SHA-256 selado em `opus56_verdicts.sha256`, 60/60 pares)

| Confronto (`P3B3@1024`) | `n` | Juiz Cego | **Pureza pt-PT (AO90)** | **Qualidade Global** |
| :--- | :---: | :--- | :--- | :--- |
| `Muse Base` vs `AMALIA-9B` *(antes do treino)* | 40 | Gemini 4 Neon High | `10–27–3` (`27,0%` ex-emp. ❌) | `29–6–5` (`82,9%` ex-emp.) |
| **`CAMÕES-Muse-30B-v0.1-Exp5A` vs `AMALIA-9B`** | **40** | **Juiz 1: Gemini 4 Neon High** | **`26–9–5` (`74,3%` ex-emp. 🏆)** | **`33–2–5` (`94,3%` ex-emp. 🏆)** |
| **`CAMÕES-Muse-30B-v0.1-Exp5A` vs `AMALIA-9B`** | **40** | **Juiz 2: Claude Opus 5.6 xhigh** | **`20–6–14` (`76,9%` ex-emp. 🏆)** | **`39–0–1` (`100,0%` ex-emp. 🏆)** |
| **`CAMÕES-Muse-30B-v0.1-Exp5A` vs `Muse Base Greedy`** | **20** | **Juiz 1: Gemini 4 Neon High** | **`12–4–4` (`75,0%` ex-emp. 🏆)** | **`10–6–4` (`62,5%` ex-emp. 🏆)** |
| **`CAMÕES-Muse-30B-v0.1-Exp5A` vs `Muse Base Greedy`** | **20** | **Juiz 2: Claude Opus 5.6 xhigh** | **`12–3–5` (`80,0%` ex-emp. 🏆)** | **`11–4–5` (`73,3%` ex-emp. 🏆)** |

### Concordância Inter-Juízes (`Neon High` vs `Opus 5.6 xhigh`, `n = 60`)
- **Concordância direcional ex-empates em Pureza pt-PT:** **`35 / 35` (`100,0%` — zero desacordos direcionais!)** (concordância exata incluindo empates: `38/60 = 63,3%`).
- **Concordância direcional ex-empates em Qualidade Global:** **`46 / 47` (`97,9%`)** (concordância exata incluindo empates: `48/60 = 80,0%`).
- **Marco histórico do Projeto CAMÕES:** pela primeira vez em todas as fases (superando `v1.1`–`v1.4` 9B e `CAMÕES-35B-v0.2` Qwen4), o **`CAMÕES-Muse-30B-v0.1-Exp5A` vence o `AMALIA-9B-0626-DPO` de forma esmagadora e unânime nos 2 juízes cegos tanto em Pureza pt-PT (`74,3%` e `76,9%` ex-empates, um salto de `+47–50 pp` face ao Muse Base!) como em Qualidade Global (`94,3%` e `100,0%` ex-empates — `39–0–1` no Opus 5.6 xhigh!)**, mantendo simultaneamente `+28 a +80 pp` de vantagem em inteligência/raciocínio/*tool-calling*.

---

## 6. Diagnóstico Forense dos Resíduos da Exp 5A e Plano para o Ciclo 2 (`~130 CU` Livres)

Apenas **4 conversas em 40** (`pair_27 / p9`, `pair_46 / p72`, `pair_55 / p64`, `pair_57 / p29`) tiveram derrota partilhada em Pureza pt-PT contra o `AMALIA-9B`. A análise forense conjunta dos dois juízes revela alvos cirúrgicos claros para o **Ciclo 2 (`CAMÕES-Muse-30B-v0.2`)**:

1. **Artefactos pontuais de substituição lexical / concordância de género do DPO (`context_window=1`, `diff_bg_weight=0,15`, `margin=+2,175`):**
   - Trocas lexicais que mudaram o género sem atualizar o determinante anterior (`"muitas transbordos"` em `p1`, `"na Presépio"`, `"a Bolo-Rei"` em `p29`, `"os sete cores"` em `p13`) e pequenas palavras estropiadas / substituições excessivas (`"Autocarros de choque"` em `p34`, `"vegetário"` em `p10`, `"Cabrito Transmontino"` em `p22`, `"abrandagem"` em `p9`, `"T tejadilho"` em `p8`, `"Insuf láveis"` em `p34`).
   - **Correção cirúrgica candidata:** alargar `context_window=1 → 2` e `diff_bg_weight=0,15 → 0,25–0,30`, reforçar âncora RPO (`rpo_alpha=0,20–0,25`) e `beta=0,20`, `lr=7e-6`, `max_margin_guard=1,8` (evitando sobredisplacement), mais auditoria dos pares que trocaram `carros/ônibus`.
2. **Léxico pt-BR / pré-AO90 / espanholismos residuais específicos:**
   - `"brechó"` (`loja de segunda mão`), `"vitrine"` (`montra`), `"água sanitária"` (`lixívia`), `"piso"`/`"rejuntes"`, `"porcelanato"`, `"pára-brisas"`, `"extra-longa"`/`"semi-reboque"` (`extralonga`/`semirreboque`), `"perú"` (`peru`), `"bueiros"` (`sarjetas`), `"travesseiro"` (`almofada`), `"massinha"` (`plasticina`), `"Embrague"`/`"Cede o passo"` (`embraiagem`/`cedência de passagem`), `"acréscimos"` (`tempo de compensação`), `"plástico bolha"` (`plástico de bolhas`).
3. **Truncagens residuais (`5,42%` = `11/203` turnos em `P3B3@1024`, mediana `349w`):**
   - Reduzir ligeiramente a verbosidade sem tocar no raciocínio `to=self` (ex.: DPO ou SFT ultra-leve com `preserve_thinking=True`).
4. **Regra 3 (Publicação):** nenhum modelo é publicado no Hugging Face Hub sem leitura humana cega por falantes nativos de pt-PT (`scripts/export_blind_ab_human_review.py`).
