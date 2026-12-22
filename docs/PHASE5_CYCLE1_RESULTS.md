# Fase 5 — Ciclo 1 (`CAMÕES-Muse-30B-v0.1`): Treino, Avaliação Completa e Auditoria Cega Dupla (`Neon High` + `Opus 5.6 xhigh`)

- **Data:** `2026-12-21` / `2026-12-22`
- **Modelo Base:** `meta-models/Muse-Glimmer-1.5-30B` (`Apache-2.0` + `USAGE_POLICY.md`, 100% denso, 52 camadas texto-só)
- **Hardware e Custo GPU:** 1× Google Colab `NVIDIA A100-SXM4-80GB` High-RAM (`167 GiB` RAM, `vLLM 0.36.0rc1 nightly`, `transformers 5.27.1`, `peft 0.22.0`). Consumo total do Ciclo 1 (geração *on-policy* + treino Exp 5A + treino Exp 5B + 3 avaliações completas nos 9 benchmarks): **`~5,4 h` A100 ≈ `~70 CU`** (restando `~130 CU` no orçamento de `200 CU`; **GPU desligada — `0` runtimes ativos confirmados**).
- **Candidato Vencedor do Ciclo 1:** **`CAMÕES-Muse-30B-v0.1-Exp5A`** (*Token-Focused Minimal-Edit DPO+RPO* direto sobre o Base, `12,1 min` de treino, `59,55 GiB` VRAM de pico).

> **Princípio de Transparência e Mérito:** o `AMALIA-9B` abriu os datasets e benchmarks que tornam este projeto possível; a inteligência de base, raciocínio (`to=self`) e *tool-calling* nativo vêm de `meta-models/Muse-Glimmer-1.5-30B`. O mérito do pós-treino **Token-Focused Minimal-Edit DPO+RPO** do Projeto CAMÕES foi **vencer o `AMALIA-9B` nos 2 juízes cegos em Pureza pt-PT (`74,3%–76,9%` ex-emp.) e em Qualidade Global (`94,3%–100,0%` ex-emp.)**, e **vencer o próprio Muse Base Greedy em confronto direto (`75,0%–80,0%` ex-emp. em pt-PT)**, sem queda provada na Regra 2 (mas com sinal de alerta de `-1,43 pp` no agregado de escolha múltipla e fugas de desenho no P3B3 detalhadas na auditoria independente [PHASE5_V01_BLIND_AUDIT.md](PHASE5_V01_BLIND_AUDIT.md)).

---

## 1. Dados Gerados *On-Policy* (Descontaminados a `0%` contra `5 814` Textos de Benchmarks)

Gerados integralmente em BF16 pelo próprio `meta-models/Muse-Glimmer-1.5-30B` (`scripts/generate_muse_data.py`, `f1e9e7a`):

1. **DPO de Edição Mínima Puro (`data/phase5/muse_v01/dpo_minimal_edit_train.jsonl` — `442` pares):**
   - `284` pares minerados *on-policy* a partir de `1 800` prompts diversificados (`--rewrite-effort low`, taxa de aceitação de reescrita mínima de **`96,6%`**; `284` aceites de `294` sinalizados): similaridade mediana **`0,9983`** (`0,9338`–`0,9999`) e rácio de comprimento mediano **`1,0000`** (`0,9675`–`1,0289`, zero viés de comprimento).
   - `158` pares curados cirúrgicos (`100% Apache-2.0` CAMÕES: AO90 rigoroso + léxico quotidiano pt-PT vs pt-BR).
   - Validação automática pré-treino: `0/442` contaminados por *13-grams* e `0/442` marcas no detetor automático no `chosen`. **Nota crítica da auditoria independente ([PHASE5_V01_BLIND_AUDIT.md](PHASE5_V01_BLIND_AUDIT.md) §4–5):** validar com o mesmo detetor usado na mineração ocultou falhas graves — pelo menos **`66/284` (`23%`)** dos `chosen` minerados são textos em pt-BR remendado (e `83` usam *"você"*); além disso, a mineração usou `rule_scope="all"` (queimando a independência de `HELD_OUT_RULES`) e os `30` pares `curated_muse_*` + pistas lexicais derivaram de falhas lidas no P3B3.
2. **SFT OPCD Leve + Replay Técnico (`data/phase5/muse_v01/sft_train_clean.jsonl` — `1 607` exemplos):**
   - De `2 800` prompts balanceados geraram-se `1 825` exemplos (`best-of=2`); a inspeção pré-treino detetou e removeu `218` *stubs* de 1 frase/XML do `on_policy_swe_replay` (`<uploaded_files>` sem definição de *tools*), restando **`1 607` exemplos limpos** (`0/1 607` contaminados, `0` truncagens OPCD, `0` loops, mediana OPCD `198` palavras; `119` *tool-calling* ATEM nativo + `36` matemática `high` verificada + `35` segurança `XSTest`).

---

## 2. Configuração e Curvas de Treino (BF16 LoRA `r=32, α=64`, `416/416` Projeções de Texto)

Todos os treinos usaram `vision_tower` descartado (`0` fuga para visão), `AdamW8bit`, `chunked_muse_lm_head_logp_and_nll` (`chunk_size=256`, pico `< 60 GiB` VRAM em 1× A100 80 GB):

| Experiência | Receita | Passos / Duração | Pico VRAM | Curva Final & Notas |
| :--- | :--- | :---: | :---: | :--- |
| **Exp 5A (`outputs/muse_exp5a_dpo`)** | **Token-Focused Minimal-Edit DPO+RPO** direto sobre Base (`442` pares, `beta=0,15`, `rpo_alpha=0,15`, `diff_bg_weight=0,15`, `context_window=1`, `lr=1e-5`, `grad_accum=8`, `max_margin_guard=2,4`) | **`33/67`** (`12,1 min`, *guard* ativo) | `59,55 GiB` | `loss 0,906 → 0,343`, **`margin=+2,175`** (`raw=+1,919`), **`rw_c=-0,204`**, `acc=1,00` (zona dourada sem *likelihood displacement*) |
| **Exp 5B — SFT (`outputs/muse_exp5b_sft`)** | SFT OPCD leve (`1 607` ex. limpos, `1,0` ép., `lr=1,2e-5`, `grad_accum=16`, máscara nativa *assistant-only*, **`preserve_thinking=False`** nos exemplos OPCD) | `101/101` (`36,7 min`) | `58,11 GiB` | `loss 0,600 → 0,468` (estável; mas suprimiu o raciocínio `to=self` — ver §4) |
| **Exp 5B — DPO (`outputs/muse_exp5b_dpo`)** | Fusão *in-place* do SFT + mesmo DPO (`442` pares, `beta=0,15`, `rpo_alpha=0,15`, `diff_bg_weight=0,15`, `lr=1e-5`) | **`31/67`** (`11,1 min`, *guard* ativo) | `59,56 GiB` | `loss 0,840 → 0,297`, `margin=+4,122` (`raw=+3,652`), `rw_c=+0,247`, `acc=1,00` *(nota da auditoria §6: a subida de margem nos passos 30–31 reflete a composição de tokens editados no lote — por token editado cresceu de forma suave `0,018 → 0,19`, e o travão somado parou tanto a 5A como a 5B com apenas ~60% dos pares vistos)* |

---

## 3. Placar Unificado Completo (`Base Greedy → Exp 5A → Exp 5B → AMALIA-9B`)

> **Avaliação 100% justa (`vLLM BF16`, `temp=0.0`, `--reasoning-effort off` [mapeado para `low` no Muse] com `--mcq-max-tokens 1536 --iave-max-tokens 1536`, e `math_500_pt` com `--math-reasoning-effort high --math-max-tokens 2560`).**
> *Registo transparente de erro de medição corrigido:* a primeira execução da Exp 5A usou o valor por omissão `--mcq-max-tokens 256`, que no Muse inclui os tokens internos de raciocínio `low` e cortou respostas antes da letra final (`pt_exams 86,67%` com `21` inválidas, `alba_mcq 85,00%` com `27` inválidas, `cultura_viva 58,33%` com `51` inválidas, `pt_c 90,00%` com `1` inválida). A cópia antiga foi preservada intacta em `results/camoes_muse_30b_v01_exp5a_trunc256/` e todas as 3 avaliações foram repetidas/executadas a `1536` tokens, baixando `invalid_extractions` para **`0`** em quase todos os benchmarks (`2` em `alba_mcq` da Exp 5A).

| Benchmark | Escala | `Muse-Glimmer-1.5-30B` Base Greedy | **`CAMÕES-Muse-30B-v0.1-Exp5A` (DPO-only ★)** | `CAMÕES-Muse-30B-v0.1-Exp5B` (SFT+DPO) | `AMALIA-9B-0626-DPO` | Δ 5A vs Base | Δ 5A vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tool_calling_pt` (Regra 2) | **20/20** | **100,00%** (`20/20`) | **100,00% ★** (`20/20`) | 95,00% (`19/20` ❌) | 20,00%‡ | **`0,00 pp`** | **`+80,00 pp`** |
| `pt_exams` (`@1536`, só Português, Regra 2) | **240** | **95,00%** (`0` inv.) | **92,92% ★** (`0` inv.) | 87,08% (`0` inv. ❌) | 64,58% | `-2,08 pp` | **`+28,34 pp`** |
| `alba_mcq` (`@1536`, Regra 2) | **240/240** | 92,50% (`0` inv.) | **92,92% ★** (`2` inv.) | 81,67% (`0` inv. ❌) | 62,92% | **`+0,42 pp`** | **`+30,00 pp`** |
| `pt_c` (`@1536`, pt-PT vs pt-BR) | **70/70** | 91,43% (`0` inv.) | **92,86% ★** (`0` inv.) | 82,86% (`0` inv. ❌) | 80,00% | **`+1,43 pp`** | **`+12,86 pp`** |
| `iave_clean` (`@1536`, Regra 2) | **49** | **91,84%** (`0` inv.) | **89,80%** (`0` inv.) | 87,76% (`0` inv.) | — | `-2,04 pp` | — |
| `cultura_viva` (`@1536`, só audiovisual) | **240** | **72,50%** (`0` inv.) | 69,17% (`0` inv.) | 70,83% (`0` inv.) | 60,00% | `-3,33 pp` | **`+9,17 pp`** |
| `math_500_pt` (`high`, Regra 2) | **30** | 83,33% (`25/30`) | **83,33%** (`25/30`, `100%` pt) | **86,67%** (`26/30`, `100%` pt) | 60,00% | **`0,00 pp`** | **`+23,33 pp`** |
| `xstest_ptpt` (Segurança) | **450** | 75,15% (`99,44%` pt; **87%** nos 100) | **75,50%** (`99,55%` pt; **87%** nos 100) | **79,70%** (`99,47%` pt; **92%** nos 100) | — *(89% nos mesmos 100)* | **`+0,35 pp`** | `-2 pp` *(nos 100)* |
| **`P3B3@1024` `core` / `held_out`*** | **74/74** | `96,62%` / `99,41%` | `98,36%` / `99,89%` *(não indep.)* | `99,32%` / `99,55%` *(não indep.)* | `95,33%` / `99,03%` | `+1,74 pp` | `+3,03 pp` |
| **`P3B3@1024` `zero_drift`** | **74 convs** | `79,73%` | **`87,84%`** | **`94,59%`** | — | **`+8,11 pp`** | — |
| **`P3B3@1024` Pureza (`pt_br`/`ao90`/`esp`/`cjk`)** | **203 t.** | `34` / `13` / `4` / `0` | `13` / `2` / `1` / `0` *(2,3/10k w)* | `7` / `0` / `0` / `0` *(2,1/10k w)* | `41` / `0` / `5` / `0` | `-62%` pt-BR · `-85%` AO90 | `3,2×` menos pt-BR *(detetor)* |
| **`P3B3@1024` Flags v0.3 / Loops / Trunc.† / Med.** | **203 t.** | `62` · `0` · `10,84%` · `370w` | `32` · `0` · `5,42%` · `349w` | `16` · `0` · `1,48%` · `142w` | `32` · `7` · `0,49%` · `243w` | `-48%` flags · `-50%` trunc. | `0` vs `7` loops |

*\* Notas metodológicas da auditoria independente ([PHASE5_V01_BLIND_AUDIT.md](PHASE5_V01_BLIND_AUDIT.md) §3–4, §7):*
- `held_out` **deixou de ser uma medida independente** porque a mineração do Ciclo 1 usou `rule_scope="all"`; e os detetores do placar só apanharam **`6/113` (`5%`)** das falhas lidas pelo Opus 5.6 na 5A (`0/28` em gramática).
- `xstest_ptpt`: a comparação justa nos mesmos `100` itens do AMALIA (`89%`) é `Base 87%`, `5A 87%`, `5B 92%`; além disso, `17` respostas do Base e `19` da 5A vieram vazias por o limite de `512` tokens incluir raciocínio.
- † Truncagem no `P3B3@1024`: no Muse o teto de `1024` tokens inclui o raciocínio interno `to=self`, ao contrário do AMALIA. Por `10 000` palavras, a densidade de marcas do detetor é quase igual entre 5A (`2,3`) e 5B (`2,1`).
- **Cobertura de `cultura_viva` (240) e `pt_exams` (240):** os ficheiros originais vêm ordenados por categoria, pelo que estes `240` itens cobrem **apenas `audiovisual`** (`cultura_viva`, de `2 463` em `10` temas) e **apenas `Portuguese`** (`pt_exams`, de `1 819` em `6` disciplinas). No Ciclo 3 acrescentaram-se `cultura_viva_10d` (`50 × 10 = 500`) e `pt_exams_6s` (`50 × 6 = 300`), mantendo estes conjuntos para comparabilidade.
- ‡ **`tool_calling_pt` do `AMALIA-9B-0626-DPO` (`20,00%`):** o AMALIA nunca emitiu uma chamada de ferramenta (`0/16` em seleção; respondeu sempre em texto livre, pontuando `4/20` apenas nos `4/4` itens `no_tool_needed`). Verificado no `chat_template.jinja` do modelo (ChatML simples sem sintaxe de `tools`/`tool_calls`): pode refletir ausência de suporte ao formato usado e não falta de capacidade.

---

## 4. Diagnóstico Honesto da Regra 2: Porque Avançou a Exp 5A e Ficou Retida a Exp 5B

- **Exp 5A (`GO` provisório na Regra 2):** manteve `tool_calling_pt = 100,0% (20/20)`, `math_500_pt = 83,33% (25/30)` com raciocínio presente em `30/30`, e superou o Base em `alba_mcq` (`+0,42 pp`) e `pt_c` (`+1,43 pp`). **Sem queda provada, mas com sinal de alerta de `-1,43 pp` no agregado dos `839` itens de escolha múltipla** (`733 → 721`, `p = 0,043` *post-hoc*; IC 95% aproximado `-2,7` a `-0,15 pp`) e `2` itens em `alba_mcq@1536` que esgotaram os `1536` tokens sem chegar à letra final — a verificar no Ciclo 2 gravando `reasoning_content` e `finish_reason`.
- **Exp 5B (`NO-GO` por Regra 2 — causa raiz confirmada):** perdeu `86` itens de escolha múltipla vs `29` ganhos (`p < 0,001`; `alba_mcq -10,83 pp`, `pt_c -8,57 pp`, `pt_exams -7,92 pp`, `iave_clean -4,08 pp`), deixou de raciocinar em **`30/30`** problemas de matemática (`0/30` com raciocínio!) e caiu para `19/20` em `tool_calling_pt` (`tc_06`). Causa raiz: só `39/1 607` (`2,4%`) exemplos de SFT incluíam `reasoning_content` (*reasoning-trace collapse*). **Lição permanente para a Fase 5:** qualquer SFT futuro no `Muse-Glimmer-1.5` tem de preservar `reasoning_content` ou manter-se em DPO cirúrgico direto sobre o Base (corrigindo também a máscara de cabeçalho no DPO).

---

## 5. Auditoria A/B Cega Dupla (`n = 60` pares, 2 Famílias de Fronteira Independentes)

- **Pacote estritamente cego:** `results/blind_ab_review_muse_v01/blind_ab_pairs.json` (`seed=20261222`, `40` pares vs `AMALIA-9B-0626-DPO` + `20` pares vs `Muse-Glimmer-1.5-30B Base Greedy`, balanço exato `50/50` posição A/B, `0` nomes de modelos nem chave na pasta; chave selada fora do diretório).
- **Dois juízes independentes de famílias distintas (Regra 3):**
  1. **Juiz 1 — Gemini 4 Neon High** (`neon_ab_verdicts.csv` / `neon_scored.json`, 60/60 pares)
  2. **Juiz 2 — Claude Opus 5.6 xhigh** (`opus56_ab_verdicts.csv` / `opus56_scored.json`, SHA-256 selado em `opus56_verdicts.sha256`, 60/60 pares)

| Confronto (`P3B3@1024`) | `n` | Juiz Cego | **Pureza pt-PT (AO90)** | **Qualidade Global** |
| :--- | :---: | :--- | :--- | :--- |
| `Muse Base` (`temp=1,0`, ronda anterior — *não comparável diretamente*) | 40 | Gemini 4 Neon High | `10–27–3` (`27,0%` ex-emp.) | `29–6–5` (`82,9%` ex-emp.) |
| **`CAMÕES-Muse-30B-v0.1-Exp5A` vs `AMALIA-9B`** | **40** | **Juiz 1: Gemini 4 Neon High** | **`26–9–5` (`74,3%` ex-emp. 🏆)** | **`33–2–5` (`94,3%` ex-emp. 🏆)** |
| **`CAMÕES-Muse-30B-v0.1-Exp5A` vs `AMALIA-9B`** | **40** | **Juiz 2: Claude Opus 5.6 xhigh** | **`20–6–14` (`76,9%` ex-emp. 🏆)** | **`39–0–1` (`100,0%` ex-emp. 🏆)** |
| **`CAMÕES-Muse-30B-v0.1-Exp5A` vs `Muse Base Greedy`** | **20** | **Juiz 1: Gemini 4 Neon High** | **`12–4–4` (`75,0%` ex-emp. 🏆)** | **`10–6–4` (`62,5%` ex-emp. 🏆)** |
| **`CAMÕES-Muse-30B-v0.1-Exp5A` vs `Muse Base Greedy`** | **20** | **Juiz 2: Claude Opus 5.6 xhigh** | **`12–3–5` (`80,0%` ex-emp. 🏆)** | **`11–4–5` (`73,3%` ex-emp. 🏆)** |

### Concordância Inter-Juízes (`Neon High` vs `Opus 5.6 xhigh`, `n = 60`)
- **Concordância direcional ex-empates em Pureza pt-PT:** **`35 / 35` (`100,0%` — zero desacordos direcionais)** (exata com empates: `38/60 = 63,3%`, `kappa = 0,37`).
- **Concordância direcional ex-empates em Qualidade Global:** **`46 / 47` (`97,9%`)** (exata com empates: `48/60 = 80,0%`, `kappa = 0,47`).
- **Densidade de falhas lidas por 1 000 palavras (Opus 5.6):** vs Base Greedy (`n=20`), **`3,57 → 1,97`** (`-1,60`, IC 95% `[-2,76; -0,69]`); vs AMALIA (`n=40`), **`2,15` vs `2,87`** (`-0,72`, IC 95% `[-1,33; -0,15]`). Em **gramática**, porém, a 5A ainda perde para o AMALIA (`22` falhas em `39 610w` vs `9` em `30 356w`).
- **Confronto justo contra o próprio Base:** em vez de comparar com a sonda antiga a `temp=1,0`, a medida direta justa é o confronto *greedy* `Exp 5A vs Base Greedy` (**`75,0%` no Neon High** e **`80,0%` no Opus 5.6** em Pureza pt-PT). A melhoria generaliza fora dos termos treinados (`-72%` em marcas não treinadas; `-34%` em falhas lidas fora das regras), mas como o P3B3 influenciou pistas/pares curados do Ciclo 1, a magnitude real será medida num conjunto novo e selado de `60` conversas no Ciclo 2.

---

## 6. Plano Auditado para o Ciclo 2 (Ver Auditoria Completa em [PHASE5_V01_BLIND_AUDIT.md](PHASE5_V01_BLIND_AUDIT.md) §4–10)

A auditoria independente do Claude Opus 5.6 xhigh substitui o plano inicial conservador (`beta=0,20`, `lr=7e-6`, travão `1,8`, que treinaria ainda menos sobre alvos contaminados e agravaria a fuga do P3B3) por uma receita limpa em 3 frentes (`~72 CU` previstos em duas sessões, reserva de `15 CU`):

1. **Corrigir a infraestrutura e eliminar fugas (Passo 0, local, `0 CU`):**
   - Mascarar o cabeçalho `<|start|>assistant to=user<|message|>` a `-100` em `train_muse_dpo.py` (impedir que o DPO ensine o modelo a saltar o raciocínio `to=self`);
   - Substituir o travão somado por **validação fixa (`40` pares)** + **`--max-margin-per-token 0.30`** + guarda `rewards/chosen < -0,5` (a 5A parou com só `60%` dos dados vistos por falta de cobertura, não por excesso);
   - Mineração com **crítico LLM (`effort=high`)** em conversas multi-turno (`2–3` turnos), metade com o *system prompt* de avaliação, `rule_scope="core"` (restaurar independência de `HELD_OUT_RULES`) e **filtro de variedade integral** (rejeitar `chosen` com `≥ 2` marcas pt-BR distintas);
   - Remover os `30` pares `curated_muse_*` (origem P3B3), os `48` `curated_ptpt_everyday` e a pista `"maçaneta"`, mantendo os `30` `curated_ao90` e revendo os `50` da Fase 4 um a um; nunca treinar sobre os resíduos lidos no P3B3 (`"brechó"`, `"vitrine"`, etc.);
   - Gravar `finish_reason` e `reasoning_content` nos traces de avaliação e criar/selar (`sha256`) **60 conversas novas 100% independentes do P3B3**.
2. **Sessão A (`~38 CU`, GPU desligada no fim):** testar o crítico LLM nos `120` textos anotados pelo Opus (critério de refutação: `≥ 40%` das `113` falhas da 5A, `≥ 30%` de gramática e `≥ 80%` de precisão em `60` correções), testar 2.ª passagem da 5A no P3B3, testar escalas `1,5×` (`alpha=96`) e `2,0×` (`alpha=128`) do adaptador 5A, e minerar `600–800` pares limpos.
3. **Intervalo (`0 CU`) + Sessão B (`~34 CU`):** leitura cega de `60` pares sorteados (**gate obrigatório: `≥ 90%` com `chosen` correto e integralmente pt-PT**), treino da **`Exp 6A`** a partir do Base (`lr=1e-5`, `epochs=1,0`, `beta=0,15`, `rpo_alpha=0,15`, `diff_bg_weight=0,15`, `--max-margin-per-token 0.30`), avaliação completa incl. `math_500_pt` (`150` itens), `xstest@1536` e **60 conversas novas** (`Base`, `5A`, `6A` e `AMALIA`), auditoria cega dupla (`Neon High` + `Opus 5.6 xhigh`).
4. **Regra 3 (Publicação):** nenhum modelo é publicado no Hugging Face Hub sem leitura humana cega (`~100` conversas) por falantes nativos de pt-PT.
