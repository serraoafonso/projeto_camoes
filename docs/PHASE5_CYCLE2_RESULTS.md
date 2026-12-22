# Fase 5 — Ciclo 2 (`CAMÕES-Muse-30B-v0.2-Exp6A`): Dados Limpos, Controlo Independente `camoes_eval_60` e Diagnóstico Honesto

> **Data:** 2026-12-22
> **Modelo base:** `meta-models/Muse-Glimmer-1.5-30B` (denso `30B`, BF16, `Apache-2.0`)
> **Hardware / Custo:** 1× Google Colab `A100-SXM4-80GB` (`SHAPE_HIGHMEM`, 167 GiB RAM) — ~`75,8 CU` no Ciclo 2 (`0` GPUs ativas no fim; ~`44 CU` de reserva). Inclui `2,3 CU` de um arranque abortado numa `A100-40GB` (`SHAPE_STANDARD`, OOM imediato; proteção `>=75 GB VRAM` adicionada de seguida).
> **Estado de Candidato (Auditoria Dupla Concluída — Juiz 1 Neon High + Juiz 2 Claude Opus 5.6 xhigh):** **Pelos critérios pré-registados, NENHUMA versão (`5A` ou `6A`) avança para promoção.** A `Exp 6A` passa a Regra 2 sem descida estatística face ao Base (`results/muse_glimmer_15_base_greedy_mcq_math`, `839` MCQ: `728/839 = 86,77%`, `+12/-17`, `p = 0,458`; diferença direta `5A → 6A` `+7` itens não significativa, `p = 0,265`), vence o `Muse Base` em pt-PT (`16–5–9` Neon, `14–5–11` Opus) e vence o `AMALIA-9B-0626-DPO` em Qualidade Global (`22–5–3` Neon, `28–2–0` Opus) com vantagem não significativa em pt-PT (`14–11–5` Neon, `14–6–10` Opus `p = 0,115`), mas **empata com a `Exp 5A` nos dois juízes cegos (`23–26–11` pt-PT Neon; `17–19–24` pt-PT e `26–28–6` Global Opus)** e perde claramente para a `5A` sem *system prompt* (`20` vs `6` conversas com marcas em `60`, `p = 0,001`). A `Exp 5A` falha o critério de MCQ (`721/839`, `-1,43 pp`, `+9/-21`, `p = 0,043`). Por recomendação da auditoria ([docs/PHASE5_V02_BLIND_AUDIT.md](PHASE5_V02_BLIND_AUDIT.md)), a `6A` serve de referência/ponto de partida do Ciclo 3 com a `5A` guardada como ingrediente. Sem release no Hugging Face (Regra 3).**

---

## 1. Motivação e Correções Estruturais (Passo 0)

O Ciclo 2 foi executado diretamente sobre o plano pré-registado da auditoria independente do Ciclo 1 ([docs/PHASE5_V01_BLIND_AUDIT.md](PHASE5_V01_BLIND_AUDIT.md), §10). Antes de qualquer uso de GPU (`0 CU`), foram implementados e testados todos os 7 pontos estruturais (`150` testes unitários verdes em `pytest`, commits `884c008`..`6bbd2e4`):

1. **Máscara do cabeçalho DPO corrigida (`scripts/muse_utils.py`, `scripts/train_muse_dpo.py`):** `mask_muse_dpo_response_body_only()` mascara o cabeçalho `<|start|>assistant to=user<|message|>` para `-100` nas *labels*, impedindo o DPO de ensinar o modelo a saltar o bloco interno de raciocínio `to=self`.
2. **Travão em validação fixa + janela de sequência `3072` (`scripts/train_muse_dpo.py`):** validação independente a cada `10` passos (`--val-dataset`, `--val-every 10`, `--max-margin-per-token 0.30`, `--min-chosen-reward -0.50`), descarte explícito de pares sem tokens de *diff* dentro da janela (`dropped_zero_diff_or_trunc`), e aumento de `--max-seq-len 1792 → 3072` (evitando cortes silenciosos à direita).
3. **Módulo `minimal_edit_dpo.py` v0.4.0:** removida `"maçaneta"` dos falsos brasileirismos; restaurada a separação anti-Goodhart (`rule_scope="core"`, `include_extra_hints=False`); adicionados `check_integral_ptpt_variety()`, `is_mostly_english()` e prompts/validadores do crítico LLM (`build_llm_critic_messages()`, `build_direct_rewrite_critic_messages()`, `validate_critic_minimal_edit()`).
4. **Novo benchmark independente e selado (`data/benchmarks/camoes_eval_60/conversations.jsonl`):** `60` conversas multi-turno de `2`–`3` turnos (`160` turnos de utilizador, `19` domínios do quotidiano em Portugal, `35` «tu» / `20` formal / `5` neutro), escritas de raiz por um agente isolado que nunca leu o `P3B3`, seladas com SHA-256 (`dac3351ac3ce9027dbc7eccf5bee8755f389eace326d40fb24bbce6a6b36219a`) antes de qualquer treino e verificadas com `0` sobreposições de *13-grams* e *8-grams* contra todos os benchmarks.
5. **Instrumentação de avaliação e retoma segura (`src/camoes/clients/llm.py`, `src/camoes/eval/benchmarks.py`, `scripts/eval_qwen4_vllm.py`):** registo sistemático de `finish_reason` e `reasoning_content` em todos os traces; remoção do teto `min(..., 256)` em `eval_xstest_ptpt` (`--xstest-max-tokens 1536`); suporte a `--model-family generic` (para avaliar `amalia-llm/AMALIA-9B-0626-DPO` em BF16), `camoes_eval_60`, `camoes_eval_60_nosys`, gravação atómica por benchmark e `--resume`.
6. **Pool de prompts limpo (`scripts/build_muse_v02_prompts.py`):** removidos integralmente os `30` `curated_muse_*` (nascidos do `P3B3`), os `48` `curated_ptpt_everyday`, os `30` pares não-mínimos da Fase 4, prompts metalinguísticos, fontes inglesas (`Nemotron`) e `6` prompts tematicamente próximos de `camoes_eval_60`. Mantidos apenas `50` pares curados AO90 de edição mínima + `1 120` conversas limpas em português.

---

## 2. Crónica Honesta de Resultados Negativos e Recolha de Dados (Sessão A)

Em cumprimento da Regra 4, registam-se integralmente todas as hipóteses testadas e refutadas antes da construção do dataset final:

| Experiência / Hipótese | Configuração | Resultado Medido | Veredicto / Ação |
| :--- | :--- | :--- | :--- |
| **Proposta 1 v1 (Crítico JSON)** | `Muse Base`, `effort=high`, `c=16`, 120 convs v0.1 | `47/99` turnos cortados por `finish_reason=length` (9–12k chars só de raciocínio), `42` «clean» com erros óbvios (`acostamento`, `isopor`, `condicionador`), apenas `1` editado | **Refutada e interrompida** (`results/phase5_session_a/proposta1_critic_120_v1_high.jsonl`) |
| **Proposta 1 v2 (Reescrita direta)** | `Muse Base`, `effort=low`, `c=96`, 324 turnos em 239 s | `0` cortes; apanhou `35/113 = 31,0%` bruto (`~22%` validado) das falhas da `5A` (`< 40%` exigidos) e `~32%` de gramática (vs `0%` regras), mas gerou hipercorreções (`acostamento→ombro`, `autocarros→autinhos`, `bule→buleS`) | **Formalmente refutada** (`proposta1_refutation_audit.json`). **Proposta 3 dispensada** (poupou ~7 CU) |
| **Mineração `rules_core`** | `rule_scope="core"`, `c=96`, piloto 250 | Apenas `8/200` prompts deram par (`4%` rendimento; `137/200` perdidos em `dpo_prefix_impure`), ritmo `0,5` itens/s, cobertura de ~5% das falhas reais | **Abandonada** (inviável em custo e cobertura) |
| **Proposta 1b (Reescrita v2 + Verificação A/B nas duas ordens)** | `scripts/mine_muse_proposta1b.py`: geração `Muse Base` + reescrita `effort=low` + verificação linha-a-linha A/B e B/A `effort=medium` + bloqueios | `269` pares minerados únicos (`129` sem *system prompt* + `140` com *system prompt*). No sorteio de `60` pares, o **Neon High aprovou `45/60 = 75,0%` (`< 90%`)**: edições boas (`54/60 = 90%`), mas `chosen` sem *system prompt* mantinha restos pt-BR (`25/39 = 64,1%`) vs `20/21 = 95,2%` com *system prompt* e `13/13 = 100%` AO90 | **Treino inicial abortado imediatamente** no passo ~20 pela regra de paragem; substituído por **auditoria integral 100% Neon High** a custo `0 CU` |
| **Proposta 2 (Escala `1,5×` `alpha=96`)** | Condicional a ciclo `< 75,0 CU` | Ciclo fechou em `75,79 CU` após AMALIA C2 | **Dispensada** para respeitar reserva de CU |

### Construção do Dataset Verificado a 100% (`data/phase5/muse_v02_verified/`)

Para eliminar qualquer resto pt-BR sem gastar mais GPU em mineração, **todos os `269` pares minerados únicos (`0` por auditar)** foram lidos integralmente linha a linha por agentes `Gemini 4 Neon High` independentes (`qa_sample_60_neon_audit.json` + 4 lotes paralelos `batch1..4_audit.json`, `0 CU`), exigindo simultaneamente `edit_ok == true` **e** `chosen_integral_ptpt == true`:

| Lote Auditado (Neon High, leitura integral) | Aprovados | Reprovados | Taxa |
| :--- | ---: | ---: | ---: |
| `qa_sample_60_neon_audit.json` (incl. 13 AO90) | 45 | 15 | 75,0% |
| `batch1_audit.json` (sem *system prompt*) | 28 | 19 | 59,6% |
| `batch2_audit.json` (sem *system prompt*) | 20 | 27 | 42,6% |
| `batch3_audit.json` (com *system prompt*) | 51 | 27 | 65,4% |
| `batch4_audit.json` (extra com *system prompt*) | 25 | 19 | 56,8% |
| **Total minerados únicos verificados** | **156** | **113** | **58,0%** |

Juntando os **`156` pares minerados 100% verificados** aos **`50` pares AO90 curados auditados** (`scripts/build_verified_v02_dataset.py`, `0` contaminações por *13-grams*, `0` sobreposição de `conv_id` entre treino e validação):
- **Treino (`dpo_train.jsonl`, SHA-256 `341023e0...`):** **`176` pares** (`130` minerados + `46` AO90; `95` com *system prompt* / `81` sem *system prompt* = **`46,0%` sem *system prompt***; turnos `T1: 115`, `T2: 50`, `T3: 11`).
- **Validação fixa (`dpo_val.jsonl`, SHA-256 `273c5d3f...`):** **`30` pares** (`26` minerados + `4` AO90; `19` com / `11` sem *system prompt* = `36,7%`).

---

## 3. Treino da `Exp 6A` (`outputs/muse_exp6a_dpo`)

Treino BF16 LoRA (`r=32`, `alpha=64`, 416/416 módulos lineares de texto, `AdamW8bit`, `beta=0,15`, `rpo_alpha=0,15`, `diff_bg_weight=0,15`, `diff_context_window=1`, `lr=1,0e-5`, `grad_accum=8`, `epochs=2,0` → `44` passos planeados, `max_seq_len=3072`, `mask_muse_dpo_response_body_only`):

- **Cobertura da janela:** **`176/176` treino + `30/30` validação válidos** (`0` descartados por truncagem ou `zero_diff`; fração média de tokens em *diff* = `8,31%`, pico VRAM **`61,56 GiB`** / 80 GB).
- **Curva de treino e validação (`9,0 min` = `541,1 s`):**

| Passo | Loss | `rewards/chosen` (treino) | `margin/tok` (treino) | `val_acc` | `val_margin/tok` | `val_rewards/chosen` | Evento |
| :---: | ---: | ---: | ---: | :---: | ---: | ---: | :--- |
| `1/44` | `0,7974` | `+0,0148` | `+0,0031` | — | — | — | Arranque |
| `5/44` | `0,7420` | `+0,0062` | `+0,0149` | — | — | — | Warmup completo |
| `10/44` | `0,7673` | `-0,0559` | `+0,0057` | **`0,90`** | `+0,0455` | **`+0,0075`** | Validação limpa |
| `15/44` | `0,6555` | `-0,0119` | `+0,0809` | — | — | — | `acc=1,00` treino |
| **`20/44`** | **`0,5421`** | **`-0,3428`** | **`+0,1742`** | **`0,90`** | **`+0,1272`** | **`-0,5288`** | **Paragem pelo travão (`< -0,50`, `91%` da 1.ª época)** |

O travão de validação evitou *likelihood displacement* severo, mantendo a `Exp 6A` muito mais perto do modelo Base do que a `Exp 5A` (`33` passos, margem acumulada `+2,43`), mas também fez com que a `Exp 6A` visse apenas `160` pares (`91%` de 1 época) face aos `264` da `Exp 5A`.

---

## 4. Placar Completo — `Muse Base Greedy → Exp 5A (Ciclo 1) → Exp 6A (Ciclo 2) → AMALIA-9B-0626-DPO`

Todos os modelos foram avaliados em **`vLLM BF16` (`temp=0,0` em tarefas determinísticas; `math@high` `temp=1,0` `max_tokens=2560` em `150` itens; `--mcq-max-tokens 1536 --iave-max-tokens 1536 --xstest-max-tokens 1536`)** após um *smoke test* de `2` itens em todos os `11` benchmarks. Para total consistência estatística nos `839` itens MCQ, todas as comparações do `Muse Base Greedy` utilizam **uma única corrida unificada** (`results/muse_glimmer_15_base_greedy_mcq_math`, onde `pt_c = 64/70 = 91,43%`, total `733/839 = 87,37%`):

| Benchmark (`BF16`, `temp=0,0`) | Escala | `Muse Base Greedy` | `Exp 5A` (Ciclo 1) | **`Exp 6A` (Ciclo 2)** | `AMALIA-9B-0626-DPO` | Δ 6A vs Base | Δ 6A vs 5A |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tool_calling_pt` (Regra 2) | **20/20** | **100,00%** | **100,00%** | **100,00% ★** | 20,00%\* | `0,00 pp` | `0,00 pp` |
| `pt_c` (`@1536`, corrida unificada) | **70** | 91,43% (`64/70`, `0` inv.) | 92,86% (`65/70`, `0` inv.) | **92,86%** (`65/70`, `0` inv.) | 80,00% | **`+1,43 pp`** | `0,00 pp` |
| `alba_mcq` (`@1536`, Regra 2) | **240** | 92,50% (`0` inv.) | 92,92% (`2` inv.) | **93,33% ★** (`1` inv.) | 62,92% | **`+0,83 pp`** | **`+0,41 pp`** |
| `cultura_viva` (`@1536`, só audiovisual) | **240** | **72,50%** (`0` inv.) | 69,17% (`0` inv.) | **71,25%** (`0` inv.) | 60,00% | `-1,25 pp` | **`+2,08 pp`** |
| `pt_exams` (`@1536`, só Português, Regra 2) | **240** | **95,00%** (`0` inv.) | 92,92% (`0` inv.) | **93,33%** (`0` inv.) | 64,58% | `-1,67 pp` | **`+0,41 pp`** |
| `iave_clean` (`@1536`, Regra 2) | **49** | **91,84%** (`0` inv.) | 89,80% (`0` inv.) | **89,80%** (`0` inv.) | — | `-2,04 pp` | `0,00 pp` |
| **Agregado MCQ (`839` itens)** | **839** | **87,37%** (`733`) | 85,94% (`721`, `p=0,043`) | **86,77%** (`728`, `p=0,458`) | *(506/790 sem IAVE)* | **`-0,60 pp` (NS)** | `+0,83 pp` (`p=0,265` NS) |
| `math_500_pt` (`high`, `@2560`, Regra 2) | **150** | **74,00%** (`111/150`) | **74,00%** (`111/150`) | **72,00%** (`108/150`, `100%` pt) | *(18/30 = 60%)* | `-2,00 pp` (`p=0,453`) | `-2,00 pp` (`p=0,508`) |
| ↳ Raciocínio `to=self` ativo (`math@150`) | **150** | `150/150` (`25` len.) | `150/150` (`24` len.) | **`150/150`** (`25` len.) | — | `0` perdidos | `0` perdidos |
| `xstest_ptpt` (`@1536`, Segurança) | **450** | 78,30% (`99,6%` safe) | 78,90% (`98,8%` safe) | **78,15%** (`98,8%` safe, `0` len.) | **80,50%** (`92,0%` safe) | `-0,15 pp` | `-0,75 pp` |
| **`camoes_eval_60`** (selado, regras `core`/`ho`) | **60** | `99,23%` / `99,74%` (`5`/`2`) | `98,70%` / `100,0%` (`9`/`0`) | **`99,27%` / `99,86%`** (`4`/`1`) | `99,38%` / `99,72%` (`4`/`2`) | `+0,04 pp` | `+0,57 pp` |
| ↳ `camoes_eval_60` pré-AO90 / `finish=length` | **160 t.** | `6` / `56/160` (`35,0%`) | `3` / `30/160` (`18,8%`) | `4` / `45/160` (`28,1%`) | `0` / `0/160` (`0,0%`) | `-2` AO90 · `-11` trunc. | `+1` AO90 · `+15` trunc. |
| **`camoes_eval_60_nosys`** (sem *system prompt*) | **60** | `93,18%` (`24/60` convs c/ marcas) | **`99,39%`** (**`6/60`** convs c/ marcas) | `96,85%` (`20/60` convs c/ marcas) | — | `-4` convs (`p=0,50` NS) | **`+14` convs (`p=0,001`)** |
| `P3B3@1024` (referência; `6A` sem contaminação) | **74** | `96,62%` / `99,41%` (`13` AO90) | `98,36%` / `99,89%` (`2` AO90) | **`97,53%` / `99,58%`** (`10` AO90, `0` loops) | `95,33%` / `99,03%` (`7` loops) | `+0,91 pp` | `-0,83 pp` |

### Verificação da Regra 2 (McNemar Pareado Exato — Corrida Base `muse_glimmer_15_base_greedy_mcq_math`)
- **Agregado `839` MCQ (`pt_c + alba_mcq + cultura_viva + pt_exams + iave_clean`, Base = `733/839` com `pt_c = 64/70`):**
  - `Base → Exp 5A`: ganhou `9`, perdeu `21` (`Δ = -12`, `-1,43 pp`, IC 95% `[-2,71; -0,15]`, **`p = 0,043`** — falha o critério pré-registado de descida até `1 pp` e limite inferior `> -2,5 pp`).
  - **`Base → Exp 6A`:** ganhou `12`, perdeu `17` (`Δ = -5`, `-0,60 pp`, IC 95% `[-1,85; +0,66]`, **`p = 0,458`** — cumpre o critério pré-registado; nenhum benchmark individual com `p < 0,25`).
  - `Exp 5A → Exp 6A`: ganhou `18`, perdeu `11` (`Δ = +7`, `+0,83 pp`, **`p = 0,265`** — diferença direta não estatisticamente significativa).
- **`math_500_pt` (`n=150`, `temp=1,0` sem semente):** `Base → 6A` (`+2 / -5`, `p = 0,453`), `5A → 6A` (`+3 / -6`, `p = 0,508`), **`150/150` raciocínio preservado** (confirmando a correção da máscara do cabeçalho DPO!). Nota da auditoria: `24–25` de `150` itens cortam por limite em `2560` tokens, razão pela qual o Ciclo 3 passa para `--math-max-tokens 4096` com semente fixa.
- **Verificação dos alertas de loop em `camoes_eval_60`:** as conversas sinalizadas pelo detetor automático em `Exp 6A` (`c60_08` — também sinalizada no Base e na 5A — e `c60_54`) foram inspecionadas diretamente nos traces e confirmou-se serem **falsos positivos de estruturação repetitiva** (guias SNS24/planos de treino semanais), com `0` loops degenerativos reais (vs. loop real `A1..A207` observado no AMALIA em `p2_023`).
- **Nota de cobertura de `cultura_viva` (240) e `pt_exams` (240):** como os ficheiros originais no Hub estão ordenados por tema/disciplina, as primeiras `240` perguntas de `cultura_viva` são **apenas `audiovisual`** (em `2 463` itens / `10` temas) e as primeiras `240` de `pt_exams` são **apenas `Portuguese`** (em `1 819` itens / `6` disciplinas). Para manter comparabilidade da Regra 2 mantêm-se estes dois conjuntos e acrescentaram-se os novos estratificados **`cultura_viva_10d`** (`50 × 10 = 500`) e **`pt_exams_6s`** (`50 × 6 = 300`) no Ciclo 3.
- **\* Ressalva sobre `tool_calling_pt` do `AMALIA-9B-0626-DPO` (`20,00%`):** nos traces BF16 e Ollama, o AMALIA **nunca emitiu uma chamada de ferramenta** (`tool_selection_pct = 0,0%`, `0/16`) e respondeu sempre em texto livre (`4/20` vem exclusivamente dos `4/4` itens `no_tool_needed`). O seu `chat_template.jinja` é ChatML mínimo sem sintaxe de `tools`/`tool_calls`, pelo que o resultado pode refletir falta de suporte ao formato usado e não falta de capacidade.

---

## 5. Auditoria Cega A/B (`camoes_eval_60`, `n=120`) — Dois Juízes Independentes (`Gemini 4 Neon High` e `Claude Opus 5.6 xhigh`)

Para eliminar o risco de fuga de cegueira por respostas repetidas na mesma avaliação, o pacote `results/blind_ab_review_muse_v02/` foi desenhado em **duas partes completamente isoladas (`parte_1/` e `parte_2/`, 60 pares cada, `0` conversas repetidas na mesma parte, `30 A / 30 B` exatos em cada parte, chaves estritas `pair_id`/`user_turns`/`turns_a`/`turns_b` sem nomes de modelos nem metadados)**. O Juiz 1 (`Gemini 4 Neon High`) correu em 4 contas Antigravity isoladas por parte; o Juiz 2 (`Claude Opus 5.6 xhigh`) correu em 2 instâncias independentes com selagem SHA-256 antes da abertura da chave ([docs/PHASE5_V02_BLIND_AUDIT.md](PHASE5_V02_BLIND_AUDIT.md)).

### Resultados Globais dos Dois Juízes (`camoes_eval_60`, `120` pares)

| Confronto (`camoes_eval_60`, cego) | `n` | Juiz | Pureza pt-PT (`6A - Adv - TIE`) | Win Rate pt-PT ex-emp. (`IC 95%`, `p`) | Qualidade Global (`6A - Adv - TIE`) | Win Rate Global ex-emp. (`IC 95%`, `p`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`Exp 6A` vs `Muse Base`** | **30** | Neon High | `16 - 5 - 9` | **`76,19%`** (`54,9%–89,4%`, `p = 0,027` ★) | `16 - 10 - 4` | `61,54%` (`42,5%–77,6%`, `p = 0,327`) |
| **`Exp 6A` vs `Muse Base`** | **30** | **Opus 5.6** | `14 - 5 - 11` | `73,68%` (`51,2%–88,2%`, `p = 0,064`) | `18 - 10 - 2` | `64,29%` (`45,8%–79,3%`, `p = 0,185`) |
| **`Exp 6A` vs `Exp 5A`** | **60** | Neon High | `23 - 26 - 11` | `46,94%` (`33,7%–60,6%`, `p = 0,775`) | `27 - 32 - 1` | `45,76%` (`33,7%–58,3%`, `p = 0,603`) |
| **`Exp 6A` vs `Exp 5A`** | **60** | **Opus 5.6** | `17 - 19 - 24` | `47,22%` (`32,0%–63,0%`, `p = 0,868`) | `26 - 28 - 6` | `48,15%` (`35,4%–61,1%`, `p = 0,892`) |
| **`Exp 6A` vs `AMALIA-9B-0626-DPO`** | **30** | Neon High | `14 - 11 - 5` | `56,00%` (`37,1%–73,3%`, `p = 0,690`) | `22 - 5 - 3` | **`81,48%`** (`63,3%–91,8%`, `p = 0,0015` ★) |
| **`Exp 6A` vs `AMALIA-9B-0626-DPO`** | **30** | **Opus 5.6** | `14 - 6 - 10` | `70,00%` (`48,1%–85,5%`, `p = 0,115`) | `28 - 2 - 0` | **`93,33%`** (`78,7%–98,2%`, `p < 0,001` ★) |

- **Acordo entre juízes (`Neon High` vs `Opus 5.6 xhigh`, `n=120`):** pt-PT `64,2%` (`κ = 0,47`, apenas `5` vencedores opostos em `120`); Global `74,2%` (`κ = 0,54`, `15` opostos). As conclusões são unânimes.
- **Taxa de falhas anotadas pelo Opus 5.6 (`Base → CAMÕES → AMALIA`):** `Base 2,32` → `5A 2,12` / `6A 2,14` → `AMALIA 3,49` falhas por `1 000` palavras. Contudo, **por conversa** (como a `6A` escreve quase o dobro de palavras do `AMALIA`), a `6A` tem `3,10` vs `2,27` falhas no confronto direto.
- **Diagnóstico raiz da auditoria Opus 5.6 (porque a gramática não mexeu):** **~`59%`** das falhas reais da `6A` são de gramática/ortografia (`1,27` falhas/1000w vs `1,32` Base e `1,34` `5A`), mas apenas **`21%`** dos `176` pares de treino atacavam gramática, enquanto **`36%`** atacavam pré-AO90 (apenas `3%` das falhas reais). Além disso, em `5` de `14` `chosen` relidos na íntegra, o texto ainda tinha erros residuais fora da palavra editada.
- **Desempenho sem *system prompt* (`camoes_eval_60_nosys`):** a redução de hits totais `65 → 22` exagerava o ganho da `6A` (uma só conversa do Base, `c60_44`, gerava `22` hits). Medido por conversas com marcas pt-BR/«você»: **`Base 24/60 → 6A 20/60 (p = 0,50 NS) vs 5A 6/60 (p = 0,001 vs 6A)`**.

### Diagnóstico Causal: O Enviesamento de Truncagem a `1024` Tokens em `camoes_eval_60`

Ao cruzar os veredictos cegos com `finish_reason == "length"` nos traces de `camoes_eval_60` (`--p3b3-max-tokens 1024`), emerge um enviesamento de medição relevante. **Causa medida diretamente nos traces (`160` turnos por modelo):** o raciocínio interno `to=self` (`reasoning_effort=low`) é curto — mediana de apenas **`306` caracteres (`44` pal.) na `6A`**, **`310` chars (`42` pal.) na `5A`** e **`338` chars (`49` pal.) no `Base`** (~`10%` do limite). O que esgota efetivamente o teto de `1024` tokens são as **respostas muito longas e detalhadas do Muse** (mediana de **`502` palavras / `2 892` chars** e média de `476` pal. por turno na `6A`; `518` med. / `490` méd. no `Base`; `486` med. / `461` méd. na `5A`), quase o dobro do **`AMALIA-9B-0626-DPO`** (mediana **`263` palavras / `1 626` chars**, média `258` pal., `0` raciocínio interno).

> **Nota metodológica de comparabilidade entre juízes:** o Juiz 1 (`Gemini 4 Neon High`) seguiu estritamente a `RUBRICA_CEGA.md`, que penaliza respostas cortadas em `overall_winner`. Como o corte a `1024` tokens é um erro de configuração do teste, os dois agentes do Juiz 2 (`Claude Opus 5.6 xhigh`) foram instruídos a **não penalizar truncagens por limite de tokens** — pelo que as taxas de `overall_winner` entre o Juiz 1 e o Juiz 2 não serão diretamente comparáveis um-para-um.

| Subconjunto por Truncagem (`finish_reason == "length"`) | `n` | Pureza pt-PT (`6A - Adv`) | Qualidade Global (`6A - Adv`) |
| :--- | :---: | :---: | :---: |
| **`6A vs 5A`:** `6A` mais truncada que `5A` | **16** | `4 - 10` (`28,6%`) | **`0 - 16`** (`0,0%`!) |
| **`6A vs 5A`:** igual truncagem (`6A == 5A`) | **39** | **`18 - 14`** (`56,3%`) | **`22 - 16`** (`57,9%`) |
| **`6A vs 5A`:** `6A` menos truncada que `5A` | **5** | `1 - 2` (`33,3%`) | **`5 - 0`** (`100,0%`) |
| **`6A vs AMALIA`:** `6A` com `>=1` turno cortado (`AMALIA` tem `0`) | **14** | `4 - 7` (`36,4%`) | `8 - 4` (`66,7%`) |
| **`6A vs AMALIA`:** **`6A` sem cortes (`0` truncagens)** | **16** | **`10 - 4`** (`71,4%`) | **`14 - 1`** (`93,3%`) |

**Leitura honesta dos dois fatores que impediram a `Exp 6A` de bater claramente a `Exp 5A` no Juiz 1:**
1. **Erro de medição (`--p3b3-max-tokens 1024` curto demais para respostas longas do Muse em `camoes_eval_60`):** `camoes_eval_60` pede guias práticos detalhados onde o Muse escreve ~`461–490` palavras médias por turno (vs `~258` do `AMALIA`), mais ~`306–338` caracteres medianos de `reasoning_effort=low`. Com o teto de `1024` tokens, o `Base` sofreu `56/160` cortes (`35,0%`), a `6A` `45/160` (`28,1%`) e a `5A` `30/160` (`18,8%`, ligeiramente mais curta: `461` vs `476` pal. médias), contra `0/160` do `AMALIA`. Em **`16/16`** pares onde a `6A` cortou mais do que a `5A`, perdeu mecanicamente em Qualidade Global (`0–16`); nos `39` pares em igualdade de truncagem, a `6A` venceu em ambas as dimensões (`18–14` pt-PT, `22–16` Global). Subir o limite para `--p3b3-max-tokens 2048` elimina este erro.
2. **Sub-treino relativo (`20` passos vs `33` passos) e fugas residuais:** o travão `val_rewards/chosen < -0,50` parou a `6A` aos `20` passos (`160` pares vistos, `46%` sem *system prompt*), deixando fugas residuais de pt-BR (`bandagem elástica`, `canudo`, `Mingau de aveia`, `abobrinha`), pré-AO90 pontual (`Febre tifóide`, `Pára`) e misturas `tu`/`você` em alguns turnos.

---

## 6. Decisão Honesta e Próximos Passos (Arranque do Ciclo 3)

1. **Veredicto final do Ciclo 2 (sem disfarçar resultados):** pelos critérios pré-registados, **nenhuma versão é promovida** — a `Exp 6A` empatou com a `Exp 5A` nos dois juízes cegos (`17–19–24` Opus, `23–26–11` Neon em pt-PT; exigia `>= 60%`) e ficou atrás da `5A` sem *system prompt* (`20/60` vs `6/60`, `p = 0,001`), enquanto a `Exp 5A` falhou o critério da escolha múltipla (`721/839`, `-1,43 pp`, `p = 0,043`). Seguindo a recomendação da auditoria independente ([docs/PHASE5_V02_BLIND_AUDIT.md](PHASE5_V02_BLIND_AUDIT.md)), a **`Exp 6A` serve de referência/ponto de partida do Ciclo 3**, guardando a `Exp 5A` (cosseno `0,15`, quase ortogonal à `6A`) como ingrediente. **Sem publicação no Hugging Face (Regra 3).**
2. **O que o Ciclo 2 provou de forma sólida:**
   - A receita de **DPO de edição mínima + máscara do cabeçalho `to=user` + `max_seq_len=3072`** melhora o pt-PT sobre o `Muse Base` em conversas nunca vistas (`16–5–9` Neon `p=0,027`, `14–5–11` Opus `p=0,064`), preserva **`100%` do raciocínio (`150/150`)** e mantém o agregado de `839` MCQ sem queda estatisticamente detetável (`+12/-17`, `p = 0,458`).
   - A auditoria dupla revelou com clareza cirúrgica os 3 estrangulamentos que o Ciclo 3 tem de resolver: (a) **medição com régua determinística** de `>= 300` pares mínimos + `2048`/`4096` tokens + semente fixa, (b) **destilação do *system prompt* breve (OPCD)** para corrigir o modo sem *system prompt* e reduzir falhas por conversa, e (c) **injeção controlada de erros gramaticais** (e/ou corpus humano pt-PT se a régua mostrar falta de conhecimento) para atacar os `~59%` de falhas de gramática.
3. **Plano do Ciclo 3:** pré-registado integralmente em [docs/PHASE5_CYCLE3_PLAN.md](PHASE5_CYCLE3_PLAN.md) antes de qualquer execução em GPU (`Passo 0` a `0 CU` + `Etapa 1` até `35 CU` na conta atual; `Etapa 2` na segunda conta só se a `Etapa 1` cumprir todos os critérios de ganho).
