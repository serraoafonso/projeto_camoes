# Fase 5 — Ciclo 3 (`CAMÕES-Muse-30B-v0.3-OPCD-Pilot`): Relatório Completo da Etapa 1

> **Data:** 2026-12-22
> **Modelo base:** `meta-models/Muse-Glimmer-1.5-30B` (denso `30B`, BF16, `Apache-2.0`) — *o raciocínio e o tool-calling provêm integralmente do modelo base*
> **Ponto de partida (aluno & professor chat):** `CAMÕES-Muse-30B-v0.2-Exp6A` (`outputs/muse_exp6a_dpo`) · **Professor replay técnico:** `Muse-Glimmer-1.5-30B` Base (`disable_adapter()`)
> **Referência nacional:** `AMALIA-9B-0626-DPO` (ecossistema e benchmarks que tornam este trabalho possível)
> **Hardware e custo acumulado (Etapa 1):** 1× `NVIDIA A100-SXM4-80GB` (`81 920 MiB`) em 3 sessões Colab — **`42,05 CU`** acumulados em `results/cycle3_stage1/cu_ledger.json` (`0` GPUs ativas confirmadas; ver desvio de `+0,16 CU` na Sessão 3).
> **Estado oficial:** **Etapa 1 concluída — TODOS os 6 critérios pré-registados de desbloqueio da Etapa 2 cumpridos; SEM promoção nem release** (faltam validação no conjunto selado `camoes_eval_100`, matemática da Regra 2 e leitura humana nativa da Regra 3). Ver auditoria cega detalhada em [PHASE5_C3_BLIND_AUDIT.md](PHASE5_C3_BLIND_AUDIT.md).

---

## 1. Critérios Pré-Registados para Desbloquear a Etapa 2 — Todos Cumpridos

Avaliação do candidato **`CAMÕES-Muse-30B-v0.3-OPCD-Pilot`** (`outputs/muse_c3_opcd_pilot_best`) contra a referência `Exp 6A @2048` e `Muse Base`, segundo os critérios selados antes da corrida em [PHASE5_CYCLE3_PLAN.md](PHASE5_CYCLE3_PLAN.md):

| Critério Pré-Registado (Etapa 1 → Etapa 2) | Limiar Obrigatório | Resultado `v0.3-OPCD-Pilot` | Referência (`Base` / `6A @2048`) | Estado |
| :--- | :---: | :--- | :--- | :---: |
| Conversas com marcas sem *system prompt* (`camoes_eval_60_nosys`) | **`<= 10/60`** | **`0/60`** *(com SP: `2/60`)* | `6A @2048`: `11/60`\* *(com SP: `7/60`)* | **CUMPRIDO** |
| Falhas anotadas por conversa (`camoes_eval_60 @2048`) | **`<= 1,95`** | Opus **`1,85`** · Neon **`1,42`** | `6A`: Opus `3,15` · Neon `2,93` | **CUMPRIDO** |
| pt-PT cego vs `6A` (ambos os juízes) | **`>= 60%`** ex-emp. | Opus **`38–12–10 = 76,0%`** `[62,6; 85,7]` (`p=0,0003`) · Neon **`42–10–8 = 80,8%`** `[68,1; 89,2]` (`p<0,0001`) | — | **CUMPRIDO** |
| Qualidade Global cega vs `6A` | **`>= 45%`** ex-emp. | Opus **`28–31–1 = 47,5%`** `[35,3; 60,0]` · Neon **`28–28–4 = 50,0%`** `[37,3; 62,7]` | *(Empate estatístico)* | **CUMPRIDO** |
| Escolha múltipla (`839` itens) vs `Muse Base` (`733/839`) | Descida `<= 1,0 pp` e IC inf. `> -2,5 pp` | **`730/839` (`87,01%`)**, **`-0,36 pp`** IC `[-1,92; +1,21]`, `p = 0,77` | Base `733/839` (`87,37%`) · `6A` `728/839` (`86,77%`) | **CUMPRIDO** |
| Ferramentas e raciocínio | **`20/20`** e **`100%`** rac. | **`20/20`** (`20/20` rac.); MCQ **`839/839`** com raciocínio | Base `20/20` · `6A` `20/20` | **CUMPRIDO** |

*\* Nota de recontagem (consistência metodológica): um registo anterior indicava `14/60` para a `6A @2048` sem SP; recontados os dois modelos com o mesmo script unificado (`core`, `held-out` ou pré-AO90), os números comparáveis são **`0/60`** (`v0.3-OPCD`) vs **`11/60`** (`6A @2048`) sem SP, e **`2/60`** vs **`7/60`** com SP.*

---

## 2. Limitações Principais (Leitura Obrigatória Antes de Qualquer Decisão)

1. **O ganho por conversa vem em boa parte de escrever menos — a gramática continua por resolver:** a mediana de palavras por conversa caiu de `1 323 → 569` com SP e de `1 454 → 449` sem SP (`0` cortes, `0` loops). **Por 1000 palavras, `v0.3-OPCD` NÃO é mais limpo do que a `6A`** (Opus `3,20 vs 2,33`; Neon `2,45 vs 2,17`) e tem densidade semelhante à do `AMALIA-9B` (Opus `3,26 vs 3,35`; Neon `2,28 vs 2,69`).
2. **Qualidade Global contra a `6A` é empate:** os intervalos de confiança (`[35,3; 60,0]` Opus; `[37,3; 62,7]` Neon) não excluem uma ligeira perda de detalhe.
3. **`camoes_eval_60` é o conjunto de desenvolvimento:** já usado em vários ciclos; falta confirmar generalização no conjunto selado **`camoes_eval_100`**.
4. **Regra 2 e Regra 3 pendentes:** falta avaliar **matemática (`math_500_pt`)** e realizar **leitura humana cega por falantes nativos de pt-PT**. **Não há promoção nem release no Hugging Face.**
5. **Limitações da auditoria LLM:** só juízes LLM avaliaram os 120 pares; contra o `AMALIA-9B` a cegueira é fraca (estilo reconhecível). No protocolo de leitura, o Opus `parte_1` gravou 4 pares (`c1_045`–`c1_048`) sem texto à vista e releu-os antes de selar; o Opus `parte_2` usou dois lotes maiores.
6. **Falsos negativos do detetor automático:** apesar de `0/60` marcas sem SP no detetor, uma leitura direta de 3 conversas revelou falhas reais não detetadas («Boletim de Ocorrência», «ligas-na», «Assinai os dois» e uma lei mal citada).

---

## 3. Registo Honesto das 3 Sessões GPU e Desvios (`42,05 CU` Acumulados, `0` GPUs Ativas)

| Sessão | Janela UTC | CU Gastos | Artefactos Guardados | Incidentes / Desvios Registados |
| :--- | :---: | ---: | :--- | :--- |
| **Sessão 1** (`s1-b5ec20cb`) | `10:41 → 12:22` | `22,84` | `BRIEF_TEACHER_VERDICT.json` (`PASSED`), `brief_teacher_40/`, `eval_6a_2048/`, médias de log do Passo 2 | **(a) Timeout Passo 2 (Régua):** KV fez fallback por ruído BF16 (`0,34–0,79 > 0,20 nats`); concluiu os 5 modelos no log mas cortou no bootstrap aos `1500 s` (não-fatal, sem JSON/IC). **(b) `HTTP 400` em `replay_tool`:** `arguments` enviado como `dict` ao vLLM; sem ensaio prévio de replay e fatal no driver curto, apagou o runtime perdendo os rollouts de chat em curso. |
| **Sessão 2** (`s2-reduzida`) | `12:34 → 13:27` | `12,05` | `opcd_rollouts/` (`406` ex.), `opcd_train_summary.json`, `outputs/muse_c3_opcd_pilot_best` (`832` tensores, `0` NaN), `tool_calling_pt 20/20` | **Corte da avaliação pelo teto `35,0 CU`:** espera de ~`2,5 min` pelo download do adaptador antes de arrancar vLLM deixou `camoes_eval_60`, `nosys` e MCQ incompletos (`34,89 CU` acumulados). |
| **Sessão 3** (`s3-avaliacao`, autorizada até `41,89 CU`) | `13:51:03 → 14:22:51` | `7,16` | `eval_opcd_sp/`, `eval_opcd_nosys/`, `eval_opcd_mcq/`, `eval_opcd_mcq2/`, `eval_opcd_cultura_viva_10d/`, `eval_opcd_pt_exams_6s/` | **Desvio de `+0,16 CU` sobre o teto `41,89 CU` (`42,05` total):** `HTTP 429` no limite por minuto de `execute_code` (agravado por um 2.º processo a consultar em paralelo) prendeu o driver; a GPU foi apagada manualmente com `0` runtimes confirmados. |
| **Total Etapa 1** | — | **`42,05`** | Avaliação completa (exceto matemática) + 4 juízes cegos selados | `0` GPUs ativas; correções de gravação incremental já integradas em `main`. |

---

## 4. Placar Completo da Etapa 1 (`Muse Base → Exp 5A → Exp 6A → v0.3-OPCD-Pilot → AMALIA-9B-0626-DPO`)

*(Raciocínio e ferramentas provêm do modelo base `Muse-Glimmer-1.5-30B`; o pós-treino CAMÕES atua na consistência pt-PT, concisão e eliminação de deriva sem *system prompt*.)*

| Benchmark (`BF16`, `temp=0.0`) | Escala | `Muse Base Greedy` | `Exp 5A` (Ciclo 1) | `Exp 6A` (Ciclo 2 / `@2048`) | **`v0.3-OPCD-Pilot`** | `AMALIA-9B-0626-DPO` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `tool_calling_pt` (Regra 2) | **20/20** | `100,00%` | `100,00%` | `100,00%` | **`100,00%`** (`20/20`, `20/20` rac.) | `20,00%`\* |
| `alba_mcq` (`@1536`, Regra 2) | **240** | `92,50%` (`222`) | `92,92%` (`223`) | `93,33%` (`224`) | **`93,33%`** (`224/240`) | `62,92%` (`151`) |
| `pt_c` (`@1536`, corrida unificada) | **70** | `91,43%` (`64`) | `92,86%` (`65`) | `92,86%` (`65`) | **`92,86%`** (`65/70`) | `80,00%` (`56`) |
| `pt_exams` (`@1536`, **só Português**) | **240** | `95,00%` (`228`) | `92,92%` (`223`) | `93,33%` (`224`) | **`93,75%`** (`225/240`) | `64,58%` (`155`) |
| `cultura_viva` (`@1536`, **só audiovisual**) | **240** | `72,50%` (`174`) | `69,17%` (`166`) | `71,25%` (`171`) | **`71,67%`** (`172/240`) | `60,00%` (`144`) |
| `iave_clean` (`@1536`, Regra 2) | **49** | `91,84%` (`45`) | `89,80%` (`44`) | `89,80%` (`44`) | **`89,80%`** (`44/49`) | *(sem par)* |
| **Agregado MCQ (`839` itens)** | **839** | **`87,37%`** (`733`) | `85,94%` (`721`, `p=0,043`) | `86,77%` (`728`, `p=0,458`) | **`87,01%`** (`730`, `-0,36 pp`, `p=0,77`, `839/839` rac.) | *(506/790 vs `686/790` OPCD)* |
| `cultura_viva_10d` (estrat. 10 temas)\*\* | **500** | — | — | — | **`74,60%`** (`373/500`; 2.ª corrida `366/500 = 73,2%`, ruído `1,4 pp` a `temp=0`) | — |
| `pt_exams_6s` (estrat. 6 disciplinas)\*\* | **300** | — | — | — | **`95,67%`** (`287/300`) | — |
| `math_500_pt` (`high`, Regra 2) | **150** | `74,00%` (`111`) | `74,00%` (`111`) | `72,00%` (`108`) | **— (pendente Etapa 2)** | *(18/30 = 60%)* |
| `camoes_eval_60` (`@2048`, marcas / med. pal.) | **60** | *(Base @1024: `5` core)* | — | `7/60` · `1 323` pal. | **`2/60`** · **`569` pal.** (`0` cortes, `0` loops) | `4` core · `0` cortes |
| `camoes_eval_60_nosys` (`@2048`, marcas / med. pal.) | **60** | *(Base @1024: `24/60`)* | *(5A @1024: `6/60`)* | `11/60` · `1 454` pal. | **`0/60`** · **`449` pal.** (`0` cortes, `0` loops) | — |
| **Cega vs `6A` — Opus 5.6 (`n=60`)** | **60** | — | — | ref. (`3,15` /conv · `2,33` /1000w) | **pt-PT `38–12–10` (`76,0%`, `p=0,0003`) · Global `28–31–1` (`47,5%`)** · `1,85` /conv · `3,20` /1000w | — |
| **Cega vs `6A` — Neon High (`n=60`)** | **60** | — | — | ref. (`2,93` /conv · `2,17` /1000w) | **pt-PT `42–10–8` (`80,8%`, `p<0,0001`) · Global `28–28–4` (`50,0%`)** · `1,42` /conv · `2,45` /1000w | — |
| **Cega vs `AMALIA` — Opus 5.6 (`n=60`)** | **60** | — | — | — | **pt-PT `43–14–3` (`75,4%`, `p=0,0002`) · Global `56–4–0` (`93,3%`)** · `1,88` /conv · `3,26` /1000w | ref. (`2,30` /conv · `3,35` /1000w) |
| **Cega vs `AMALIA` — Neon High (`n=60`)** | **60** | — | — | — | **pt-PT `45–9–6` (`83,3%`, `p<0,0001`) · Global `55–5–0` (`91,7%`)** · `1,32` /conv · `2,28` /1000w | ref. (`1,85` /conv · `2,69` /1000w) |

*\* Ressalva `AMALIA tool_calling_pt`: `0/16` chamadas emitidas; ChatML sem sintaxe de `tools`. \*\* `cultura_viva_10d` e `pt_exams_6s` ainda sem corrida de referência nos restantes modelos.*

---

## 5. Professor Breve, Passo 2 (Régua) e Detalhes do Treino OPCD

### 5.1 Teste Cego do Professor Breve (`n = 40`, `BRIEF_TEACHER_VERDICT.json`)
- **Comprimento (`0` cortes `finish=length`):** mediana `795,5 → 177,5` palavras (**`-77,69%`**).
- **Juiz Cego `Gemini 4 Neon High` (2 lotes isolados × `20` pares, regra neutra de comprimento):** Qualidade Global **`23–8–9` (`74,19%`, `p = 0,0107`)** e pt-PT **`24–2–14` (`92,31%`, `p < 0,0001`)** → **`PASSED = true`**.

### 5.2 Passo 2 — Régua de Pares Mínimos (Apenas Médias de Log, Sem IC → Sem Decisão sobre a Soma)
Como o timeout de `1500 s` interrompeu o bootstrap antes de gravar `ruler_step2.json`, existem apenas as médias agregadas do `driver.log` (`276` pares imparciais × 2 modos = `552` avaliações, `combination_type="cat"`), **sem IC nem decisão sobre `5A+6A`**:
- `base`: `31,34%` (média `-2,741` nats: `with_sp -2,782`, `no_sp -2,700`)
- `6a`: `30,62%` (média `-2,429` nats: `with_sp -2,369`, `no_sp -2,490`)
- `5a`: `35,87%` (média `-1,873` nats: `with_sp -1,898`, `no_sp -1,848`)
- `sum_07_07`: `33,33%` (média `-1,930` nats: `with_sp -1,907`, `no_sp -1,952`)
- `sum_1_1`: `38,77%` (média `-1,452` nats: `with_sp -1,427`, `no_sp -1,479`) *(efeito de escala dupla, não prova superioridade)*.

### 5.3 Composição Exata do Dataset e Curva de Treino (`opcd_train_summary.json`)
- **Dataset (`opcd_train_480.jsonl`, SHA-256 `2f5c95b2...`):** **`406` exemplos** (`168` chat aluno sem SP em `reverse_kl`, `36` deles com marcas e `sft_alpha=0`; `176` chat professor breve em `forward_kl`; `26` matemática + `36` ferramentas gerados pela `6A` com professor `Base` via `disable_adapter()`). **`57,0%`** multi-turno no chat (`196/344`). **`1` descartado** no alinhamento (`0,25%`, 3 turnos) → **`405` treinados**. Licenças: `apache-2.0` (`240`), `odc-by` (`89`), `cc0-1.0` (`50`), `cc-by-4.0` (`24`), `mit` (`3`).
- **Treino:** LoRA BF16 (`student` e `teacher` inicializados da `6A`), `max_seq_len = 4096`, `lr = 2,0e-5`, `grad_accum = 8`, `epochs = 1,0`, `51` passos em `964,7 s`, pico **`68,1 GiB`** VRAM. Adaptador guardado em `outputs/muse_c3_opcd_pilot_best` (`832` tensores, mesmas chaves da `6A`, `0` `NaN`).
- **KL médio por bloco de passos** *(lotes distintos de treino, não validação fixa)*: passo 1 `0,2806` → passo 5 `0,3600` → passo 10 `0,1564` → passo 15 `0,0717` → passo 20 `0,0851` → passo 30 `0,0899` → passo 40 `0,0710` → passo 50 `0,0560` → passo 51 `0,0880`.

---

## 6. Próximos Passos (Etapa 2 — Condicional à Autorização do Dono)

Todos os critérios da Etapa 1 estão cumpridos, desbloqueando o desenho da **Etapa 2** ([PHASE5_CYCLE3_PLAN.md](PHASE5_CYCLE3_PLAN.md) §5), com foco explícito nas lacunas confirmadas pela auditoria:
1. **Atacar a densidade gramatical (~59% das falhas reais, ainda por resolver por 1000 palavras)** — Proposta 4 sobre texto humano pt-PT limpo (com gate `>= 95/100` antes de treinar) ou Proposta 5 após diagnóstico de margem.
2. **Validar fora do conjunto dev:** corrida cega no conjunto selado **`camoes_eval_100`** (`50` com / `50` sem SP) + **matemática `math_500_pt`** (`@4096`, semente fixa — Regra 2) + referências de `cultura_viva_10d` / `pt_exams_6s`.
3. **Leitura humana cega por falantes nativos de pt-PT** (Regra 3) obrigatória antes de qualquer promoção ou publicação no Hugging Face.
