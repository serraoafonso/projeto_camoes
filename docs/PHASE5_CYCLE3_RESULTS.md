# Fase 5 — Ciclo 3 (`CAMÕES-Muse-30B-v0.3-OPCD-Pilot`): Relatório da Etapa 1

> **Data:** 2026-12-22
> **Modelo base:** `meta-models/Muse-Glimmer-1.5-30B` (denso `30B`, BF16, `Apache-2.0`)
> **Ponto de partida (aluno & professor chat):** `CAMÕES-Muse-30B-v0.2-Exp6A` (`outputs/muse_exp6a_dpo`)
> **Professor replay técnico:** `Muse-Glimmer-1.5-30B` Base (`disable_adapter()`)
> **Hardware e custo acumulado (Etapa 1):** 1× `NVIDIA A100-SXM4-80GB` (`81 920 MiB`) em 2 sessões Colab — **`34,89 CU`** acumulados em `results/cycle3_stage1/cu_ledger.json` (teto rígido `35,0 CU`, `0` GPUs ativas confirmadas no final).
> **Estado oficial:** **«Treinado, por avaliar; sem promoção»** — o adaptador OPCD (`outputs/muse_c3_opcd_pilot_best`) está concluído e guardado no Mac, mas **ainda não existe qualquer medida de português (nem escolha múltipla)** do candidato porque a avaliação principal foi interrompida pelo teto de `35,0 CU`.

---

## 1. Resumo Executivo

A Etapa 1 do Ciclo 3 decorreu em duas sessões GPU sob o teto acumulado de `35,0 CU` (plano pré-registado e desvios documentados antes da 2.ª sessão em [PHASE5_CYCLE3_PLAN.md](PHASE5_CYCLE3_PLAN.md)):

1. **Professor breve validado em teste cego (`PASSED = true`, `0 s` de GPU parada):** em `40` conversas multi-turno novas na `Exp 6A`, o *system prompt* breve reduziu a mediana de palavras em **`-77,69%`** (`795,5 → 177,5` palavras, `0` cortes `finish=length`) e venceu o *system prompt* padrão no juiz cego `Gemini 4 Neon High` (2 lotes isolados × `20` pares, instrução pré-registada de neutralidade de comprimento): **`23–8–9` (`74,19%`, `p = 0,0107`)** em Qualidade Global e **`24–2–14` (`92,31%`, `p < 0,0001`)** em pureza pt-PT.
2. **Referência `Exp 6A @2048` medida e preservada:** subir o limite de `1024 → 2048` eliminou quase totalmente os cortes na `Exp 6A` (`camoes_eval_60`: `1/160` cortes por `length` vs `45/160` no Ciclo 2; `camoes_eval_60_nosys`: `0/160` cortes, `14/60` conversas com marcas).
3. **Piloto OPCD treinado integralmente e guardado no Mac (`outputs/muse_c3_opcd_pilot_best`):** `405` exemplos alinhados (`1` descartado, `0,25%`), `51` passos, `lr = 2,0e-5`, `max_seq_len = 4096`, `965 s`, pico **`68,1 GiB`** em A100 80 GB, `832` tensores (mesmas chaves da `6A`, `0` `NaN`).
4. **Avaliação incompleta por limite de `35,0 CU`:** apenas **`tool_calling_pt`** terminou (**`20/20 = 100,0%`** com **`20/20` raciocínio ativo**). `camoes_eval_60`, `camoes_eval_60_nosys` e os benchmarks de escolha múltipla foram cortados a meio pelo teto de `35,0 CU` e não gravaram resultados. **Não existe ainda evidência de melhoria em português; o modelo fica retido no estado «treinado, por avaliar; sem promoção».**

---

## 2. Registo Honesto das Duas Falhas da 1.ª Sessão (`22,84 CU`) e da Causa do Corte na 2.ª Sessão (`12,05 CU`)

| Sessão | Janela UTC | CU Gastos | O que ficou guardado | Falhas / Causa Raiz |
| :--- | :---: | ---: | :--- | :--- |
| **Sessão 1** (`s1-b5ec20cb`) | `10:41 → 12:22` | `22,84` | `BRIEF_TEACHER_VERDICT.json` (`PASSED`), `brief_teacher_40/`, `eval_6a_2048/` (`camoes_eval_60` e `nosys` `@2048`), médias de log do Passo 2 | **(a) Timeout do Passo 2 (Régua):** o KV cache fez *fallback* para *forward* completo por ruído numérico BF16 (`mean Δmargem 0,34–0,79 > 0,20 nats`); a régua imprimiu os 5 modelos no log mas excedeu o timeout de `1500 s` durante o bootstrap final, sem gravar `ruler_step2.json` (tratado como não-fatal). **(b) Falha `HTTP 400` nos rollouts `replay_tool`:** conversas de ferramentas com histórico enviavam `tool_calls[].function.arguments` como `dict` para o vLLM (que exige string JSON). Sem ensaio prévio de replay e tratando a exceção como fatal no driver curto, o runtime foi apagado às `12:22Z`, perdendo os rollouts de chat em curso. |
| **Sessão 2** (`s2-reduzida`) | `12:34 → 13:27` | `12,05` | `opcd_rollouts/` (`406` ex.), `opcd_train_summary.json`, adaptador `outputs/muse_c3_opcd_pilot_best` (`832` tensores, `0` NaN), `eval_opcd_mcq/scoreboard.json` (`tool_calling_pt 20/20`) | **Corte da avaliação pelo teto de `35,0 CU`:** o driver esperou ~`2,5 min` pelo download do adaptador antes de arrancar o vLLM, deixando tempo insuficiente antes dos `35,0 CU` (`34,89 CU` acumulados); `camoes_eval_60` e `camoes_eval_60_nosys` foram interrompidos a meio e não gravaram traces parciais, e a escolha múltipla não chegou a ser medida. |
| **Total Etapa 1** | — | **`34,89`** | Teto rígido `35,0 CU` respeitado; `0` GPUs ativas confirmadas | Correções de engenharia aplicadas logo a `0 CU` (secção 6). |

---

## 3. Passo 2 — Régua Determinística de Pares Mínimos (Apenas Médias de Log, Sem IC → Sem Decisão sobre a Soma)

Na Sessão 1, `score_minimal_pairs_ruler.py` avaliou os `276` pares imparciais (`Base + AMALIA`, com e sem *system prompt* = `552` avaliações por modelo, `max_seq_len=768`, `combination_type="cat"`), com sonda de `20` itens em `4,42 CU <= 5,0 CU`. Como o timeout de `1500 s` interrompeu o processo durante o cálculo do bootstrap final antes de gravar `ruler_step2.json`, dispomos **apenas das médias agregadas impressas no `driver.log`**, **sem intervalos de confiança nem desagregação `AMALIA-only`**. Consequentemente, **não há decisão sobre a soma `5A+6A`** (além disso, como pré-registado em [PHASE5_CYCLE3_PLAN.md](PHASE5_CYCLE3_PLAN.md) §2.2, `sum_1_1` tem o dobro da escala de peso e pode subir margem apenas por escala).

| Modelo / Composição (log `driver.log`, `n=552`) | Acerto (`margin > 0`) | Margem Média Global (nats) | `with_sp` (nats) | `no_sp` (nats) | Tempo |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Muse Base` (`base`) | `31,34%` | `-2,741` | `-2,7824` | `-2,7004` | `295,3 s`* |
| `Exp 6A` (`6a`) | `30,62%` | `-2,429` | `-2,3691` | `-2,4898` | `331,7 s` |
| `Exp 5A` (`5a`) | `35,87%` | `-1,873` | `-1,8976` | `-1,8475` | `332,3 s` |
| `0,7·5A + 0,7·6A` (`sum_07_07`, `cat`) | `33,33%` | `-1,930` | `-1,9069` | `-1,9524` | `255,8 s` |
| `1,0·5A + 1,0·6A` (`sum_1_1`, `cat`) | `38,77%` | `-1,452` | `-1,4265` | `-1,4785` | `255,8 s` |

*\* Nota: o tempo de `base` inclui também a passagem sobre os `200` pares injetados da Proposta 4, cujo resumo JSON não chegou a ser escrito antes do timeout.*

---

## 4. Composição Exata dos Dados e Curva de Treino OPCD (Sessão 2)

### 4.1 Dataset Final (`results/cycle3_stage1/opcd_rollouts/opcd_train_480.jsonl`, SHA-256 `2f5c95b2...`)
- **Total combinado:** **`406` exemplos** (`344` chat + `62` replay), dos quais **`405` alinhados** e **`1` descartado** no alinhamento (`0,25%`, conversa de 3 turnos; bem abaixo da trava de `10%`).
  - **Chat aluno sem *system prompt* (`reverse_kl`, `rollout_source="student_6a_nosys"`):** **`168`** exemplos, incluindo **`36` com marcas dos detetores** mantidos propositadamente com **`sft_alpha = 0`** (`29` `ptbr_core_mark`, `7` `pre_ao90_mark`, entre outros).
  - **Chat professor breve (`forward_kl`, `rollout_source="teacher_6a_brief"`):** **`176`** exemplos limpos (dos `370` prompts tentados no chat, `26` foram descartados: `14` truncagem de texto, `4` loops, `4` marcas pt-BR em `forward_kl`, `2` `finish=length`, `1` vazio, `1` inglês).
  - **Multi-turno no chat:** **`196/344 = 57,0%`** (`195/343` após alinhamento; acima do mínimo de `40%`).
  - **Replay técnico (`reverse_kl`, `rollout_source="student_6a"`, professor `Muse Base` via `disable_adapter()`):** **`62`** exemplos (**`26`** matemática + **`36`** *tool-calling*; `10` descartados em matemática: `9` `finish_length` e `1` loop).
- **Licenças registadas por fonte (`opcd_train_480_manifest.json`):** `apache-2.0` (`240`), `odc-by` (`89` — `bagaco3-shuffle` `54`, `WildChat-1M` só pedidos de utilizador `35`), `cc0-1.0` (`50`), `cc-by-4.0` (`24`), `mit` (`3`).

### 4.2 Hiperparâmetros e Curva de Treino (`results/cycle3_stage1/opcd_train_summary.json`)
- **Configuração:** LoRA BF16 (`student` e `teacher` inicializados de `outputs/muse_exp6a_dpo` sobre `Muse-Glimmer-1.5-30B` BF16 único em VRAM), `max_seq_len = 4096`, `epochs = 1,0`, `grad_accum = 8`, `lr = 2,0e-5` (cosseno + warmup), `sft_alpha = 0,05` (`0,0` nas `36` linhas marcadas), `AdamW8bit`, `51` passos completos em **`964,7 s`** (~`16,1 min`), pico **`68,1 GiB`** VRAM.
- **Adaptador final guardado:** `outputs/muse_c3_opcd_pilot_best` (`838 MB`, **`832` tensores**, mesmas chaves da `Exp 6A`, **`0` `NaN`**).

| Passo | `loss` | `kl` | `nll` | `grad_norm` | `lr` | VRAM Pico (GiB) | Tempo (s) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1/51` | `0,3003` | `0,2806` | `0,4258` | `2,95` | `4,00e-6` | `62,4` | `27,5` |
| `5/51` | `0,3932` | `0,3600` | `0,6632` | `1,67` | `2,00e-5` | `64,3` | `92,6` |
| `10/51` | `0,1777` | `0,1564` | `0,4726` | `63,96` | `1,96e-5` | `64,3` | `180,3` |
| `15/51` | `0,0885` | `0,0717` | `0,3359` | `1,75` | `1,82e-5` | `64,3` | `271,3` |
| `20/51` | `0,0984` | `0,0851` | `0,3549` | `0,76` | `1,58e-5` | `65,3` | `389,7` |
| `30/51` | `0,1106` | `0,0899` | `0,4574` | `1,84` | `9,32e-6` | `66,1` | `575,4` |
| `40/51` | `0,0941` | `0,0710` | `0,4635` | `13,19` | `3,17e-6` | `68,1` | `763,8` |
| `50/51` | `0,0725` | `0,0560` | `0,3794` | `0,79` | `9,00e-8` | `68,1` | `953,5` |
| `51/51` | `0,1131` | `0,0880` | `0,5023` | `0,79` | `2,00e-8` | `68,1` | `962,6` |

*(Ressalva obrigatória: os valores de `kl` acima são médias por bloco de passos sobre lotes distintos de treino, não sobre um conjunto fixo de validação.)*

---

## 5. Placar Parcial da Etapa 1 (`Muse Base → Exp 6A → v0.3-OPCD-Pilot → AMALIA-9B-0626-DPO`)

| Benchmark (`BF16`, `temp=0.0`) | Escala | `Muse Base Greedy` | `Exp 6A` (Ciclo 2 / `@2048`) | **`v0.3-OPCD-Pilot`** | `AMALIA-9B-0626-DPO` | Estado OPCD |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| `tool_calling_pt` (Regra 2) | **20/20** | `100,00%` | `100,00%` | **`100,00%`** (`20/20`, `20/20` rac.) | `20,00%`\* | **Concluído (`16,2 s`)** |
| `camoes_eval_60` (`@2048`, regras) | **60** | *(Base @1024: `99,23%`)* | `99,20%` (`5` core, `0` ho, `7` AO90, `1/160` len.) | **— (por avaliar)** | `99,38%` (`4` core, `0` AO90, `0` len.) | Cortado a meio pelo teto `35 CU` |
| `camoes_eval_60_nosys` (`@2048`, regras) | **60** | *(Base @1024: `93,18%`, `24/60`)* | `96,82%` (`23` core, `14/60` convs, `0/160` len.) | **— (por avaliar)** | — | Cortado a meio pelo teto `35 CU` |
| Agregado `839` MCQ (`@1536`, Regra 2) | **839** | `87,37%` (`733/839`) | `86,77%` (`728/839`) | **— (por avaliar)** | *(506/790 sem IAVE)* | Não medido |
| `cultura_viva_10d` / `pt_exams_6s` | **500 / 300** | — (por avaliar) | — (por avaliar) | **— (por avaliar)** | — (por avaliar) | Não medido |
| Juízo cego duplo (`camoes_eval_60 @2048`) | **60 pares** | — | — | **— (por avaliar)** | — | Aguarda traces |

*\* Ressalva `AMALIA tool_calling_pt`: `0/16` chamadas emitidas; ChatML sem sintaxe de `tools`.*

---

## 6. Correções de Engenharia Aplicadas a `0 CU` e Próximo Passo

Para impedir que interrupções por timeout ou limite de CU voltem a descartar trabalho já pago:
1. **Gravação incremental por modelo na régua (`scripts/score_minimal_pairs_ruler.py`):** grava atomicamente `out_json` (`is_partial: true`, `completed_specs`, `specs_summary` e `per_item`) logo que cada modelo termina, com suporte a `--resume` por modelo.
2. **Gravação incremental por conversa e `--resume` por conversa (`scripts/eval_qwen4_vllm.py`):** em `run_custom_multiturn_concurrent` (`camoes_eval_60`, `camoes_eval_60_nosys`, `camoes_eval_100`) e `run_p3b3_concurrent` (`p3b3`), cada conversa é anexada ao JSONL com `flush` + `fsync` assim que termina, e `--resume` reutiliza automaticamente as conversas válidas já presentes no ficheiro.

**Próximo passo (pendente de autorização do dono):** uma corrida curta **só de avaliação** do adaptador já guardado `outputs/muse_c3_opcd_pilot_best` (`camoes_eval_60`, `camoes_eval_60_nosys`, `839` MCQ, `cultura_viva_10d`, `pt_exams_6s`) seguida de auditoria cega dupla vs `Exp 6A @2048`. Como ultrapassa o teto inicial de `35,0 CU` (`34,89 CU` já gastos), **nenhuma GPU será ligada sem aprovação explícita do dono**.
