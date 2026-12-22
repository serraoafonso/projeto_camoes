# Fase 5 — Plano Pré-Registado do Ciclo 3 (`CAMÕES-Muse-30B-v0.3`)

> **Data de pré-registo:** 2026-12-22 (redigido e selado em Git **antes** de qualquer execução do Passo 0 ou uso de GPU no Ciclo 3)
> **Modelo base:** `meta-models/Muse-Glimmer-1.5-30B` (denso `30B`, BF16, `Apache-2.0`)
> **Referências de partida:** `CAMÕES-Muse-30B-v0.2-Exp6A` (`outputs/muse_exp6a_dpo`, recomendação de ponto de partida da auditoria `docs/PHASE5_V02_BLIND_AUDIT.md`) + `CAMÕES-Muse-30B-v0.1-Exp5A` (`outputs/muse_exp5a_dpo`, ingrediente quase ortogonal — cosseno `0,15` — com forte desempenho sem *system prompt*) + `AMALIA-9B-0626-DPO` (referência nacional).
> **Orçamento confirmado:** **`50 CU`** na conta Google atual (reserva obrigatória `15 CU` → teto operacional da **Etapa 1 = `35,0 CU`**) + **`~78 CU`** numa segunda conta Google (exige login do dono; reserva `15 CU` → teto operacional da **Etapa 2 = `63,0 CU`**, **SÓ desbloqueada se a Etapa 1 cumprir todos os critérios de ganho**).
> **Regra de cegueira (Regra D):** NUNCA escrever resultados, taxas de corte ou pistas do Ciclo 3 em `AGENTS.md` ou `CLAUDE.md` antes de todos os juízes cegos terminarem.

---

## 1. Diagnóstico Herdado do Ciclo 2 (`docs/PHASE5_V02_BLIND_AUDIT.md`)

A auditoria independente dupla (`Gemini 4 Neon High` + `Claude Opus 5.6 xhigh`, `n=120` em `camoes_eval_60`) estabeleceu quatro factos que definem o desenho do Ciclo 3:

1. **A gramática (~`59%` das falhas reais) não mexeu em nenhuma versão CAMÕES** (`Base 1,32` → `5A 1,34` → `6A 1,27` falhas/1000w), porque apenas `21%` dos pares de treino atacavam gramática enquanto `36%` atacavam pré-AO90 (`3%` das falhas).
2. **Sem *system prompt*, a `6A` quase não melhora o Base** (`Base 24/60` → `6A 20/60`, `p=0,50`) enquanto a `5A` desce para `6/60` (`p=0,001`).
3. **Por conversa, o AMALIA tem menos falhas (`2,27` vs `3,10` da `6A`)** porque a `6A` escreve quase o dobro (~`476` vs `258` palavras médias/turno), causando ainda cortes a `1024` tokens (`45/160` vs `0/160`).
4. **Os detetores automáticos por regras apanham apenas ~`5%` das falhas reais**, e a matemática a `2560` tokens / `temp=1,0` sem semente corta `~17%` dos itens.

---

## 2. Desenho das Cinco Propostas e Decisão Explícita Professor/Aluno na Destilação (OPCD)

### 2.1 Proposta 1 — Régua Determinística de Pares Mínimos (`746` totais; subconjunto imparcial `276` Base+AMALIA)
- **Objetivo:** medir com sinal determinístico `ΔlogP = log P(certo | contexto) - log P(errado | contexto)` (em nats, soma e normalizado por token) nas falhas reais anotadas nas duas auditorias cegas (`v01` em `P3B3` e `v02` em `camoes_eval_60`), **pontuando cada par tanto COM como SEM *system prompt* (`with_sp` + `no_sp`)**, com contexto `<= 768` tokens e reutilização verificada de KV cache no prefixo comum (`DynamicCache.crop`).
- **Correção de viés de origem (pré-registada antes de qualquer corrida GPU):** cada par da régua nasceu de uma falha de um modelo específico (`5A: 255`, `6A: 215`, `Base: 138`, `AMALIA: 138`), pelo que esse modelo perde nele por construção. Portanto:
  1. **Validação/refutação da régua (`5A` e `6A` vs `Muse Base`):** medida **exclusivamente nos `138` pares de origem `AMALIA-9B-0626-DPO`** (`amalia_only`), em `pt_br` e global. Se `5A` e `6A` não ficarem acima do `Base` em `pt_br` (diferença média de margem emparelhada `> 0`), a régua é descartada.
  2. **Seleção entre `5A`, `6A`, somas e destilado:** medida **exclusivamente nos `276` pares imparciais `Base + AMALIA`** (`with_sp` + `no_sp` = `552` avaliações por modelo), decidindo por **diferença média de margem emparelhada com IC 95% por *cluster bootstrap* sobre os `276` `base_id` independentes (`n_boot = 5 000`)**, e não apenas por taxa de acerto.
- **Trava de custo:** mede os primeiros `20` itens no `base` e aborta automaticamente (`exit 2`) se a projeção total exceder **`5,0 CU`**.
- **Isolamento estrito:** a régua **nunca entra no treino**. `camoes_eval_60` passa a conjunto de desenvolvimento; o teste cego final passa para **`camoes_eval_100`** (`100` conversas, `50` com / `50` sem *system prompt*).
- **Diagnóstico causal (decide entre Proposta 4 e Proposta 5 na Etapa 2):** mede `200` pares injetados regenerados (sem regras `se_*`) no `Base` — se `>= 20%` ficarem `< 3 nats`, escolhe-se Proposta 4 (reconstruída sobre texto humano pt-PT no Mac em paralelo com a GPU); caso contrário entra Proposta 5.

### 2.2 Proposta 2 — Composição Exata de Adaptadores `5A` + `6A` (`combination_type="cat"` e `--weights`)
- Como `5A` e `6A` são quase ortogonais (cosseno `0,15`), avaliam-se exatamente `base`, `5a`, `6a`, `1,0·5A + 1,0·6A` e `0,7·5A + 0,7·6A` na régua imparcial (`276` itens, `with_sp` + `no_sp`), usando **`add_weighted_adapter(..., combination_type="cat")`** (erro `0%` vs `~111%` de termos cruzados em `"linear"`) e fusão ponderada via `merge_muse_lora_for_vllm.py --weights` (ex.: `--weights 0.7 0.7`).
- **Critério de aprovação:** uma soma só avança se superar **tanto `5A` como `6A`** na diferença média de margem emparelhada nos `276` itens imparciais com limite inferior do IC 95% por bootstrap `> 0`. *(Nota de interpretação: como `1,0+1,0` tem o dobro da escala de peso, pode ganhar em margem média na régua apenas por escala — passar na régua dá direito a avaliação completa em vLLM/cega, não prova superioridade.)*

### 2.3 Proposta 3 — Destilação de *System Prompt* Breve (OPCD, fora do DPO): **Definição Explícita de Professor, Aluno e Rollouts**
- **Aluno (`Student`):** **parte da `Exp 6A`** (adaptador `"student"` inicializado de `outputs/muse_exp6a_dpo` sobre o `Muse-Glimmer-1.5-30B` BF16 único em VRAM), recebendo prompts **sem *system prompt*** nos `85%` de `kind == "chat"` e prompts padrão nos `15%` de `kind == "replay"`.
- **Professor (`Teacher`):**
  - Em `kind == "chat"` (`85%`): **`Exp 6A` congelada** (`"teacher"` no mesmo modelo em VRAM) com `MUSE_BRIEF_PTPT_SYSTEM_PROMPT`.
  - Em `kind == "replay"` (`15%` matemática + *tool-calling*): **`Muse Base` puro (`disable_adapter()`)** — âncora direta da Regra 2.
- **Origem e mistura dos `~480` rollouts do piloto (`scripts/generate_cycle3_opcd_rollouts.py`):**
  - **`~408` rollouts `kind == "chat"` gerados pela própria `Exp 6A`** (no Passo 3, com `merged_6a` ainda carregada após aprovação do professor breve):
    - **50% (`~204`) gerados pelo aluno (`6A` sem SP) → `kl_mode = "reverse_kl"`**;
    - **50% (`~204`) gerados pelo professor (`6A` com *brief SP*) → `kl_mode = "forward_kl"`** (ensina o aluno a parar mais cedo / ser mais conciso);
    - **`>= 40%` multi-turno (`2`–`3` turnos)** com os turnos anteriores gerados pela própria `6A` (pool com `55%` multi-turno para folga).
  - **`~72` rollouts `kind == "replay"` gerados pelo `Muse Base`** (no Passo 4: `36` matemática `effort=high @4096` + `36` *tool-calling* validado sem sequências `user -> tool`).
  - **Filtro de limpeza obrigatório nos rollouts:** descartam-se sempre respostas com `finish_reason == "length"`, truncagens e loops degenerados. Em **`forward_kl`** (professor), descartam-se também respostas com marcas dos detetores (`core` pt-BR, pré-AO90, scripts estrangeiros); em **`reverse_kl`** (aluno), **mantêm-se as respostas com marcas pt-BR/pré-AO90** (contabilizadas no manifesto) aplicando **`sft_alpha=0` nessas linhas**, porque é precisamente nesses erros que o professor corrige o aluno sem o NLL imitar o texto errado. A seleção final é estratificada por fonte e número de turnos com semente fixa, e o `combine` falha explicitamente se ficar abaixo de `350` exemplos de chat ou `< 40%` multi-turno.
- **Treino e seleção pela régua (`--max-seq-len 4096 --max-drop-pct 10.0 --save-every 20`):** `~480` exemplos / `grad_accum=8` = `~60` passos (janela `4096` evita descartar conversas de 3 turnos por truncagem à direita; aborta antes do 1.º passo se descartar `> 10%` e regista descartes por n.º de turnos) → checkpoints guardados aos passos `20`, `40` e `final` (**3 pontos** avaliados na régua imparcial, com custo incluído no Passo 5).
- **Teste de refutação do professor breve (Passo 3a, em paralelo com avaliação da `6A` @2048):**
  - `40` prompts multi-turno novos gerados na `6A` (`brief SP` vs `standard SP`).
  - **Instrução obrigatória pré-registada para o juiz cego Neon High (antes de ver qualquer par):** *«O comprimento, por si só, não conta a favor nem contra. Uma resposta mais curta que resolve o pedido vale tanto como uma longa; penaliza só se faltar algo de que a pessoa precisa. Não penalizes texto cortado no fim.»*
  - **Cai (aborta OPCD)** se: (a) a mediana de palavras **não descer `>= 25%`**, **OU** (b) perder em Qualidade Global cega (Neon High paralelo no Mac) em **`> 55%` dos pares decididos**.

### 2.4 Proposta 4 — Injeção Controlada de Erros Gramaticais e de Registo (`scripts/generate_grammar_error_pairs.py`)
- **Mecanismo:** parte de respostas verificadas limpas em pt-PT (excluindo estritamente `camoes_eval_60` e `camoes_eval_100`) e injeta 1–2 erros realistas de alta prevalência na auditoria (`concordância de género`, `regência verbal/nominal`, `imperativo negativo`, `infinitivo flexionado`, `colocação pronominal/clíticos`, `mistura tu/você`, `porquê vs porque`), construindo pares `(chosen=limpo, rejected=injetado)` para DPO focado nos tokens de *diff*.
- **Controlo de qualidade no Passo 0 (0 CU):** `100` pares sorteados lidos integralmente (`chosen` + `rejected` completos!) por agentes Neon High — **só avançam para treino com `>= 95/100` certos**.
  - **Resultado honesto do Passo 0 (`v1`, `qa_audit_100_summary.json`):** **`50/100` (`50,0%` — REPROVADO no gate `>= 95/100`)**. Causas-raiz medidas: (a) `injection_ok = 86/100`, com `70/70` (`100%`) nas 5 regras centrais (`clitic_proclisis`, `gender_agreement`, `imperative_neg`, `por_que_interrogative`, `regencia`), mas `0/12` em `se_fores`/`se_quiseres` (regras já removidas do gerador); (b) **`chosen_integral_ptpt = 58/100`** (`42%` das respostas *on-policy* `sft_train_clean` do Muse Base contêm erros gramaticais/pt-BR invisíveis aos detetores). Consequentemente, **`v1` não entra em treino DPO**: usa-se apenas a injeção corrigida no diagnóstico de margem da Etapa 1 (`~1 CU`), e caso a Proposta 4 seja escolhida para a Etapa 2, o conjunto de treino será reconstruído sobre **textos humanos pt-PT permissivos** (`Your Europe`, `ParlaMint-PT`, `Bagaço3`) filtrados com **LanguageTool `pt-PT == 0`** e reauditado até **`>= 95/100`** antes de treinar.
- **Teste de refutação em GPU (no Passo 2 da Etapa 1):** medir a margem (`log P(chosen) - log P(rejected)`) de **`200` pares injetados regenerados** (sem regras `se_*`) no `Muse Base`. **Cai se menos de `20%` dos pares ficarem abaixo de `3 nats`** (sinal de erros demasiado óbvios).

### 2.5 Proposta 5 (Aposta condicional da Etapa 2) — Texto Humano pt-PT Limpo da Fase 4
- Só entra na Etapa 2 se a régua + teste de margem da Proposta 4 mostrarem que falta conhecimento gramatical (e com `1M` tokens de teste primeiro: **cai se a gramática na régua não subir `>= 5` pontos**; inclui replay obrigatório de raciocínio/ferramentas para não repetir a regressão da `5B`).

---

## 3. Protocolo Passo 0 (Local, 0 CU, Sem GPU) — Estado e Verificações Executadas

1. `docs/PHASE5_CYCLE3_PLAN.md` (este documento) pré-registado antes de qualquer uso de GPU.
2. **Régua `data/benchmarks/ptpt_minimal_pairs_ruler/ruler.jsonl` (SHA-256 `ca7f1d43...`):** **`746` pares mínimos verificados** (`>= 300`; `297` `grammar`, `223` `pt_br`, `96` `calque_foreign`, `50` `pre_ao90`, `44` `corrupted_word`, `36` `tu_voce`; `465` confirmados por ambos os juízes) extraídos das notas das auditorias `v01` e `v02` com contexto real dos traces e origem registada. Nunca entra no treino.
3. **`data/benchmarks/camoes_eval_100/conversations.jsonl` + `SHA256SUMS` (`41ed5e01...`):** `100` conversas novas (2–3 turnos, `268` turnos, `20` domínios × `5`, `50` `use_system_prompt: true` / `50` `false`), escritas por um agente isolado que nunca viu falhas nem testes, verificadas com **`0` sobreposições de *13-grams* e *8-grams***.
4. **Novos conjuntos estratificados de cultura e exames (`data/benchmarks/stratified_mcq/`):** mantendo `cultura_viva` (primeiros `240` = só `audiovisual`) e `pt_exams` (primeiros `240` = só `Portuguese`) para comparabilidade da Regra 2, acrescentaram-se **`cultura_viva_10d`** (`50 × 10` domínios = `500`, SHA-256 `ff873bae...`) e **`pt_exams_6s`** (`50 × 6` disciplinas = `300`, SHA-256 `48410e8e...`) com `seed=20261222`. Confirmou-se que a descontaminação por *13-grams* já cobre os ficheiros inteiros (`2 463` e `1 819` perguntas).
5. **Código novo/atualizado com testes unitários + execução ponta-a-ponta em CPU/MPS com modelo minúsculo (`tests/test_cycle3_passo0.py`) + validação com tokenizer REAL do Muse (`scripts/verify_muse_real_tokenizer.py`):**
   - `scripts/score_minimal_pairs_ruler.py` (`combination_type="cat"` com 0% erro cruzado, `with_sp` + `no_sp`, filtro `--origins unbiased`, *cluster bootstrap* por `base_id`, KV cache de prefixo partilhado verificado, sonda 20 itens / trava `5,0 CU`, diagnóstico `200` pares injetados).
   - `scripts/merge_muse_lora_for_vllm.py` (`--weights` para fusão ponderada exata `w1·Δ5A + w2·Δ6A`, ex. `0,7+0,7`).
   - `scripts/generate_grammar_error_pairs.py` (regras `se_*` removidas; `injected_grammar_pairs.jsonl` regenerado com `0` ocorrências `se_*`), `scripts/build_cycle3_opcd_prompts.py` (`brief_teacher_40_prompts.jsonl` + `opcd_480_prompts.jsonl`, `55%` multi-turno, `0` sequências `user -> tool`) e `scripts/generate_cycle3_opcd_rollouts.py` (modos `brief_teacher_40`, `chat_6a` 50/50 `reverse_kl`/`forward_kl`, `replay_base` e `combine`, com filtros e contagem de descartes).
   - `scripts/train_muse_opcd.py` (destilação multi-adaptador `student` + `teacher_6a` + `Base` replay, falha explícita sem `kind`, `kl_mode` por linha, `--save-every 20`, seleção pela régua em 3 checkpoints).
   - `scripts/train_muse_dpo.py` (`--save-every 20` + `--disable-chosen-reward-stop`).
   - `scripts/run_phase5_cycle3_stage1_driver.py` (driver Etapa 1: teto `35,0 CU`, timeouts por passo, GPU `>= 75 GB`, ensaio 2 itens por passo, sync após cada passo, GPU apagada no `finally`).
   - `scripts/eval_qwen4_vllm.py` (`--p3b3-max-tokens 2048`, `--math-max-tokens 4096`, `--seed 42`, `temperature`/`seed` gravados no `scoreboard.json`, suporte a `camoes_eval_100`, `cultura_viva_10d`, `pt_exams_6s` e `--use-brief-system-prompt`).
6. **Auditoria integral Neon High de `100` pares injetados (`v1`):** **`50/100` (`50,0%`) — REPROVADO no gate `>= 95/100`** (`qa_audit_100_summary.json`; ver §2.4).
7. **Teste do LanguageTool local (`pt-PT` v6.8, `docs/PHASE5_CYCLE3_LANGUAGETOOL_EVAL.json`):** **`30,97%` (`231/746`)** de cobertura exata no *span* anotado (**PASSA** o critério `>= 25%`; `52,41%` na frase inteira; `8,04%` falsos positivos no *span* correto; por categoria: `90,0%` pré-AO90, `68,2%` palavras estropiadas, `31,3%` calques, `30,9%` pt-BR, `18,5%` gramática, `5,6%` tu/você). Fica aprovado como filtro auxiliar local.
8. **Proveniência e licenciamento (`LICENSE` + `docs/DATA_PROVENANCE.md` §6–8):** texto oficial `Apache-2.0` na raiz; regra estrita para o Ciclo 3 (texto de treino apenas do próprio Muse, regras programáticas ou fontes humanas permissivas; Gemini e Claude só avaliam; licença registada por fonte); ressalva registada para `AMALIA tool_calling_pt` (`0/16` chamadas emitidas; ChatML sem sintaxe de ferramentas).

---

## 4. Plano GPU — Etapa 1 (Conta Atual, Teto Rígido `35,0 CU`, Reserva `15 CU`)

**Driver oficial:** `scripts/run_phase5_cycle3_stage1_driver.py` (teto `35,0 CU`, timeout por passo, verificação GPU `>= 75 GB`, ensaio de 2 itens por passo, sync após cada passo, GPU apagada incondicionalmente no `finally`).

| Ordem | Passo | Detalhe Operacional | Timeout | CU Estimados |
| :---: | :--- | :--- | :---: | ---: |
| 1 | Arranque + descarga + uploads | GPU `>= 75 GB` (`A100-80GB` / `G4`), clone + deps + `snapshot_download(Muse)` + uploads (`5A`, `6A`, prompts OPCD, injetados regenerados) | `25 min` | `4,8` |
| 2 | Régua imparcial (`276` × 2 modos) + `200` injetados | `score_minimal_pairs_ruler.py --origins unbiased --include-no-sys --max-seq-len 768` (`cat`, KV prefixo partilhado, sonda 20 itens aborta se `> 5,0 CU`): `base`, `5a`, `6a`, `1+1`, `0,7+0,7` + `200` pares injetados no Base | `25 min` | `4,0` |
| 3 | `Exp 6A` em vLLM: Prof. Breve (`40`) + `6A @2048` + MCQ estrat. + **`408` rollouts chat `6A`** | (a) `40` pares brief vs standard sincronizados já para juízo cego paralelo no Mac; (b) `6A` em `camoes_eval_60`, `nosys` `@2048`, `cultura_viva_10d` (500), `pt_exams_6s` (300); (c) se prof. breve passou, gera `408` rollouts chat (`204` aluno sem SP `reverse_kl` + `204` prof. brief SP `forward_kl`, `>= 40%` multi-turno) na `6A` ainda quente | `35 min` | `5,8` |
| 4 | `Muse Base` em vLLM: `Base @2048` + MCQ estrat. + **`72` rollouts replay `Base`** | `Base` em `camoes_eval_60`, `nosys` `@2048`, `cultura_viva_10d`, `pt_exams_6s`; se prof. breve passou, gera `72` rollouts replay (`36` math `@4096` + `36` tool-calling válido) e combina `opcd_train_480.jsonl` | `30 min` | `4,5` |
| 5 | Piloto OPCD (`~480` ex., `--save-every 20`) + **Régua nos 3 pontos** | `train_muse_opcd.py` (`student=6A`, `teacher=6A brief` / `Base replay`, `kl_mode` por linha, `~4,4 CU`) + `score_minimal_pairs_ruler.py` nos 3 pontos (`step-20`, `step-40`, `final`, `~1,8 CU`), sincronizando o melhor adaptador para o Mac | `35 min` | `6,2` |
| 6 | Avaliação do Destilado vencedor | Merge + vLLM: `camoes_eval_60` + `nosys` `@2048`, `839` MCQ `@1536`, `cultura_viva_10d`, `pt_exams_6s`, `tool_calling_pt` (20/20) | `35 min` | `6,0` |
| 7 | **Prioridade:** Soma `5A+6A` se passou na régua; senão **`AMALIA` primeiro (`1,2 CU`)**, `5A` só se sobrar | Se `1+1` ou `0,7+0,7` vencer `5A` e `6A` na régua imparcial (IC 95% `> 0`), tem prioridade (`merge_muse_lora_for_vllm.py --weights ...`); caso contrário corre primeiro `AMALIA-9B` em `cultura_viva_10d` + `pt_exams_6s` (`1,2 CU`), e `5A` (`2,0 CU`) apenas se sobrar orçamento dentro de `35,0 CU` | `25 min` | `3,2` |
| | **Total máximo Etapa 1** | **Teto rígido `35,0 CU` (reserva `15 CU`); GPU apagada incondicionalmente no `finally`** | — | **`34,5 CU`** |

*(Nota: o AMALIA não precisa de nova corrida em `camoes_eval_60` porque teve `0/160` cortes.)*

### 4.1 Registo da 1.ª Sessão GPU (`s1-b5ec20cb`, Falha Parcial) e Desvios Pré-Registados para a 2.ª Sessão (`s2-reduzida`)

- **Registo honesto da 1.ª sessão GPU (`2026-12-22`, `10:41Z → 12:22Z`, `A100-SXM4-80GB`, `22,84 CU` acumulados em `cu_ledger.json`, GPU apagada):**
  - **Concluído e preservado no Mac:**
    - Passo 1 (`Step1-Setup` + uploads paralelos `.tar`).
    - Passo 2 (Régua imparcial): KV fez fallback para forward completo por ruído BF16 (`mean Δmargem 0,34–0,79 > 0,20 nats`), sonda `4,42 CU <= 5,0`; completou os 5 modelos no log (`base -2,741 [31,34%]`, `6a -2,429 [30,62%]`, `5a -1,873 [35,87%]`, `sum_07_07 -1,930 [33,33%]`, `sum_1_1 -1,452 [38,77%]`), mas excedeu o timeout de `1500 s` durante o bootstrap final (tratado como não-fatal).
    - Passo 3a (**Professor Breve — `PASSED = true`**): mediana `795,5 → 177,5` palavras (**`-77,69%`**, `0` cortes), juiz cego Neon High (`n=40`, instrução pré-registada de comprimento): **`23–8–9` (`74,19%`, `p=0,0107`)** em Qualidade Global e **`24–2–14` (`92,31%`, `p<0,0001`)** em pt-PT (`results/cycle3_stage1/BRIEF_TEACHER_VERDICT.json`).
    - Passo 3b (`eval_6a_2048`, com e sem *system prompt* a `2048` tokens).
  - **Causa raiz da interrupção às `12:22Z` (`22,84 CU`):** durante a troca para o driver curto, os rollouts `replay_tool` com histórico enviavam `tool_calls[].function.arguments` como `dict` para a API OpenAI/vLLM, que devolveu `HTTP 400` (exige string JSON); sem ensaio prévio de replay e tratando a exceção como fatal, o driver curto encerrou e apagou o runtime, perdendo os rollouts de chat em curso.
  - **Correções aplicadas e testadas antes da 2.ª sessão (`0 CU`):** `serialize_tool_call_arguments()` em `scripts/eval_qwen4_vllm.py` (converte apenas no pedido HTTP, mantendo `dict` nos dados) e `_result_or_error()` em `scripts/generate_cycle3_opcd_rollouts.py` (um pedido falhado passa a descarte `request_error:*` sem derrubar os restantes).

- **Desvios pré-registados da 2.ª sessão (`s2-reduzida`, mesmo teto acumulado `35,0 CU`, saldo restante `~12,16 CU`):**
  1. **Origem do replay:** rollouts de `replay` (`math` + `tool`) gerados pela própria **`Exp 6A` (aluno)** já carregada em vLLM (evitando segundo arranque vLLM do Base), mantendo o **`Muse Base` puro (`disable_adapter()`) como professor** no treino OPCD (`rollout_source="student_6a"`, `teacher_adapter="base"`).
  2. **Volume do piloto OPCD:** **`370` prompts de chat** (`185` aluno `reverse_kl` + `185` professor breve `forward_kl`) e **mínimo `300`** exemplos de chat no `combine` (em vez de `408` / `350`).
  3. **Taxa de aprendizagem:** **`lr = 2,0e-5`** em vez de `1,0e-5`, justificada pelo menor número de passos (`~45` passos com `grad_accum=8`) e porque o alvo KL é o próprio modelo (`6A`) sob instrução breve.
  4. **Âmbito reduzido para caber nos `35,0 CU` acumulados:** sem nova corrida `Base @2048`, sem régua nos 3 checkpoints (avalia diretamente o checkpoint `final` do OPCD) e sem Passo 7 (soma / AMALIA / 5A adiados).

### Critérios Pré-Registados para Desbloquear a Etapa 2 (TODOS obrigatórios face à `6A` @2048)

| Medida | Critério Obrigatório | Referência `6A` (Ciclo 2) |
| :--- | :--- | :--- |
| Conversas com marcas sem *system prompt* (`camoes_eval_60_nosys`) | **`<= 10` em `60`** | `20/60` (`5A`: `6/60`) |
| Falhas anotadas por conversa (`camoes_eval_60` @2048) | **`<= 1,95`** | `2,58`–`3,10` |
| pt-PT cego vs `6A` (ambos os juízes: Neon High + Opus 5.6 xhigh) | **`>= 60%` ex-empates** | — |
| Qualidade Global cega vs `6A` | **`>= 45%` ex-empates** | — |
| Escolha múltipla (`839` itens) vs `Muse Base` (`733/839`) | **Descida `<= 1,0 pp` e limite inferior IC 95% `> -2,5 pp`** | `-0,60 pp` `[-1,85; +0,66]` |
| Ferramentas e raciocínio | **`20/20` e `100%` raciocínio ativo** | `20/20` e `100%` |

*(A matemática completa fica para a Etapa 2; até lá, a Regra 2 do candidato fica pendente e não há promoção.)*

---

## 5. Plano GPU — Etapa 2 (Segunda Conta Google, Teto `63,0 CU`, Reserva `15 CU`)

**Só arranca se a Etapa 1 cumprir todos os critérios acima** (requer login do dono na segunda conta Google com `~78 CU`):

| Passo | Descrição | CU Estimados |
| :--- | :--- | ---: |
| 1 | Arranque + descarga do modelo | `5` |
| 2 | Destilação alargada (`2 000` prompts, vencedor da Etapa 1) | `18` |
| 3 | Gramática: **Proposta 4** se `>= 20%` dos pares injetados ficaram `< 3 nats` (`8 CU`) **ou** **Proposta 5** se a margem for longa (`20 CU`, teste `1M` tokens primeiro: cai se gramática na régua não subir `>= 5` pp) | `8`–`20` |
| 4 | Avaliação completa (`camoes_eval_100` selado @2048, `839` MCQ, `cultura_viva_10d` + `pt_exams_6s`, `tool_calling_pt`, `xstest`) de 2 candidatos (ou 1 se Proposta 5) + `5A`/`AMALIA` em `cultura_viva_10d` + `pt_exams_6s` (se adiados na Etapa 1) | `17` |
| 5 | Matemática `math_500_pt` com `300` itens a `4096` tokens + semente fixa (Base, 6A, candidatos) | `7` |
| **Total** | **Dentro de `63 CU` (se Proposta 5, avalia-se apenas 1 candidato completo)** | **`54`–`63 CU`** |

### Regras de Corte de Orçamento e Paragem Obrigatória
1. Se o saldo apertar: cortar primeiro a matemática alargada (`300 → 150`) e o 2.º candidato completo; depois reduzir destilação `2 000 → 1 000` prompts.
2. **Nunca cortar:** `839` MCQ, matemática de `150` itens, `tool_calling_pt` (`20/20`) nem juízo cego duplo.
3. **Se a Etapa 1 não cumprir os critérios de ganho:** **NÃO gastar os `78 CU` da segunda conta** — `6A` mantém-se como referência, regista-se o resultado negativo e revê-se a hipótese.
4. **Sem publicação no Hugging Face** sem leitura humana cega nativa (Regra 3).
