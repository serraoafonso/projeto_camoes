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

### 2.1 Proposta 1 — Régua Determinística de Pares Mínimos (`>= 300` pares, `data/benchmarks/ptpt_minimal_pairs_ruler/`)
- **Objetivo:** medir com sinal determinístico (sem ruído de geração) `ΔlogP = log P(certo | contexto) - log P(errado | contexto)` (em nats, soma e normalizado por token) nas falhas reais anotadas nas duas auditorias cegas (`v01` em `P3B3` e `v02` em `camoes_eval_60`), por categoria (`grammar`, `pt_br`, `calque_foreign`, `tu_voce`, `corrupted_word`, `pre_ao90`).
- **Isolamento estrito:** a régua **nunca entra no treino** (adicionada às exclusões de descontaminação). `camoes_eval_60` passa formalmente a **conjunto de desenvolvimento**; o teste cego final passa para o novo conjunto selado **`camoes_eval_100`** (`100` conversas, `50` com / `50` sem *system prompt*).
- **Critério de validação/refutação da régua:** tem de colocar **tanto a `5A` como a `6A` acima do `Muse Base`** na subcategoria `pt_br` (e `pre_ao90`). **Se não vir a `5A` e a `6A` acima do `Base` em `pt_br`, a régua é descartada.**
- **Diagnóstico causal que a régua fornece (decide entre Proposta 4 e Proposta 5 na Etapa 2):**
  - Se nos itens de gramática onde o modelo erra a margem estiver próxima de `0` (i.e., `>= 20%` dos pares injetados ficam a `< 3 nats` no Base), o modelo já tem o conhecimento e basta **Proposta 4** (injeção de erros em DPO, `~8 CU`).
  - Se a margem ficar sistematicamente longe (`< 20%` a `< 3 nats` ou défice estrutural na régua), falta exposição linguística e entra a **Proposta 5** (treino em texto humano pt-PT limpo da Fase 4, `~20 CU`).

### 2.2 Proposta 2 — Composição de Adaptadores `5A` + `6A` e Escalas (sem fundir em disco)
- Como `5A` e `6A` são quase ortogonais (cosseno `0,15`), avaliam-se diretamente em memória na régua de pares mínimos (custo total `~5 CU` em conjunto com Base/5A/6A):
  - `1,0·5A + 1,0·6A`, `0,7·5A + 0,7·6A`, `1,5·5A` (`alpha=96`), `1,5·6A` (`alpha=96`).
- **Critério de refutação:** cai se nenhuma combinação superar a melhor das duas isoladas (`max(5A, 6A)`) na régua global e em `pt_br`. Só a melhor combinação aprovada na régua avança para avaliação completa em vLLM (Passo 7 da Etapa 1).

### 2.3 Proposta 3 — Destilação de *System Prompt* Breve (OPCD, fora do DPO): **Definição Explícita de Professor e Aluno**
- **Esclarecimento e justificação (ponto B.1):**
  - **Aluno (`Student`):** **parte da `Exp 6A`** (adaptador LoRA `"student"` inicializado com os pesos de `outputs/muse_exp6a_dpo` sobre o `Muse-Glimmer-1.5-30B` BF16 único em VRAM), gerando/recebendo prompts **sem *system prompt*** nos `85%` de conversas pt-PT e com prompt normal nos `15%` de *replay* técnico (matemática + *tool-calling*).
  - **Professor (`Teacher`):**
    - Nos **`85%` de conversas pt-PT:** **`Exp 6A` congelada** (adaptador PEFT `"teacher_6a"` no **mesmo** modelo 30B em VRAM — zero VRAM extra!) com o ***system prompt* pt-PT AO90 breve e conciso** (que instrui pt-PT natural AO90 **e respostas diretas, concisas e sem preenchimento**).
    - Nos **`15%` de *replay* técnico (matemática e *tool-calling*):** **`Muse Base` puro (`model.disable_adapter()`)** com o prompt técnico padrão — protegendo diretamente a Regra 2 contra qualquer deriva acumulada!
  - **Porquê `Aluno = 6A` + `Professor = 6A (brief SP) / Base (replay)` em vez de `(Base, Base)`:**
    1. **Quebra o teto do Base:** a auditoria provou que `Base + SP` tem `2,32` falhas/1000w e `10/60` conversas com marcas, enquanto `6A + SP` já bate o Base em `74–76%` cego (`1,88`–`2,10` falhas/1000w). Destilar a partir do `Base` limitaria o aluno ao teto do `Base` (pior do que a `6A`).
    2. **Ataca simultaneamente os dois problemas da `6A`:** transfere o comportamento de `6A + brief SP` para o uso **sem *system prompt*** (`20/60 → <= 10/60`) **e** reduz o comprimento médio em `>= 25%` (baixando falhas por conversa de `2,6` para `~1,8` e eliminando cortes).
    3. **Proteção máxima da Regra 2 sem dupla fusão:** como `student`, `teacher_6a` e `Base` (`disable_adapter()`) partilham a **mesma** instância BF16 de `55,6 GiB` em VRAM (pico `~62 GiB` na A100 80 GB), o resultado final é **um único adaptador LoRA limpo sobre o `Muse Base`**, sem fusões sucessivas e com âncora KL exata ao `Muse Base` nos `15%` de matemática e *tool-calling*.
  - **Perda de destilação:** KL reversa / JSD *on-policy* token-a-token (em *chunks* sobre o vocabulário `202k` para baixa VRAM) apenas sobre os tokens da resposta (máscara de cabeçalho `to=user` preservada!), sobre `600` rollouts *on-policy* na Etapa 1 (`2 000` na Etapa 2).
  - **Teste de refutação do professor breve (~1 CU, em paralelo com a avaliação da `6A` @2048):**
    - `40` prompts novos (fora de `camoes_eval_60` e `camoes_eval_100`) gerados em `Exp 6A` com o *system prompt* breve vs `Exp 6A` com o *system prompt* padrão.
    - **Cai (e aborta-se a destilação)** se: (a) a mediana de palavras **não descer pelo menos `25%`**, **OU** (b) o professor breve perder em Qualidade Global cega (Juiz Neon High em paralelo) em **mais de `55%` dos pares decididos**.

### 2.4 Proposta 4 — Injeção Controlada de Erros Gramaticais e de Registo (`scripts/generate_grammar_error_pairs.py`)
- **Mecanismo:** parte de respostas verificadas limpas em pt-PT (excluindo estritamente `camoes_eval_60` e `camoes_eval_100`) e injeta 1–2 erros realistas de alta prevalência na auditoria (`concordância de género`, `regência verbal/nominal`, `imperativo negativo`, `infinitivo flexionado`, `colocação pronominal/clíticos`, `mistura tu/você`, `porquê vs porque`), construindo pares `(chosen=limpo, rejected=injetado)` para DPO focado nos tokens de *diff*.
- **Controlo de qualidade no Passo 0 (0 CU):** `100` pares sorteados lidos integralmente (`chosen` + `rejected` completos!) por agentes Neon High — **só avançam para treino com `>= 95/100` certos**.
  - **Resultado honesto do Passo 0 (`v1`, `qa_audit_100_summary.json`):** **`50/100` (`50,0%` — REPROVADO no gate `>= 95/100`)**. Causas-raiz medidas: (a) `injection_ok = 86/100`, com `70/70` (`100%`) nas 5 regras centrais (`clitic_proclisis`, `gender_agreement`, `imperative_neg`, `por_que_interrogative`, `regencia`), mas `0/12` em `se_fores`/`se_quiseres` (regras já removidas do gerador); (b) **`chosen_integral_ptpt = 58/100`** (`42%` das respostas *on-policy* `sft_train_clean` do Muse Base contêm erros gramaticais/pt-BR invisíveis aos detetores). Consequentemente, **`v1` não entra em treino DPO**: usa-se apenas a injeção corrigida no diagnóstico de margem da Etapa 1 (`~1 CU`), e caso a Proposta 4 seja escolhida para a Etapa 2, o conjunto de treino será reconstruído sobre **textos humanos pt-PT permissivos** (`Your Europe`, `ParlaMint-PT`, `Bagaço3`) filtrados com **LanguageTool `pt-PT == 0`** e reauditado até **`>= 95/100`** antes de treinar.
- **Teste de refutação em GPU (~1 CU no Passo 2 da Etapa 1):** medir a margem (`log P(chosen) - log P(rejected)`) de `500` pares injetados no `Muse Base`. **Cai se menos de `20%` dos pares ficarem abaixo de `3 nats`** (sinal de erros demasiado óbvios).

### 2.5 Proposta 5 (Aposta condicional da Etapa 2) — Texto Humano pt-PT Limpo da Fase 4
- Só entra na Etapa 2 se a régua + teste de margem da Proposta 4 mostrarem que falta conhecimento gramatical (e com `1M` tokens de teste primeiro: **cai se a gramática na régua não subir `>= 5` pontos**; inclui replay obrigatório de raciocínio/ferramentas para não repetir a regressão da `5B`).

---

## 3. Protocolo Passo 0 (Local, 0 CU, Sem GPU) — Estado e Verificações Executadas

1. `docs/PHASE5_CYCLE3_PLAN.md` (este documento) pré-registado antes de qualquer uso de GPU.
2. **Régua `data/benchmarks/ptpt_minimal_pairs_ruler/ruler.jsonl` (SHA-256 `ca7f1d43...`):** **`746` pares mínimos verificados** (`>= 300`; `297` `grammar`, `223` `pt_br`, `96` `calque_foreign`, `50` `pre_ao90`, `44` `corrupted_word`, `36` `tu_voce`; `465` confirmados por ambos os juízes) extraídos das notas das auditorias `v01` e `v02` com contexto real dos traces e origem registada. Nunca entra no treino.
3. **`data/benchmarks/camoes_eval_100/conversations.jsonl` + `SHA256SUMS` (`41ed5e01...`):** `100` conversas novas (2–3 turnos, `268` turnos, `20` domínios × `5`, `50` `use_system_prompt: true` / `50` `false`), escritas por um agente isolado que nunca viu falhas nem testes, verificadas com **`0` sobreposições de *13-grams* e *8-grams***.
4. **Novos conjuntos estratificados de cultura e exames (`data/benchmarks/stratified_mcq/`):** mantendo `cultura_viva` (primeiros `240` = só `audiovisual`) e `pt_exams` (primeiros `240` = só `Portuguese`) para comparabilidade da Regra 2, acrescentaram-se **`cultura_viva_10d`** (`50 × 10` domínios = `500`, SHA-256 `ff873bae...`) e **`pt_exams_6s`** (`50 × 6` disciplinas = `300`, SHA-256 `48410e8e...`) com `seed=20261222`. Confirmou-se que a descontaminação por *13-grams* já cobre os ficheiros inteiros (`2 463` e `1 819` perguntas).
5. **Código novo/atualizado com testes unitários + execução ponta-a-ponta em CPU/MPS com modelo minúsculo (`tests/test_cycle3_passo0.py`):**
   - `scripts/score_minimal_pairs_ruler.py` (Base, 5A, 6A, somas/escalas sem fundir em disco, margem de pares injetados).
   - `scripts/generate_grammar_error_pairs.py` (regras `se_*` removidas após QA v1) e `scripts/build_cycle3_opcd_prompts.py` (`brief_teacher_40_prompts.jsonl` + `opcd_600_prompts.jsonl` descontaminados com registo por licença).
   - `scripts/train_muse_opcd.py` (destilação multi-adaptador `student` + `teacher_6a` + `Base` replay, `--save-every 10`, seleção pela régua).
   - `scripts/train_muse_dpo.py` (`--save-every 10` + `--disable-chosen-reward-stop`).
   - `scripts/eval_qwen4_vllm.py` (`--p3b3-max-tokens 2048`, `--math-max-tokens 4096`, `--seed 42`, `temperature`/`seed` gravados no `scoreboard.json`, suporte a `camoes_eval_100`, `cultura_viva_10d`, `pt_exams_6s` e `--use-brief-system-prompt`).
6. **Auditoria integral Neon High de `100` pares injetados (`v1`):** **`50/100` (`50,0%`) — REPROVADO no gate `>= 95/100`** (`qa_audit_100_summary.json`; ver §2.4).
7. **Teste do LanguageTool local (`pt-PT` v6.8, `docs/PHASE5_CYCLE3_LANGUAGETOOL_EVAL.json`):** **`30,97%` (`231/746`)** de cobertura exata no *span* anotado (**PASSA** o critério `>= 25%`; `52,41%` na frase inteira; `8,04%` falsos positivos no *span* correto; por categoria: `90,0%` pré-AO90, `68,2%` palavras estropiadas, `31,3%` calques, `30,9%` pt-BR, `18,5%` gramática, `5,6%` tu/você). Fica aprovado como filtro auxiliar local.
8. **Proveniência e licenciamento (`LICENSE` + `docs/DATA_PROVENANCE.md` §6–8):** texto oficial `Apache-2.0` na raiz; regra estrita para o Ciclo 3 (texto de treino apenas do próprio Muse, regras programáticas ou fontes humanas permissivas; Gemini e Claude só avaliam; licença registada por fonte); ressalva registada para `AMALIA tool_calling_pt` (`0/16` chamadas emitidas; ChatML sem sintaxe de ferramentas).

---

## 4. Plano GPU — Etapa 1 (Conta Atual, Teto `35,0 CU`, Reserva `15 CU`)

**Ordem otimizada para ZERO GPU ociosa (juízo cego do professor breve em paralelo com avaliação da `6A` @2048).** Inclui os novos conjuntos estratificados **`cultura_viva_10d` (500) + `pt_exams_6s` (300)** (`~4,1 min ≈ 0,9 CU` por modelo Muse já carregado; `~1,2 CU` para arranque + avaliação no `AMALIA-9B`, contado à parte):

| Ordem | Passo | Detalhe Operacional | CU Estimados |
| :---: | :--- | :--- | ---: |
| 1 | Arranque + descarga + upload paralelo | `A100-SXM4-80GB` (`>= 75 GB` verificado), setup + `snapshot_download` em paralelo com uploads (`5A`, `6A`, régua `746`, pares injetados, `camoes_eval_100`, `brief_teacher_40`, `opcd_600`) | `5,0` |
| 2 | Régua (`746`) + margem injetados (sem fundir) | `score_minimal_pairs_ruler.py` em Base, 5A, 6A, `1+1`, `0,7+0,7`, `1,5·5A`, `1,5·6A` + diagnóstico de margem (`< 3 nats`) no Base | `5,0` |
| 3 | `Exp 6A` @2048 + **Professor Breve (`40`)** + MCQ estrat. | Carrega `merged_6a` em vLLM: (a) gera `40` pares `brief SP` vs `standard SP` (~1,5 min) e **sincroniza para o Mac**; (b) **enquanto o Neon High avalia os `40` pares no Mac em paralelo (0s GPU parada!)**, corre `camoes_eval_60` + `nosys` @2048 + **`cultura_viva_10d` + `pt_exams_6s`** na `6A` | `4,7` |
| 4 | `Muse Base` @2048 + MCQ estrat. + `600` rollouts OPCD | Carrega `Base` em vLLM: corre `camoes_eval_60` + `nosys` @2048 + **`cultura_viva_10d` + `pt_exams_6s`**; se o professor breve passou, gera `600` rollouts *on-policy* (`510` chat + `90` math/tool replay) | `5,3` |
| 5 | Piloto OPCD (`600` ex.) + seleção pela régua | Só se o professor breve passou: `train_muse_opcd.py` (`student=6A`, `teacher=6A brief SP` / `Base replay`, `--save-every 10`), escolhe melhor checkpoint na régua | `5,5` |
| 6 | Avaliação do Destilado (Etapa 1) | `camoes_eval_60` + `nosys` @2048, `839` MCQ @1536, **`cultura_viva_10d` + `pt_exams_6s`**, `tool_calling_pt` (20/20) | `6,3` |
| 7 | `AMALIA-9B` + `Exp 5A` (MCQ estrat.) **ou** `5A+6A` | `AMALIA-9B` arranque + `cultura_viva_10d` + `pt_exams_6s` (**`1,2 CU`**) + `Exp 5A` carga + `cultura_viva_10d` + `pt_exams_6s` (**`2,0 CU`**) = `3,2 CU` *(se a soma `5A+6A` superar `max(5A,6A)` na régua e o professor breve tiver passado, prioriza-se a melhor candidata dentro dos `35,0 CU`, ficando a outra para o início da Etapa 2; se o professor breve falhar, sobram `11,8 CU` e correm todas)* | `3,2` |
| | **Total máximo Etapa 1** | **GPU apagada imediatamente (`0` ativas); juízo cego final fora da GPU** | **`35,0 CU`** |

*(Nota: o AMALIA não precisa de nova corrida em `camoes_eval_60` porque teve `0/160` cortes.)*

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
