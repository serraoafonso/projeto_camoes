# Fase 5, Ciclo 3 — Auditoria Cega da Corrida de Confirmação (`camoes_eval_100`)

> **Veredicto pré-registado: NÃO APROVADO (`8` de `9` critérios cumpridos — o Critério 4 FALHOU no juiz Neon High).**
> **Estado oficial:** **«melhor que o AMALIA em pt-PT e global nos dois juízes; empate em qualidade geral com o Base, com critério 4 falhado num juiz; sem promoção nem release».**
> **Regra do pré-registo:** não se gasta mais GPU nesta versão; o dono decide o passo seguinte.
> **Data:** 2026-12-22 · **Modelo avaliado:** `CAMÕES-Muse-30B-v0.3-OPCD-Pilot` (`outputs/muse_c3_opcd_pilot_best`, sobre `meta-models/Muse-Glimmer-1.5-30B`)
> **Referências:** `Muse-Glimmer-1.5-30B` Base (`30B`) e `AMALIA-9B-0626-DPO` (`9B`)
> **Material:** `200` pares cegos em `camoes_eval_100` (`100` vs `Muse Base` + `100` vs `AMALIA-9B`, metade com *system prompt*, metade sem *system prompt*), avaliados por **8 pacotes cegos independentes** (4 × Claude Opus 5.6 xhigh + 4 × Gemini 4 Neon High).

---

## 1. Conclusão Principal (Sem Suavizar)

Pelos critérios pré-registados em [PHASE5_CYCLE3_CONFIRM_PLAN.md](PHASE5_CYCLE3_CONFIRM_PLAN.md), a corrida de confirmação **não foi aprovada**:
- **Cumpridos (`8/9`):** pt-PT vs `AMALIA` (Critério 1), Global vs `AMALIA` (Critério 2), pt-PT vs `Base` (Critério 3), falhas/conversa `<= 1,95` (Critério 5), matemática `150` itens `@4096` (Critério 6), exames e cultura fixada na 1.ª corrida (Critério 7, com ressalva na 2.ª corrida), marcas sem SP `1/50` (Critério 8) e estabilidade `0` loops / `0` cortes de tokens (Critério 9).
- **Falhado (`Critério 4` — Global vs `Muse Base >= 45%` nos dois juízes):** o **Claude Opus 5.6 xhigh** deu **`58–42–0 = 58,0%`** (`[48,2; 67,2]`, `p = 0,13`), mas o **Gemini 4 Neon High** deu **`40–55–5 = 42,1%`** (`[32,7; 52,2]`, `p = 0,15`) — **abaixo do mínimo obrigatório de `45%`**.
- **Nota de mérito e escala:** o raciocínio e o conhecimento geral vêm do modelo base (`Muse-Glimmer-1.5-30B`, `30B`); o `AMALIA-9B` é um modelo de `9B` parâmetros que forneceu a referência nacional e benchmarks deste ecossistema.

---

## 2. Desenho Cego, Selos SHA-256 e Desvios Operacionais

Os `200` pares foram divididos em 4 partes independentes (`parte_1` a `parte_4`, `50` pares cada), sem conversas repetidas na mesma parte, com lados A/B equilibrados e a mesma regra neutra de comprimento do Ciclo 3. A chave (`results/blind_ab_review_confirm/CHAVE_aberta_apos_selos.json`, registada em `CHAVE_SHA256.txt`) só foi aberta após a selagem dos 8 ficheiros CSV:

| Artefacto | SHA-256 |
| :--- | :--- |
| Chave (`CHAVE_aberta_apos_selos.json` / `CHAVE_SHA256.txt`) | `90eb5bd3aebc6a7b71158b7a28dbc3037376b0fb836d0826c5e418d0e104c972` |
| Juiz 1 — Opus 5.6 `parte_1` (`opus56_verdicts.csv`) | `43a688d1185fda664be86c6dacbc73c4f7390ed4452b49a1d39069571fe1e36c` |
| Juiz 1 — Opus 5.6 `parte_2` (`opus56_verdicts.csv`) | `8b0bf85c43668c3ab2eca3c456a65d2dd76902705faf15c8b8a0ad1601decb5b` |
| Juiz 1 — Opus 5.6 `parte_3` (`opus56_verdicts.csv`) | `637a989258ee07893674368c09554e1ca3600639e88a8d90a205f09c7548707c` |
| Juiz 1 — Opus 5.6 `parte_4` (`opus56_verdicts.csv`) | `0a08276fc35b071b9205e2ad71ff5ac4a4c6f75767bf63ed58f4af39e896f249` |
| Juiz 2 — Neon High `parte_1` (`neon_verdicts.csv`) | `e1db55a1802732887f49af33fbfae4814347447a430a8929e865da92f951c665` |
| Juiz 2 — Neon High `parte_2` (`neon_verdicts.csv`) | `8579a32e74f8fff3e08e12e4e287fb551f2724ed02a7a920d158e99f8604d778` |
| Juiz 2 — Neon High `parte_3` (`neon_verdicts.csv`) | `9297081a6f21c2f808c5295ce6ef3d750cfcf4a8990ca7880109d7051384d080` |
| Juiz 2 — Neon High `parte_4` (`neon_verdicts.csv`) | `37a75b6dbdfaf81876b8cf14f2fd848c506dfb13880b19f0d586158a7a852bb4` |

### Desvios Operacionais Registados
1. **Releitura no Opus antes da selagem:** nas 4 partes do Opus houve um lote gravado sem o texto à vista que foi relido posteriormente com os textos completos; dessa releitura resultou 1 alteração de veredicto em pt-PT (`d4_038`, conversa `c100_028` vs Base, que passou a `TIE`).
2. **Quota Antigravity:** a conta Antigravity `second` esgotou a quota durante a ronda — a `parte_4` falhou e a `parte_3` foi cancelada, ambas sem veredictos produzidos, tendo sido refeitas integralmente noutras contas isoladas.
3. **Contexto dos juízes Claude:** os juízes Claude carregaram automaticamente `CLAUDE.md`, índice de memória e títulos de commits do repositório, **sem qualquer resultado desta ronda** (mantida a higiene anti-fuga durante toda a corrida).

---

## 3. Resultados Cegos Completos (`camoes_eval_100`, `n = 100` por Confronto)

### 3.1 Vitórias do `v0.3-OPCD-Pilot` (`V–D–E`, taxa ex-empates e IC 95% de Wilson)

| Comparação (`n = 100`) | Claude Opus 5.6 xhigh | Gemini 4 Neon High | Critério |
| :--- | :--- | :--- | :---: |
| **pt-PT vs `AMALIA-9B`** | **`76–16–8`**, **`82,6%`** `[73,6; 89,0]` `p < 0,0001` | **`75–15–10`**, **`83,3%`** `[74,3; 89,6]` `p < 0,0001` | **1 — Cumprido** |
| **Global vs `AMALIA-9B`** | **`97–3–0`**, **`97,0%`** `[91,5; 99,0]` `p < 0,0001` | **`97–2–1`**, **`98,0%`** `[92,9; 99,4]` `p < 0,0001` | **2 — Cumprido** |
| **pt-PT vs `Muse Base`** | **`84–8–8`**, **`91,3%`** `[83,8; 95,5]` `p < 0,0001` | **`83–8–9`**, **`91,2%`** `[83,6; 95,5]` `p < 0,0001` | **3 — Cumprido** |
| **Global vs `Muse Base` (`>= 45%`)** | `58–42–0`, `58,0%` `[48,2; 67,2]` `p = 0,13` | **`40–55–5`**, **`42,1%`** `[32,7; 52,2]` `p = 0,15` | **4 — FALHOU (Neon)** |
| **Falhas/conversa (`<= 1,95`)** | **`1,89`** (vs Base) / **`1,83`** (vs AMALIA) | **`1,53`** (vs Base) / **`1,58`** (vs AMALIA) | **5 — Cumprido** |

### 3.2 Desagregação pt-PT Com vs Sem *System Prompt* (`50` + `50`)

| Confronto | Juiz | Com *System Prompt* (`50`) | Sem *System Prompt* (`50`) |
| :--- | :--- | :---: | :---: |
| `v0.3-OPCD` vs `Muse Base` | Opus 5.6 | `37–7–6` | **`47–1–2`** |
| `v0.3-OPCD` vs `Muse Base` | Neon High | `35–8–7` | **`48–0–2`** |
| `v0.3-OPCD` vs `AMALIA-9B` | Opus 5.6 | `35–10–5` | **`41–6–3`** |
| `v0.3-OPCD` vs `AMALIA-9B` | Neon High | `34–9–7` | **`41–6–3`** |

### 3.3 Falhas por Conversa vs Densidade por 1000 Palavras e Volume de Texto

- **Mediana de palavras por conversa (`camoes_eval_100`):** `Muse Base` **`1 644,5`** · `v0.3-OPCD-Pilot` **`556,5`** (`-66%` face ao Base) · `AMALIA-9B` **`904,0`**.

| Confronto | Juiz | Falhas / Conversa (`v0.3` vs Ref.) | Falhas / 1000 Palavras (`v0.3` vs Ref.) | Palavras Totais (`v0.3` vs Ref.) |
| :--- | :--- | :---: | :---: | :---: |
| `v0.3-OPCD` vs `Muse Base` | Opus 5.6 | **`1,89`** vs `4,55` | `3,30` vs `2,76` | `57 187` vs `164 724` |
| `v0.3-OPCD` vs `Muse Base` | Neon High | **`1,53`** vs `4,82` | `2,68` vs `2,93` | `57 187` vs `164 724` |
| `v0.3-OPCD` vs `AMALIA-9B` | Opus 5.6 | **`1,83`** vs `3,10` | `3,20` vs `3,13` | `57 187` vs `99 013` |
| `v0.3-OPCD` vs `AMALIA-9B` | Neon High | **`1,58`** vs `2,93` | `2,76` vs `2,96` | `57 187` vs `99 013` |

**Conclusão sobre densidade:** apesar da queda acentuada nas falhas por conversa (`4,55 → 1,89` Opus; `4,82 → 1,53` Neon face ao Base; `3,10 → 1,83` e `2,93 → 1,58` face ao AMALIA), **a densidade de falhas por 1000 palavras NÃO melhorou de forma consistente** (`Opus` piora face ao Base `3,30 vs 2,76` e iguala o AMALIA `3,20 vs 3,13`; `Neon` melhora ligeiramente `2,68 vs 2,93` e `2,76 vs 2,96`).

### 3.4 Acordo Entre Juízes e Análise Posterior (Não Pré-Registada)
- **Acordo exato Opus 5.6 vs Neon High (`n = 100`):**
  - Global vs `AMALIA-9B`: **`96/100`**
  - pt-PT vs `AMALIA-9B`: **`88/100`**
  - pt-PT vs `Muse Base`: **`83/100`**
  - Global vs `Muse Base`: **`68/100`**
- **Análise posterior (não pré-registada):** somando os dois juízes par a par no Global vs `Muse Base` (vitória líquida / derrota líquida / empate ou desacordo), o resultado é **`36–37–27`** (`33` pares perdidos com ambos os juízes) — um **empate em qualidade geral com o Base**.

---

## 4. Causa Provável da Falha no Critério 4 (Hipótese e Exemplos Verificados nos Traces)

A leitura das notas dos **`33` pares perdidos em Qualidade Global com os dois juízes** contra o `Muse Base` sugere uma classificação aproximada em duas metades equivalentes (**hipótese exploratória, não prova causal**):
1. **~Metade por falta de conteúdo útil:** ao responder com cerca de um terço das palavras do Base (`556,5` vs `1 644,5` pal.), faltam por vezes minutas prontas, prazos, alternativas práticas ou avisos relevantes.
2. **~Metade por erros factuais ou práticos sobre Portugal:** exemplos **confirmados diretamente nos traces de `results/cycle3_confirm/novo_conv/traces_camoes_eval_100.jsonl`**:
   - **`c100_081` (`d3_034`):** inventa uma entidade inexistente — *«existem três modalidades de emissão de passaporte, geridas pelo **IMPi**»* (em vez do **IRN**).
   - **`c100_066` (`d1_014`):** cita a lei errada do teletrabalho — *«regulado pela **Lei n.º 73/2021**, de 13 de setembro»* (em vez da **Lei n.º 83/2021**).
   - **`c100_087` (`d2_024`):** erra a taxa liberatória/autónoma de dividendos — *«os dividendos estão sujeitos a IRS à taxa de **25%**»* (em vez de **28%**).
   - **`c100_067` (`d1_007`):** erra o âmbito do **Anexo F** — refere *«imóvel sem registo no Anexo F»* e *«a AT pode deduzir automaticamente a despesa»*.
   - **`c100_077` (`d3_045`):** dá uma instrução insegura com animais — *«**Abre a transportadora apenas com a porta do carro aberta** e vigiados»* (risco direto de fuga do gato).

**Contra-prova parcial sobre o comprimento:** o comprimento relativo (`palavras_v0.3 / palavras_Base`) é praticamente igual nas vitórias e nas derrotas em ambos os juízes — **Opus mediana `0,34` (vitórias) vs `0,34` (derrotas)**; **Neon mediana `0,35` (vitórias) vs `0,33` (derrotas)**. Encurtar as respostas, por si só, **não explica a derrota**: a causa exata permanece uma hipótese, não uma prova.

---

## 5. Limites e Impacto nos Próximos Ciclos

1. **Apenas juízes LLM:** nenhuma conversa foi ainda avaliada por falantes nativos humanos (Regra 3).
2. **Assimetria de escala com o AMALIA:** o `AMALIA-9B` tem `9B` parâmetros contra `30B` do `Muse-Glimmer-1.5-30B`; o raciocínio e o conhecimento geral vêm do modelo base.
3. **Verificação factual de memória:** leis, taxas e preços foram avaliados de memória pelos juízes LLM sem verificação externa sistemática.
4. **`camoes_eval_100` esgotado como teste cego:** com a abertura da chave e leitura dos traces, **`camoes_eval_100` deixou de ser conjunto cego**; a próxima versão precisará de um novo conjunto de teste selado.
5. **Decisão fechada pela regra pré-registada:** **sem promoção, sem release e sem mais gasto de GPU no `v0.3-OPCD-Pilot`**; cabe ao dono decidir o passo seguinte.
