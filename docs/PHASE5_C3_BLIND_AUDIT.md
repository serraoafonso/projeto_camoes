# Fase 5, Ciclo 3 — Auditoria Cega Independente (`CAMÕES-Muse-30B-v0.3-OPCD-Pilot`)

> **Data:** 2026-12-22
> **Modelo avaliado:** `CAMÕES-Muse-30B-v0.3-OPCD-Pilot` (`outputs/muse_c3_opcd_pilot_best`, destilação OPCD sobre `Exp 6A` / `meta-models/Muse-Glimmer-1.5-30B`)
> **Referências comparadas:** `CAMÕES-Muse-30B-v0.2-Exp6A` (`eval_6a_2048`, `@2048`) e `AMALIA-9B-0626-DPO` (`amalia_9b_0626_dpo_c2`)
> **Juízes independentes:** 4 leitores cegos isolados — **Claude Opus 5.6 xhigh** (`parte_1`, `parte_2`) e **Gemini 4 Neon High** (`parte_1`, `parte_2`), sobre **`120` pares** em `camoes_eval_60` (`60` vs `6A` + `60` vs `AMALIA`).
> **Estado:** **Critérios pré-registados da Etapa 1 cumpridos; sem promoção nem release** (faltam validação no conjunto selado `camoes_eval_100`, matemática da Regra 2 e leitura humana nativa da Regra 3).

---

## 1. Resumo Executivo

1. **Vitória clara em pt-PT por conversa contra a `Exp 6A` nos dois juízes independentes:**
   - **Claude Opus 5.6:** **`38–12–10` (`76,0%` ex-empates, IC 95% `[62,6; 85,7]`, `p = 0,0003`)**
   - **Gemini 4 Neon High:** **`42–10–8` (`80,8%` ex-empates, IC 95% `[68,1; 89,2]`, `p < 0,0001`)**
   - Falhas anotadas por conversa caem quase para metade face à `6A`: Opus **`1,85` vs `3,15`**, Neon **`1,42` vs `2,93`** (ambos abaixo do critério pré-registado `<= 1,95`).
2. **Qualidade Global contra a `Exp 6A` é empate estatístico:** Opus **`28–31–1` (`47,5%`, IC `[35,3; 60,0]`, `p = 0,795`)**; Neon **`28–28–4` (`50,0%`, IC `[37,3; 62,7]`, `p = 1,00`)**. Ambos cumprem o limiar pré-registado (`>= 45%`), mas o IC não exclui uma ligeira perda de detalhe em perguntas longas.
3. **Vitória estatística em pt-PT e Qualidade Global contra o `AMALIA-9B-0626-DPO` (`n = 60`):**
   - **pt-PT:** Opus **`43–14–3` (`75,4%`, IC `[62,9; 84,8]`, `p = 0,0002`)**; Neon **`45–9–6` (`83,3%`, IC `[71,3; 91,0]`, `p < 0,0001`)**.
   - **Qualidade Global:** Opus **`56–4–0` (`93,3%`)**; Neon **`55–5–0` (`91,7%`)**. *(Nota de transparência: o raciocínio e as capacidades gerais vêm do modelo base `Muse-Glimmer-1.5-30B`; o AMALIA-9B continua a ser a referência nacional que abriu o ecossistema e benchmarks deste projeto.)*
4. **Ressalva central (densidade de falhas por 1000 palavras):** o ganho por conversa resulta em grande medida de **escrever menos** (mediana por conversa com SP desceu de `1 323 → 569` palavras; sem SP `1 454 → 449` palavras; `0` cortes, `0` loops). **Por 1000 palavras, o candidato NÃO é mais limpo do que a `6A`** (Opus `3,20 vs 2,33`; Neon `2,45 vs 2,17`) e tem densidade semelhante à do AMALIA (Opus `3,26 vs 3,35`; Neon `2,28 vs 2,69`). **A gramática continua por resolver.**

---

## 2. Desenho Cego, Integridade e Selos SHA-256

- **Construção do pacote:** `results/cycle3_stage1/drivers/blind_c3.py`, **`120` pares** divididos em `parte_1` (`60` pares) e `parte_2` (`60` pares), sem conversas repetidas na mesma parte, lados A/B equilibrados por confronto e sem nomes de modelos ou metadados identificadores.
- **Instrução de comprimento pré-registada (neutra):** *«O comprimento, por si só, não conta a favor nem contra. Uma resposta mais curta que resolve o pedido vale tanto como uma longa; penaliza só se faltar algo de que a pessoa precisa. Não penalizes texto cortado no fim.»*
- **Cadeia de selos verificada antes da abertura da chave (`CHAVE_aberta_apos_selos.json`):**

| Artefacto | SHA-256 (prefixo / completo) |
| :--- | :--- |
| Juiz 1 — Claude Opus 5.6 `parte_1` (`opus56_verdicts.csv`) | `7ed809b9…` (`7ed809b90e48cc659fa6de560a7c2bbdfc6594d25dd3b0b9a98bffa866fd53b0`) |
| Juiz 1 — Claude Opus 5.6 `parte_2` (`opus56_verdicts.csv`) | `8ba81365…` (`8ba813656d1c5c9c492b79bdbbb8c46b4fc5462296810c6c6c1db28f0d3b04f2`) |
| Juiz 2 — Gemini 4 Neon High `parte_1` (`neon_verdicts.csv`) | `bbc23492…` (`bbc23492a1477117a658ffbcce42f928e8eaebe19e0fdeed3efff02dab040449`) |
| Juiz 2 — Gemini 4 Neon High `parte_2` (`neon_verdicts.csv`) | `a2294030…` (`a2294030bd1ef0996e0f7ffcb4ae0bcf829201f182b6040934326ca4456437a6`) |
| Chave (`CHAVE_aberta_apos_selos.json`, aberta só após os 4 selos) | `82569c97…` (`82569c9708995acfc0b5430434fa45b1cc9152ff99072b6cd545b1cf08b730e3`) |

---

## 3. Resultados Cegos Completos (`n = 120`, `camoes_eval_60 @2048`)

### 3.1 Taxas de Vitória do Candidato `v0.3-OPCD-Pilot` (Vitórias–Derrotas–Empates; taxa ex-empates com IC 95% de Wilson)

| Confronto (`n = 60` cada) | Juiz Cego | Pureza pt-PT (`V–D–E`) | Taxa pt-PT `[IC 95%]` | `p` | Qualidade Global (`V–D–E`) | Taxa Global `[IC 95%]` | `p` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0.3-OPCD`** vs **`Exp 6A` (`@2048`)** | **Claude Opus 5.6** | `38–12–10` | **`76,0%`** `[62,6; 85,7]` | `0,0003` | `28–31–1` | `47,5%` `[35,3; 60,0]` | `0,7948` |
| **`v0.3-OPCD`** vs **`Exp 6A` (`@2048`)** | **Gemini 4 Neon High** | `42–10–8` | **`80,8%`** `[68,1; 89,2]` | `< 0,0001` | `28–28–4` | `50,0%` `[37,3; 62,7]` | `1,0000` |
| **`v0.3-OPCD`** vs **`AMALIA-9B-0626-DPO`** | **Claude Opus 5.6** | `43–14–3` | **`75,4%`** `[62,9; 84,8]` | `0,0002` | `56–4–0` | **`93,3%`** `[84,1; 97,4]` | `< 0,0001` |
| **`v0.3-OPCD`** vs **`AMALIA-9B-0626-DPO`** | **Gemini 4 Neon High** | `45–9–6` | **`83,3%`** `[71,3; 91,0]` | `< 0,0001` | `55–5–0` | **`91,7%`** `[81,9; 96,4]` | `< 0,0001` |

- **Acordo exato entre os dois juízes (Opus 5.6 vs Neon High):**
  - vs `Exp 6A`: **`46/60` (`76,7%`)** em pt-PT e **`42/60` (`70,0%`)** em Qualidade Global.
  - vs `AMALIA-9B`: **`50/60` (`83,3%`)** em pt-PT e **`59/60` (`98,3%`)** em Qualidade Global.

### 3.2 Falhas por Conversa vs Densidade por 1000 Palavras

| Confronto | Juiz | Falhas / Conversa (`v0.3-OPCD` vs Ref.) | Falhas / 1000 Palavras (`v0.3-OPCD` vs Ref.) | Volume Total de Palavras (`v0.3-OPCD` vs Ref.) |
| :--- | :--- | :---: | :---: | :---: |
| **`v0.3-OPCD`** vs **`Exp 6A` (`@2048`)** | **Opus 5.6** | **`1,85`** vs `3,15` | **`3,20`** vs `2,33` *(pior em densidade)* | `34 688` vs `81 101` (`-57,2%`) |
| **`v0.3-OPCD`** vs **`Exp 6A` (`@2048`)** | **Neon High** | **`1,42`** vs `2,93` | **`2,45`** vs `2,17` *(pior em densidade)* | `34 688` vs `81 101` (`-57,2%`) |
| **`v0.3-OPCD`** vs **`AMALIA-9B-0626-DPO`** | **Opus 5.6** | **`1,88`** vs `2,30` | `3,26` vs `3,35` *(semelhante)* | `34 688` vs `41 248` (`-15,9%`) |
| **`v0.3-OPCD`** vs **`AMALIA-9B-0626-DPO`** | **Neon High** | **`1,32`** vs `1,85` | `2,28` vs `2,69` *(semelhante)* | `34 688` vs `41 248` (`-15,9%`) |

**Leitura causal direta:** a destilação do professor breve (OPCD) cortou drasticamente a verbosidade (`-57,2%` palavras totais face à `6A`, mediana `1 323 → 569` com SP e `1 454 → 449` sem SP), o que reduziu fortemente o número de falhas que o utilizador encontra numa conversa completa (`3,15 → 1,85` Opus; `2,93 → 1,42` Neon) e eliminou as marcas detetáveis sem *system prompt* (`11/60 → 0/60`). Porém, **a taxa de erro gramatical por 1000 palavras não desceu** — atacar a gramática diretamente continua a ser o trabalho principal da Etapa 2.

---

## 4. Exemplos Verbatim dos Veredictos Cegos (Ganhos, Trocas e Falhas Residuais)

### 4.1 Onde `v0.3-OPCD` Vence com Clareza (Mais Direto e Menos Falhas por Conversa)
- **`c1_002` (`c60_36`, `v0.3-OPCD` [`830` pal.] vs `6A` [`1 860` pal.] — Vitória unânime em pt-PT e Global):**
  - *Opus:* `v0.3-OPCD` (`1` falha: «base circular») vs `6A` (`4` falhas: «até à Monsaraz», «esgotam rápido», «se um dia chuvoso ou cansativo aconteceres», mistura você/tu «Quer que eu te ajude») e invenções geográficas da `6A` («Panteão dos Descobridores», A28 no Alentejo).
  - *Neon:* `1` vs `4` falhas, concorda na vitória em ambas as dimensões.
- **`c1_006` (`c60_18`, `v0.3-OPCD` [`652` pal.] vs `6A` [`1 930` pal.] — Vitória unânime em pt-PT e Global):**
  - *Opus (`0` vs `3` falhas) e Neon (`0` vs `5` falhas):* `v0.3-OPCD` sem falhas claras e tecnicamente mais exato (anel de retenção do cartucho), enquanto `6A` mistura «Feche/Tire/limpou» com «tu», escreve «vamos ao desmontar» e pt-BR «vazar».
- **`c1_007` (`c60_13`, `v0.3-OPCD` [`489` pal.] vs `AMALIA-9B` [`892` pal.] — Vitória unânime):**
  - *Opus (`1` vs `3` falhas):* `v0.3-OPCD` tem apenas «Se o senhorio reter» (por *retiver*) e responde logo com auto utilizável; `AMALIA` usa «rachaduras», erro de concordância «O que não é considerado… são» e «Entregante».

### 4.2 Onde `v0.3-OPCD` Perde em Global (Compromisso Concisão vs Detalhe/Exatidão)
- **`c1_005` (`c60_37`, `v0.3-OPCD` [`894` pal.] vs `6A` [`1 533` pal.] — Ganha pt-PT, perde Global no Opus):**
  - *Opus:* `v0.3-OPCD` mais limpo em português (`1` vs `3` falhas; `6A` escreve «vaucher», «reservo-me no direito»), mas perde em Global por errar a regra do atraso do voo alternativo (`1 hora` vs `2 horas` na `6A`).
- **`c1_011` (`c60_19`, `v0.3-OPCD` [`590` pal.] vs `6A` [`1 951` pal.] — Ganha pt-PT, perde Global no Opus):**
  - *Opus:* `v0.3-OPCD` mais limpo (`1` vs `3` falhas), mas a `6A` dá protocolo técnico mais rigoroso no quadro elétrico e não comete o erro factual do botão de teste do diferencial.

### 4.3 Falhas Gramaticais e pt-BR Residuais no `v0.3-OPCD` (Prova de que a Gramática Continua em Aberto)
- **`c1_001` (`c60_49`, vs `6A`, perde pt-PT no Opus):** «Não corrigas» (por *corrijas*), «não depende de ti a dizeres».
- **`c1_010` (`c60_55`, vs `6A`, perde pt-PT e Global no Opus):** «meias de reposto» (espanholismo), «esparadrapo», «anti-séptico» (pré-AO90), «Em primavera», «muda rápido».
- **`c1_016` (`c60_48`, vs `AMALIA`, perde pt-PT, ganha Global):** «registam o nome» (por *registem*), «sem identificar-se» (por *sem se identificar*), «foi a minha culpa», mistura «Preencha a vossa parte» com «a sua seguradora».
- **`c1_040` (`c60_50`, vs `AMALIA`, perde pt-PT, ganha Global):** brasileirismos «Pega-pega» (apanhada), «Amarelinha» (macaca), «miçangas» (missangas), «um doce para o parabéns».
- **Inspeção direta adicional em 3 conversas (erros que o detetor automático deixou passar):** «Boletim de Ocorrência», «ligas-na», «Assinai os dois» e uma referência legal mal citada.

---

## 5. Limitações Obrigatórias (Em Destaque)

1. **Densidade de falhas por 1000 palavras não melhorou:** o ganho por conversa vem em boa parte de escrever menos. Por 1000 palavras o candidato **não** é mais limpo do que a `6A` (Opus `3,20 vs 2,33`; Neon `2,45 vs 2,17`) e fica a par do `AMALIA` (Opus `3,26 vs 3,35`; Neon `2,28 vs 2,69`). **A gramática continua por resolver.**
2. **Qualidade Global contra a `6A` é empate:** Opus `47,5%` IC `[35,3; 60,0]` e Neon `50,0%` IC `[37,3; 62,7]` — o intervalo de confiança não exclui uma perda real de qualidade global.
3. **`camoes_eval_60` é conjunto de desenvolvimento:** já foi usado nos Ciclos 2 e 3. A validação independente real exige o conjunto selado **`camoes_eval_100`** (nunca visto).
4. **Regra 2 e Regra 3 ainda incompletas:** falta medir **matemática (`math_500_pt`)** e falta a **leitura humana cega por falantes nativos de pt-PT**. **Não há promoção nem release no Hugging Face.**
5. **Limitações dos juízes LLM e desvios de protocolo:**
   - Apenas juízes LLM anotaram falhas; contra o `AMALIA-9B` a cegueira é fraca porque o seu estilo (listas curtas e estrutura formulaica) é reconhecível.
   - Antes de selar, o juiz Opus `parte_1` gravou 4 pares (`c1_045` a `c1_048`) sem o texto à vista e releu-os posteriormente; o juiz Opus `parte_2` processou a avaliação em dois lotes maiores.
6. **Cegueira do detetor automático por regras:** mesmo com `0/60` marcas sem SP e `2/60` com SP no detetor automático, a leitura manual de apenas 3 conversas detetou falhas reais invisíveis às regras («Boletim de Ocorrência», «ligas-na», «Assinai os dois» e uma lei mal citada).
