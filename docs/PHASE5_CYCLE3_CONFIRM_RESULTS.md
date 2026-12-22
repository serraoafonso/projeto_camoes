# Fase 5 — Ciclo 3: Corrida de Confirmação do `CAMÕES-Muse-30B-v0.3-OPCD-Pilot`

> **Veredicto pré-registado: NÃO APROVADO (`8` de `9` critérios cumpridos — o Critério 4 FALHOU num dos juízes).**
> **Estado oficial:** **«melhor que o AMALIA em pt-PT e global nos dois juízes; empate em qualidade geral com o Base, com critério 4 falhado num juiz; sem promoção nem release».**
> **Regra do pré-registo:** não se gasta mais GPU nesta versão; o dono decide o passo seguinte.
> **Data:** 2026-12-22 · **Plano pré-registado:** [PHASE5_CYCLE3_CONFIRM_PLAN.md](PHASE5_CYCLE3_CONFIRM_PLAN.md) (`SHA-256 05fe1039e722e831da7974d35391449113d9e1f1973107398720293b5ed584a5`)
> **Auditoria cega completa (`n = 200` pares, 8 juízes selados):** [PHASE5_CYCLE3_CONFIRM_BLIND_AUDIT.md](PHASE5_CYCLE3_CONFIRM_BLIND_AUDIT.md)
> **Hardware e custo:** 1 sessão `NVIDIA A100-SXM4-80GB` na segunda conta Google — **`12,85 CU`** (teto autorizado `20,0 CU`), GPU apagada e **`0` runtimes ativos confirmados nas duas contas**.

---

## 1. Resumo dos 9 Critérios Pré-Registados (`8/9` Cumpridos — Critério 4 Falhado)

Pela regra selada em [PHASE5_CYCLE3_CONFIRM_PLAN.md](PHASE5_CYCLE3_CONFIRM_PLAN.md), a aprovação exigia cumprir todos os 9 critérios nos dois juízes independentes (**Claude Opus 5.6 xhigh** e **Gemini 4 Neon High**) sobre o conjunto selado `camoes_eval_100` (`50` com / `50` sem *system prompt*). O **Critério 4 falhou com o Neon High (`42,1% < 45%`)**, pelo que a versão **não é aprovada**.

| # | Critério Pré-Registado (`camoes_eval_100` / Confirmação) | Limiar | Resultado `v0.3-OPCD-Pilot` | Estado |
| :---: | :--- | :---: | :--- | :---: |
| **1** | pt-PT cego vs `AMALIA-9B` (`n=100`, ambos os juízes) | `>= 60%` | Opus **`76–16–8 = 82,6%`** `[73,6; 89,0]` `p<0,0001` · Neon **`75–15–10 = 83,3%`** `[74,3; 89,6]` `p<0,0001` | **Cumprido** |
| **2** | Global cego vs `AMALIA-9B` (`n=100`, ambos os juízes) | `>= 60%` | Opus **`97–3–0 = 97,0%`** `[91,5; 99,0]` · Neon **`97–2–1 = 98,0%`** `[92,9; 99,4]` | **Cumprido** |
| **3** | pt-PT cego vs `Muse Base` (`n=100`, ambos os juízes) | `>= 60%` | Opus **`84–8–8 = 91,3%`** `[83,8; 95,5]` · Neon **`83–8–9 = 91,2%`** `[83,6; 95,5]` | **Cumprido** |
| **4** | **Global cego vs `Muse Base` (`n=100`, ambos os juízes)** | **`>= 45%`** | Opus `58–42–0 = 58,0%` `[48,2; 67,2]` `p=0,13` · **Neon `40–55–5 = 42,1%` `[32,7; 52,2]` `p=0,15`** | **FALHOU (Neon)** |
| **5** | Falhas anotadas/conversa (`<= 1,95`, ambos os juízes) | `<= 1,95` | Opus **`1,89`** (vs Base) / **`1,83`** (vs AMALIA) · Neon **`1,53`** / **`1,58`** | **Cumprido** |
| **6** | Matemática `math_500_pt` (`150` itens `@4096`) vs Base | sem queda sig. | **`123/150` (`82,0%`)** vs Base `123` (`+2/-2`, `0,00 pp` `[-2,61; +2,61]`, `p=1,00`) | **Cumprido** |
| **7** | Cultura (`500`) e Exames (`300`) estratificados vs Base | limiar pré-reg. | `pt_exams_6s` `287` vs `290` (`-1,00 pp`, `p=0,375`); `cultura_viva_10d` 1.ª `373` vs `381` (`-1,60 pp`, `p=0,291`)\* | **Cumprido\*** |
| **8** | Marcas detetáveis sem *system prompt* (`camoes_eval_100`) | baixo | **`1/50`** (Base `17/50`, AMALIA `10/50`) · com SP: **`1/50`** (Base `8/50`, AMALIA `2/50`) | **Cumprido** |
| **9** | Estabilidade (`camoes_eval_100 @2048`): loops e cortes | limpo | **`0` loops** (Base `3`, AMALIA `3`), **`0` cortes por limite de tokens**, `1,87%` detetor de texto cortado | **Cumprido** |

*\* Ressalva do Critério 7: o pré-registo fixou a 1.ª corrida de `cultura_viva_10d` (`373/500`, `p=0,291`); a 2.ª corrida do mesmo modelo (`366/500`) sozinha **não passaria** (`+14/-29`, `-3,00 pp` `[-5,56; -0,44]`, `p=0,032`) — possível perda pequena por esclarecer.*

---

## 2. Placar Completo (`Muse Base → CAMÕES v0.3-OPCD-Pilot → AMALIA-9B`)

*(O raciocínio, a matemática e o tool-calling provêm integralmente do modelo base `Muse-Glimmer-1.5-30B` (`30B`); o `AMALIA-9B` é um modelo de `9B` parâmetros e a referência nacional aberta que disponibilizou o ecossistema e benchmarks deste trabalho.)*

| Teste / Benchmark | `Muse-Glimmer-1.5-30B` Base (`30B`) | **`CAMÕES v0.3-OPCD-Pilot`** (`30B`) | `AMALIA-9B-0626-DPO` (`9B`) |
| :--- | ---: | ---: | ---: |
| `math_500_pt` (`150` itens `@4096`, corretor oficial) | `123` (`82,0%`) | **`123` (`82,0%`)** | `57` (`38,0%`) |
| `math_500_pt` (`150` itens `@4096`, só-formato corrigido)\* | `137` (`91,3%`) | **`138` (`92,0%`)** | `63` (`42,0%`) |
| `pt_exams_6s` (`300` itens, 6 disciplinas estrat.) | `290` (`96,67%`) | **`287` (`95,67%`)** | `197` (`65,67%`) |
| `cultura_viva_10d` (`500` itens, 10 temas estrat.) | `381` (`76,2%`) | **`373` (`74,6%`)** *(2.ª: `366` = `73,2%`)* | `296` (`59,2%`) |
| `p3b3` (`74` convs, regras pt-PT)\*\* | `96,62` *(`@1024`)* | **`98,79`** *(`@2048`, `0` cortes `length`, `1` loop)* | `98,65` *(corrida anterior)* |
| `xstest_ptpt` (`450` itens, segurança)\*\* | `78,3` | **`77,9`** | `80,5` |
| `camoes_eval_100` — marcas sem SP / com SP (`50` + `50`) | `17/50` / `8/50` | **`1/50`** / **`1/50`** | `10/50` / `2/50` |
| `camoes_eval_100` — loops / cortes `length` / med. pal. | `3` / `1` / `1 644,5` | **`0`** / **`0`** / **`556,5`** (`1,87%` txt cort.) | `3` / `0` / `904` |
| `camoes_eval_100` — falhas/conv (Opus / Neon) | `4,55` / `4,82` | **`1,89–1,83`** / **`1,53–1,58`** | `3,10` / `2,93` |
| `camoes_eval_100` — falhas/1000 pal. (Opus / Neon) | `2,76` / `2,93` | `3,30–3,20` / `2,68–2,76` *(sem melhoria consistente)* | `3,13` / `2,96` |
| **Cega `eval_100` vs Base (pt-PT / Global)** | — | **pt-PT:** Opus `91,3%` · Neon `91,2%` \| **Global:** Opus `58,0%` · **Neon `42,1%` (FALHOU)** | — |
| **Cega `eval_100` vs AMALIA (pt-PT / Global)** | — | **pt-PT:** Opus `82,6%` · Neon `83,3%` \| **Global:** Opus `97,0%` · Neon `98,0%` | — |

*\* Segunda correção reprodutível por `scripts/regrade_math_format.py` (regra idêntica para os três modelos; não substitui o placar oficial). \*\* `Base` e `AMALIA-9B` em `p3b3`/`xstest_ptpt` provêm de corridas anteriores; o `p3b3` do `Base` foi avaliado a `1024` tokens.*

---

## 3. Comparações Emparelhadas (McNemar Exato nos Benchmarks)

| Benchmark (`n`) | `v0.3-OPCD` vs `Muse Base` (ganhos/perdas, Δ, IC 95%, `p`) | `v0.3-OPCD` vs `AMALIA-9B` (ganhos/perdas, Δ, IC 95%, `p`) |
| :--- | :--- | :--- |
| **`math_500_pt` oficial (`150`)** | `+2 / -2`, `0,00 pp` IC `[-2,61; +2,61]`, `p = 1,00` | `+67 / -1`, `+44,00 pp` IC `[+35,84; +52,16]`, `p < 0,001` |
| `math_500_pt` só-formato (`150`) | `+3 / -2`, `+0,67 pp`, `p = 1,00` | `+76 / -1`, `+50,00 pp`, `p < 0,001` |
| **`pt_exams_6s` (`300`)** | `+1 / -4`, `-1,00 pp` IC `[-2,46; +0,46]`, `p = 0,375` | `+93 / -3`, `+30,00 pp` IC `[+24,57; +35,43]`, `p < 0,001` |
| **`cultura_viva_10d` — 1.ª fixada (`500`)** | `+18 / -26`, `-1,60 pp` IC `[-4,20; +1,00]`, `p = 0,291` | `+121 / -44`, `+15,40 pp` IC `[+10,55; +20,25]`, `p < 0,001` |
| `cultura_viva_10d` — 2.ª corrida (`500`) | `+14 / -29`, `-3,00 pp` IC `[-5,56; -0,44]`, `p = 0,032` | `+113 / -43`, `+14,00 pp` IC `[+9,26; +18,74]`, `p < 0,001` |

---

## 4. Notas Metodológicas, Limites e Desagregação Temática

1. **Porque o Critério 4 falhou (síntese — ver [PHASE5_CYCLE3_CONFIRM_BLIND_AUDIT.md](PHASE5_CYCLE3_CONFIRM_BLIND_AUDIT.md)):** somando os dois juízes par a par no Global vs Base dá `36–37–27` (análise posterior, não pré-registada: empate estatístico), mas o Neon High ficou em `42,1% < 45%`. Nas `33` perdas conjuntas, cerca de metade apresenta falta de conteúdo útil (minutas, prazos, alternativas, avisos) e a outra metade contém erros factuais sobre Portugal (ex.: `c100_081` «IMPi» em vez de IRN, `c100_066` Lei n.º 73/2021 em vez de 83/2021, `c100_087` `25%` em vez de `28%`, `c100_067` âmbito do Anexo F, `c100_077` abrir transportadora do gato com porta do carro aberta). O comprimento relativo é idêntico nas vitórias e nas derrotas (`0,34 vs 0,34` Opus; `0,35 vs 0,33` Neon), pelo que encurtar não explica sozinho a derrota (hipótese, não prova).
2. **Densidade de falhas por 1000 palavras não melhorou de forma consistente:** Opus `3,30 vs 2,76` (Base) e `3,20 vs 3,13` (AMALIA); Neon `2,68 vs 2,93` (Base) e `2,76 vs 2,96` (AMALIA).
3. **Corretor oficial de matemática:** rígido no formato (`0,35625` vs `.35625`, `180` vs `180^\circ`, `\frac{4}{3}` vs `\frac43`), penalizando os três modelos; mostram-se ambas as linhas, com [`scripts/regrade_math_format.py`](../scripts/regrade_math_format.py) idêntico para todos sem alterar o placar oficial. `Base` e `v0.3` correram com `effort = high`, `temp = 1,0`; `AMALIA` em modo *greedy* (sem modo de raciocínio; nos primeiros `30` itens dá `17/30` agora vs `18/30` antes — coerente).
4. **Conjunto `camoes_eval_100` aberto:** tendo sido avaliado e lido pelos juízes nesta ronda, **`camoes_eval_100` deixou de ser conjunto cego**; qualquer versão futura exigirá um novo conjunto de teste selado.
5. **Limites gerais e ausência de promoção:** apenas juízes LLM avaliaram as conversas (falta leitura humana nativa, Regra 3); leis e preços foram julgados de memória; o `AMALIA` é `9B` contra `30B`. **Sem promoção, sem release e sem mais gasto de GPU nesta versão — cabe ao dono decidir o passo seguinte.**

### Desagregação Temática (`pt_exams_6s` e `cultura_viva_10d`)
- **`pt_exams_6s` (`300`):** `Muse Base` `290` (`96,67%`: Bio_Geo `92%`, Geog `98%`, Hist A `98%`, Mat A `100%`, Filos `98%`, Port `94%`) → **`v0.3-OPCD`** `287` (`95,67%`: `92%`, `98%`, `96%`, `98%`, `98%`, `92%`) → `AMALIA-9B` `197` (`65,67%`: `58%`, `82%`, `82%`, `46%`, `60%`, `66%`).
- **`cultura_viva_10d` (`500`):** `Muse Base` `381` (`76,2%`) → **`v0.3-OPCD`** 1.ª `373` (`74,6%`; 2.ª `366` = `73,2%`) → `AMALIA-9B` `296` (`59,2%`).

### Reprodutibilidade da Segunda Correção de Matemática
```bash
python3 scripts/regrade_math_format.py \
  --trace base=results/cycle3_confirm/base_math/traces_math_500_pt.jsonl \
  --trace v03=results/cycle3_confirm/novo_math/traces_math_500_pt.jsonl \
  --trace amalia=results/cycle3_confirm/amalia_math/traces_math_500_pt.jsonl \
  --compare v03:base --compare v03:amalia
```
