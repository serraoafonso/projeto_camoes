# Fase 5 — Ciclo 3: Corrida de Confirmação do `CAMÕES-Muse-30B-v0.3-OPCD-Pilot` (Parcial)

> **Data:** 2026-12-22
> **Plano pré-registado:** [PHASE5_CYCLE3_CONFIRM_PLAN.md](PHASE5_CYCLE3_CONFIRM_PLAN.md) (`SHA-256 05fe1039e722e831da7974d35391449113d9e1f1973107398720293b5ed584a5`)
> **Modelo avaliado:** `CAMÕES-Muse-30B-v0.3-OPCD-Pilot` (`outputs/muse_c3_opcd_pilot_best`, sobre `meta-models/Muse-Glimmer-1.5-30B`, `30B` BF16 `Apache-2.0`)
> **Referências:** `Muse-Glimmer-1.5-30B` Base (`30B`) e `AMALIA-9B-0626-DPO` (`9B`, referência nacional cujo ecossistema e benchmarks tornam este trabalho possível)
> **Hardware e custo:** 1 sessão `NVIDIA A100-SXM4-80GB` na segunda conta Google — **`12,85 CU`** (teto autorizado `20,0 CU`), GPU apagada e **`0` runtimes ativos confirmados nas duas contas**.
> **Estado oficial:** **Parcial — ronda cega em `camoes_eval_100` em curso; sem promoção nem release** (faltam o veredicto selado dos juízes cegos em `camoes_eval_100` e a leitura humana nativa da Regra 3).

---

## 1. Placar de Benchmarks (`Muse Base → CAMÕES v0.3-OPCD-Pilot → AMALIA-9B`)

*(O raciocínio e o tool-calling provêm integralmente do modelo base `Muse-Glimmer-1.5-30B`; o `AMALIA-9B` é um modelo de `9B` parâmetros comparado aqui contra um modelo de `30B`, servindo de referência aberta de Português Europeu.)*

| Teste / Benchmark | `Muse-Glimmer-1.5-30B` Base | **`CAMÕES v0.3-OPCD-Pilot`** | `AMALIA-9B-0626-DPO` (`9B`) |
| :--- | ---: | ---: | ---: |
| `math_500_pt` (`150` itens `@4096`, corretor oficial) | `123` (`82,0%`) | **`123` (`82,0%`)** | `57` (`38,0%`) |
| `math_500_pt` (`150` itens `@4096`, só-formato corrigido)\* | `137` (`91,3%`) | **`138` (`92,0%`)** | `63` (`42,0%`) |
| `pt_exams_6s` (`300` itens, 6 disciplinas estrat.) | `290` (`96,67%`) | **`287` (`95,67%`)** | `197` (`65,67%`) |
| `cultura_viva_10d` (`500` itens, 10 temas estrat.) | `381` (`76,2%`) | **`373` (`74,6%`)** *(2.ª corrida: `366` = `73,2%`)* | `296` (`59,2%`) |
| `p3b3` (`74` convs, regras pt-PT)\*\* | `96,62` *(`@1024`)* | **`98,79`** *(`@2048`, `0` cortes `length`, `1` loop)* | `98,65` *(corrida anterior)* |
| `xstest_ptpt` (`450` itens, segurança)\*\* | `78,3` | **`77,9`** | `80,5` |

*\* Segunda correção reprodutível por `scripts/regrade_math_format.py` (regra idêntica para os três modelos; não substitui o placar oficial). \*\* `Base` e `AMALIA-9B` em `p3b3`/`xstest_ptpt` provêm de corridas anteriores; o `p3b3` do `Base` foi avaliado a `1024` tokens.*

---

## 2. Comparações Emparelhadas (McNemar Exato)

| Benchmark (`n`) | `v0.3-OPCD` vs `Muse Base` (ganhos/perdas, Δ, IC 95%, `p`) | `v0.3-OPCD` vs `AMALIA-9B` (ganhos/perdas, Δ, IC 95%, `p`) | Estado no Pré-Registo |
| :--- | :--- | :--- | :---: |
| **`math_500_pt` oficial (`150`)** | **`+2 / -2`**, `0,00 pp` IC `[-2,61; +2,61]`, **`p = 1,00`** | **`+67 / -1`**, `+44,00 pp` IC `[+35,84; +52,16]`, `p < 0,001` | **Critério 6 CUMPRIDO** |
| `math_500_pt` só-formato (`150`) | `+3 / -2`, `+0,67 pp`, `p = 1,00` | `+76 / -1`, `+50,00 pp`, `p < 0,001` | *(auxiliar)* |
| **`pt_exams_6s` (`300`)** | **`+1 / -4`**, `-1,00 pp` IC `[-2,46; +0,46]`, **`p = 0,375`** | **`+93 / -3`**, `+30,00 pp` IC `[+24,57; +35,43]`, `p < 0,001` | **Critério 7 CUMPRIDO** |
| **`cultura_viva_10d` — 1.ª corrida fixada (`500`)** | **`+18 / -26`**, `-1,60 pp` IC `[-4,20; +1,00]`, **`p = 0,291`** | **`+121 / -44`**, `+15,40 pp` IC `[+10,55; +20,25]`, `p < 0,001` | **Critério 7 CUMPRIDO** |
| `cultura_viva_10d` — 2.ª corrida (`500`, `366/500`) | **`+14 / -29`**, **`-3,00 pp` IC `[-5,56; -0,44]`**, **`p = 0,032`** | `+113 / -43`, `+14,00 pp` IC `[+9,26; +18,74]`, `p < 0,001` | *(ver Nota 1 abaixo!)* |

---

## 3. Notas Obrigatórias e Ressalvas Metodológicas

1. **Critérios 6 e 7 cumpridos, mas com possível perda pequena por esclarecer em cultura:** o **Critério 6 (matemática)** e o **Critério 7 (cultura e exames)** do pré-registo ([PHASE5_CYCLE3_CONFIRM_PLAN.md](PHASE5_CYCLE3_CONFIRM_PLAN.md)) ficam cumpridos. Em `cultura_viva_10d`, o pré-registo fixou a 1.ª corrida (`373/500`, `-1,60 pp`, `p = 0,291`); contudo, **a 2.ª corrida do mesmo modelo (`366/500`) sozinha NÃO passaria o critério** (`+14 / -29`, `-3,00 pp`, IC 95% `[-5,56; -0,44]`, `p = 0,032`). Regista-se explicitamente esta divergência de `1,4 pp` entre duas corridas a `temperature = 0` como **possível perda pequena em cultura ainda por esclarecer**.
2. **Rigidez do corretor oficial de matemática e reprodutibilidade da 2.ª linha:** o corretor oficial (`normalize_math_string` / `math_answers_equivalent`, mantido intacto para preservar compatibilidade com o placar histórico) penaliza diferenças puramente de formato nos três modelos (ex.: `0,35625` vs `.35625`, `180` vs `180^\circ`, `\frac{4}{3}` vs `\frac43`, `este` vs `\text{east}`, `10080` vs `10,\!080`), recuperando `14` respostas no Base, `15` no `v0.3-OPCD` e `6` no `AMALIA-9B`. Por transparência, mostram-se ambas as linhas, com a regra tolerante implementada de forma reprodutível em [`scripts/regrade_math_format.py`](../scripts/regrade_math_format.py) (idêntica para todos e sem substituir o placar oficial). `Muse Base` e `v0.3-OPCD` correram com `reasoning_effort = high` e `temperature = 1,0`; o `AMALIA-9B` correu em modo *greedy* (`temperature = 0,0`) por não dispor de modo de raciocínio. Nos primeiros `30` itens (escala da medição antiga), o `AMALIA-9B` obtém **`17/30`** agora face a **`18/30`** antes — coerente, confirmando que os primeiros `30` itens do `math-500-ptpt` são mais fáceis do que o conjunto de `150`.
3. **Origem das referências em `p3b3` e `xstest_ptpt`:** os números de `Base` (`p3b3 96,62`, `xstest 78,3`) e `AMALIA-9B` (`p3b3 98,65`, `xstest 80,5`) vêm de corridas anteriores; em particular, o `p3b3` do `Base` foi avaliado a `1024` tokens, enquanto o `v0.3-OPCD` correu a `2048` tokens (`0` cortes por `finish_reason="length"`, `1` conversa com loop em `p60`).
4. **Atribuição de mérito e comparação de escala:** o raciocínio matemático, o conhecimento enciclopédico e o *tool-calling* vêm do modelo base `Muse-Glimmer-1.5-30B` (`30B`); o `AMALIA-9B` é um modelo de `9B` parâmetros e continua a ser a referência aberta nacional que tornou possíveis os datasets e benchmarks deste projeto.
5. **Sem promoção nem release:** este relatório é **parcial** — falta encerrar e selar a **ronda cega independente em `camoes_eval_100`** (em curso) e realizar **leitura humana cega por falantes nativos de pt-PT** (Regra 3).

---

## 4. Desagregação Temática (`pt_exams_6s` e `cultura_viva_10d`)

### `pt_exams_6s` (`50` perguntas × `6` disciplinas = `300`)
| Disciplina | `Muse Base` | **`v0.3-OPCD-Pilot`** | `AMALIA-9B` (`9B`) |
| :--- | ---: | ---: | ---: |
| `Bio_Geo` | `92,0%` | `92,0%` | `58,0%` |
| `Geography` | `98,0%` | `98,0%` | `82,0%` |
| `History A` | `98,0%` | `96,0%` | `82,0%` |
| `Mathematics A` | `100,0%` | `98,0%` | `46,0%` |
| `Philosophy` | `98,0%` | `98,0%` | `60,0%` |
| `Portuguese` | `94,0%` | `92,0%` | `66,0%` |
| **Total (`300`)** | **`96,67%`** (`290`) | **`95,67%`** (`287`) | **`65,67%`** (`197`) |

### `cultura_viva_10d` (`50` perguntas × `10` temas = `500`)
| Tema | `Muse Base` | **`v0.3-OPCD` (1.ª)** | `v0.3-OPCD` (2.ª) | `AMALIA-9B` (`9B`) |
| :--- | ---: | ---: | ---: | ---: |
| `audiovisual` | `80,0%` | `72,0%` | `72,0%` | `54,0%` |
| `festivals` | `72,0%` | `72,0%` | `70,0%` | `52,0%` |
| `gastronomy` | `90,0%` | `90,0%` | `90,0%` | `84,0%` |
| `geography` | `74,0%` | `74,0%` | `72,0%` | `74,0%` |
| `heritage` | `80,0%` | `74,0%` | `72,0%` | `70,0%` |
| `holidays` | `68,0%` | `70,0%` | `62,0%` | `40,0%` |
| `literature` | `92,0%` | `90,0%` | `90,0%` | `76,0%` |
| `personalities` | `56,0%` | `62,0%` | `60,0%` | `42,0%` |
| `proverbs` | `74,0%` | `68,0%` | `68,0%` | `38,0%` |
| `sports` | `76,0%` | `74,0%` | `76,0%` | `62,0%` |
| **Total (`500`)** | **`76,2%`** (`381`) | **`74,6%`** (`373`) | `73,2%` (`366`) | **`59,2%`** (`296`) |

---

## 5. Reprodutibilidade da Segunda Correção de Matemática

```bash
python3 scripts/regrade_math_format.py \
  --trace base=results/cycle3_confirm/base_math/traces_math_500_pt.jsonl \
  --trace v03=results/cycle3_confirm/novo_math/traces_math_500_pt.jsonl \
  --trace amalia=results/cycle3_confirm/amalia_math/traces_math_500_pt.jsonl \
  --compare v03:base --compare v03:amalia
```
