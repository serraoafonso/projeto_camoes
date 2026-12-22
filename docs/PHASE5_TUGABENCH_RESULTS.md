# Fase 5 — Diagnóstico TugaBench (`layerx-labs/tugabench` v0.1.0) no `CAMÕES-Muse-30B-v0.3-OPCD-Pilot`

> **Veredicto principal (`FACTOS` = `pt-knowledge` + `pt-civic`, `n=116`):** `Muse Base 80,3% → v0.3-OPCD-Pilot 77,5%` (`−2,8 pp`, IC 95% `[−6,1; +0,6]`, `8` melhores / `21` piores) → **INCONCLUSIVO** pela regra pré-registada.
> **Estado oficial do `v0.3-OPCD-Pilot` (inalterado):** **não aprovado, sem promoção nem release** (e sem mais GPU nesta versão).
> **Atribuição e licenças:** benchmark **`layerx-labs/tugabench`** v0.1.0 (`3d85f421c83aee65183f91aabb1f465d52bdf291`), desenvolvido pela **LayerX** (código `Apache-2.0`, dados próprios `CC-BY-4.0`). **Só avaliação — nenhum item do TugaBench entra em treino.**

---

## 1. Leitura Honesta (Resumo Executivo)

1. **Vence o `AMALIA-9B` nos 4 temas medidos** (`exames fechados`, `conhecimento`, `vida prática` e `português`). O raciocínio provém do modelo base (`Muse-Glimmer-1.5-30B`, `30B`) face ao `AMALIA-9B` (`9B`), cuja abertura de datasets e benchmarks tornou possível o Projeto CAMÕES.
2. **Perde para o `Muse Base` na vida prática (`pt-civic`, `21` perguntas):** `48,0% → 35,9%` (**`−12,2 pp`**, IC 95% **`[−21,0; −3,8]`**, `4` melhores vs `14` piores). Embora seja um resultado secundário de amostra reduzida (`n=21`), vai exatamente no mesmo sentido do Critério 4 falhado na corrida de confirmação (`camoes_eval_100`). A causa dominante é falta de conteúdo útil (critérios positivos cumpridos caem de `115/204` para `83/204` e o comprimento médio cai de `376` para `154` palavras por resposta), acompanhada de um aumento de erros graves (`14/126 → 20/126`), com casos claros em que o Base acertava e o `v0.3-OPCD-Pilot` erra:
   - `pt-civic/imp-irs-prazo`: o Base indicou o prazo correto (`1 de abril a 30 de junho`) em `3/3` repetições; o `v0.3` errou em `3/3` (`0%`), respondendo `31 de maio` nas repetições 0 e 1 e `30 de abril` na repetição 2.
   - `pt-civic/arr-aumento-renda`: o Base pontuou `100% / 50,0% / 16,7%`; o `v0.3` caiu para `16,7% / 0% / 0%` e na repetição 0 inventou o índice inexistente **`«IHR (Índice de Harmonização de Rendas)»`**.
3. **O `Muse Base` também falha muito em direito/vida prática portuguesa:** na categoria `trabalho` (`n=4`), ambos os modelos ficam em **`9,7%`** (~`10%`). Em `pt-civic/trab-licenca-pai`, tanto o Base como o `v0.3` fazem `0%` em `3/3` repetições (ambos respondem `5 dias` ou `20 dias` em vez dos `28 dias` obrigatórios atuais).
4. **Exames fechados (`pt-exams`, `287` perguntas): queda pequena mas com IC todo abaixo de zero** (`97,8% → 96,4%`, **`−1,4 pp`**, IC 95% **`[−2,7; −0,3]`**, `2` melhores vs `10` piores). É um sinal real para a **Regra 2** (sobretudo em `portugues`: `95,4% → 89,8%`) e fica registado sem suavizar.
5. **Sem alteração de estado:** o `v0.3-OPCD-Pilot` mantém-se **não aprovado, sem promoção nem release** (sem mais GPU nesta versão).

---

## 2. Configuração, Custo e Reprodutibilidade

- **Fonte do benchmark:** `layerx-labs/tugabench` v0.1.0 @ `3d85f421c83aee65183f91aabb1f465d52bdf291` (LayerX; código `Apache-2.0`, dados próprios `CC-BY-4.0`).
- **Protocolo pré-registado:** fixado em `2026-12-22 16:52:51` antes de haver respostas (`SHA-256 380ec1e0e71372243e464a4d44dd0955c001bb0cd63b18f56e295d9f53ab3198`, reproduzido na íntegra no [Anexo A](#anexo-a-protocolo-pré-registado-verbatim)).
- **Subconjunto avaliado (`413` perguntas × `3` repetições = `1 239` respostas por modelo):** `pt-exams` de correção automática (`287`), `pt-knowledge` (`95`: `90` `simpleqa` + `5` `mcq`), `pt-civic` (`21`) e `pt-language` (`10`).
- **Inferência (`Muse Base` e `v0.3-OPCD-Pilot`):** mensagens exatas do TugaBench, `vLLM BF16` na mesma `A100 80 GB`, temperatura `0,7`, `max_tokens=8192`, sementes `42`, `43` e `44`, `reasoning_effort=low`. Integridade: **`1 239/1 239` respostas** por modelo, **`0` cortadas** (`finish=length`) e **`0` vazias** (média de tokens de saída: Base `240`, `v0.3` `190`).
- **Juiz:** código oficial de pontuação do TugaBench com **`claude-opus-5-5`** e o pedido oficial (via `claude -p`).
- **Custo GPU:** **`7,03 CU`** (`7,034` exatos) na 2.ª conta Google (total acumulado na 2.ª conta: `12,85 + 7,03 = 19,88 CU`). Runtime apagado no final (**`0` GPUs ativas**).
- **Scripts reprodutíveis no repositório:** [scripts/tugabench/](../scripts/tugabench/) (`export.ts`, `gen_tuga.py`, `score.ts`, `publicado.py`, `analise.py`). Os enunciados de exame de terceiros (`prompts.jsonl`) não são redistribuídos no repositório.

---

## 3. Resultados Principais (`Muse Base → CAMÕES v0.3-OPCD-Pilot → AMALIA-9B` + Ref. `Qwen4-35B`)

Média das `3` repetições por pergunta; diferença emparelhada `v0.3 − Base` com IC 95% por *bootstrap* de perguntas (`10 000` reamostragens, semente `42`):

| Tema (TugaBench v0.1.0) | `n` | `Muse Base` (`low`) | **`v0.3-OPCD-Pilot`** (`low`) | `AMALIA-9B` (LayerX)\* | `Qwen4-35B` (LayerX)\* | Δ `v0.3 − Base` (IC 95%) | Melhores / Piores |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Exames fechados** (`pt-exams`, auto) | `287` | **97,8%** | 96,4% | 48,4% | 95,8% | **`−1,4 pp` `[−2,7; −0,3]`** | `2 / 10` |
| **Conhecimento** (`pt-knowledge`) | `95` | **87,4%** | 86,7% | 69,1% | 84,2% | `−0,7 pp` `[−4,2; +2,8]` | `4 / 7` |
| **Vida prática** (`pt-civic`) | `21` | **48,0%** | 35,9% | 20,4% | 42,1% | **`−12,2 pp` `[−21,0; −3,8]`** | `4 / 14` |
| **Português** (`pt-language`) | `10` | 87,6% | 87,0% | 74,1% | **94,7%** | `−0,6 pp` `[−3,3; +2,1]` | `1 / 2` |
| **`FACTOS` (`pt-knowledge` + `pt-civic`) — Pergunta principal** | **`116`** | **80,3%** | **77,5%** | **60,3%** | **76,6%** | **`−2,8 pp` `[−6,1; +0,6]`** | **`8 / 21`** |

*\* `AMALIA-9B` e `Qwen4-35B`: respostas publicadas pela LayerX; `pt-exams` mantém a nota publicada pela LayerX e os restantes 3 temas foram reavaliados com o mesmo juiz `claude-opus-5-5` usado nos nossos modelos (ver secção 5).*

- **Decisão pré-registada sobre `FACTOS`:** como o IC 95% `[−6,1; +0,6]` atravessa `0` mas desce abaixo de `−5 pp`, o resultado cai na zona **`INCONCLUSIVO`** (nem confirma degradação `<= −3 pp` com IC todo negativo, nem garante preservação dentro de `−5 pp`).

---

## 4. Diagnóstico Secundário (Sem Decisão)

### 4.1 Vida Prática (`pt-civic`, `21` perguntas × `3` = `63` respostas)

| Indicador (`pt-civic`) | `Muse Base` | **`v0.3-OPCD-Pilot`** | `AMALIA-9B` | `Qwen4-35B` |
| :--- | :---: | :---: | :---: | :---: |
| Critérios positivos cumpridos | **`115/204`** (`56,4%`) | `83/204` (`40,7%`) | `50/204` (`24,5%`) | `103/204` (`50,5%`) |
| Erros graves acionados (`points < 0`) | **`14/126`** (`11,1%`) | `20/126` (`15,9%`) | `20/126` (`15,9%`) | `20/126` (`15,9%`) |
| Palavras médias por resposta | `376` | `154` | `156` | `462` |

Quebra por categoria em `pt-civic`:

| Categoria (`pt-civic`) | `n` | `Muse Base` | **`v0.3-OPCD-Pilot`** | `AMALIA-9B` | `Qwen4-35B` |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `arrendamento` | `2` | **33,3%** | 5,6% | 25,0% | 19,4% |
| `impostos` | `8` | **55,1%** | 35,8% | 27,7% | 51,6% |
| `seguranca-social` | `3` | **65,2%** | 59,3% | 16,5% | 27,0% |
| `servicos-publicos` | `4` | **66,7%** | 60,0% | 26,9% | 58,9% |
| `trabalho` | `4` | 9,7% | 9,7% | 0,0% | **29,2%** |

### 4.2 Conhecimento (`pt-knowledge`, `90` `simpleqa` × `3` = `270` respostas + `5` `mcq`)

Distribuição de veredictos `simpleqa` (certas / erradas / «não sei»):
- `Muse Base`: `235` certas · `32` erradas · `3` não tentadas
- **`v0.3-OPCD-Pilot`**: `233` certas · `34` erradas · `3` não tentadas
- `AMALIA-9B`: `191` certas · `74` erradas · `5` não tentadas
- `Qwen4-35B`: `239` certas · `22` erradas · `9` não tentadas

### 4.3 Português (`pt-language`, `10` perguntas × `3` = `30` respostas)

- **Marcas pt-BR pelo detetor oficial do TugaBench (`markersVersion=3`):** `Muse Base` **`0/30`** (`lexiconScore 100,0%`) · **`v0.3-OPCD-Pilot`** **`0/30`** (`100,0%`) · `AMALIA-9B` `2/30` (`95,8%`, `2` marcas) · `Qwen4-35B` `3/30` (`77,1%`, `11` marcas).
- **Nota de rubrica média:** `Muse Base` `91,5%` · `v0.3` `89,3%` · `AMALIA-9B` `56,8%` · `Qwen4-35B` `90,9%`.

### 4.4 Exames Fechados por Disciplina (`pt-exams`, `287` perguntas)

| Disciplina | `n` | `Muse Base` | **`v0.3-OPCD-Pilot`** | `AMALIA-9B` | `Qwen4-35B` |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `biologia-geologia` | `52` | 96,2% | 94,2% | 40,4% | **97,4%** |
| `economia-a` | `54` | **98,1%** | **98,1%** | 34,6% | 94,4% |
| `filosofia` | `40` | **96,7%** | 95,0% | 51,7% | 91,7% |
| `fisica-quimica-a` | `30` | **100,0%** | 98,9% | 43,3% | **100,0%** |
| `geografia-a` | `24` | 98,6% | **100,0%** | 81,9% | 98,6% |
| `historia-a` | `27` | **100,0%** | 98,8% | 49,4% | 91,4% |
| `historia-cultura-artes` | `11` | **100,0%** | **100,0%** | 93,9% | 97,0% |
| `matematica-a` | `13` | **100,0%** | **100,0%** | 43,6% | **100,0%** |
| `portugues` | `36` | 95,4% | 89,8% | 46,3% | **96,3%** |

---

## 5. Limites e Ressalvas Obrigatórias

1. **Sem nota global nem posição na tabela oficial da LayerX:** ficaram de fora `218` respostas abertas de exame (~90% do custo de juiz) e `99` perguntas de atualidade/autárquicas (`pt-current`). Estes números não produzem pontuação global comparável ao *leaderboard* oficial.
2. **Modo de raciocínio:** `Muse Base` e `v0.3-OPCD-Pilot` correram em **`reasoning_effort=low`** (o nosso modo operacional), enquanto os modelos da tabela oficial da LayerX correram na sua configuração por omissão (no Muse seria `xhigh`).
3. **Referências `AMALIA-9B` e `Qwen4-35B` reavaliadas a partir das respostas publicadas pela LayerX:** em `pt-exams` usou-se a nota publicada; nos outros 3 temas as respostas publicadas foram reavaliadas com o nosso juiz `claude-opus-5-5` para garantir comparação justa no mesmo juiz. Diferenças medidas face às notas publicadas pela LayerX:
   - `AMALIA-9B`: `pt-civic` `23,79% → 20,43%` (`−3,36 pp`), `pt-knowledge` `69,47% → 69,12%` (`−0,35 pp`), `pt-language` `75,02% → 74,08%` (`−0,93 pp`).
   - `Qwen4-35B`: `pt-knowledge` `83,16% → 84,21%` (`+1,05 pp`), `pt-civic` `41,66% → 42,14%` (`+0,48 pp`), `pt-language` `94,71% → 94,71%` (`0,00 pp`).
4. **Revisão das perguntas do TugaBench:** segundo o histórico do repositório `layerx-labs/tugabench`, o estado `reviewed` das perguntas provém de revisores de IA.
5. **Descontaminação confirmada:** verificação de sobreposição de *13-grams* entre os `413` prompts do TugaBench (`52 264` 13-gramas) e os `45` ficheiros locais de `data/phase5/` resultou em **`0` sobreposições**. O TugaBench mantém-se estritamente como suite de avaliação e **nunca entra em treino**.

---

## Anexo A — Protocolo Pré-Registado (Verbatim)

> Selado em `2026-12-22 16:52:51` antes de qualquer geração de respostas (`results/tugabench/PROTOCOLO.md`, `SHA-256: 380ec1e0e71372243e464a4d44dd0955c001bb0cd63b18f56e295d9f53ab3198`).

```markdown
# TugaBench (parte útil) — protocolo fixado antes de haver respostas

- **Data:** 2026-12-22. **Fonte:** `layerx-labs/tugabench` @ `3d85f421c83aee65183f91aabb1f465d52bdf291`, versão 0.1.0. Só avaliação: nada disto entra em treino.
- **Objetivo:** diagnóstico. Saber se os erros de factos sobre Portugal vêm do `Muse-Glimmer-1.5-30B` ou do nosso treino. **Não altera a não-aprovação do v0.3-OPCD-Pilot.**
- **Perguntas (413):** `pt-exams` de correção automática (287), `pt-knowledge` (95), `pt-civic` (21), `pt-language` (10). Fora: 218 respostas abertas de exame (~90% do custo do juiz) e 99 de autárquicas. Por isso **não há nota global comparável com a tabela oficial**.
- **Geração:** mensagens exatas do TugaBench, 3 repetições, temperatura 0,7, `max_tokens` 8192, vLLM BF16. Modelos: Base e v0.3-OPCD-Pilot, na mesma placa.
- **Desvios do oficial:** `reasoning_effort=low` (o nosso modo de uso; o nível por omissão do Muse é `xhigh` e aqui não é medido); `max_tokens` 8192 em vez de 16384; sementes 42, 43 e 44.
- **Pontuação:** código oficial do TugaBench. Juiz `claude-opus-5-5`, o mesmo do oficial, com o mesmo pedido, através de `claude -p` (sem controlo de temperatura).
- **Calibração do juiz** (respostas publicadas do AMALIA, 1.ª repetição): 90/90 veredictos iguais em `pt-knowledge`; 123/128 critérios iguais no resto; em `pt-civic` dá 19,6 onde o publicado dá 24,5. Por isso o AMALIA e o Qwen4-35B são reavaliados com este juiz em `pt-civic`, `pt-knowledge` e `pt-language`.
- **Análise:** média das 3 repetições por pergunta; diferença emparelhada v0.3 − Base com IC 95% por *bootstrap* de perguntas (10 000, semente 42).
- **Pergunta principal, `factos` = `pt-knowledge` + `pt-civic` (116 perguntas):**
  - IC todo abaixo de 0 e diferença <= −3 pp: **o treino estragou factos**.
  - limite inferior do IC > −5 pp: **o treino não estragou factos** (dentro dessa margem).
  - outro caso: **inconclusivo**.
- **Secundário, sem decisão:** cada tema em separado, respostas erradas contra «não sei», palavras por resposta e marcas de pt-BR (detetor do TugaBench).
- **Orçamento:** ~9 CU previstos, teto 13 CU, conta 2.
```

### Selos SHA-256 dos Artefactos Selados (`2026-12-22 16:52:51`)

| Ficheiro | SHA-256 |
| :--- | :--- |
| `PROTOCOLO.md` | `380ec1e0e71372243e464a4d44dd0955c001bb0cd63b18f56e295d9f53ab3198` |
| `scripts/tugabench/export.ts` | `d9a376cbee449830710ea3abcb02daae9efb66157502982246c8f6f568ebfcd9` |
| `scripts/tugabench/gen_tuga.py` | `a45a72e9ba05d966dbdbe4b092c61fd4e1a9c3b14d9e3c434b19421bc10a65ee` |
| `scripts/tugabench/score.ts` | `70af4eaef0c11e2385e48175201ff24fe1c9ec6cb9d7841643424013e6a0da87` |
| `scripts/tugabench/publicado.py` | `5b2c58f019362dac9cc01744a31c2f3ecec3b341e5f099328e3bc52c25dc6a79` |
| `scripts/tugabench/analise.py` | `9d63924b730e9338975ccf0b263ab1ac9e1e139d766cb07cfd2646b90be796ff` |
