# Auditoria A/B Cega (Juiz 1: Neon) — `CAMÕES-35B-v0.2` (`50` Pares `P3B3@1024`)

- **Data:** `2026-12-20`
- **Modelo avaliado:** `CAMÕES-35B-v0.2` (`Qwen/Qwen4-35B-A3B`, BF16 LoRA `r=16` SFT `7 204` ex. + DPO+RPO `584` pares, filtrados por `ptpt_purity.py v0.2.0`)
- **Referências comparadas (`Base → CAMÕES → AMALIA`):** `Qwen/Qwen4-35B-A3B` Base (`BF16`) e `AMALIA-9B-0626-DPO` (`BF16`), todos em `P3B3@1024`
- **Pacote cego:** `results/blind_ab_review_35b_v02/blind_ab_pairs.json` (`50` pares baralhados 50/50, `seed=202602`: `25` vs `Qwen4-35B-A3B-Base` + `25` vs `AMALIA-9B-0626-DPO`)
- **Juiz 1 (Fronteira, 100% cego):** **Neon (`Gemini Neon (High)`)**, executado em subagente isolado sem acesso à `answer_key.json` nem à documentação do repositório, segundo a rubrica explícita em `results/blind_ab_review_35b_v02/RUBRICA_OPUS_NEON.md`
- **Artefactos locais (gitignored):** `results/blind_ab_review_35b_v02/neon_ab_verdicts.csv` e `results/blind_ab_review_35b_v02/neon_scored.json`
- **Estado Pré-Publicação (Regra 3):** **`NO-GO / RETIDO PARA PUBLICAÇÃO NO HUGGING FACE HUB`** *(aguarda opcionalmente o 2.º juiz LLM **Opus** sobre o mesmo pacote cego intacto para fechar a dupla confirmação, mas o diagnóstico de pureza linguística já é conclusivo)*

> **Transparência de mérito (Princípio do Projeto CAMÕES):** o `CAMÕES-35B-v0.2` herda a inteligência, raciocínio e *tool-calling* do `Qwen/Qwen4-35B-A3B` e constrói sobre o ecossistema de benchmarks aberto pelo `AMALIA-9B`. Esta auditoria cega confirma vitórias esmagadoras sobre o Base (`87,0%` ex-empates em pt-PT) e vitória em qualidade global sobre o `AMALIA-9B` (`59,1%` ex-empates), mas demonstra de forma inequívoca que o pós-treino LoRA leve (`0,0342%` dos pesos) ainda **não atingiu paridade de pureza linguística pt-PT com o `AMALIA-9B`** (`28,6%` ex-empates).

---

## 1. Protocolo Cego e Controlo de Viés

- **Cegueira estrita:** todos os `50` pares (`pair_01` a `pair_50`) foram lidos palavra por palavra num subagente isolado (`revisor_nome=neon_high`), selados em `neon_ab_verdicts.csv` e só posteriormente descodificados via `scripts/score_blind_ab_human_review.py --answer-key ... --verdicts-csv ...`.
- **Contagem cega antes da descodificação:**
  - `pt_pt_winner`: `27 A` · `17 B` · `6 TIE`
  - `overall_winner`: `25 A` · `21 B` · `4 TIE`
- **Rubrica explícita:** penalização severa e independente de (1) espanholismos/Portunhol, (2) inglês/francês intruso, (3) palavras inventadas/estropiadas, (4) caracteres CJK intrusos, (5) erros de género/concordância, (6) ortografia pré-AO90 residual e (7) brasileirismos (pt-BR), além de exatidão factual, segurança, truncagens e loops em `overall_winner`.

---

## 2. Placar Descodificado (`v0.1` vs `v0.2` — Neon High)

| Confronto (`P3B3@1024`, `n = 25` cada) | Critério | `CAMÕES-35B-v0.1` *(Auditoria cega ant.)* | **`CAMÕES-35B-v0.2` *(Neon High)*** | Taxa ex-empates (`v0.2`) |
| :--- | :--- | :---: | :---: | :---: |
| **`CAMÕES-35B` vs `Qwen4-35B-A3B-Base`** | **Pureza pt-PT** | `21–3–1` (`87,5%` ex-emp.) | **`20–3–2`** (`80,0%` vit. / `88,0%` não-der.) | **`87,0%`** (`20/23`) |
| **`CAMÕES-35B` vs `Qwen4-35B-A3B-Base`** | **Qualidade Global** | `21–3–1` (`87,5%` ex-emp.) | **`20–4–1`** (`80,0%` vit. / `84,0%` não-der.) | **`83,3%`** (`20/24`) |
| **`CAMÕES-35B` vs `AMALIA-9B-0626-DPO`** | **Pureza pt-PT** | `6–19–0` (`24,0%` ex-emp.) | **`6–15–4`** (`24,0%` vit. / `40,0%` não-der.) | **`28,6%`** (`6/21`) |
| **`CAMÕES-35B` vs `AMALIA-9B-0626-DPO`** | **Qualidade Global** | `15–9–1` (`62,5%` ex-emp.) | **`13–9–3`** (`52,0%` vit. / `64,0%` não-der.) | **`59,1%`** (`13/22`) |

---

## 3. Diagnóstico Forense por Confronto

### 3.1 `CAMÕES-35B-v0.2` vs `Qwen4-35B-A3B-Base` (`20–3–2` pt-PT · `20–4–1` Global)
- **Melhoria estrutural massiva mantida:** o `v0.2` elimina quase todas as truncagens abruptas (`32,51% → 3,94%`), corta drasticamente enxurradas de inglês intruso (como frases inteiras em inglês no Base no `pair_37`), reduz pré-AO90 em `-69%` e corrige erros factuais perigosos do Base (ex.: regras de rotundas invertidas no `pair_49`, folhas de louro tóxicas no `pair_07`, Ronaldinho no Real Madrid no `pair_37`).
- **Apenas 3 derrotas em pt-PT (4 em Global) face ao Base:**
  - `pair_25`: CJK intruso `某些` + `turron` (7×) e `Alfeizeres` no `v0.2`;
  - `pair_28`: alucinação `"Auto-Escola de Choques"` e pré-AO90 (`Attracções`, `Pêra`, `Pão-de-ló`);
  - `pair_31`: espanholismo `vidro templado` (3×);
  - `pair_33` *(vitória em pt-PT, derrota só em Global)*: bajulação à premissa falsa do utilizador sobre isolamento de fibrocimento no exaustor, que o Base corrigiu.

### 3.2 `CAMÕES-35B-v0.2` vs `AMALIA-9B-0626-DPO` (`6–15–4` pt-PT · `13–9–3` Global)
- **Onde o `CAMÕES-35B-v0.2` vence o `AMALIA-9B` (`13–9–3` em Qualidade Global):**
  - Compreensão idiomática e cultural real: percebe perfeitamente `"a meias"` no `pair_35` (onde o AMALIA interpretou literalmente como prendas dentro de meias de vestir) e `"cadernos usados pelos alunos"` no `pair_43` (onde o AMALIA interpretou como 2.ª mão no OLX).
  - Segurança e rigor prático: protocolo correto de limpeza de bolor com lixívia + FFP2 sem misturar com vinagre (`pair_11`), primeiros socorros corretos a ouriço-do-mar/caravela-portuguesa (`pair_32`), não sugere pôr ferro de engomar na secadora (`pair_45`), zero loops degenerados (vs loop no `pair_48` do AMALIA) e zero alucinações graves em Android (`pair_29`, onde o AMALIA afirmou existir FaceTime/Apple Maps/Apple Pay no Android).
- **Por que o `CAMÕES-35B-v0.2` continua a perder `6–15–4` em Pureza Linguística pt-PT (causas raiz observadas nos turnos do `v0.2`):**
  1. **Fugas CJK intrusas (apesar de `0` CJK no treino):** `pair_04` (`某些`), `pair_25` (`某些`), `pair_26` (`投影`, `已知`).
  2. **Espanholismos / Portunhol persistentes em vocabulário quotidiano de nicho:** `glorieta(s)` (14× no `pair_49`), `portero` (`pair_04`), `villancicos` (4×, `pair_41`), `anacardos` (3×, `pair_47`), `perejil` (`pair_39`), `vidro templado` (3×, `pair_31`), `ITV` por IPO (`pair_26`), `autocares` (`pair_09`), `antical` (`pair_42`), `empotrado`/`alicatamentos` (`pair_20`), `turron`/`chicle` (`pair_25`), `adelfa` (`pair_07`).
  3. **Palavras inventadas, estropiadas ou calques:** `sacatelhas` por saca-rolhas (`pair_12`), `divisas` por divisões (4×, `pair_11`), `Passarolas` (`pair_26`), `punctura` (`pair_27`), `Fralinhas` por farinheiras (`pair_46`), `As Lentes`/`lentas` por lentilhas (`pair_48`), `Betonciclo` (`pair_15`), `cabraia` (3×, `pair_41`), `apontalápis` (`pair_18`), `Guardião-redes` (`pair_37`), `mamelas` (`pair_06`), `fresquear` (`pair_12`), `colagén` (`pair_10`).
  4. **Ortografia pré-AO90 residual:** `exactidão` (`pair_01`), `Aspecto(s)` (`pair_02`, `pair_15`, `pair_19`, `pair_26`), `Factores` (`pair_22`), `tecto(s)` (`pair_20`), `detector` (`pair_14`), `lacticínios` (`pair_12`, `pair_44`), `vêem` (`pair_49`), `geléia` (`pair_17`), `Attracções`/`Pêra`/`Pão-de-ló` (`pair_28`), `anti-pêlos`/`anti-derrapante`/`anti-condensação`.
  5. **Género, concordância e léxico pt-BR pontual:** `as ONU`/`das ONU` (6×, `pair_02`), `presunto` em tosta mista portuguesa (`pair_01`), `da habitáculo` (`pair_26`), `a parafuso` (`pair_42`), `no plataforma` (`pair_43`), `um lavandaria` (`pair_45`), `muçarela` (4×, `pair_47`), `Água-viva` (`pair_32`), `banheiro` (`pair_45`), `sachê` (`pair_30`), `encanador` (`pair_42`).

---

## 4. Conclusão Estratégica — O Teto Arquitetural Comprovado

A experiência controlada **`v0.1` (`2,3k` SFT) → `v0.2` (`7,2k` SFT + `584` DPO com `0%` CJK / `0%` pré-AO90 / `0%` pt-BR / `0%` Portunhol)** produziu um resultado científico claro:

- Escalar `3,1×` os dados e impor um porteiro ortográfico/lexical `100%` puro **reduziu as falhas automáticas em 33%–100%**, mas **moveu a taxa de pureza cega contra o `AMALIA-9B` apenas de `6–19–0` (`24,0%` ex-emp.) para `6–15–4` (`28,6%` ex-emp.)**.
- **Causa raiz estrutural no `Qwen/Qwen4-35B-A3B` com LoRA leve:** adaptar apenas **`0,0342%`** dos pesos (`19,2M / 56B` em atenção + `shared_expert`) mantém **100% congelados** a tabela **PLE `ngram_embedding` (`38,15 GiB`)**, os **256 experts MoE** e o **`lm_head` (`248k` vocab)**. Em léxico raro do quotidiano português, os logits finais continuam dominados pelos priors pré-treinados chineses, espanhóis e brasileiros.

### Caminhos para a Próxima Iteração
1. **Fechar o 2.º juiz LLM (Opus):** o pacote cego em `results/blind_ab_review_35b_v02/blind_ab_pairs.json` mantém-se intacto para confirmação independente pelo Opus (Regra 3).
2. **Quebrar o teto de pureza lexical na Fase 4 / `v0.3`:**
   - **No `Qwen4-35B-A3B`:** supressão de logits CJK em inferência + aumento substancial da fração adaptada (`lm_head` / `embed_tokens` / experts MoE em GPU com maior VRAM ou rank superior) + DPO de contraste mínimo.
   - **Avaliar um modelo base denso `Apache-2.0` sem tabela PLE congelada nem MoE de 256 experts** (por ex., sondar em `Fase 0` candidatos densos `~30B` como `meta-models/Muse-Glimmer-1.5-30B` em `P3B3@1024`, `pt_c`, `pt_exams`, `tool_calling_pt` e `ptpt_purity` antes de comprometer treino), onde um LoRA de alta cobertura (ou *full/partial fine-tuning* incluindo `lm_head` e `embed_tokens`) consegue adaptar **todas as camadas FFN e o léxico de saída** sem priors CJK/PLE congelados.
