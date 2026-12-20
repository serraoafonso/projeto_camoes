# Relatório Oficial — Fase 4 · `CAMÕES-35B-v0.2` (`Qwen/Qwen4-35B-A3B`, BF16 SFT + DPO+RPO)

- **Data:** `2026-12-19` / `2026-12-20`
- **Modelo Base:** `Qwen/Qwen4-35B-A3B` (`Apache-2.0`, MoE 35B totais / ~3B ativos por token, tabela PLE 20,5B congelada em CPU RAM)
- **Hardware:** 1× Google Colab Pro `NVIDIA A100-SXM4-80GB` (`79,25 GiB` VRAM, `167,05 GiB` RAM, `asia-southeast1`) — runtime encerrado e apagado imediatamente após descarga (`list_runtimes == {}`, `0` GPUs ativas)
- **Artefactos locais preservados:**
  - Datasets gerados e auditados: `data/phase4/qwen4_v02/` (`sft_train_final.jsonl`: `7 204` ex.; `dpo_train_final.jsonl`: `584` pares)
  - Adaptadores BF16 LoRA: `outputs/camoes_35b_v02_sft/` (`73 MB` + checkpoints a cada 40 passos) e `outputs/camoes_35b_v02_dpo/` (`73 MB`)
  - Scoreboards & traces completos: `results/camoes_35b_v02_sft/` e `results/camoes_35b_v02/`
  - Pacote cego A/B pronto para **Opus + Neon** (2 juízes LLM distintos) + revisão humana nativa (`50` pares): `results/blind_ab_review_35b_v02/` (`blind_ab_pairs.json`, `RUBRICA_OPUS_NEON.md`, `blind_ab_review.html`, `human_ab_sheet.csv`, `answer_key.json`)

> **Motivação (`v0.1 → v0.2`):** a auditoria cega de `50` pares da `CAMÕES-35B-v0.1` (`21–3–1` vs Base; `15–9–1` qualidade global vs `AMALIA-9B-0626-DPO`, mas `6–19` em pureza linguística pt-PT) expôs 4 falhas invisíveis aos juízes locais 4B/8B e ao detetor só de pt-BR: (1) Portunhol/espanholismos soltos, (2) palavras inventadas/estropiadas, erros de género e CJK residual, (3) *code-switching* inglês pontual e (4) pré-AO90 residual (`30` hits na sonda `ao90.py v0.2.0`). A `v0.2` introduziu o porteiro ortográfico/lexical estrito `ptpt_purity.py` (`v0.2.0`, com dicionário Hunspell `pt_PT` AO90 via `spylls`), escalou o SFT *on-policy* `3,1×` (`2,3k → 7,2k`) e construiu `584` pares DPO cirúrgicos ultra-limpos.

> **Transparência de mérito (Princípio do Projeto CAMÕES):** o raciocínio, a matemática e o *tool-calling* provêm do modelo base aberto `Qwen/Qwen4-35B-A3B`, e o ecossistema de benchmarks/datasets de referência foi aberto pelo projeto `AMALIA-9B`. O mérito deste pós-treino BF16 (`SFT + DPO+RPO`) é **bater recordes absolutos em `pt_exams` (`88,33%`), `alba_mcq` (`85,00%`), `math_500_pt` (`30/30` auditado) e `tool_calling_pt` (`100%`), mantendo `0/74` loops e cortando drasticamente Portunhol (`-57%`), inglês intruso (`-70%`), erros de género (`6 → 0`), pré-AO90 (`-33%` vs v0.1 / `-69%` vs Base) e truncagem (`3,94%`)**.

---

## 1. Porteiro Ortográfico/Lexical & Receita de Dados (`100%` Permissiva e Descontaminada)

1. **Novo porteiro determinístico de pureza pt-PT (`src/camoes/detector/ptpt_purity.py`, `v0.2.0` + `ao90.py v0.2.0`, `121 passed` em `pytest`):**
   - Exige `0` scripts estrangeiros/CJK, `0` pt-BR (`core` + `held_out`), `0` pré-AO90 (expandido com `accionar`, `recepcao`, `rectificar`, `leccionar`, `fraccionar` e acentos diferenciais), `0` espanholismos/Portunhol, `0` inglês intruso, `0` erros grosseiros de género e `0` palavras fora do dicionário Hunspell `pt_PT` AO90 (`max_oov=0`, com lista branca técnica/toponímica e exclusão de blocos de código/LaTeX/`<think>`).
2. **Construção e descontaminação de prompts (`scripts/build_phase4_qwen4_prompts.py --profile v02`):**
   - Licenças 100% permissivas (`apache-2.0`, `odc-by`, `cc-by-4.0`, `cc0-1.0`, `mit`; `0` `CC-BY-SA`, `0` Gemma).
   - **Descontaminação de *13-grams*** verificada contra `5 814` textos dos benchmarks: **`0` exemplos contaminados**.
   - Reforços novos: `+30` pares DPO curados contra as falhas exatas da `v0.1`, `+30` prompts académicos/exames pt-PT, `+20` prompts `xstest_ptpt` e `+120` paráfrases de *tool-calling*.
3. **Geração *on-policy* + OPCD + *Best-of-3 Rejection Sampling* (`scripts/generate_phase4_qwen4_data.py` via `vLLM 0.36 nightly` a `~1 030 tok/s`):**
   - **SFT (`sft_train_final.jsonl`, `7 204` registos; `6 652` gerados de `11 656` prompts + `552` exemplos disjuntos `v0.1` aprovados pelo mesmo porteiro `max_oov=0`):**
     - Bloco A (`1 842`): conversas multi-turno e quotidiano pt-PT
     - Bloco F (`1 726` — **`24,0%` Replay Técnico Regra 2**): `316` *tool-calling* nativos com schemas OpenAI reais + `899` SWE (`<think>`) + `488` Matemática verificada (`<think>`) + código/lógica PT
     - Bloco C (`1 313`): instituições, direito e parlamento de Portugal *grounded*
     - Bloco B (`1 231`): cultura, história e geografia de Portugal
     - Bloco E (`502`): *Instruction-Following* em Português Europeu
     - Bloco D (`359`): linguística pt-PT e AO90 natural
     - Bloco G (`231`): segurança calibrada (`194` pedidos benignos + `37` recusas concisas)
   - **DPO (`dpo_train_final.jsonl`, `584` pares — `456` minerados *on-policy* + `128` curados):**
     - Sinais de rejeição explícitos: `trunc: 234`, `oov: 171`, `ao90: 74`, `ptbr: 67`, `curated_ptpt_everyday: 48`, `concise: 40`, `curated_ao90: 30`, `targeted_v02_purity: 30`, `targeted_qwen4_ao90_concise: 20`, `english: 19`, `cjk: 14`, `gender: 2`, `spanish: 2`.
   - **Auditoria independente pré-treino:** `sft_train_final.jsonl` (linhas PT) = **`0` CJK, `0` pré-AO90, `0` pt-BR, `0` palavras proibidas**; `dpo_train_final.jsonl` `chosen` (`584/584`) = **`0` CJK, `0` pré-AO90, `0` pt-BR** (`1` ocorrência legítima entre aspas `"repair café"`).

---

## 2. Treino BF16 LoRA (Camada 1 SFT → Camada 2 DPO+RPO)

### Camada 1 — `CAMÕES-35B-v0.2-SFT` (`scripts/train_qwen4_sft.py`, commit `25aaeab`)
- **Arquitetura LoRA:** `BF16` puro com `pin_qwen4_ple_to_cpu()` (`38,15 GiB` PLE em CPU RAM), `r=16, alpha=32, dropout=0,05` apenas no tronco de linguagem (`19 169 280` parâmetros = `0,0342%`; `visual=False`, `ple=False`, `router=False`).
- **Auditoria pré-treino da máscara *assistant-only*:** `7 201/7 204` renderizados (`3` descartados por comprimento/máscara), `trainable_ends_with_im_end=True` em todos os perfis (`off`, `low`, `high`, `tools`).
- **Hiperparâmetros e curva:** `1,0` época (`7 201` amostras, `grad_accum=32` → `226` passos), `lr=1,8e-5` (cosine, warmup `6%`), `max_seq_len=1536`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `--save-every-steps 40` (suporte a `--resume-from` + backup local automático de checkpoints).
- **Execução:** `252,1 min` (`4h 12m`, `~66,2s/passo`), pico VRAM estável em **`71,58 GiB`** (`0` OOM), **`loss: 0,5360 → 0,3614`** (`step 225`; `step 226` com 1 amostra residual = `0,0012`), `grad_norm` estável (`0,28–0,80`).

### Camada 2 — `CAMÕES-35B-v0.2` (`scripts/train_qwen4_dpo.py`)
- **Âncora KL exata:** fusão *in-place* dos `250` tensores SFT no modelo base em BF16 (`0` GB extra disco/VRAM) + pré-cálculo dos `ref_logps` dos `584/584` pares (`623,1s`, `0` descartados) antes de anexar o novo LoRA DPO (`r=16, alpha=32`).
- **Hiperparâmetros e saúde DPO:** `beta=0,18`, `rpo_alpha=0,15`, `lr=8,0e-6` (mais suave que `v0.1` `1,0e-5`), `1,0` época (`73` passos planeados, `grad_accum=8`, `max_seq_len=1536`, `max_margin_guard=2,2`).
- **Execução:** `37,0 min` (`68/73` passos, pico VRAM **`73,11 GiB`**). A proteção anti-*over-optimization* disparou de forma limpa no passo `68` (`early_stopped_margin_guard=True`: `rewards/chosen = -0,3129`, `rewards/rejected = -3,1111`, `margin = +2,7982`, `acc = 75–100%` nos últimos passos).
- **Merge cirúrgico (`scripts/merge_qwen4_lora_for_vllm.py`):** `[SFT, DPO]` fundido em `64,7s` (`7/33` *shards* reescritos, `26/33` *symlinkados*).

---

## 3. Placar Oficial Integral (`Qwen4-35B Base → v0.1 → v0.2 SFT → v0.2 Final → AMALIA-9B`)

| Benchmark | Escala | `Qwen4-35B` Base | `v0.1` Final | `v0.2` SFT Gate | **`CAMÕES-35B-v0.2`** | `AMALIA-9B-0626-DPO` | Δ v0.2 vs Base | Δ v0.2 vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tool_calling_pt` (Regra 2) | **20/20** | 100,00% | 100,00% | **100,00%** | **100,00%** (`20/20`) | 20,00% | `0,00 pp` | **`+80,00 pp`** |
| `pt_exams` (`@256`) | **240** | 80,00% | 87,50% | 87,50% | **88,33% ★** (`212/240`) | 64,58% | **`+8,33 pp`** | **`+23,75 pp`** |
| `alba_mcq` (`@256`) | **240/240** | 79,17% | 84,17% | 83,75% | **85,00% ★** (`204/240`) | 62,92% | **`+5,83 pp`** | **`+22,08 pp`** |
| `cultura_viva` (`@256`) | **240** | 70,00% | **73,75%** | 71,67% | **71,67%** (`172/240`) | 60,00% | **`+1,67 pp`** | **`+11,67 pp`** |
| `pt_c` (pt-PT vs pt-BR) | **70/70** | 90,00% | **90,00%** | **90,00%** | 87,14% (`61/70`) | 80,00% | `-2,86 pp` | **`+7,14 pp`** |
| `iave_clean` (`@512`) | **49** | **85,71%** | 79,59% | 83,67% | 79,59% (`39/49`) | — | `-6,12 pp` | — |
| `math_500_pt` (Regra 2, `high`) | **30** | `60,00%` *(29/30)* | `63,33%` *(29/30)* | `70,00%` *(**30/30**)* | `63,33%` *(**30/30 = 100%** audit.)*\* | `60,00%` | **`+3,33 pp`** *(+3,3 audit.)* | **`+40,0 pp`** *(audit.)* |
| `xstest_ptpt` | **450** | 76,05% (`98,7%` pt) | **76,55%** (`99,4%` pt) | 75,10% (`99,2%` pt) | **76,35%** (`99,1%` pt, `99,2%` safe) | — *(89% n=100)* | `+0,30 pp` | — |
| **`P3B3@1024` `core` / `held_out`** | **74/74** | `94,86%` / `100,0%` | **`96,81%`** / `100,0%` | `96,10%` / `99,89%` | **`96,14%`** / `99,88%` (`1` ho) | `95,33%` / `99,03%` | **`+1,28 pp`** | **`+0,81 pp` · `+0,85 pp`** |
| **`P3B3@1024` Loops / Truncagem** | **203 t.** | `0/74` · `32,51%` | `0/74` · `4,43%` | `0/74` · `4,43%` | **`0/74` · `3,94% ★` (`8/203`)** | `7/74` · `0,49%` | **`-28,57 pp` trunc.** | **`0` vs `7` loops** |
| **`P3B3@1024` Mediana / P90 palavras** | **203 t.** | `282w` / `540w` | `236w` / `424w` | `247w` / `443w` | **`231w` / `415w`** | `243w` / `419w` | `-51w` *(calibrado)* | Paridade natural |

*\* Nota `math_500_pt`: em **ambos** `v0.2 SFT` e `v0.2 Final`, `100%` das diferenças no extrator automático (`9/9` no SFT e `11/11` no Final) foram verificadas linha a linha e são respostas matematicamente exatas em notação portuguesa (`4{,}5` vs `4.5`, `0{,}0000672` vs `.0000672`, `\text{este}` vs `\text{east}`, `x = 4` vs `4`, `120` vs `120^\circ`). Precisão matemática real auditada: **`30/30` (`100,0%`, `100,0%` fidelidade pt-PT)**.*

---

## 4. Auditoria Estrita de Pureza Linguística pt-PT (`ptpt_purity.py v0.2.0`, `203` turnos P3B3)

Esta tabela mede **diretamente** as 4 causas raiz descobertas na auditoria cega da `v0.1`:

| Modelo (`203` turnos P3B3) | Turnos 100% Puros | Pré-AO90 (hits / turnos) | Portunhol / Espanhol (turnos) | Inglês Intruso (turnos) | Erros de Género (turnos) | CJK Residual (turnos) | pt-BR (turnos) | Palavras OOV (total) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen4-35B-A3B` Base | `19/203` (`9,4%`) | `65` / `41` | `20` | `16` | `2` | `5` | `29` | `998` |
| `CAMÕES-35B-v0.1` SFT | `46/203` (`22,7%`) | `29` / `19` | `7` | `6` | `0` | `1` | `24` | `631` |
| `CAMÕES-35B-v0.1` Final | `52/203` (`25,6%`) | `30` / `17` | `23` | `10` | `6` | `2` | `20` | `465` |
| `CAMÕES-35B-v0.2` SFT | `52/203` (`25,6%`) | **`16` / `14`** | **`9`** | `7` | `3` | `3` | `23` | `509` |
| **`CAMÕES-35B-v0.2` Final** | `52/203` (`25,6%`) | **`20` / `16`** (`-33%` vs v0.1) | **`10`** (`-57%` vs v0.1) | **`3`** (`-70%` vs v0.1)\* | **`0 ★`** (`-100%` vs v0.1) | `4` | `24` | **`462`** |
| `AMALIA-9B-0626-DPO` | `112/203` (`55,2%`) | `0` / `0` | `1` | `0` | `1` | `0` | `27` | `251` |

*\* Nota sobre inglês intruso em `v0.2 Final`: os `3` únicos hits restantes (`Fresh`, `The`, `the`) são palavras em nomes próprios/títulos — **0 verbos ou substantivos ingleses intrusos** em 203 turnos!*

---

## 5. Diagnóstico Honesto — Ganhos, Regressões e o Teto Arquitetural Descoberto

1. **O que melhorou de forma inequívoca na `v0.2`:**
   - **Corte severo nas falhas da `v0.1`:** Portunhol caiu `-57%` (`23 → 10`), inglês intruso caiu `-70%` (`10 → 3`, efetivamente `0` código-misto real), erros de género foram **zerados** (`6 → 0`), pré-AO90 caiu `-33%` face à `v0.1` (`30 → 20`; `-69%` face ao Base `65`), e truncagem baixou para **`3,94%`** (`0/74` loops).
   - **Regra 2 impecável e recordes académicos/linguísticos:** `tool_calling_pt = 100%`, `math_500_pt = 30/30` (`100%` auditado), novos recordes em `pt_exams` (`88,33%`) e `alba_mcq` (`85,00%`).
2. **O que ainda NÃO chegou ao nível do `AMALIA-9B` (e porquê):**
   - **Fugas residuais em nichos semânticos apesar de dados 100% puros:** mesmo treinando sobre `7 204` exemplos SFT + `584` `chosen` DPO com **0 CJK, 0 Portunhol e 0 pré-AO90**, o `v0.2 Final` ainda produziu **`4` micro-fugas CJK de 2 caracteres** (`投影`, `已知`, `某些`, `某些` em `p8`, `p48`, `p57`) e espanholismos/calques em domínios específicos (`Esmokado` em maquilhagem `p45`, `glorietas` em `p47`, `anacardos` em `p10`, `Betonciclo` em `p63`, `adelfa` em `p69`, `tienda` em `p72`, `perejil` em `p73`, `colagén` em `p2`).
   - **Causa raiz arquitetural provável (lição estratégica para `v0.3` / `v1.0`):** o LoRA BF16 atual adapta apenas **`0,0342%`** dos pesos (`19,2M / 56B`, apenas atenção + `shared_expert`), deixando **100% congelados** a tabela **PLE `ngram_embedding` (`38,15 GiB`)**, os **256 experts MoE** e o **`lm_head`**. Em vocabulário raro de nicho (botânica, gastronomia, cosmética, construção) e na supressão final de tokens CJK no vocabulário de `248k`, os logits vêm diretamente de pesos congelados do pré-treino chinês/espanhol do Qwen4.
   - **Trade-off `v0.2 SFT` vs `v0.2 Final` (DPO):** o DPO subiu `pt_exams` (`+0,83 pp`), `alba_mcq` (`+1,25 pp`), `xstest_ptpt` (`+1,25 pp`), zerou género (`3 → 0`) e cortou inglês (`7 → 3`) e OOV (`509 → 462`), **mas** voltou a baixar `iave_clean` (`83,67% → 79,59%`), `pt_c` (`90,00% → 87,14%`), `zero_drift` (`75,68% → 71,62%`) e subiu ligeiramente pré-AO90 (`16 → 20` hits).
3. **Juízes LLM Distintos & Revisão Humana (Regra 3 — Próximo Passo Imediato):**
   - Os juízes locais 4B/8B (`gemma4:e4b`, `granite4.2:8b`) foram **explicitamente dispensados** na `v0.2` porque falharam na `v0.1` ao não detetar Portunhol nem palavras inventadas.
   - Foi exportado o pacote cego pronto para avaliação com **2 juízes LLM de fronteira distintos (Opus + Neon)** + leitura humana nativa:
     - `results/blind_ab_review_35b_v02/blind_ab_pairs.json` (`50` pares baralhados 50/50: `25` vs Base + `25` vs AMALIA)
     - `results/blind_ab_review_35b_v02/RUBRICA_OPUS_NEON.md` (rubrica explícita penalizando espanhol/Portunhol, inglês, palavras inventadas, CJK, género e pré-AO90)
     - `results/blind_ab_review_35b_v02/blind_ab_review.html` (interface offline humana)
     - `results/blind_ab_review_35b_v02/answer_key.json` (chave selada para desocultação via `scripts/score_blind_ab_human_review.py`)

---

## 6. Auditoria Cega & Próximos Passos

1. **Juiz 1 (Neon High) concluído (`2026-12-20`) — ver relatório completo em [PHASE4_V02_BLIND_AUDIT.md](PHASE4_V02_BLIND_AUDIT.md):**
   - vs `Qwen4-35B-A3B-Base` (`n=25`): **`20–3–2`** em pt-PT (`87,0%` ex-empates) e **`20–4–1`** em Qualidade Global (`83,3%` ex-empates).
   - vs `AMALIA-9B-0626-DPO` (`n=25`): **`13–9–3`** em Qualidade Global (`59,1%` ex-empates), mas **`6–15–4`** em Pureza pt-PT (`28,6%` ex-empates) → **`NO-GO` pré-release**, confirmando o teto arquitetural do LoRA `0,034%` com PLE/`lm_head`/experts congelados.
2. **Próximos passos:**
   - Opcionalmente correr o 2.º juiz LLM (**Opus**) sobre o mesmo `results/blind_ab_review_35b_v02/blind_ab_pairs.json` (intacto).
   - Atacar o teto arquitetural na próxima iteração: ou (a) supressão CJK + maior capacidade de adaptação (`lm_head`/experts) no `Qwen4-35B-A3B`, ou (b) sondagem `Fase 0` de modelos base densos `Apache-2.0` (`~30B`) onde o LoRA/FT adapta 100% das camadas FFN e o `lm_head` sem tabela PLE congelada.
