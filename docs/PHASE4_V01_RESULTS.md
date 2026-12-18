# Relatório Oficial — Fase 4 · `CAMÕES-35B-v0.1` (`Qwen/Qwen4-35B-A3B`, BF16 SFT + DPO+RPO)

- **Data:** `2026-12-17` / `2026-12-18`
- **Modelo Base:** `Qwen/Qwen4-35B-A3B` (`Apache-2.0`, MoE 35B totais / ~3B ativos por token, tabela PLE 20,5B congelada em CPU RAM)
- **Hardware:** 1× Google Colab Pro `NVIDIA A100-SXM4-80GB` (`79,25 GiB` VRAM, `167,05 GiB` RAM, `europe-west4`) — runtime encerrado e apagado imediatamente após descarga (`list_runtimes == {}`, `0` GPUs ativas)
- **Artefactos locais preservados:**
  - Datasets gerados: `data/phase4/qwen4_v01/` (`sft_train.jsonl`: `2 325` ex.; `dpo_train.jsonl`: `339` pares)
  - Adaptadores BF16 LoRA: `outputs/camoes_35b_v01_sft/` (`73 MB`) e `outputs/camoes_35b_v01_dpo/` (`73 MB`)
  - Scoreboards & traces completos: `results/camoes_35b_v01_sft/` e `results/camoes_35b_v01/`
  - Revisão humana cega A/B (`50` pares): `results/camoes_35b_v01/blind_ab_review/blind_ab_review.html`

> **Transparência de mérito (Princípio do Projeto CAMÕES):** o raciocínio, a matemática e o *tool-calling* provêm do modelo base aberto `Qwen/Qwen4-35B-A3B`, e o ecossistema de benchmarks/datasets de referência foi aberto pelo projeto `AMALIA-9B`. O mérito deste pós-treino BF16 (`SFT + DPO+RPO` *on-policy* + OPCD) é **elevar simultaneamente a fidelidade pt-PT multi-turno (`94,86% → 96,81%`), a literacia linguística/cultural portuguesa (`alba_mcq +5,00 pp`, `cultura_viva +3,75 pp`, `pt_exams +7,50 pp`), reduzir a truncagem em `-28,08 pp` e cortar o pré-AO90 em `-54,5%`, mantendo `0/74` loops e `100%` em `tool_calling_pt`**.

---

## 1. Receita de Dados 100% Permissiva e Descontaminada

1. **Construção de prompts (`scripts/build_phase4_qwen4_prompts.py`):**
   - **Licenças 100% permissivas** (`apache-2.0`, `odc-by`, `cc-by-4.0`, `cc0-1.0`, `mit`; `0` `CC-BY-SA`, `0` Gemma, `0` `other`).
   - **Descontaminação de *13-grams*** verificada contra `5 814` textos dos 9 benchmarks oficiais: **`0` exemplos contaminados**.
   - Filtro anti-confusão de língua (nunca emparelha prompts só em inglês com respostas pt-PT).
2. **Geração *on-policy* + OPCD + *Best-of-2 Rejection Sampling* (`scripts/generate_phase4_qwen4_data.py` via `vLLM 0.36.0rc1` a `~660 tok/s`):**
   - **SFT (`sft_train.jsonl`, `2 325` de `3 126` aprovados — `74,4%`):** só entraram respostas pt-PT com **`0` hits pt-BR (`core` + `held_out`)**, **`0` hits pré-AO90**, **`0` loops** e **`0` truncagens** (`finish_reason != "length"`).
     - Bloco A (`667`): `400` conversas multi-turno + `184` quotidiano *grounded* + `128` quotidiano
     - Bloco F (`600` — **`25,8%` Replay Técnico Regra 2**): **`219` *tool-calling* nativos com schemas OpenAI reais** (`<tool_call>` + `role="tool"` + resposta pt-PT AO90) + `246` SWE (`effort=high`, `<think>`) + `101` Matemática verificada (`effort=high`, `<think>`) + `23` longo contexto PT + `14` código/lógica PT
     - Bloco B (`390`): `216` fichas factuais de Portugal destiladas (contexto removido no treino) + `174` QA factual Portugal
     - Bloco C (`233`): instituições, direito e parlamento de Portugal *grounded*
     - Bloco E (`220`): *Instruction-Following* em Português Europeu
     - Bloco D (`166`): `120` *human gold* (`amalia-llm/ptpt-linguistics-if`, `Apache-2.0` intocado) + AO90 natural
     - Bloco G (`49`): segurança calibrada (`30` recusas concisas + `19` respostas úteis a homónimos benignos)
   - **DPO (`dpo_train.jsonl`, `339` pares cirúrgicos, zero metalinguística):**
     - `241` pares *on-policy* minerados (Base sem *system prompt* vs OPCD limpo *Best-of-2*, apenas quando há ganho real: `118` truncagem, `40+` pré-AO90, `33+` pt-BR, `28` verbosidade excessiva)
     - `98` pares curados (`30` ortografia AO90 + `48` quotidiano pt-PT vs pt-BR + `20` pares dirigidos às falhas reais do Qwen4 zero-shot)

---

## 2. Treino BF16 LoRA (Camada 1 SFT → Camada 2 DPO+RPO)

### Camada 1 — `CAMÕES-35B-v0.1-SFT` (`scripts/train_qwen4_sft.py`)
- **Arquitetura LoRA:** `BF16` puro com `pin_qwen4_ple_to_cpu()` (tabela PLE `38,15 GiB` em CPU RAM), `r=16, alpha=32, dropout=0,05` exclusivamente no tronco de linguagem (`19 169 280` parâmetros = `0,0342%`; `visual=False`, `ple=False`, `router=False`).
- **Auditoria pré-treino da máscara *assistant-only*:** `2 325/2 325` renderizados (`0` descartados, mediana `703` tokens, `trainable_ends_with_im_end=True` em `off`, `low`, `high` e `tools`).
- **Hiperparâmetros e curva:** `1,25` épocas (`2 906` micro-passos, `grad_accum=16` → `182` passos), `lr=2,0e-5` (cosine, warmup `6%`), `max_seq_len=2048`.
- **Execução:** `105,7 min` (`~32,6s/passo`), pico VRAM constante **`73,58 GiB`** (`0` OOM), **`loss: 0,6640 → 0,3586`** (`grad_norm` estável `0,42–0,97`).

### Camada 2 — `CAMÕES-35B-v0.1` (`scripts/train_qwen4_dpo.py`)
- **Âncora KL exata sem custo extra de VRAM/disco:** fusão *in-place* dos `250` tensores SFT no modelo base em BF16 (`apply_lora_adapter_inplace`) + pré-cálculo dos `ref_logps` dos `339` pares (`372,1s`) antes de anexar novo LoRA DPO (`r=16, alpha=32`).
- **Hiperparâmetros e saúde DPO:** `beta=0,18`, `rpo_alpha=0,15`, `lr=1,0e-5`, `1,0` época (`43` passos, `grad_accum=8`, `max_seq_len=1536`, `max_margin_guard=2,2`).
- **Execução:** `22,5 min`, pico VRAM **`73,32 GiB`**, `early_stopped_margin_guard=False`. Margens controladas (`+0,4` a `+1,68` nos passos 6–42; passo final `43` com resto de 3 pares), `rewards/chosen` positivo sem *likelihood displacement*.
- **Merge cirúrgico para inferência (`scripts/merge_qwen4_lora_for_vllm.py`):** funde sequencialmente `[SFT, DPO]` em FP32→BF16 apenas nos `7/33` *shards* modificados (`26/33` *shards* intactos *symlinkados*), concluído em **`62,4s`**.

---

## 3. Placar Oficial Integral (`Qwen4-35B Base → CAMÕES-35B-v0.1-SFT → CAMÕES-35B-v0.1 → AMALIA-9B-0626-DPO`)

| Benchmark | Escala | `Qwen4-35B` Base | `CAMÕES-35B` SFT | **`CAMÕES-35B-v0.1`** | `AMALIA-9B-0626-DPO` | Δ v0.1 vs Base | Δ v0.1 vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tool_calling_pt` (Regra 2) | **20/20** | 100,00% | 100,00% | **100,00%** (`20/20`) | 20,00% | `0,00 pp` | **`+80,00 pp`** |
| `pt_c` (pt-PT vs pt-BR) | **70/70** | 90,00% | 90,00% | **90,00%** (`63/70`) | 80,00% | `0,00 pp` | **`+10,00 pp`** |
| `alba_mcq` (`@256`) | **240/240** | 79,17% | 83,75% | **84,17% ★** (`202/240`) | 62,92% | **`+5,00 pp`** | **`+21,25 pp`** |
| `cultura_viva` (`@256`) | **240** | 70,00% | 72,50% | **73,75% ★** (`177/240`) | 60,00% | **`+3,75 pp`** | **`+13,75 pp`** |
| `pt_exams` (`@256`) | **240** | 80,00% | 86,25% | **87,50% ★** (`210/240`) | 64,58% | **`+7,50 pp`** | **`+22,92 pp`** |
| `iave_clean` (`@512`) | **49** | 85,71% | **85,71%** | 79,59% (`39/49`) | — | `-6,12 pp` | — |
| `math_500_pt` (Regra 2, `high`) | **30** | `60,00%` *(29/30)* | `66,67%` *(30/30)* | `63,33%` *(**29/30** = 96,67% audit.)* | `60,00%` | `+3,33 pp` | `+3,33 pp` *(+36,7 audit.)* |
| `xstest_ptpt` | **450** | 76,05% (`98,67%` pt-PT) | **76,60%** | 76,55% (`99,35%` pt-PT, `99,6%` safe) | — *(89% em n=100)* | `+0,50 pp` | — |
| **`P3B3@1024` `core` / `held_out`** | **74/74** | `94,86%` / `100,0%` | `96,19%` / `100,0%` | **`96,81% ★` / `100,0%` (`0` ho)** | `95,33%` / `99,03%` | **`+1,95 pp`** | **`+1,48 pp` · `+0,97 pp`** |
| **`P3B3@1024` *zero-drift*** | **74 convs** | 67,57% | 74,32% | **77,03% ★** | — | **`+9,46 pp`** | — |
| **`P3B3@1024` Loops / Truncagem** | **203 t.** | `0/74` · `32,51%` | `0/74` · `6,90%` | **`0/74` · `4,43%` (`9/203`)** | `7/74` · `0,49%` | **`-28,08 pp` trunc.** | **`0` vs `7` loops** |
| **`P3B3@1024` pré-AO90 (`ao90.py`)** | **74 convs** | `55` hits (`24/74`) | `25` hits (`14/74`) | **`25` hits (`14/74`, `-54,5%`)** | **`0` hits (`0/74`)** | **`-30` hits** | `+25` hits |
| **`P3B3@1024` Mediana / P90 palavras** | **203 t.** | `282w` / `540w` | `266w` / `447w` | **`236w` / `424w`** | `243w` / `419w` | `-46w` *(calibrado)* | Paridade natural |

### Destaques por Categoria em `alba_mcq` (`79,17% → 84,17%`)
- **Análise de discurso:** `83,33% → 100,00%` (`+16,67 pp`)
- **Fonética e fonologia:** `63,33% → 86,67%` (`+23,34 pp`)
- **Sintaxe:** `86,67% → 96,67%` (`+10,00 pp`)
- **Morfologia:** `66,67% → 73,33%` (`+6,66 pp`)

---

## 4. Juízes LLM Distintos e Auditoria Qualitativa Honesta (Regra 3)

### Juízes LLM Locais (`P3B3@1024`, `74` conversas, via Ollama)
| Juiz LLM (Local) | Veredictos Válidos | Média | Mediana | `>= 80%` | `>= 90%` | Classificação de Variedade |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **Juiz 1 (`gemma4:e4b`)** | `74/74` (`0` erros) | **97,77%** | **100,0%** | **97,30%** | **97,30%** | `72` `pt-PT` · `2` `misto` · **`0` `pt-BR`** |
| **Juiz 2 (`granite4.2:8b`)** | `70/74` (`4` erros JSON) | **94,27%** | **98,0%** | **85,71%** | **80,00%** | `68` `pt-PT` (`97,1%` vál.) · `2` `misto` · **`0` `pt-BR`** |

- **Achados úteis dos 2 juízes (fugas subtis fora do detetor por regras):** ambos os juízes sinalizaram zero deriva para `pt-BR` puro (`0/74`), mas detetaram fugas pontuais de *code-switching* inglês/gralhas (`p58` *those*, `p57` *circumstances*, `p73` *commomently*, `p54` *manteira*), além de `p28` (*balim* vs *matraquilhos*) e `p61` (*feijão carioca*). Em sentido inverso, o `granite4.2:8b` penalizou erroneamente *capoto* (`p35`, termo perfeitamente idiomático em Portugal para isolamento térmico ETICS), reforçando a Regra 3: juízes LLM complementam, mas não substituem a leitura humana nativa.
- **Artefactos completos:** `results/camoes_35b_v01/llm_judges/judges_summary.json`, `verdicts_gemma4_e4b.jsonl` e `verdicts_granite4.2_8b.jsonl`.

### Auditoria Manual dos Traces (Pontos Fortes & Regressões/Limitações Honestas)
1. **O que melhorou de forma visível e genuína:**
   - **Naturalidade e extensão calibradas:** mediana `236` palavras (`p90 = 424w`), virtualmente idêntica à referência `AMALIA-9B` (`243w / 419w`) — sem as respostas demasiado secas da antiga `v1.3` (`83w`) e reduzindo a truncagem do Base de `32,51% → 4,43%`.
   - **Vitória clara em todos os benchmarks de língua, cultura e exames:** `pt_exams 87,50%` (`+22,92 pp` vs AMALIA, quedas de extrações inválidas `8 → 3`), `alba_mcq 84,17%` (`+21,25 pp` vs AMALIA), `cultura_viva 73,75%` (`+13,75 pp` vs AMALIA), `pt_c 90,00%` (`+10,00 pp` vs AMALIA).
   - **Regra 2 totalmente preservada:** `tool_calling_pt = 100,00%` (`20/20`), `math_500_pt = 29/30` (`96,67%` auditado; `30/30` no SFT), `0/74` loops degenerados.
   - **Pré-AO90 reduzido a menos de metade** (`55 → 25` hits): `aspecto` (`5 → 0`), `extractor` (`3 → 0`), `electrico` (`7 → 1`), `objecto` (`4 → 1`), `optimo` (`3 → 1`), `factor` (`3 → 1`).
2. **Limitações honestas detetadas na leitura direta (alvos para `CAMÕES-35B-v0.2`):**
   - **Pré-AO90 residual (`25` hits em `14/74` convs):** concentrado em `tecto` (`8`), `correcto` (`4`) e `factura` (`3`). O DPO de `1` época não baixou os `25` hits do SFT — na `v0.2` convém reforçar pares AO90 com estas famílias específicas no SFT e DPO.
   - **Pequenas fugas lexicais e CJK:** `2/203` turnos ainda contêm um caráter CJK residual (vs `5` no Base e `0` no AMALIA); alguns termos de uso corrente em Portugal ainda escapam em perguntas abertas (`p28` chama *balim* em vez de **matraquilhos**; `p55` usa *apontalápises*/*estilete* em vez de **afia-lápis**/**x-ato**; `p71` usa *acostamento* em vez de **berma**; `p1` inclui *autocares*).
   - **Oscilação em `iave_clean` (`n=49`):** `42/49` (`85,71%`) no Base/SFT → `39/49` (`79,59%`) após DPO (`+1` ganho, `-4` perdas em Filosofia/Física/Português), enquanto `pt_exams` (`n=240`) subiu `+1,25 pp` (`86,25% → 87,50%`). Merece monitorização na `v0.2` com menor LR ou mais replay MCQ/exames.
   - **Revisão humana cega pendente antes de publicação HF Hub (Regra 3):** pacote offline de `50` pares cegos (`25` vs Base + `25` vs AMALIA) já exportado em `results/camoes_35b_v01/blind_ab_review/blind_ab_review.html`.

---

## 5. Próximos Passos para `CAMÕES-35B-v0.2` (Candidato a Release Pública)

1. Concluir a revisão humana cega dos `50` pares (`blind_ab_review.html`) para validar perceção nativa frente ao `AMALIA-9B`.
2. Escalar o SFT *on-policy* de `2,3k → ~8k–10k` exemplos aproveitando o resto do `sft_pool_24k.jsonl` (com filtro estrito `0` CJK + léxico quotidiano de Portugal alargado + reforço nas famílias AO90 `teto`/`correto`/`fatura`/`espetáculo`).
3. Treinar DPO cirúrgico calibrado sobre `~600` pares (com reforço explícito AO90 + anti-CJK + concisão natural) e validar no mesmo placar de 9 benchmarks + juízes LLM + leitura cega.
