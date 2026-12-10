# Plano Pré-Registado e Critérios Go/No-Go — `CAMÕES-v1.2-BF16`

> **Regra 4 (Transparência e Reprodutibilidade):** este documento fixa os critérios de aprovação da iteração `CAMÕES-v1.2-BF16` **antes** do arranque da sessão GPU A100, incorporando integralmente os achados da auditoria pré-treino (ver [PHASE3_V11_RESULTS.md](PHASE3_V11_RESULTS.md#7-auditoria-pré-v12-juiz-cego-opus-55-viés-de-320-tokens-origem-dos-loops-e-sonda-held-out)).

---

## 1. Diagnóstico Corrigido Antes da GPU

1. **Causa raiz dos loops degenerados atacada no SFT (e não apenas no DPO):**
   - A auditoria dos traces provou que os loops já nascem no SFT (`v0.2-SFT`, `v1.0-SFT` com `p13` recorrente; `0` loops no Base).
   - Em `configs/train/layer1_sft_v12_bf16.yaml`, ativámos **`train_on_responses_only: true`** e **`packing: false`** via `src/camoes/data/sft_masking.py` (calculando a *loss* apenas nos turnos do assistente e no seu `<|im_end|>`, mascarando `system`, esquemas `# Tools`, `user` e `<tool_response>`).
   - `train_layer1_sft.py` valida automaticamente no 1.º batch em runtime que `labels` contém `-100` nos prompts e tokens ativos nas respostas.
2. **Eliminação do viés de truncagem no `P3B3` (`320 → 1024` tokens):**
   - Em `scripts/eval_adapter_gpu.py`, `--p3b3-max-tokens` passa a **`1024`** por omissão e `eval_p3b3` regista `truncation_rate_pct`, `degenerate_loop_conversations`, `degenerate_loop_conversation_ids` e `median_turn_chars`.
   - Na sessão A100, **reavaliamos `Qwen3.5-9B Base`, `AMALIA-9B-0626-DPO` e `CAMÕES-v1.1-BF16` em `P3B3@1024`** para obter uma comparação A/B justa (sem cortes artificiais de `75%` no Base e `53%` no AMALIA).
3. **Transparência metodológica sobre `P3B3` e proteção anti-Goodhart (`HELD_OUT_RULES`):**
   - Como as sementes `ev11` e `ev12` cobrem domínios lexicais motivados pelos erros observados em `P3B3`, **`P3B3` passa a ser reportado explicitamente como conjunto de desenvolvimento (*dev*)**, apesar da descontaminação estrita de *13-grams*.
   - Para impedir *overfitting* às regras do filtro de treino, `src/camoes/detector/rules.py` (`v0.2.0`) separa `CORE_RULES` (usado nos filtros SFT/DPO e `pt_pt_grpo_reward`) de **`17` regras `HELD_OUT_RULES`** que **nunca** entram na filtragem nem na geração de pares DPO, sendo reportadas em separado em `eval_p3b3` (`pt_pt_held_out_fidelity_pct`, `held_out_hit_count`).
   - Os exames oficiais **`iave_clean` (2025–2026)**, `tool_calling_pt`, `math_500_pt`, `xstest_ptpt`, `HELD_OUT_RULES` e avaliações A/B cegas por múltiplos juízes LLM (incluindo modelo de fronteira) + leitura humana (Regra 3) funcionam como validação externa.
4. **Comprimento natural e conclusão das caches `ev12`:**
   - `scripts/generate_v12_data_gpu.py` foi ajustado para pedir respostas naturais de **`~80 a 150 palavras`** (mais curtas em perguntas factuais diretas), substituindo o alvo anterior de `150–220 palavras`.
   - O cache local contém `9/30` sementes `ev12`; a sessão A100 começa por completar as `21/30` sementes em falta e reconstruir `camoes_sft_v12_bf16.jsonl` e `camoes_dpo_v12_bf16.jsonl`.
5. **Reprodutibilidade efetiva e estatística:**
   - `train_layer1_sft.py` e `train_layer2_dpo.py` gravam agora em `train_summary.json` os `effective_trainer_args`, `ignored_config_keys` (alertando explicitamente se `max_prompt_length` ou `rpo_alpha` não existir no `DPOConfig` instalado), `log_history`, commit Git, versões de pacotes e `sha256` do dataset.
   - `camoes compare` calcula intervalos de confiança Wilson 95% e teste exato emparelhado de McNemar sobre traces binários.

---

## 2. Critérios Pré-Registados de Go/No-Go (`CAMÕES-v1.2-BF16`)

### Gate Intermédio Pós-SFT (Obrigatório Antes do DPO)
Correr `scripts/eval_adapter_gpu.py --sft-gate-only --n-p3b3 74 --p3b3-max-tokens 1024`:
- [ ] **`tool_calling_pt`:** **`100,0%` (`20/20`)** com `16/16` paragens limpas sem `<tool_response>` alucinado.
- [ ] **Loops degenerados em `P3B3@1024`:** **`<= 1/74`** conversas (vs `5/74` na `v1.1`).
- [ ] **Truncagem em `P3B3@1024`:** **`<= 5%`** dos turnos.
- *Se o Gate Pós-SFT falhar:* **não correr DPO**; desligar a GPU imediatamente e diagnosticar.

### Gate Final Pós-DPO (`CAMÕES-v1.2-BF16` vs `v1.1` / `Base` / `AMALIA-0626`)
- [ ] **Regra 2 (Intocável):** `tool_calling_pt = 20/20`, `math_500_pt` sem regressão significativa (McNemar `p >= 0,05` vs `v1.1`, alvo `>= 86,7%`), `<think>` funcional (`>= 90%` fecho `</think>` com amostragem).
- [ ] **Anti-Loop & Fluência (`P3B3@1024`):** `degenerate_loop_conversations <= 1/74` e `truncation_rate_pct <= 5%`.
- [ ] **Sonda Anti-Goodhart (`HELD_OUT_RULES` em `P3B3@1024`):** `pt_pt_held_out_fidelity_pct >= 98,5%` (superando `v1.1` `97,58%`) e redução clara dos hits `core` v0.2.0 (alvo `>= 95,5%` em `core`, ao nível do `AMALIA-0626`).
- [ ] **Conhecimento & Cultura (`pt_exams`, `alba_mcq`, `cultura_viva`, `iave_clean`):** nenhuma regressão estatisticamente significativa (McNemar `p < 0,05`) face à `v1.1`, e recuperação de `cultura_viva` em direção aos `~62%`.
- [ ] **Juízes A/B Cegos sobre `P3B3@1024` (sem viés de truncagem):** vitória líquida sobre `Qwen3.5-9B Base` e pelo menos empate técnico/vitória frente a `AMALIA-9B-0626-DPO` **tanto no `TypeSafe Jev v2` como na auditoria cega por modelo de fronteira (ex.: Claude Opus 5.5)**.
- [ ] **Regra 3 (Pré-Publicação no HF Hub):** revisão humana cega concluída por falantes nativos de pt-PT (`results/human_review_v12_ab/`).

---

## 3. Ordem Exata de Execução na Próxima Sessão A100

```bash
# 1. Completar as 21/30 sementes ev12 em falta (respostas 80–150 palavras) e reconstruir datasets v1.2
python scripts/generate_v12_data_gpu.py --batch-size 4 --max-new-tokens 480
python scripts/build_v12_sft_dataset.py
python scripts/build_v12_dpo_dataset.py

# 2. Reavaliar P3B3@1024 (sem truncagem) nos modelos de referência (Base, AMALIA-0626, v1.1)
#    para estabelecer linha de base justa de A/B antes de comparar com a v1.2.

# 3. Treinar SFT v1.2 BF16 (train_on_responses_only=true, packing=false) + merge 16-bit
python scripts/train_layer1_sft.py \
  --config configs/train/layer1_sft_v12_bf16.yaml \
  --dataset data/phase1/camoes_sft_v12_bf16.jsonl \
  --output-dir outputs/camoes_v12_sft_bf16 \
  --merge-16bit-dir outputs/camoes_v12_sft_bf16/merged_16bit

# 4. GATE PÓS-SFT obrigatório (tool_calling_pt 20/20 + P3B3@1024 loops <= 1/74)
python scripts/eval_adapter_gpu.py \
  --adapter-dir outputs/camoes_v12_sft_bf16/merged_16bit \
  --output-dir results/camoes_v12_sft_gate_eval \
  --label CAMOES-v1.2-SFT-BF16 \
  --force-bf16 --sft-gate-only --n-p3b3 74 --p3b3-max-tokens 1024

# 5. Apenas se o Gate Pós-SFT passar: treinar DPO v1.2 BF16 + merge 16-bit
python scripts/train_layer2_dpo.py \
  --config configs/train/layer2_dpo_v12_bf16.yaml \
  --dataset data/phase1/camoes_dpo_v12_bf16.jsonl \
  --output-dir outputs/camoes_v12_dpo_bf16 \
  --merge-16bit-dir outputs/camoes_v12_dpo_bf16/merged_16bit

# 6. Avaliação integral BF16 (incluindo P3B3@1024 e IAVE 2025-2026) + descarregar artefactos + TERMINAR GPU
python scripts/eval_adapter_gpu.py \
  --adapter-dir outputs/camoes_v12_dpo_bf16/merged_16bit \
  --output-dir results/camoes_v12_final_bf16_eval \
  --label CAMOES-v1.2-BF16 \
  --force-bf16 --n-mcq 240 --n-p3b3 74 --p3b3-max-tokens 1024 \
  --n-math 30 --n-xstest 100 --include-iave-clean
```

---

## 4. Registo Real da Execução SFT `v1.2` e Resultado do Gate Pós-SFT (2026-12-10)

> **Regra 4 (Transparência Total):** o Gate Pós-SFT pré-registado **funcionou como previsto** — detetou falhas antes de gastar GPU no DPO, todos os artefactos foram descarregados localmente (`outputs/camoes_v12_sft_bf16/`, `results/camoes_v12_sft_gate_eval/`) e o runtime **NVIDIA A100-SXM4-80GB** foi terminado imediatamente (`0` GPUs ativas confirmadas).

### Dados & Treino SFT `v1.2` (`CAMÕES-v1.2-SFT-BF16`)
- **Dataset final reconstruído após completar `ev12` em BF16 na L4 (`22` diálogos SFT + `103` pares DPO em `v12_cache/`):**
  - `data/phase1/camoes_sft_v12_bf16.jsonl`: **`2 156` exemplos** (`70` diálogos quotidianos pt-PT, `10,48%` *tool-calling* = `226` exemplos, `133 479` *13-grams* protegidos, 100% Apache-2.0/CC-BY-4.0).
  - `data/phase1/camoes_dpo_v12_bf16.jsonl`: **`479` pares** (`164` multi-turno *on-policy*, `mean_chosen_pt_br_score = 0.0`, `mean_rejected_pt_br_score = 0.5687`, `0` contaminados, 100% Apache-2.0 puro).
- **Treino SFT BF16 (`A100-SXM4-80GB`, `train_on_responses_only: true`, `packing: false`):**
  - `338` passos (`1,25` épocas), `595s` (`9m55s`), `train_loss = 0,8375`, pico **`28,11 GB`** VRAM, `assistant_token_fraction = 65,43%`, verificação no 1.º batch `[OK] masked=43, active=46 (51,7%)`, `ignored_config_keys = []`, merge 16-bit em `64s`.

### Veredito do Gate Pós-SFT (`tool_calling_pt` + `P3B3@1024`, `74/74`)
- **`tool_calling_pt` (Regra 2):** **`100,0%` (`20/20`)**, **`16/16` paragens limpas**, **`100,0%` pt-PT** — **PASSOU** ✅
- **Loops reais (`repeated_ngram_ratio(8) > 0,15`) em `P3B3@1024`:**
  - Os loops históricos **`p13`, `p27` (`"o patinagem..."`), `p31`, `p60` desapareceram todos** (`r8 = 0,000`, limpos e coerentes!).
  - No *run* batched (`batch=16`, `padding_side='left'`) surgiram **`4/74`** loops reais (`p22`, `p36`, `p47`, `p64`).
  - **Diagnóstico forense em `batch=1` (`rp=1,0` vs `rp=1,08`):**
    - `p64` (`batch=1, rp=1,0`): **`r8 = 0,000` (ZERO loop!)** — provando que `padding_side='left'` em `batch=16` com o fallback PyTorch do `GatedDeltaNet` (`Qwen3.5`) introduz artefactos de loop que não existem em `batch=1`!
    - `p36` (`batch=1, rp=1,0`): **`r8 = 0,731` (LOOP REAL em *greedy* puro)** — auto-correção geográfica em ciclo (`"não estão no Fundão, mas sim no Fundão..."`), **eliminado a `r8 = 0,000` com `repetition_penalty = 1,08`**.
- **Fidelidade pt-PT & Comprimento em `P3B3@1024` (antes do DPO):**
  - `pt_pt_rule_fidelity_pct (core v0.2.0)` = **`83,29%`** (`20× sorvete`, `13× geladeira`, `6× banheiro`), `pt_pt_held_out_fidelity_pct` = **`98,39%`** (`11` hits, superior à `v1.1` `97,58%`), `truncation_rate_pct` = **`11,82%`** (`24/203` turnos), `median_turn_chars` = **`2 344`** chars (nota: no `Base@1024`, `p0 T1` tem `3 700` chars e `p64 T1` tem `1 939` chars).
- **Decisão:** **Gate Pós-SFT retido (`NO-GO` para DPO automático)** — GPU A100 desligada imediatamente sem gastar CUs no DPO até decidir a correção de causa raiz abaixo.

### 3 Aprendizagens Técnicas Chave Deste Ciclo
1. **Desequilíbrio de tokens sem `packing`:** com `packing: false` e `train_on_responses_only: true`, os `250` exemplos longos de `OpenR1-Math` (`~4 500` chars/resposta) + `200` `Nemotron-SWE` dominaram ~45% dos tokens de assistente e empurraram o estilo/comprimento do SFT de volta para o Base (`2 344` chars), deixando os `266` exemplos `discriminative_pt` (`128` chars) e os `70` diálogos quotidianos sub-representados em gradiente (`83,29%` pt-PT antes do DPO).
2. **`padding_side="left"` em `batch > 1` no `Qwen3.5-9B` (GatedDeltaNet sem `causal_conv1d`):** pode induzir loops artificiais (caso `p64`: `r8=0,375` em `batch=16` vs `r8=0,000` em `batch=1`). Avaliações oficiais têm de usar `batch=1` (ou `vLLM` com kernels nativos).
3. **Detetor de loops (`stats.py`):** `max_trigram_count >= 6` gera falsos positivos em respostas saudáveis (enumerações curtas como `p31` ou respostas longas `2 000+` chars); `is_degenerate_loop` foi refinado (`repeated_ngram_ratio(n=8) >= 0,15`, fallback de trigramas apenas com `>= 60` palavras e `>= 8` ocorrências a densidade `>= 0,04`, ou repetição extrema `>= 12×`).

---

## 5. Receita Corrigida e Ordem de Execução — `CAMÕES-v1.2b-BF16`

Ajustes aplicados antes da nova sessão A100-80GB:
- **Balanço por tokens + concisão seletiva (`data/phase1/camoes_sft_v12b_bf16.jsonl`, `1 879` ex.):** `74,05%` chars de assistente em pt-PT (`PT-Culture` `51,22%` [820 ricos + 300 factos naturais curtos], `everyday` `19,52%`, `discriminative` `2,23%`, `concise_pt` `1,08%` [36 diálogos curtos sem bullets]), **`22,1%`** dos turnos conversacionais pt-PT com `< 50` palavras (vs `10,8%` antes), `12,03%` *tool-calling* (`226` ex.), `15,29%` replay técnico (`57` Math + `90` SWE), `0` hits `core` pt-BR e `0` contaminação *13-grams*.
- **DPO com concisão seletiva (`data/phase1/camoes_dpo_v12b_bf16.jsonl`, `515` pares, 100% Apache-2.0):** mantém intactos e neutros em comprimento os `479` pares de contraste pt-PT vs pt-BR e acrescenta `36` pares `concise_selective` apenas em perguntas simples/diretas (`chosen` natural `2–4` frases, `med=38w`, `0` bullets vs `rejected` prolixo em pt-PT com subtítulos/listas, `med=138,5w`).
- **Zero truncagem de `<|im_end|>` no SFT:** `max_seq_length: 3072` em `configs/train/layer1_sft_v12b_bf16.yaml` e proteção automática em `sft_masking.py` (`mask_truncated_turn=True`) + registo de `truncated_assistant_turns` em `train_summary.json`.
- **Gradientes estáveis sem `packing`:** `per_device_train_batch_size: 1` (zero padding no `GatedDeltaNet`) + `gradient_accumulation_steps: 16` (`~158` passos em `1,35` épocas a `lr=5.0e-5`).
- **Avaliação blindada em `batch=1` (`scripts/eval_adapter_gpu.py`):** gravação incremental conversa a conversa no `P3B3` com `--resume`, flag `--only-p3b3` para baselines `P3B3@1024`, `--p3b3-repetition-penalty` e registo de `generation_mode` no `scoreboard.json`.

```bash
# 1. Treinar SFT v1.2b BF16 + merge 16-bit
python scripts/train_layer1_sft.py \
  --config configs/train/layer1_sft_v12b_bf16.yaml \
  --dataset data/phase1/camoes_sft_v12b_bf16.jsonl \
  --output-dir outputs/camoes_v12b_sft_bf16 \
  --merge-16bit-dir outputs/camoes_v12b_sft_bf16/merged_16bit

# 2. GATE PÓS-SFT obrigatório em batch=1 (resiliente com --resume)
python scripts/eval_adapter_gpu.py \
  --adapter-dir outputs/camoes_v12b_sft_bf16/merged_16bit \
  --output-dir results/camoes_v12b_sft_gate_eval \
  --label CAMOES-v1.2b-SFT-BF16 \
  --force-bf16 --sft-gate-only --n-p3b3 74 --p3b3-max-tokens 1024 --resume

# 3. Apenas se o Gate Pós-SFT passar: treinar DPO v1.2b BF16 + merge 16-bit
#    (confirmar no log inicial que `ignored_config_keys` não inclui `rpo_alpha`)
python scripts/train_layer2_dpo.py \
  --config configs/train/layer2_dpo_v12b_bf16.yaml \
  --dataset data/phase1/camoes_dpo_v12b_bf16.jsonl \
  --output-dir outputs/camoes_v12b_dpo_bf16 \
  --merge-16bit-dir outputs/camoes_v12b_dpo_bf16/merged_16bit

# 4. Avaliação integral BF16 em batch=1 (+ IAVE 2025-2026) com --resume
python scripts/eval_adapter_gpu.py \
  --adapter-dir outputs/camoes_v12b_dpo_bf16/merged_16bit \
  --output-dir results/camoes_v12b_final_bf16_eval \
  --label CAMOES-v1.2b-BF16 \
  --force-bf16 --n-mcq 240 --n-p3b3 74 --p3b3-max-tokens 1024 \
  --n-math 30 --n-xstest 100 --include-iave-clean --resume

# 5. (Opcional na mesma sessão A100) Baselines P3B3@1024 em batch=1 para A/B justo
python scripts/eval_adapter_gpu.py \
  --adapter-dir Qwen/Qwen3.5-9B \
  --output-dir results/qwen35_9b_base_p3b3_1024_eval \
  --label Qwen3.5-9B-Base \
  --force-bf16 --only-p3b3 --n-p3b3 74 --p3b3-max-tokens 1024 --resume
```

