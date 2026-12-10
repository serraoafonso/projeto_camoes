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
python scripts/generate_v12_data_gpu.py --batch-size 6
python scripts/build_v12_sft_dataset.py --cache-only-everyday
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
