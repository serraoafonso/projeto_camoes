# Fase 3 — Resultados e Diagnóstico Causal das Iterações `CAMÕES-v1.2` e `CAMÕES-v1.2b` (**NO-GO no Gate Pós-SFT**)

> **Regra 4 (Transparência Total):** nenhuma falha é escondida. Tanto `CAMÕES-v1.2-SFT-BF16` como `CAMÕES-v1.2b-SFT-BF16` **foram travadas no Gate Pós-SFT obrigatório** antes da camada DPO. O diagnóstico causal desta fase isolou definitivamente a origem real dos loops degenerados que persistiam desde a `v0.2` e abriu caminho direto para a arquitetura `CAMÕES-v1.3-BF16`.

---

## 1. Resumo Comparativo dos Gates Pós-SFT (`P3B3@1024`, `BF16`)

| Métrica | Critério Pré-Registado (`PHASE3_V12_PLAN.md`) | `CAMÕES-v1.2-SFT-BF16` (`batched`, `2048` tok) | `CAMÕES-v1.2b-SFT-BF16` (`batch=1`, `3072` tok, concisão) | Estado |
| :--- | :---: | :---: | :---: | :---: |
| **`tool_calling_pt`** | **`100,0%` (`20/20`, `16/16` paragens limpas)** | `100,0%` (`20/20`, `16/16`) | **`100,0%` (`20/20`, `16/16`)** | **PASSOU** |
| **`P3B3@1024` fidelidade `core`** | Informativo pré-DPO | `83,29%` | `86,45%` (`+3,16 pp`) | Informativo |
| **`P3B3@1024` fidelidade `held_out`** | Anti-Goodhart | `98,39%` (`11` hits) | **`99,00%`** (`7` hits) | Forte |
| **`P3B3@1024` mediana chars/turno** | Reduzir verbosidade | `2 344` chars | **`1 063` chars** (`-54,6%`, `169` palavras) | Melhorou |
| **`P3B3@1024` truncagem (`1024` tok)** | **`<= 5,0%`** | `11,82%` (`24/203`) | `6,40%` (`13/203`) | **NO-GO** |
| **`P3B3@1024` loops degenerados** | **`<= 1/74`** | `17/74` | `8/74` (`5/74` loops severos + `3` listas longas) | **NO-GO** |
| **Decisão do Gate** | — | **NO-GO (GPU desligada)** | **NO-GO (GPU desligada)** | Bloqueado antes do DPO |

---

## 2. Configuração e Execução da `v1.2b-SFT-BF16` (10 de Dezembro de 2026)

- **Hardware:** NVIDIA A100-SXM4-40GB (`torch 2.14.1+cu130`, `transformers 5.18.0`, `trl 1.19.0`, `peft 0.22.0`, `unsloth 2026.12.6`), commit `91adec0`.
- **Dataset (`data/phase1/camoes_sft_v12b_bf16.jsonl`, `sha256: 65019a65f45a...`):** `1 879` exemplos 100% `Apache-2.0`/permissivos (`1 789` `apache-2.0`, `90` `cc-by-4.0`), `0` contaminação (`133 479` *13-grams* protegidos), `12,03%` (`226`) tool-calling, `74,05%` de chars de assistente em pt-PT, `22,1%` dos turnos pt-PT com `< 50` palavras (36 diálogos curtos `camoes_concise_pt` + 300 factos naturais).
- **Hiperparâmetros (`configs/train/layer1_sft_v12b_bf16.yaml`):** `load_in_4bit: false`, `max_seq_length: 3072`, `train_on_responses_only: true`, `packing: false`, `batch=1`, `grad_accum=16`, `lr=5,0e-5`, `num_train_epochs=1,35` (`160` steps, `515,2s`, `train_loss=1,1051`, pico `26,82 GB` VRAM, `0` turnos truncados sem `<|im_end|>`, `ignored_config_keys=[]`).
- **O que melhorou de `v1.2` → `v1.2b`:**
  - Cortar o desequilíbrio de tokens técnicos (`50,5% → 15,3%`), calibrar concisão (`22,1% < 50w`), subir `max_seq_length` (`2048 → 3072`), `grad_accum` (`8 → 16`) e avaliar em `batch=1` reduziu a mediana de resposta em **`-54,6%`** (`2 344 → 1 063` chars), a truncagem de `11,82% → 6,40%`, os loops de `17/74 → 8/74` (5 severos), e subiu `held_out` para **`99,00%`**.
  - **Mas ainda falhou o Gate (`<= 1/74` loops e `<= 5%` truncagem).**

---

## 3. Sonda Causal Definitiva (Base vs `checkpoint-100` vs `step-160`)

Antes de desligar a A100, corremos uma sonda controlada exatamente nos 5 prompts com loops reais severos da `v1.2b-SFT` (`p34` *"o jogo do"* 166×, `p47` *"(se o veículo"* 32×, `p56` *"pode ter sido"* 34×, `p57` *"um «doce de..."* 10×, `p73` *"a cebolada, a"* 184×):

| Modelo / Condição (`batch=1`, `max_new_tokens=1024`) | Loops (`p34, p47, p56, p57, p73`) | Evidência nos traces |
| :--- | :---: | :--- |
| **`Qwen/Qwen3.5-9B` Base puro (`adapter OFF`, `rp=1,0`)** | **`0/5` (`0%`)** | Todas as 5 respostas fecham ou terminam sem repetição degenerada |
| `CAMÕES-v1.2b-SFT` `checkpoint-100` (`0,85` épocas, `rp=1,0`) | **`3/5`** (`p34, p56, p73`) | Loops já presentes antes de completar 1 época |
| `CAMÕES-v1.2b-SFT` final (`step 160`, `1,35` épocas, `rp=1,0`) | **`5/5`** (`p34, p47, p56, p57, p73`) | Degradação monotónica com mais *steps* de SFT |
| `CAMÕES-v1.2b-SFT` final (`step 160`, `rp=1,05`) | **`1/5`** (`p34`) | Mesmo com penalização de repetição, `p34` entra em *"montanha-russa com 82, 83, 84 loops..."* |

### Causa Raiz Isolada
1. **O modelo base `Qwen/Qwen3.5-9B` não tem loops em `greedy @1024` (`0/5`).**
2. **A causa real dos loops** não era `packing`, nem `batch=16`, nem `max_seq_length=2048` — era **SFT *off-policy* demasiado agressivo (`lr=5,0e-5`, `1,35` épocas)** sobre um modelo já fortemente alinhado com RL (`Qwen3.5-9B`), puxado por:
   - `60%` dos exemplos provenientes de `PT-Culture_Data` (*off-policy*, gerado por outro modelo), e
   - `156` exemplos formulaicos de `camoes_discriminative_pt` com o molde repetitivo `"Em Português Europeu, a opção mais natural é «...»"` — literalmente visível no colapso de `p57` (`«açúcar de confeiteiro» ou um «açúcar de cristal»...`).
3. **Consequência para a `CAMÕES-v1.3-BF16`:** em vez de insistir em SFT pesado a `lr=5e-5`, a `v1.3` parte desta prova causal para fazer uma ablação controlada entre:
   - **Candidato A — DPO Direto (`dpo_direct_v13_bf16.yaml`)** sobre `Qwen/Qwen3.5-9B` Base (zero SFT *off-policy*, 100% KL-ancorado ao Base de `0/5` loops + pares de contraste pt-PT/pt-BR + concisão seletiva + 20 novos pares anti-enumeração), e
   - **Candidato B — SFT Ultra-Suave (`layer1_sft_v13_bf16.yaml`: `lr=1,0e-5`, `1,0` época, `0` templates `«...»`, `PT-Culture_Data` curado para ~38% dos chars e `19,7%` tool-calling) → DPO `v1.3`**.
