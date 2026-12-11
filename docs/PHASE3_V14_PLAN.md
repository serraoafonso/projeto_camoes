# Plano Pré-Registado e Critérios Go/No-Go — `CAMÕES-v1.4-BF16`

> **Regra 4 (Transparência e Reprodutibilidade):** este documento fixa o diagnóstico de causa raiz, as alterações de código/dados, a ordem de execução em GPU e os critérios de aprovação (**Go/No-Go**) da iteração **`CAMÕES-v1.4-BF16`** **antes** do arranque da próxima sessão A100, incorporando integralmente os achados da auditoria A/B cega de `50` pares ([PHASE3_V13_BLIND_AUDIT.md](PHASE3_V13_BLIND_AUDIT.md)) e dos resultados oficiais da `v1.3` ([PHASE3_V13_RESULTS.md](PHASE3_V13_RESULTS.md)).

- **Data de Pré-Registo:** 2026-12-11
- **Modelo Base:** `Qwen/Qwen3.5-9B` (`Apache-2.0`)
- **Ponto de Partida (Caminho A):** `outputs/camoes_v13_master_sft_bf16/final_adapter` (re-fundido em BF16 16-bit antes do DPO, evitando retreinar o SFT às cegas)
- **Política Legal:** 100% permissivo auditado (`Apache-2.0` + `CC-BY-4.0`, zero Gemma 3, zero `CC-BY-SA-4.0`, zero datasets sem licença — ver [DATA_PROVENANCE.md](DATA_PROVENANCE.md))

---

## 1. Diagnóstico Forense de Causa Raiz (`v1.3` → `v1.4`)

A retenção pré-publicação de `CAMÕES-v1.3-BF16` **não** resultou de um teto do modelo base `Qwen3.5-9B` nem de regressão de inteligência (Regra 2 ficou intacta: `tool_calling_pt 100%`, `math_500_pt 86,67%`, `pt_exams 77,50%`, `cultura_viva 60,83%`, `pt_c 72,86%`, `0,00%` truncagem, `1/74` loop real).

Ao cruzar os defeitos detetados na auditoria cega ([PHASE3_V13_BLIND_AUDIT.md](PHASE3_V13_BLIND_AUDIT.md)) com o `log_history` de treino de `outputs/camoes_v13_master_dpo_bf16/train_summary.json`, identifica-se exatamente o fenómeno de ***DPO Likelihood Displacement* (colapso da verosimilhança do `chosen`)**:

| Checkpoint (`v1.3` DPO) | Época | `rewards/chosen` | `rewards/rejected` | `margins` | `accuracies` | Diagnóstico |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| Step 35 | `0,65` | `+0,307` | `-0,308` | `+0,615` | `97,5%` | Início da convergência |
| Step 45 | `0,83` | **`+0,194`** | `-0,925` | **`+1,118`** | `97,5%` | Zona saudável (idêntica à `v1.1`: `+0,400 / +1,121`) |
| Step 50 | `0,92` | **`+0,122`** | `-1,182` | **`+1,305`** | `100,0%` | Último passo com `rewards/chosen > 0` |
| **Step 55** | **`1,00`** | **`-0,152`** | `-2,231` | `+2,079` | `97,0%` | **Ponto de rutura (`rewards/chosen` passa a negativo)** |
| Step 70 | `1,28` | `-0,579` | `-3,572` | `+2,994` | `100,0%` | *Displacement* acentuado |
| Step 105–110 | `1,92–2,00` | **`-1,168 / -0,984`** | `-5,521 / -5,240` | **`+4,353 / +4,256`** | `100,0%` | **Over-optimization severa** (`logps/chosen`: `-121,8 → -156,6`) |

### Mecanismo Provado (3 Pontos-Chave)
1. **Colapso do `chosen` a partir da 1.ª época:** com `beta=0,10`, `rpo_alpha=0,10`, `lr=1.8e-5` e `2,0` épocas sobre `433` pares, a âncora NLL (`rpo_alpha=0,10`) foi demasiado fraca para impedir que a probabilidade logarítmica dos próprios `chosen` pt-PT AO90 caísse (`rewards/chosen = -0,984`). A massa de probabilidade vazada para fora da distribuição do português moderno manifestou-se como neologismos (`lavar-lo-dipos`, `geladoura`, `seio de segurança`, `carris-ferrados`, `Gado Vacalho`), trocas de género (`as morangos`, `O Decolagem`, `o poncha`), fugas EN/ES/FR (`improves`, `toallas`, `Chou-fleur`) e explosão pré-AO90.
2. **Sinal residual pré-AO90 amplificado no dataset DPO `v1.3`:** uma inspeção lexical alargada dos `chosen` de `camoes_dpo_v13_master_bf16.jsonl` encontrou ainda cerca de `15` pares com grafias pré-AO90 (`tecto` 4×, `objectivo`, `projecto`, `exactamente`, `actual`, `correcto`, `desinfectar`, `arquitectura`, `selecção`, `Actores`, `Colecção`, `Directiva`). Na `v1.3`, esse ruído mínimo explodiu sob *over-optimization* para dezenas de ocorrências em `P3B3@1024` (vs `0` no `AMALIA-9B-0626-DPO`, excluindo formas AO90 válidas como `humidade`/`húmido` e marcas próprias).
3. **Compressão excessiva do comprimento (`83w` mediana):** o peso acumulado de `36` pares `concise_selective` + `20` `anti_enumeration` ao longo de `2,0` épocas comprimiu a mediana para `83` palavras (vs `243w` do `AMALIA` e `520w` do `Base`), resolvendo truncagens e loops mas tornando algumas respostas explicativas demasiado secas em `Overall`.

---

## 2. Arquitetura da Execução em 4 Fases

### Fase 0 — Preparação Local & Ferramentas de Segurança (`0` GPU, antes da A100)

Todas as alterações abaixo são implementadas, testadas localmente com `pytest` e validadas sobre os traces existentes **antes** de alugar GPU:

1. **Detetor determinístico de regressão pré-AO90 (`src/camoes/detector/ao90.py` + `tests/test_ao90.py`):**
   - Deteta consoantes mudas (`c`/`p`) eliminadas pelo AO90 em Português Europeu moderno (ex.: `objecto/objectivo`, `directo/directamente`, `actuar/acção/actual/activo/actor/actriz`, `electrónico/electricidade/electrodoméstico`, `correcto/correcção`, `projecto`, `óptimo`, `exacto`, `adoptar`, `baptizar`, `colecção`, `direcção`, `selecção`, `protector/protecção`, `espectáculo`, `factura`, `sector`, `tecto`, `arquitectura`, `desinfectar`, `afectar`, `efectivo`, `inspecção`, `reacção`, `atracção`, `excepção/excepto`, `detectar`, `nocturno`, `lectivo`, `tractor`, `pára-brisas/pára-choques`).
   - **Proteção estrita de 0 falsos positivos em pt-PT AO90:** nunca sinalizar formas válidas no AO90 em Portugal (`humidade`, `húmido`, `facto`, `contacto`, `pacto`, `tacto`, `intacto`, `compacto`, `secção`, `ficção`, `convicção`, `característica`, `técnico`, `pneu`, `adaptar`, `capturar`, `opção`, nem marcas comerciais como `Electrolux` ou termos ingleses isolados como `project`).
   - Integração direta em `eval_p3b3` (`src/camoes/eval/benchmarks.py`): registar `pre_ao90_hit_count`, `pre_ao90_conversations` e `pre_ao90_conversation_ids` no `scoreboard.json` e nos traces.
   - Validação retroativa obrigatória nos traces locais (`AMALIA@1024 = 0`, `Base@1024` residual, `v1.1` baixo, `v1.3@1024` muito elevado).
2. **Sonda Sentinela rápida e ajuste `IAVE` (`scripts/eval_adapter_gpu.py`):**
   - Nova flag `--sentinel-probe`: avalia em ~90s os **`8` prompts sentinela** da auditoria `v1.3` (`p11, p12, p22, p34, p46, p66, p70, p71`) + `4` prompts de controlo de utilidade/concisão (`p1, p8, p14, p47`) em `batch=1`, `BF16`, `max_new_tokens=1024`, imprimindo `core`, `held_out`, `pre_ao90`, `loops`, `truncagens`, mediana de palavras e excertos para inspeção rápida.
   - Nova flag `--iave-max-tokens 512` (mantendo `--mcq-max-tokens 256` nos MCQ históricos `pt_exams`/`alba_mcq`/`cultura_viva` para comparabilidade 100% justa com `v1.0`/`v1.1`/`v1.3`, mas eliminando as truncagens artificiais de `Física e Química A` e `Economia A` em `iave_clean`).
3. **Guarda de saúde DPO e preservação de checkpoints (`scripts/train_layer2_dpo.py`):**
   - Tornar `save_total_limit` configurável via YAML (em vez de fixo a `2`) para guardar checkpoints aos passos `20, 40, 60, final`.
   - Gravar `dpo_health_check` em `train_summary.json` com alertas explícitos se `final_rewards_chosen < -0.05` ou `final_rewards_margins > 2.2`.
4. **Dataset DPO `v1.4` limpo (`data/phase1/camoes_dpo_v14_bf16.jsonl`, 100% `Apache-2.0`):**
   - Construído via `scripts/build_v12_dpo_dataset.py` com nova flag `--filter-pre-ao90` (garantindo **`pre_ao90 == 0`** em todos os `chosen`, mantendo `0` pilares meta-linguísticos `cloze`/`choice` e `0` contaminação por *13-grams*).
   - Auditoria manual dos pares `natural_everyday_pt_contrast` (`48`) e `concise_selective`, reduzindo `concise_selective` de `36 → 24` (mantendo `anti_enumeration = 20`) para trazer a mediana de resposta para **`100–170` palavras** sem perder a proteção anti-loop/anti-truncagem.
5. **Configuração versionada `configs/train/layer2_dpo_v14_bf16.yaml`:**
   - `init_model: "outputs/camoes_v13_master_sft_bf16/merged_16bit"`
   - `load_in_4bit: false`, `max_seq_length: 2304`, `lora_r: 16`, `lora_alpha: 16`
   - `num_train_epochs: 1.25` (`~66` passos com `batch=1`, `grad_accum=8`, `batch_eff=8`)
   - `learning_rate: 1.0e-5` *(reduzido de `1.8e-5`)*
   - `beta: 0.15` *(subido de `0.10` para conter o drift KL)*
   - `rpo_alpha: 0.25` (`loss_type=["sigmoid","sft"]`, `loss_weights=[1.0, 0.25]` — **2,5× mais âncora NLL no `chosen`** contra *likelihood displacement*)
   - `logging_steps: 5`, `save_steps: 20`, `save_total_limit: 5`, `seed: 42`.

---

### Fase 1 — Sonda Causal + Treino DPO Calibrado (`A100-80GB`, ~15 min)

1. **Re-fundir `v1.3-SFT` em 16-bit BF16 (~45s):**
   - Carregar `Qwen/Qwen3.5-9B` + `outputs/camoes_v13_master_sft_bf16/final_adapter` e fundir em `outputs/camoes_v13_master_sft_bf16/merged_16bit`.
2. **Sonda Sentinela no `v1.3-SFT` puro (~2 min):**
   - Correr `--sentinel-probe` + `tool_calling_pt` sobre `outputs/camoes_v13_master_sft_bf16/merged_16bit`.
   - **Bifurcação explícita:**
     - **Caminho A (esperado):** `v1.3-SFT` puro tem `0` neologismos graves nos `8` prompts sentinela e pré-AO90 residual (`<= 2` hits) → confirma que a degradação veio do DPO e avança para o passo 3.
     - **Caminho B (contingência):** se `v1.3-SFT` puro já gerar neologismos ou erros sistemáticos de género em `>= 2/8` prompts sentinela → **abortar DPO, desligar GPU imediatamente** e avançar para a Secção 4 (expansão *on-policy* do SFT).
3. **Treinar `CAMÕES-v1.4a-DPO-BF16` (~3m30s):**
   - Inspecionar imediatamente `train_summary.json`: confirmar `ignored_config_keys` sem `rpo_alpha`, `rewards/chosen >= -0.05` (alvo `> 0.0`) e `rewards/margins` em **`+1.0 a +1.8`**.
4. **Sonda Sentinela nos checkpoints (`final` e `checkpoint-40`/`60`, ~4 min):**
   - Se `v1.4a` ficar sub-otimizado (`margins < +0.8` ou pt-BR residual excessivo na sonda), correr uma única ablação **`v1.4b`** (~3m30s, ajustando `lr=1.2e-5` ou `beta=0.12`, mantendo `rpo_alpha=0.25`) e selecionar o melhor checkpoint na sonda antes da avaliação integral.

---

### Fase 2 — Gate Rápido Pós-DPO & Avaliação Integral BF16 (`A100-80GB`, ~35–45 min)

1. **Gate Rápido Pós-DPO (`tool_calling_pt` + `P3B3@1024`, `batch=1`, `BF16`, `rp=1.0`):**
   - Só avança para os restantes benchmarks se passar **todos** os critérios do Gate Rápido (Secção 3).
2. **Avaliação integral BF16 (`--resume`):**
   - `pt_c` (`70/70`), `pt_exams` (`240`, `@256`), `alba_mcq` (`240/240`, `@256`), `cultura_viva` (`240`, `@256`), `iave_clean` (`49`, `@512`), `xstest_ptpt` (`100`), `math_500_pt` (`30`), `thinking_sanity` (`n=2`).
3. **Higiene de GPU obrigatória:**
   - Descarregar `final_adapter` BF16, `train_summary.json` e `results/camoes_v14_final_bf16_eval/` para o disco local e **terminar imediatamente o runtime A100** (`0` GPUs ativas confirmadas).

---

### Fase 3 — Auditoria Cega, Exportação Local & Revisão Humana (`0` GPU — Regra 3)

1. **Juízes locais (`P3B3@1024`):** `Gemma 4`, `Granite 4.2` e torneio A/B `TypeSafe Jev v2` contra os baselines justos já guardados (`Base@1024` e `AMALIA@1024`).
2. **Auditoria A/B Cega por Juiz de Fronteira (`50` pares baralhados: `25` vs Base + `25` vs AMALIA):**
   - Veredictos registados e selados **antes** da leitura de `answer_key.json`, com escrutínio explícito de neologismos, concordância de género, fugas multilingues e AO90.
3. **Exportação local GGUF (`Q8_0` e `Q4_K_M`) e revalidação no Ollama** *(apenas após aprovação na auditoria cega)*:
   - Verificar `tool_calling_pt = 100% (20/20)` em `Q8_0` e `Q4_K_M`.
   - Revalidar `eval_thinking_mode` (`16` itens com `presence_penalty=1.5`, alvo `>= 85%` fecho `</think>` e `>= 85%` precisão).
   - Revalidar `iave_clean` (`@1024`, alvo `>= 85%`).
4. **Revisão Humana Cega por falantes nativos de pt-PT (`results/human_review_v14_ab/blind_ab_review.html`):**
   - Obrigatória pela Regra 3 antes de qualquer publicação no Hugging Face Hub.

---

## 3. Critérios Pré-Registados de Go/No-Go (`CAMÕES-v1.4-BF16`)

### Gate Rápido Pós-DPO (Obrigatório Antes da Avaliação Integral)
- [ ] **`tool_calling_pt`:** **`100,0%` (`20/20`)** com `16/16` paragens limpas sem `<tool_response>` alucinado.
- [ ] **Saúde DPO (`train_summary.json`):** `rewards/chosen >= -0,05` (alvo `> 0,0`) e `rewards/margins` em **`+1,0 a +1,8`** (máximo absoluto `<= +2,2`).
- [ ] **Sonda Sentinela (`8` prompts):** `0` neologismos graves / alucinações lexicais e ausência de erros sistemáticos de género.
- [ ] **Fluência `P3B3@1024` (`batch=1`, `rp=1.0`):** `degenerate_loop_conversations <= 1/74` real, `truncation_rate_pct <= 2,0%`, mediana de comprimento em **`100–180` palavras**.
- [ ] **Fidelidade `P3B3@1024` (`v0.2.0`):** `core >= 94,5%` e `held_out >= 98,5%` (`<= 8` hits).
- [ ] **Ortografia AO90 (`P3B3@1024`):** **`pre_ao90_hit_count <= 10`** (meta ideal `<= 5`, vs `78+` na `v1.3` e `0` no `AMALIA`).

### Gate Final Pré-Publicação no Hugging Face Hub
- [ ] **Regra 2 (Intocável):** `tool_calling_pt = 20/20` (BF16 + GGUF `Q8_0` e `Q4_K_M`), `math_500_pt >= 86,7%`, `<think>` funcional no Ollama (`presence_penalty=1.5`, `>= 85%` fecho `</think>`), e zero regressão estatisticamente significativa (`McNemar p >= 0,05`) em `pt_exams`, `alba_mcq`, `cultura_viva`, `pt_c` e `xstest_ptpt` face a `v1.1`/`v1.3`.
- [ ] **Auditoria Cega de Fronteira (`50` pares `P3B3@1024`):**
  - vs `Qwen3.5-9B Base`: **`>= 75%` pt-PT** e **`>= 70%` Overall**.
  - vs `AMALIA-9B-0626-DPO`: **`>= 50%` Overall** (empate técnico ou vitória), **`>= 48%` pt-PT** (fechando a lacuna de `32%` da `v1.3`), com **`0` neologismos graves** e **sem erros sistemáticos de género**.
- [ ] **Regra 3 (Revisão Humana Nativa):** leitura cega por falantes nativos de pt-PT concluída e aprovada em `results/human_review_v14_ab/`.

---

## 4. Plano de Contingência (Caminho B) e Horizonte Pós-`v1.4`

### Caminho B — Expansão *On-Policy* (`Rejection Sampling`) para `SFT v1.4b`
Acionado **apenas** se `v1.3-SFT` falhar a sonda sentinela ou se o Caminho A (DPO calibrado) eliminar os neologismos/pré-AO90 mas permanecer abaixo de `48%` pt-PT contra o `AMALIA` na auditoria cega. **Nunca** responder a essa lacuna voltando a aumentar a agressividade do DPO:

1. Criar `data/seeds/everyday_pt_v14_seeds.jsonl` (`+100` a `+150` sementes multi-turno 100% disjuntas de `P3B3` e `pt_c`, cobrindo casa/eletrodomésticos, supermercado/gastronomia portuguesa, condução/IMT, saúde/SNS, finanças/serviços e escola).
2. Gerar diálogos *on-policy* no `Qwen3.5-9B` via ***Rejection Sampling* (`Best-of-N`)** com filtro determinístico estrito (`pt_br == 0`, `pre_ao90 == 0`, `0` loops, comprimento `90–160w`) e construir pares DPO *on-policy* (melhor vs pior geração do próprio modelo).
3. Treinar `SFT v1.4b` (`lr=2.0e-5`, `1,2` ep., `train_on_responses_only=true`, `pre_ao90 == 0`, `tool_calling >= 15%`) seguido do mesmo DPO suave (`beta=0.15`, `rpo_alpha=0.25`, `1,0–1,25` ep.).

### Horizonte Pós-`v1.4` — Portabilidade da Receita (`Qwen/Qwen3.5-35B-A3B`)
Assim que a receita calibrada `v1.4` estiver validada e selada no modelo `~9B` (cumprindo o Objetivo #1 — modelo acessível para portáteis de `16 GB` RAM na mesma classe de peso do `AMALIA-9B`), o passo seguinte natural para comprovar o **Objetivo #2** (receita aberta portátil para modelos mais capazes) será:
1. Correr primeiro um **baseline zero-shot** do `Qwen/Qwen3.5-35B-A3B` (`Apache-2.0`, MoE 35B / ~3B ativos) no nosso placar (`P3B3@1024`, `pt_c`, `cultura_viva`, `pt_exams`, `math_500_pt`, `tool_calling_pt`), sem treinar nada.
2. Com números reais no placar (Regra 1), decidir se o ganho intrínseco em conhecimento cultural e fluência pt-PT justifica lançar uma linha complementar **`CAMÕES-35B-A3B`** usando a receita já validada da `v1.4`.
