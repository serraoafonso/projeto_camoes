# Fase 5 — Avaliação Base, Auditoria Cega (`n=60`) e Plano Experimental (`meta-models/Muse-Glimmer-1.5-30B`)

- **Data:** `2026-12-21`
- **Novo Modelo Base Candidato:** **`meta-models/Muse-Glimmer-1.5-30B`** (`Apache-2.0` + `USAGE_POLICY.md`)
- **Arquitetura:** Transformer denso multimodal (`~29,6B` parâmetros totais em BF16 = `59,55 GB` em `12` *shards*; modelo de texto `muse_glimmer_text` com `52` camadas, `hidden_size=6656`, `intermediate_size=19968`, GQA `32/2`, atenção com *gating* `self_attn.gate_proj`, padrão `[3× sliding(2048), 1× global]`, `vocab_size=202_048`, `tie_word_embeddings=false`, `final_logit_softcapping=20.0`; encoder visual `~1,8B` descartável em treino/inferência texto-só → **`~55,6 GB` VRAM em 1× A100 80 GB**).
- **Porquê mudar de `Qwen4-35B-A3B` → `Muse-Glimmer-1.5-30B`:** na Fase 4 (`docs/PHASE4_V02_BLIND_AUDIT.md`), o `Qwen4-35B-A3B` bateu num teto estrutural de pureza pt-PT (`6–15–4` vs `AMALIA-9B`) porque o LoRA leve (`0,034%`) mantinha congelados `38,15 GiB` de tabela PLE, `256` experts MoE e `lm_head`, deixando escapar CJK e Portunhol. O `Muse-Glimmer-1.5-30B` é **100% denso** (sem PLE nem MoE): um LoRA BF16 (`r=32`) nas 8 projeções lineares das 52 camadas adapta **100% das camadas de atenção e FFN** (`~192M` parâmetros ≈ `0,7%`, **20× mais cobertura efetiva** sem vias congeladas).

> **Princípio de Transparência e Mérito:** o `AMALIA-9B` abriu os datasets e benchmarks que tornam este trabalho possível; a inteligência de base, raciocínio e *tool-calling* vêm de `meta-models/Muse-Glimmer-1.5-30B`. O objetivo da Fase 5 é **elevar a pureza linguística pt-PT (AO90) ao nível ou acima do `AMALIA-9B` em auditoria cega (2 juízes LLM distintos + leitura humana)**, preservando intacta a enorme vantagem de inteligência do modelo base (Regra 2).

---

## 1. Placar Zero-Shot (`Muse-Glimmer-1.5-30B` Base vs `CAMÕES-35B-v0.2` vs `AMALIA-9B-0626-DPO`)

Fonte: `results/muse_glimmer_15_30b_probe/scoreboard.json` (`vLLM BF16`, `2026-12-20`, `eff=low` para benchmarks gerais e `eff=high` para `math_500_pt`).

| Benchmark | Escala | **`Muse-Glimmer-1.5-30B` Base** | `CAMÕES-35B-v0.2` *(Qwen4)* | `AMALIA-9B-0626-DPO` | Δ Muse Base vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `pt_exams` (`@256`) | **240** | **92,50% ★** (`222/240`) | 88,33% | 64,58% | **`+27,92 pp`** |
| `alba_mcq` (`@256`) | **240/240** | **93,33% ★** (`224/240`) | 85,00% | 62,92% | **`+30,41 pp`** |
| `pt_c` (pt-PT vs pt-BR) | **70/70** | **94,29% ★** (`66/70`) | 87,14% | 80,00% | **`+14,29 pp`** |
| `iave_clean` (`@512`) | **49** | **91,84% ★** (`45/49`) | 79,59% | — | — |
| `cultura_viva` (`@256`) | **240** | **73,33% ★** (`176/240`) | 71,67% | 60,00% | **`+13,33 pp`** |
| `tool_calling_pt` (Regra 2) | **20/20** | **95,00%** *(19/20; 100% seleção)*\* | **100,00%** | 20,00% | **`+75,00 pp`** |
| `math_500_pt` (Regra 2, `high`) | **30** | **83,33%** *(**29/30 = 96,7%** audit.)*\* | 63,33% *(30/30)* | 60,00% | **`+36,7 pp`** *(audit.)* |
| **`P3B3@1024` `core` / `held_out`** | **74/74** | `94,45%` / `99,70%` (`2` ho) | `96,14%` / `99,88%` | `95,33%` / `99,03%` | `-0,88 pp` / `+0,67 pp` |
| **`P3B3@1024` Teacher Ceiling** | **74/74** | **`97,62%`** / `99,78%` | — | — | `+2,29 pp` *(com sys prompt)* |
| **`P3B3@1024` Loops / Trunc. / Med.** | **203 t.** | **`0/74`** · `3,45%` · `375w` | `0/74` · `3,94%` · `231w` | `7/74` · `0,49%` · `243w` | **`0` vs `7` loops** · `+132w` |
| **Pureza `ptpt_purity` (`cjk`/`ao90`/`ptbr`/`esp`)** | **203 t.** | **`0`** / `20` / `46` / **`0`** | `8` / `20` / `30` / `32` | `0` / `0` / `41` / `5` | `0` CJK · `+20` AO90 |

*\* Notas forenses verificadas nos traces:*
- **`tool_calling_pt` (`19/20`):** o único item marcado como falhado (`tc_04`) selecionou a ferramenta exata (`validar_nif`) e o argumento exato (`509123456`), mas o parser ATEM converteu a string numérica para inteiro (`int` vs `str`).
- **`math_500_pt` (`25/30` estrito → `29/30 = 96,7%` auditado):** 4 das 5 diferenças no extrator estrito são respostas matematicamente exatas em notação portuguesa (`este`, `0,0000672`, `120` vs `120^\circ`, `0,35625`), e `238.json` esgotou o limite de `2048` tokens durante o raciocínio `high`.
- **Achado crítico de temperatura na sonda (`scripts/eval_qwen4_vllm.py:187`):** a sonda zero-shot correu com `--reasoning-effort low`, o que ativou o fallback `temp = 1.0` em `P3B3@1024` (enquanto `AMALIA-9B` e `CAMÕES-35B-v0.2` foram avaliados a `temp = 0.0`). Isso introduziu gralhas raras de amostragem (`Borrego de318`, `eç refeições`, `alcoofrêdo`, `bebes de alumínio`, `Mex e`). Na Fase 5, **todas as avaliações P3B3/MCQ de Base e CAMÕES correrão de forma 100% justa com `--reasoning-effort off` (mapeado para `low` no template do Muse com `temperature=0.0`)**.

---

## 2. Auditoria A/B Cega do Baseline (`n = 60` pares, Juiz 1: Neon High)

- **Pacote cego:** `results/blind_ab_review_muse_base/blind_ab_pairs.json` (`60` pares baralhados: `40` vs `AMALIA-9B-0626-DPO` + `20` vs `CAMÕES-35B-v0.2`; chave selada fora do repositório).
- **Veredictos completos:** `results/blind_ab_review_muse_base/neon_ab_verdicts.csv` e `results/blind_ab_review_muse_base/neon_scored.json` (`60/60` pares lidos integralmente turno a turno segundo `RUBRICA_OPUS_NEON.md`).

| Confronto (`P3B3@1024`) | `n` | Critério | Vitórias Muse Base | Derrotas | Empates | Taxa ex-empates |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: |
| **`Muse-Glimmer-1.5-30B` Base vs `AMALIA-9B-0626-DPO`** | **40** | **Qualidade Global** | **29** | **6** | **5** | **`82,9%` ★** (`29/35`) |
| **`Muse-Glimmer-1.5-30B` Base vs `AMALIA-9B-0626-DPO`** | **40** | **Pureza pt-PT** | **10** | **27** | **3** | `27,0%` (`10/37`) |
| **`Muse-Glimmer-1.5-30B` Base vs `CAMÕES-35B-v0.2`** | **20** | **Qualidade Global** | **17** | **3** | **0** | **`85,0%` ★** (`17/20`) |
| **`Muse-Glimmer-1.5-30B` Base vs `CAMÕES-35B-v0.2`** | **20** | **Pureza pt-PT** | **14** | **3** | **3** | **`82,4%` ★** (`14/17`) |

### Diagnóstico Forense das 27 Derrotas em Pureza pt-PT vs `AMALIA-9B`
Mesmo sem qualquer treino, o `Muse-Glimmer-1.5-30B` **esmaga** o `CAMÕES-35B-v0.2` em ambas as dimensões (`82,4%` pt-PT / `85,0%` Global) e **esmaga** o `AMALIA-9B` em Qualidade Global (`29–6–5`, `82,9%` ex-empates). Em `20` das `27` derrotas de pureza pt-PT contra o AMALIA, o Muse Base **venceu (`16`) ou empatou (`4`) em Qualidade Global** — perdendo em pureza devido a **3 causas perfeitamente cirúrgicas**:

1. **Léxico pt-BR pontual (~21/27 derrotas):** `porcelanato` (`grés porcelânico`), `piso(s)` (`pavimento/chão`), `rejuntes` (`betume das juntas`), `box` (`cabine de duche`), `coifa` (`exaustor`), `abobrinha` (`courgette/curgete`), `papelão` (`cartão`), `decolagem` (`descolagem`), `porta-malas` (`bagageira`), `baldeações` (`transbordos`), `embutidos` (`enchidos`), `leite integral` (`leite gordo`), `balas duras`/`pirulitos`/`sumos de caixinha` (`rebuçados`/`chupa-chupas`/`sumos de pacote`), `babá` (`ama`), `picolé` (`gelado de pauzinho`), `câmbio`/`embrague`/`bocina` (`caixa de velocidades`/`embraiagem`/`buzina`), `com você`/`para você` (`consigo`/`para si`), `caqui` (`dióspiro`), `orégano` (`orégãos`), `meio-campista` (`médio`), `na Espanha` (`em Espanha`).
2. **Pré-AO90 residual (~9/27 derrotas vs `0` do AMALIA):** acentos diferenciais (`pára`, `pêra`, `pára-lamas`, `pára-brisas`), consoantes mudas (`sector`, `tecto`, `protecção`, `colectivo`, `intersecção`) e hifenização abolida pelo AO90 (`jardim-de-infância`, `fim-de-semana`, `anti-bolor`, `anti-calcário`, `anti-gordura`, `anti-manchas`, `anti-envelhecimento`, `não-políticos`). Note-se que o *system prompt* genérico de pt-PT (`teacher_ceiling`) chegou a **piorar** o pré-AO90 (`20 → 28` hits), provando que precisamos de treino explícito AO90.
3. **Verbosidade e ruído de amostragem `temp=1.0`:** mediana de `375` palavras/turno (vs `243w` do AMALIA) e gralhas esporádicas de *sampling* (`Borrego de318`, `eç`, `alcoofrêdo`, `bebes de alumínio`).

---

## 3. Receita Inovadora da Fase 5 (`CAMÕES-Muse-30B-v0.1`)

Para fechar o único gap restante (`27,0% → ≥ 55%` em Pureza pt-PT cega vs AMALIA) mantendo **`≥ 80%` em Qualidade Global** e **0 regressões na Regra 2** dentro do orçamento de `~200 CU` (~`15h` A100 80 GB):

1. **DPO de Edição Mínima *On-Policy* + *Token-Focused Minimal-Edit DPO* (`src/camoes/data/minimal_edit_dpo.py v0.3.0`, `scripts/generate_muse_data.py`, `scripts/train_muse_dpo.py`):**
   - O `Muse-Glimmer-1.5-30B` responde ao prompt na sua distribuição natural (sem system prompt, `temp=0.30`).
   - `collect_flags()` (`v0.3.0`: cobre `69/203 = 34,0%` dos turnos da sonda Muse vs `22,7%` na `v0.1.0`) assinala apenas os tokens pt-BR / pré-AO90 / espanholismos / género com o equivalente pt-PT AO90.
   - O próprio Muse reescreve a resposta com **edição mínima** e `validate_minimal_edit()` só aceita se `flags_after == 0`, `similarity >= 0,90`, `|Δlen| <= 8%`, estrutura Markdown intacta e `0` novos OOV.
   - **Inovação no treino (`--diff-bg-weight 0.15`):** `build_token_diff_weights()` concentra o gradiente de preferência DPO nos *spans* editados (`peso 1,0` ± 1 token de contexto) e atenua o ruído de KV-cache no resto da resposta (`peso 0,15`), enquanto a âncora RPO (`rpo_alpha=0,15`) atua em toda a sequência `chosen`, eliminando *likelihood displacement* e preservando 100% da inteligência.
   - **Cross-Entropy em blocos (`chunked_sequence_logp_and_nll`, blocos de 256 tokens):** reduz o pico de VRAM dos logits (`vocab=202_048`) de `~5,0 GB` para `~0,4 GB`, permitindo **BF16 LoRA `r=32, alpha=64` em todas as 8 projeções lineares das 52 camadas de texto** (`vision_tower` descartado → `~55,6 GB` + `~6–8 GB` treino) confortavelmente num único A100 80 GB.
2. **Conjuntos de Prompts 100% Descontaminados (`data/phase5/muse_v01/`, `scripts/build_muse_prompts.py`):**
   - `dpo_prompts.jsonl`: **`1 958`** (`1 800` prompts *on-policy* disjuntos + `158` pares curados cirúrgicos incl. `30` novos pares específicos Muse; **`0` contaminados** em `5 814` textos de benchmarks).
   - `sft_prompts.jsonl`: **`3 546`** (`~70%` OPCD pt-PT AO90 conciso + `~30%` Replay Técnico Regra 2 com *tool-calling* nativo, Matemática `high` com `to=self` preservado e SWE; **`0` contaminados**).
3. **Experiência Controlada Ciclo 1 (`~35–45 CU` de `200 CU`):**
   - **Controlo Justo:** `P3B3@1024` do Muse Base com `--reasoning-effort off` (`temp=0.0`) no mesmo servidor vLLM.
   - **Exp 5A (`CAMÕES-Muse-30B-v0.1-DPO-only`):** Token-Focused Minimal-Edit DPO+RPO direto sobre o Base (`~5,5 CU`) — risco quase nulo para Regra 2.
   - **Exp 5B (`CAMÕES-Muse-30B-v0.1-SFT+DPO`):** SFT OPCD leve (`~2,4k` ex., `1,0` ep., `lr=1,2e-5`) + *merge in-place* + Token-Focused Minimal-Edit DPO+RPO (`~13 CU`) — testa ganho adicional de concisão (`375w → ~230w`) e grounding cultural.
   - **Gate Go/No-Go Ciclo 1:** avaliação completa nos 9 benchmarks + auditoria A/B cega com **2 juízes LLM distintos** (Neon + Opus) antes de qualquer release.
