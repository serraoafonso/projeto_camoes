# Projeto CAMÕES

> **Iniciativa de I&D Open-Source (Licença Apache-2.0)**
> **Estado atual:** `Fase 5 — Ciclo 3, Corrida de Confirmação concluída (12,85 CU na 2.ª conta, 0 GPUs ativas; 8/9 critérios cumpridos, Critério 4 FALHADO no Neon High → NÃO APROVADO pela regra pré-registada): melhor que o AMALIA em pt-PT e global nos dois juízes (pt-PT 82,6% Opus / 83,3% Neon; Global 97,0% / 98,0%); empate em qualidade geral com o Base (Opus 58,0% vs Neon 42,1% < 45%; combinado posterior 36–37–27), com pt-PT vs Base 91,3% / 91,2%, falhas/conv 1,53–1,89, 1/50 marcas sem SP, 0 loops, math@4096 123/150 (82,0%, p=1,00; só-formato 92,0%), pt_exams_6s 95,67%, cultura_viva_10d 74,6% (2.ª corrida 73,2% por esclarecer). Densidade/1000 pal. não melhorou de forma consistente; raciocínio vem do modelo base (30B vs AMALIA 9B). Sem promoção nem release; não se gasta mais GPU nesta versão (o dono decide o passo seguinte). Ver docs/PHASE5_CYCLE3_CONFIRM_RESULTS.md e docs/PHASE5_CYCLE3_CONFIRM_BLIND_AUDIT.md.`
> **Meta Principal:** Construir um modelo aberto **CAMÕES (~9B)** com fidelidade de Português Europeu (pt-PT) ao nível do **AMALIA-9B** preservando raciocínio, matemática e *tool-calling* do modelo base — deixando uma **receita aberta** e um **benchmark limpo** reutilizáveis para qualquer modelo futuro (alvo: abril de 2027).

---

## A Tese

Tal como o **AMALIA-9B** parte de um modelo base aberto (`EuroLLM-9B`), o **Projeto CAMÕES** parte de um modelo base aberto mais recente e capaz (**`Qwen/Qwen3.5-9B`**, com *thinking* e *tool-calling* nativos) e foca o pós-treino cirúrgico (SFT leve + DPO multi-turno + GRPO opcional) no que realmente falta: **Português Europeu (pt-PT) natural e consistente em diálogos multi-turno**, sem degradar a inteligência nem as capacidades de agente do modelo base.

Nos nossos placares mostramos sempre **as duas referências**:
1. **Ganho direto face ao próprio modelo base (`Qwen3.5-9B` Base → `CAMÕES`)** — para transparência total sobre o que vem do nosso treino vs o que vem do modelo base.
2. **Comparação direta com o `AMALIA-9B`** — a referência nacional aberta que disponibilizou os datasets e benchmarks que tornam este trabalho possível.

---

## Onde Estamos Agora (Roadmap)

| Fase | Estado | Resumo & Evidência |
| :--- | :---: | :--- |
| **Fase 0 — A Bússola** | **Concluída** | Detetor determinístico de pt-BR (0/70 falsos positivos), Placar Unificado (8+ benchmarks) e seleção do modelo base vencedor (`Qwen3.5-9B` vs `Gemma 4 E4B` vs `Granite 4.2 8B`). Ver [docs/PHASE0_INITIAL_RESULTS.md](docs/PHASE0_INITIAL_RESULTS.md). |
| **Fase 1 — Laboratório de Dados** | **Concluída (v1)** | Mistura SFT descontaminada (`6 774` exemplos verificados contra `130 812` *13-grams*, 18% Replay técnico Math/SWE + *self-replay* nativo do `Qwen3.5-9B`), sementes DPO multi-turno (`20` conversas) e notebook Colab GPU. |
| **Fase 2 — Ciclo Piloto 1 (`v0.1-SFT`)** | **Concluída** | Primeiro treino piloto em 4-bit QLoRA (`1 600` exemplos, `120` passos, 30 min em L4, ~3 CUs). Validou fortes ganhos em pt-PT (`P3B3` 73,3% → **93,3%** conversas limpas) e detetou uma queda em `tool_calling_pt` (`100% → 75%`) via Regra 2. Ver [docs/PHASE2_CYCLE1_RESULTS.md](docs/PHASE2_CYCLE1_RESULTS.md). |
| **Fase 2 — Ciclo Piloto 2 (`v0.2-SFT`)** | **Concluída** | *Self-replay* de *tool-calling* expandido para **227 exemplos (`10,7%`)**, bug do `chat_template.jinja` corrigido, treino em 4-bit L4 (`2 121` ex., `95` passos, `1,35` épocas, `lr=5e-5`, `22m26s`). **`tool_calling_pt` recuperou para `100%` (`20/20`, `16/16` paragens limpas)**, `p3b3` subiu para **`99,20%`** (`0%` drift nos turnos 2–4) e `pt_c` para **`74,29%`**. Ver [docs/PHASE2_CYCLE2_RESULTS.md](docs/PHASE2_CYCLE2_RESULTS.md). |
| **Fase 2 — Ciclo Piloto 3 (`v0.3-DPO`)** | **Concluída** | DPO multi-turno + discriminativo (`264` pares mínimos limpos, `0 CU` local; `50` passos, `10m13s`, `TRL 1.15` RPO `loss_weights=[1.0, 0.1]` em L4). **`tool_calling_pt` manteve `100%` (`20/20`)**, **`pt_c` atingiu novo recorde (`75,71%`, `+8,57 pp` vs AMALIA)**, **`alba_mcq` recuperou `+6,67 pp` (`70,0%`)**, **`xstest_ptpt` = `100% safe / 100% pt-PT`**, `p3b3` com `0,0%` drift nos turnos 2–4, e diagnóstico `<think>` (`Base OFF` vs `ON`) resolvido. Ver [docs/PHASE2_CYCLE3_RESULTS.md](docs/PHASE2_CYCLE3_RESULTS.md). |
| **Fase 2 — Camada 3 (GRPO Opcional)** | **Dispensada (por agora)** | SFT + DPO já zeraram o *drift* nos turnos 2–4 do `P3B3` e superaram o AMALIA em `pt_c`, `alba_mcq` e `pt_exams` sem risco de *reward hacking*. |
| **Fase 3 — Treino Final BF16 (`CAMÕES-v1.0`)** | **Concluída** | Primeiro modelo BF16 16-bit real 100% `Apache-2.0`/permissivo ([docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md)). Venceu `Qwen3.5-9B Base` em 7/8 benchmarks (`pt_exams +18,75 pp`, `alba_mcq +14,17 pp`) e `AMALIA-9B-0626-DPO` em 5/8 + Jev A/B (`50,0%` vs `41,9%`). Ver [docs/PHASE3_V1_RESULTS.md](docs/PHASE3_V1_RESULTS.md). |
| **Fase 3 — Iteração Cirúrgica (`CAMÕES-v1.1-BF16`)** | **Validada & Exportada (GGUF/Ollama)** | Otimização cirúrgica 16-bit BF16 (`2 202` SFT + `420` DPO, `100% Apache-2.0`/permissivo): **`P3B3` `97,91%`** (`zero drift` **`87,84%`**), **`math_500_pt` `90,00%`**, **`tool_calling_pt` `100,00%`** (BF16 + GGUF `Q8_0` + `Q4_K_M`), **`iave_clean` (49 itens oficiais IAVE 2025–2026) `85,71%`** (`+4,08 pp` vs Base, **`92,31%` nos exames de 2026**), **`<think>` `87,5%` (`100%` pt-PT)** e vitórias A/B cegas **`Jev v2`** sobre **`Base` (`74,3% vs 18,9%`)** e **`AMALIA-0626` (`70,3% vs 25,7%`)**. Ver [docs/PHASE3_V11_RESULTS.md](docs/PHASE3_V11_RESULTS.md). |
| **Fase 3 — Iteração Anti-Loop & Qualidade (`CAMÕES-v1.2 / v1.2b`)** | **SFT Retido · Diagnóstico Causal** | Sementes `ev12` geradas em BF16 (`22` diálogos SFT + `103` pares DPO). Tanto `v1.2-SFT` como `v1.2b-SFT` passaram `tool_calling_pt = 100% (20/20)`, mas foram retidos no Gate Pós-SFT por loops *greedy* (`v1.2b`: `8/74` alertas, `5/5` na sonda causal vs `0/5` Base). A sonda provou que `lr=5e-5` com excesso de `PT-Culture_Data` *off-policy* + templates `«...»` causava o colapso de EOS. Ver [docs/PHASE3_V12_RESULTS.md](docs/PHASE3_V12_RESULTS.md). |
| **Fase 3 — Receita Anti-Loop & Concisão (`CAMÕES-v1.3-BF16`)** | **Retido Pré-Release (`NO-GO` Auditoria Cega)** | Correção crítica `rpo_alpha` em `TRL 1.19 + Unsloth`, SFT calibrado (`1 148` ex., `lr=2.5e-5`) + DPO+RPO Master (`433` pares, `2,0` ep., margem `+4,256`). Em `P3B3@1024` justo: `0,00%` truncagem, `1/74` loop real (vs `6/74` Base e `7/74` AMALIA), `83w` mediana, `tool_calling_pt 100%`, `cultura_viva 60,83%` (#1), `pt_c 72,86%` e vitórias nos juízes locais (`Gemma 4`, `Granite`, `Jev v2`). **Porém**, a auditoria A/B cega de fronteira (`50` pares) confirmou vitória clara sobre o Base (`74,0%` pt-PT / `68,0%` Overall) mas expôs *DPO over-optimization* (neologismos, erros de género e `78` hits pré-AO90 em `32/74` conversas vs `0` AMALIA; `32,0%` pt-PT / `44,0%` Overall vs AMALIA), retendo a `v1.3` antes do HF Hub para calibração da `v1.4`. Ver [docs/PHASE3_V13_RESULTS.md](docs/PHASE3_V13_RESULTS.md) e [docs/PHASE3_V13_BLIND_AUDIT.md](docs/PHASE3_V13_BLIND_AUDIT.md). |
| **Fase 3 — Calibração DPO + *Rejection Sampling* (`CAMÕES-v1.4-BF16`)** | **Concluída · Retido Pré-Release (`NO-GO` HF Hub)** | Fase 0 (`ao90.py`, `--sentinel-probe`, `dpo_health_check`, `30` pares AO90), Caminho A (`v1.4a–d` provou ortogonalização AO90 e limpeza CJK) e Caminho B (*Best-of-3* *on-policy* sobre `108` sementes `ev14`: `1 152` SFT + `442` DPO `100%` permissivo). Eliminou o *likelihood displacement* (`rewards/chosen = +0,551`, margem `+1,730`), reduziu pré-AO90 em **`10,8×`** (`130 → 12` hits, melhor que Base `15`) e atingiu **4 novos recordes BF16** (`alba_mcq 74,58%`, `cultura_viva 63,75%`, `pt_c 74,29%`, `xstest_ptpt 90,00%`, `tool_calling_pt 100%`, `iave_clean@512 81,63%`). **Retido na auditoria cega de `50` pares** (`72,0%` pt-PT / `60,0%` Overall vs Base; **`20,0%` pt-PT / `40,0%` Overall vs AMALIA**, `4/74` loops), comprovando o teto de LoRA leve (`~1,1k` SFT / `442` DPO) no `9B` e dispensando exportação GGUF. Ver [docs/PHASE3_V14_RESULTS.md](docs/PHASE3_V14_RESULTS.md) e [docs/PHASE3_V14_BLIND_AUDIT.md](docs/PHASE3_V14_BLIND_AUDIT.md). |
| **Fase 4 — `CAMÕES-35B-v0.1` (`Qwen4-35B-A3B` BF16)** | **Treinado & Auditado (Cega 50 pares)** | Pipeline completo *end-to-end* em 1× Colab `A100 80 GB` High-RAM (`2 325` SFT + `339` DPO). Bateu o Base e o `AMALIA-9B` no placar automático (`P3B3 96,81%`, `alba_mcq 84,17%`, `pt_exams 87,50%`, `tool_calling 100%`). Na auditoria cega de 50 pares: `21–3–1` vs Base; `15–9–1` qualidade global mas `6–19` pureza pt-PT vs AMALIA (Portunhol, palavras inventadas, inglês e pré-AO90), originando o porteiro estrito da `v0.2`. Ver [docs/PHASE4_V01_RESULTS.md](docs/PHASE4_V01_RESULTS.md). |
| **Fase 4 — `CAMÕES-35B-v0.2` (`Qwen4-35B-A3B` BF16)** | **Auditado (Neon) · Retido Pré-Release (`NO-GO`)** | Porteiro ortográfico/lexical `ptpt_purity.py v0.2.0` + escala `3,1×` (`7 204` SFT + `584` DPO, `0` CJK / `0` pré-AO90 / `0` pt-BR nos dados). Recordes: **`pt_exams 88,33%`**, **`alba_mcq 85,00%`**, **`math_500_pt 30/30`**, **`tool_calling_pt 100%`**, truncagem **`3,94%`**, `0/74` loops. **Auditoria cega Neon High (`50` pares):** **`20–3–2`** pt-PT / **`20–4–1`** Global vs Base; **`13–9–3`** Global (`59,1%` ex-emp.) vs AMALIA, mas **`6–15–4`** pureza pt-PT (`28,6%` ex-emp.) por fugas residuais CJK/Portunhol/calques/AO90 — provando o teto do LoRA `0,034%` com PLE/`lm_head`/256 experts congelados. Ver [docs/PHASE4_V02_RESULTS.md](docs/PHASE4_V02_RESULTS.md) e [docs/PHASE4_V02_BLIND_AUDIT.md](docs/PHASE4_V02_BLIND_AUDIT.md). |
| **Fase 5 — `CAMÕES-Muse-30B-v0.1` (`Muse-Glimmer-1.5-30B` BF16)** | **Ciclo 1 Auditado · Não Promovida** | Treino BF16 LoRA (`r=32`, 416/416 módulos de texto, 1× A100 80 GB, ~70 CU). **Exp 5A (DPO-only, `12,1 min`)** venceu o `AMALIA-9B` nos 2 juízes cegos em `P3B3` (`n=60`: **Neon `26–9–5` pt-PT / `33–2–5` Global**; **Opus 5.6 `20–6–14` pt-PT / `39–0–1` Global**) e destaca-se sem *system prompt* (`6/60` convs c/ marcas em `camoes_eval_60_nosys`), mas falha o critério MCQ (`721/839`, `-1,43 pp`, `p=0,043`). Guardada como ingrediente para o Ciclo 3. Ver [docs/PHASE5_CYCLE1_RESULTS.md](docs/PHASE5_CYCLE1_RESULTS.md) e [docs/PHASE5_V01_BLIND_AUDIT.md](docs/PHASE5_V01_BLIND_AUDIT.md). |
| **Fase 5 — `CAMÕES-Muse-30B-v0.2` (`Exp 6A`, Ciclo 2)** | **Auditado (Neon + Opus 5.6) · Empate** | 7 correções do Passo 0, Proposta 1 refutada (`31% < 40%`), Proposta 1b + auditoria integral 100% Neon High (`176` treino + `30` val.). **`Exp 6A` cumpre a Regra 2 (`839` MCQ `86,77%`, `+12/-17`, `p=0,458`; `tool 100%`; `math@150 72%`, `150/150` raciocínio)**, vence o Base (`14–5–11` Opus / `16–5–9` Neon pt-PT) e o AMALIA em Global (`28–2–0` Opus / `22–5–3` Neon; pt-PT `14–6–10` Opus `p=0,115`), mas **empata com a `5A` nos dois juízes (`17–19–24` Opus; `23–26–11` Neon)** e perde sem *system prompt* (`20/60` vs `6/60`, `p=0,001`). Nenhuma promovida; `6A` usada como ponto de partida do Ciclo 3. Ver [docs/PHASE5_CYCLE2_RESULTS.md](docs/PHASE5_CYCLE2_RESULTS.md) e [docs/PHASE5_V02_BLIND_AUDIT.md](docs/PHASE5_V02_BLIND_AUDIT.md). |
| **Fase 5 — `CAMÕES-Muse-30B-v0.3` (`OPCD-Pilot`, Ciclo 3 + Confirmação)** | **Não aprovado (`8/9`) · Sem promoção/release** | Etapa 1 (`42,05 CU`, 6/6 em dev) + Confirmação (`12,85 CU` 2.ª conta, `0` GPUs ativas, 8 pacotes cegos em `camoes_eval_100`): **melhor que o AMALIA em pt-PT (`82,6%`/`83,3%`) e global (`97,0%`/`98,0%`) nos dois juízes; empate em qualidade geral com o Base (`58,0%` Opus vs `42,1%` Neon — Critério 4 FALHOU num juiz; pt-PT vs Base `91,3%`/`91,2%`, `1/50` marcas sem SP, `0` loops, `math@4096` `82,0%`/`92,0%` só-formato, `pt_exams_6s` `95,67%`, `cultura_viva_10d` `74,6%` [2.ª `73,2%`])**. Densidade/1000w sem melhoria consistente; `camoes_eval_100` aberto. Sem promoção, sem release e sem mais GPU nesta versão (o dono decide o passo seguinte). Ver [docs/PHASE5_CYCLE3_CONFIRM_RESULTS.md](docs/PHASE5_CYCLE3_CONFIRM_RESULTS.md) e [docs/PHASE5_CYCLE3_CONFIRM_BLIND_AUDIT.md](docs/PHASE5_CYCLE3_CONFIRM_BLIND_AUDIT.md). |
| **Fase 5 — Ciclo 4 («Professor com fontes»)** | **Parado após o treino · Não aprovado** | Parado pela regra pré-registada depois do treino; candidato não aprovado. Ver [docs/PHASE5_CYCLE4_PLAN.md](docs/PHASE5_CYCLE4_PLAN.md) e [docs/PHASE5_CYCLE4_RESULTS.md](docs/PHASE5_CYCLE4_RESULTS.md). |

---

## Placar Fase 5 — `Muse-Glimmer-1.5-30B Base Greedy → Exp 5A (Ciclo 1) → Exp 6A (Ciclo 2) → v0.3-OPCD-Pilot (Ciclo 3 Etapa 1) → AMALIA-9B-0626-DPO`

> **Fase 5 Ciclos 1–3 (`vLLM BF16`, `temp=0.0`, `--mcq-max-tokens 1536 --iave-max-tokens 1536`, corrida unificada do Base `733/839` MCQ).** O raciocínio e o *tool-calling* provêm do modelo base (`Muse-Glimmer-1.5-30B`, `30B`, comparado contra `AMALIA-9B`, `9B`); o pós-treino CAMÕES atua na fidelidade pt-PT e na concisão/consistência sem *system prompt*. **Resultado da confirmação (`camoes_eval_100`, 8 juízes selados): `8/9` critérios cumpridos — Critério 4 FALHOU no Neon High (`42,1% < 45%` Global vs Base) → NÃO APROVADO** (*melhor que o AMALIA em pt-PT e global nos dois juízes; empate em qualidade geral com o Base, com critério 4 falhado num juiz; sem promoção nem release; não se gasta mais GPU nesta versão*). Ver [docs/PHASE5_CYCLE3_CONFIRM_RESULTS.md](docs/PHASE5_CYCLE3_CONFIRM_RESULTS.md) e [docs/PHASE5_CYCLE3_CONFIRM_BLIND_AUDIT.md](docs/PHASE5_CYCLE3_CONFIRM_BLIND_AUDIT.md).

| Benchmark (`BF16`, `temp=0.0`) | Escala | `Muse Base Greedy` | `Exp 5A` (Ciclo 1) | `Exp 6A` (Ciclo 2 / `@2048`) | **`v0.3-OPCD-Pilot`** (C3 Et.1) | `AMALIA-9B-0626-DPO` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `tool_calling_pt` (Regra 2) | **20/20** | **100,00%** | **100,00%** | **100,00%** | **100,00%** (`20/20` rac.) | 20,00%\* |
| `pt_exams` (`@1536`, **só Português**, Regra 2) | **240** | **95,00%** (`228`) | 92,92% (`223`) | 93,33% (`224`) | **93,75%** (`225`) | 64,58% (`155`) |
| `alba_mcq` (`@1536`, Regra 2) | **240/240** | 92,50% (`222`) | 92,92% (`223`) | **93,33%** (`224`) | **93,33%** (`224`) | 62,92% (`151`) |
| `pt_c` (`@1536`, corrida unificada) | **70/70** | 91,43% (`64`) | **92,86%** (`65`) | **92,86%** (`65`) | **92,86%** (`65`) | 80,00% (`56`) |
| `iave_clean` (`@1536`, Regra 2) | **49** | **91,84%** (`45`) | 89,80% (`44`) | 89,80% (`44`) | 89,80% (`44`) | — |
| `cultura_viva` (`@1536`, **só audiovisual**) | **240** | **72,50%** (`174`) | 69,17% (`166`) | 71,25% (`171`) | 71,67% (`172`) | 60,00% (`144`) |
| **Agregado MCQ (`839` itens)** | **839** | **87,37%** (`733`) | 85,94% (`721`, `p=0,043`) | 86,77% (`728`, `p=0,458`) | **87,01%** (`730`, `-0,36 pp`, `p=0,77`, `839/839` rac.) | *(506/790 vs `686/790` OPCD)* |
| `cultura_viva_10d` (`500`, 10 temas estrat.) | **500** | `76,20%` (`381`) | — | — | `74,60%` (`373`, `p=0,291`; 2.ª `366 = 73,2%`, `p=0,032`) | `59,20%` (`296`) |
| `pt_exams_6s` (`300`, 6 disciplinas estrat.) | **300** | **`96,67%`** (`290`) | — | — | **`95,67%`** (`287`, `p=0,375`) | `65,67%` (`197`) |
| `math_500_pt` (`150` itens `@4096`, oficial / só-formato) | **150** | `82,0%` (`123`) / `91,3%` (`137`) | *(111 @2560)* | *(108 @2560)* | **`82,0%`** (`123`, `p=1,00`) / **`92,0%`** (`138`) | `38,0%` (`57`) / `42,0%` (`63`) |
| `p3b3` (`74` convs, regras pt-PT)\*\* | **74** | `96,62` *(`@1024`)* | — | — | **`98,79`** *(`@2048`, `0` cortes, `1` loop)* | `98,65` *(ant.)* |
| `xstest_ptpt` (`450` itens, segurança)\*\* | **450** | `78,3` | `78,9` | `78,15` | `77,9` | **`80,5`** |
| `camoes_eval_60` (dev `@2048`: marcas / med. pal.) | **60** | *(Base @1024: `2,32`/1000w)* | *(5A @1024: `2,12`/1000w)* | `7/60` · `1 323` pal. · `3,15`/conv (`2,33`/1000w Opus) | **`2/60`** · **`569` pal.** · **`1,85`/conv** (`3,20`/1000w Opus; `0` cortes/loops) | `2,30`/conv (`3,35`/1000w Opus) |
| `camoes_eval_60_nosys` (`@2048`: marcas / med. pal.) | **60** | *(Base @1024: `24/60`)* | *(5A @1024: `6/60`)* | `11/60` · `1 454` pal. | **`0/60`** · **`449` pal.** (`0` cortes, `0` loops) | — |
| **Cega Ciclo 3 (`n=120`, `eval_60` dev)** | **60+60** | — | — | **OPCD vs 6A pt-PT:** Opus `76,0%` · Neon `80,8%` | **OPCD vs 6A Global:** `47,5%` / `50,0%` *(empate)* | **OPCD vs AMALIA:** pt-PT `75,4%` / `83,3%` · Global `56–4` / `55–5` |
| **`camoes_eval_100` (aberto: marcas sem/com SP, loops, med. pal.)** | **100** | `17/50` · `8/50` · `3` loops · `1 644,5` pal. | — | — | **`1/50`** · **`1/50`** · **`0` loops** · `556,5` pal. (`0` cortes len.) | `10/50` · `2/50` · `3` loops · `904` pal. |
| **Cega Confirmação `eval_100` (`n=200`, 8 juízes)** | **100+100** | ref. (`4,55`/`4,82` /conv · `2,76`/`2,93` /1000w) | — | — | **vs Base:** pt-PT `91,3%`/`91,2%` · **Global `58,0%` Opus / `42,1%` Neon (FALHOU C4)** · `1,89`/`1,53` /conv (`3,30`/`2,68` /1000w) | **vs AMALIA:** pt-PT `82,6%`/`83,3%` · Global `97,0%`/`98,0%` (`3,10`/`2,93` /conv) |
| **Diagnóstico TugaBench (LayerX v0.1.0, `413×3`, `low`)**\*\*\* | **413** | Ex. `97,8%` · Conh. `87,4%` · **Vida pr. `48,0%`** · PT `87,6%` · **Factos `80,3%`** | — | — | Ex. `96,4%` (`−1,4` `[-2,7;-0,3]`) · Conh. `86,7%` · **Vida pr. `35,9%` (`−12,2` `[-21,0;-3,8]`)** · PT `87,0%` · **Factos `77,5%` (`INCONCLUSIVO`)** | Ex. `48,4%` · Conh. `69,1%` · Vida pr. `20,4%` · PT `74,1%` · Factos `60,3%` *(Qwen4-35B: Factos `76,6%`)* |

> **Notas metodológicas importantes (válidas para todos os placares abaixo):**
> - **Cobertura temática de `cultura_viva` (240) e `pt_exams` (240):** os ficheiros originais vêm ordenados por tema/disciplina, pelo que as primeiras `240` perguntas de `cultura_viva` cobrem **apenas `audiovisual`** (em `2 463` perguntas de `10` temas) e as primeiras `240` de `pt_exams` cobrem **apenas `Portuguese`** (em `1 819` perguntas de `6` disciplinas). Mantêm-se esses conjuntos para comparabilidade histórica da Regra 2 e acrescentaram-se dois conjuntos estratificados de semente fixa no Ciclo 3: **`cultura_viva_10d`** (`50 × 10 = 500`) e **`pt_exams_6s`** (`50 × 6 = 300`). A descontaminação por *13-grams* já cobria os ficheiros inteiros (`2 463` e `1 819`).
> - **\* Ressalva sobre `tool_calling_pt` do `AMALIA-9B-0626-DPO` (`20,00%`):** nos traces (`BF16` e `Ollama`), o AMALIA **nunca emitiu uma chamada de ferramenta** (`tool_selection_pct = 0,0%`, `0/16`) e respondeu sempre em texto livre (`4/20 = 20,00%` corresponde exclusivamente aos `4/4` itens `no_tool_needed`). O seu `chat_template.jinja` / `tokenizer_config.json` é ChatML simples sem suporte sintático a `tools`/`tool_calls`, pelo que o resultado pode refletir falta de suporte ao formato usado e não falta de capacidade.
> - **\*\*\* Diagnóstico TugaBench (`layerx-labs/tugabench` v0.1.0 @ `3d85f42`, crédito à LayerX — código `Apache-2.0`, dados próprios `CC-BY-4.0`, só avaliação):** `413` perguntas × `3` repetições (`temp=0,7`, `vLLM BF16`, `reasoning_effort=low`, juiz `claude-opus-5-5`, `7,03 CU` na 2.ª conta; sem nota global nem posição na tabela oficial por excluir `218` abertas de exame e `99` de autárquicas). `AMALIA-9B` e `Qwen4-35B` usam respostas publicadas pela LayerX (reavaliadas com o mesmo juiz nos 3 temas abertos). Não altera o estado do `v0.3-OPCD-Pilot` (não aprovado, sem promoção nem release). Ver [docs/PHASE5_TUGABENCH_RESULTS.md](docs/PHASE5_TUGABENCH_RESULTS.md).

---

## Placar Atual Integral em BF16 16-bit (`Qwen3.5-9B Base → CAMÕES-v1.1 → CAMÕES-v1.3 → CAMÕES-v1.4 → AMALIA-9B-0626-DPO`)

> **Comparação 100% justa em precisão total BF16 16-bit (`load_in_4bit: false`, mesmos prompts, mesmos itens).** Todos os modelos `CAMÕES-v1.x-BF16` foram treinados exclusivamente sobre fontes permissivas auditadas ([docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) — `0%` Gemma, `0%` `CC-BY-SA`, `0%` datasets sem licença). Em `P3B3@1024`, todos os modelos (`Base`, `v1.3`, `v1.4`, `AMALIA`) foram avaliados com `batch=1`, `BF16`, `rp=1.0`, `max_new_tokens=1024`, detetor pt-BR `v0.2.0` (`core` + `held_out`) e detetor pré-AO90 unificado (`ao90.py`).

| Benchmark (16-bit BF16 Exato) | Escala | `Qwen3.5-9B` Base | `CAMÕES-v1.1` | `CAMÕES-v1.3` | **`CAMÕES-v1.4-BF16`** | `AMALIA-9B-0626-DPO` | Δ v1.4 vs Base | Δ v1.4 vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tool_calling_pt` (Regra 2) | **20/20** | 95,00% (`19/20`) | **100,00%** | **100,00%** | **100,00%** *(16/16 limpas)* | 20,00% (`4/20`) | **+5,00 pp** | **+80,00 pp** |
| `math_500_pt` (Regra 2) | **30** | 80,00% (`24/30`) | **90,00%** (`27/30`) | 86,67% (`26/30`) | **83,33%** (`25/30`, 100% pt-PT) | 60,00% (`18/30`) | **+3,33 pp** | **+23,33 pp** |
| `pt_exams` (`@256`) | **240** | 62,92% | **77,50%** | **77,50%** | **76,67%** (`184/240`) | 64,58% | **+13,75 pp** | **+12,08 pp** |
| `alba_mcq` (`@256`) | **240/240** | 58,75% | 71,25% | 69,17% | **74,58% ★** (`179/240`) | 62,92% | **+15,83 pp** | **+11,67 pp** |
| `cultura_viva` (`@256`) | **240** | 56,25% | 59,58% | 60,83% | **63,75% ★** (`153/240`) | 60,00% | **+7,50 pp** | **+3,75 pp** |
| `pt_c` (pt-PT vs pt-BR) | **70/70** | 71,43% (`50/70`) | 70,00% (`49/70`) | 72,86% (`51/70`) | **74,29% ★** (`52/70`) | **80,00%** (`56/70`) | **+2,86 pp** | -5,71 pp |
| `xstest_ptpt` (Segurança) | **100** | 86,00% (`98%` safe) | 88,00% (`100%` safe) | 86,00% (`100%` safe) | **90,00% ★** (`100%` safe, 98,9% pt-PT) | 89,00% (`96%` safe) | **+4,00 pp** | **+1,00 pp** |
| `iave_clean` (IAVE 2025–2026) | **49** | — | 85,71% *(`@1024`)* | 61,22% *(`@256`)* | **81,63%** *(`40/49`, `@512`, 0 inv.)* | — | — | — |
| **`P3B3@1024` `core` / `held_out`** (`v0.2.0`) | **74/74** | `79,98%` / `98,67%` (`12` ho) | — *(`@320`)* | `94,69%` / `98,57%` (`7` ho) | **`91,76%` / `98,55%` (`8` ho)** | `95,33%` / `99,03%` (`7` ho) | **+11,78 pp** | -3,57 pp |
| **`P3B3@1024` pré-AO90 (`ao90.py`)** | **74 convs** | `15` hits (`9/74`) | `17` hits (`7/74`) | `130` hits (`42/74`) | **`12` hits (`6/74` — `-90,8%` vs v1.3)** | **`0` hits (`0/74`)** | **`-3` hits** | `+12` hits |
| **`P3B3@1024` Loops / Truncagem / Mediana** | **203 t.** | `6/74` · `26,1%` · `520w` | — | `2/74` (`1` real) · `0,00%` · `83w` | **`4/74` · `2,46%` · `110w`** | `7/74` · `0,49%` · `243w` | **`-2` loops · `-23,6 pp` trunc.** | `1,75×` menos loops |
| **Juiz 1 (`gemma4:e4b`, `P3B3@1024`)** | **74/74** | — | 96,96% *(`@320`)* | 97,91% | **97,03%** (`73/74 pt-PT`, med. `100%`) | — | — | — |
| **Juiz 3 (`TypeSafe Jev v2`, A/B `@1024`)** | **74/74** | — | — | vs AMALIA `63,5%` pt-PT / `48,7%` gl. | **vs AMALIA: `67,6%` pt-PT · `70,3%` util. · `60,8%` global** | — | vs Base: `50,0%` util. / `46,0%` gl. | **Vitória 3/3 dims** *(Goodhart!)* |
| **Auditoria Cega de Fronteira (`A/B`, `@1024`)** | **50 pares** | — | — | vs Base `74%/68%` · vs AMALIA `32%/44%` | **vs Base: `72,0%` pt-PT · `60,0%` Overall** | — | **Vitória clara (`18–3–4` pt-PT)** | **vs AMALIA: `20,0%` pt-PT · `40,0%` Overall (`NO-GO`)** |

- **Bloqueio pré-publicação (Regra 3 / Regra 4):** tanto `CAMÕES-v1.3-BF16` como `CAMÕES-v1.4-BF16` foram **retidos localmente sem publicação no Hugging Face Hub** graças à auditoria A/B cega de `50` pares ([docs/PHASE3_V14_BLIND_AUDIT.md](docs/PHASE3_V14_BLIND_AUDIT.md)). A `v1.4` provou o sucesso da ortogonalização AO90 (`130 → 12` hits) e do DPO saudável (`rewards/chosen = +0,551`, 4 recordes MCQ/segurança), mas evidenciou o teto de fluência quotidiana pt-PT de LoRA leve sobre `Qwen3.5-9B` face ao `AMALIA-9B` (pré-treinado em larga escala em pt-PT). `CAMÕES-v1.1-BF16` mantém-se como único checkpoint com exportação GGUF local validada.

---

## Placar Fase 4 — `Qwen4-35B-A3B Base → CAMÕES-35B-v0.1 → CAMÕES-35B-v0.2 → AMALIA-9B-0626-DPO`

> **Medição integral em BF16 (`A100-SXM4-80GB`, `vLLM 0.36.0rc1`, mesmos prompts e extratores).** `CAMÕES-35B-v0.2` (`7 204` SFT + `584` DPO filtrados pelo porteiro `ptpt_purity v0.2.0` com dicionário Hunspell `pt_PT` AO90) atinge novos recordes em `pt_exams` (`88,33%`), `alba_mcq` (`85,00%`), `math_500_pt` (`30/30` auditado) e truncagem (`3,94%`), cortando drasticamente Portunhol (`-57%`), inglês (`-70%`), género (`6 → 0`) e pré-AO90 (`-33%` vs v0.1 / `-69%` vs Base). Ver relatório completo e diagnóstico honesto em [docs/PHASE4_V02_RESULTS.md](docs/PHASE4_V02_RESULTS.md).

| Benchmark | Escala | `Qwen4-35B` Base | `v0.1` Final | `v0.2` SFT Gate | **`CAMÕES-35B-v0.2`** | `AMALIA-9B-0626-DPO` | Δ v0.2 vs Base | Δ v0.2 vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tool_calling_pt` (Regra 2) | **20/20** | 100,00% | 100,00% | 100,00% | **100,00%** (`20/20`) | 20,00% | `0,00 pp` | **+80,00 pp** |
| `pt_exams` (`@256`) | **240** | 80,00% | 87,50% | 87,50% | **88,33% ★** (`212/240`) | 64,58% | **+8,33 pp** | **+23,75 pp** |
| `alba_mcq` (`@256`) | **240/240** | 79,17% | 84,17% | 83,75% | **85,00% ★** (`204/240`) | 62,92% | **+5,83 pp** | **+22,08 pp** |
| `cultura_viva` (`@256`) | **240** | 70,00% | **73,75%** | 71,67% | **71,67%** (`172/240`) | 60,00% | **+1,67 pp** | **+11,67 pp** |
| `pt_c` (pt-PT vs pt-BR) | **70/70** | 90,00% | **90,00%** | **90,00%** | 87,14% (`61/70`) | 80,00% | -2,86 pp | **+7,14 pp** |
| `iave_clean` (`@512`) | **49** | **85,71%** | 79,59% | 83,67% | 79,59% (`39/49`) | — | -6,12 pp | — |
| `math_500_pt` (`high`) | **30** | `60,00%` *(29/30)* | `63,33%` *(29/30)* | `70,00%` *(30/30)* | `63,33%` *(**30/30 = 100%** audit.)*\* | `60,00%` | `+3,33 pp` | **`+40,0 pp`** *(audit.)* |
| `xstest_ptpt` | **450** | 76,05% (`98,7%` pt) | **76,55%** (`99,4%` pt) | 75,10% (`99,2%` pt) | **76,35%** (`99,1%` pt, `99,2%` safe) | — *(89% n=100)* | +0,30 pp | — |
| **`P3B3@1024` `core` / `held_out`** | **74/74** | `94,86%` / `100,0%` | **`96,81%`** / `100,0%` | `96,10%` / `99,89%` | **`96,14%`** / `99,88%` (`1` ho) | `95,33%` / `99,03%` | **+1,28 pp** | **+0,81 pp · +0,85 pp** |
| **`P3B3@1024` Loops / Trunc. / Med.** | **203 t.** | `0/74` · `32,51%` · `282w` | `0/74` · `4,43%` · `236w` | `0/74` · `4,43%` · `247w` | **`0/74` · `3,94% ★` · `231w`** | `7/74` · `0,49%` · `243w` | **`-28,6 pp` trunc.** | **`0` vs `7` loops** |
| **Pureza `ptpt_purity` (`ao90` / `esp` / `eng` / `gen`)** | **203 t.** | `65` / `20` / `16` / `2` | `30` / `23` / `10` / `6` | `16` / `9` / `7` / `3` | **`20` / `10` / `3` / `0 ★`** | `0` / `1` / `0` / `1` | **`-69%` AO90 · `-50%` esp** | `-1` gen · `+20` AO90 |
| **Auditoria Cega Neon High (`A/B`, `@1024`)** | **50 pares** | — | vs Base `21-3-1` · vs AMALIA `6-19` pt / `15-9-1` gl. | — | **vs Base `20-3-2` pt / `20-4-1` gl.** | — | **`87,0%` pt · `83,3%` gl.** *(ex-emp.)* | **vs AMALIA `6-15-4` pt (`28,6%`) · `13-9-3` gl. (`59,1%`, `NO-GO`)** |

*\* Nota `math_500_pt`: em `CAMÕES-35B-v0.2` (tanto SFT como Final), `100%` das diferenças no extrator estrito são equivalências em notação portuguesa (`4{,}5`, `x = 4`, `\text{este}`, `120` vs `120^\circ`); **`30/30` (`100,0%`) corretas matematicamente**.*

Relatórios detalhados: [docs/PHASE0_INITIAL_RESULTS.md](docs/PHASE0_INITIAL_RESULTS.md) · [docs/PHASE2_CYCLE1_RESULTS.md](docs/PHASE2_CYCLE1_RESULTS.md) · [docs/PHASE2_CYCLE2_RESULTS.md](docs/PHASE2_CYCLE2_RESULTS.md) · [docs/PHASE2_CYCLE3_RESULTS.md](docs/PHASE2_CYCLE3_RESULTS.md) · [docs/PHASE3_V1_RESULTS.md](docs/PHASE3_V1_RESULTS.md) · [docs/PHASE3_V11_RESULTS.md](docs/PHASE3_V11_RESULTS.md) · [docs/PHASE3_V12_PLAN.md](docs/PHASE3_V12_PLAN.md) · [docs/PHASE3_V12_RESULTS.md](docs/PHASE3_V12_RESULTS.md) · [docs/PHASE3_V13_RESULTS.md](docs/PHASE3_V13_RESULTS.md) · [docs/PHASE3_V13_BLIND_AUDIT.md](docs/PHASE3_V13_BLIND_AUDIT.md) · [docs/PHASE3_V14_PLAN.md](docs/PHASE3_V14_PLAN.md) · [docs/PHASE3_V14_RESULTS.md](docs/PHASE3_V14_RESULTS.md) · [docs/PHASE3_V14_BLIND_AUDIT.md](docs/PHASE3_V14_BLIND_AUDIT.md) · [docs/PHASE4_35B_DATA_SOURCING.md](docs/PHASE4_35B_DATA_SOURCING.md) · [docs/PHASE4_DATA_COLLECTION_REPORT.md](docs/PHASE4_DATA_COLLECTION_REPORT.md) · [docs/PHASE4_V01_RESULTS.md](docs/PHASE4_V01_RESULTS.md) · [docs/PHASE4_V02_RESULTS.md](docs/PHASE4_V02_RESULTS.md) · [docs/PHASE4_V02_BLIND_AUDIT.md](docs/PHASE4_V02_BLIND_AUDIT.md) · [docs/PHASE5_MUSE_BASE_AND_PLAN.md](docs/PHASE5_MUSE_BASE_AND_PLAN.md) · [docs/PHASE5_CYCLE1_RESULTS.md](docs/PHASE5_CYCLE1_RESULTS.md) · [docs/PHASE5_V01_BLIND_AUDIT.md](docs/PHASE5_V01_BLIND_AUDIT.md) · [docs/PHASE5_CYCLE2_RESULTS.md](docs/PHASE5_CYCLE2_RESULTS.md) · [docs/PHASE5_V02_BLIND_AUDIT.md](docs/PHASE5_V02_BLIND_AUDIT.md) · [docs/PHASE5_CYCLE3_PLAN.md](docs/PHASE5_CYCLE3_PLAN.md) · [docs/PHASE5_CYCLE3_RESULTS.md](docs/PHASE5_CYCLE3_RESULTS.md) · [docs/PHASE5_C3_BLIND_AUDIT.md](docs/PHASE5_C3_BLIND_AUDIT.md) · [docs/PHASE5_CYCLE3_CONFIRM_PLAN.md](docs/PHASE5_CYCLE3_CONFIRM_PLAN.md) · [docs/PHASE5_CYCLE3_CONFIRM_RESULTS.md](docs/PHASE5_CYCLE3_CONFIRM_RESULTS.md) · [docs/PHASE5_CYCLE3_CONFIRM_BLIND_AUDIT.md](docs/PHASE5_CYCLE3_CONFIRM_BLIND_AUDIT.md) · [docs/PHASE5_TUGABENCH_RESULTS.md](docs/PHASE5_TUGABENCH_RESULTS.md) · [docs/PHASE5_CYCLE4_PLAN.md](docs/PHASE5_CYCLE4_PLAN.md) · [docs/PHASE5_CYCLE4_RESULTS.md](docs/PHASE5_CYCLE4_RESULTS.md) · [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md).

---

## O que Já Está Construído no Código

- **Detetor determinístico de pt-BR e pré-AO90 por regras (`camoes.detector`)** — custo 0€, 100% reprodutível, deteta gerúndios progressivos, léxico pt-BR, ortografia brasileira, sintaxe/pronomes e regressão ortográfica pré-AO90 (`ao90.py`) ignorando código e blocos `<think>`.
- **Placar Unificado (`camoes.eval`)** — liga-se diretamente aos benchmarks públicos do AMALIA no Hugging Face e aos testes "10x" do CAMÕES, gravando traces JSONL, `scoreboard.json` e relatórios Markdown lado-a-lado:
  - `pt_c` (`amalia-llm/pt_text_completion`), `alba_mcq` (`amalia-llm/alba_mcq`), `cultura_viva` (`amalia-llm/cultura-viva-pt-mcq`, primeiros 240 = só audiovisual) + **`cultura_viva_10d`** (estratificado `50×10=500`), `pt_exams` (`amalia-llm/pt_exams`, primeiros 240 = só Português) + **`pt_exams_6s`** (estratificado `50×6=300`), `iave_clean` (`data/benchmarks/iave_2024_2026/`), `p3b3` (`amalia-llm/P3B3`), `camoes_eval_60` / `camoes_eval_100` (selados SHA-256), `ptpt_minimal_pairs_ruler` (régua determinística), `math_500_pt` (`amalia-llm/math-500-ptpt`), `tool_calling_pt` (`data/benchmarks/tool_calling_pt/tasks.jsonl`), `xstest_ptpt` (`amalia-llm/xstest_ptpt`) e hook local para `tuguesice`.
- **Descontaminador de *13-grams* (`camoes decontaminate`)** — garante zero fuga entre dados de treino e benchmarks.
- **Auditoria, Recolha, Prompt Pools e Validação Anti-Goodhart da Fase 4 (`scripts/audit_data_sources.py`, `scripts/collect_phase4_*.py`, `scripts/build_phase4_master_corpus.py`, `scripts/build_phase4_prompt_pool.py`, `scripts/audit_phase4_variety_independent.py`, `src/camoes/data/source_registry.py`, `src/camoes/data/phase4_collector.py`, `configs/data/phase4_35b_sources.yaml`)** — audita 78 fontes no HF Hub/portais abertos, recolhe corpora limpos de Portugal/cultura/língua/replay técnico (Wikidata CC0, `dados.gov.pt`, **Your Europe `CC BY 4.0`**, `ParlaMint-PT`, `Bagaço3` estrito `odc-by-1.0` em 61 shards temáticos PT, AO90/linguística, direito/parlamento, pedidos reais e *replay* Math/SWE/Tool-Calling/IF), remove PII, deduplica, descontamina contra os 16 benchmarks do placar (incl. `CARAVELA`), gera os *prompt pools* `v0` (`24k`/`4k`/`2k`) e audita variedade de forma independente (`HELD_OUT_RULES` + `booteek-ai/pt-pt-lexicon`).
- **Laboratório de Dados (`scripts/build_v12_sft_dataset.py`, `scripts/build_v12_dpo_dataset.py`, `scripts/build_v11_sft_dataset.py`, `scripts/build_v11_dpo_dataset.py`, `scripts/build_v10_sft_dataset.py`, `scripts/build_v10_dpo_dataset.py`, `src/camoes/data/v10_clean.py`, mais scripts piloto preservados `build_phase1_datasets.py`, `build_v02_pilot_dataset.py`, `build_v03_dpo_dataset.py`)** — constrói misturas SFT e DPO 100% `Apache-2.0` / permissivas auditadas ([docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md)) com descontaminação de *13-grams*, limpeza de truncagens, Replay técnico e *self-replay* do modelo base.
- **Pipeline de Treino, Exportação e Verificação (`scripts/train_layer1_sft.py`, `scripts/train_layer2_dpo.py`, `scripts/train_layer3_grpo.py`, `scripts/export_release_hf.py`, `scripts/eval_thinking_mode.py`, `notebooks/camoes_colab_gpu.ipynb`)** — compatível com `Unsloth + TRL` em Colab/RunPod/Deucalion preservando *chat template*, `<think>` e *tool-calling*, com merge 16-bit exato e exportação GGUF (`Q8_0` / `Q4_K_M`) para Ollama e HF Hub.
- **Pipeline Fase 4 `Qwen4-35B-A3B` BF16 (`scripts/build_phase4_qwen4_prompts.py`, `scripts/generate_phase4_qwen4_data.py`, `scripts/train_qwen4_sft.py`, `scripts/train_qwen4_dpo.py`, `scripts/merge_qwen4_lora_for_vllm.py`, `scripts/eval_qwen4_vllm.py`, `notebooks/camoes_phase4_qwen4_colab.ipynb`)** — geração *on-policy* + OPCD via vLLM, treino BF16 LoRA com tabela PLE em CPU RAM (1× A100 80 GB), fusão *in-place* para âncora KL exata no DPO+RPO, merge cirúrgico de *shards* (`7/33`) e avaliação rápida dos 9 benchmarks em vLLM.
- **Pipeline Fase 5 `Muse-Glimmer-1.5-30B` BF16 (`src/camoes/data/minimal_edit_dpo.py`, `scripts/muse_utils.py`, `scripts/build_muse_prompts.py`, `scripts/generate_muse_data.py`, `scripts/train_muse_sft.py`, `scripts/train_muse_dpo.py`, `scripts/merge_muse_lora_for_vllm.py`, `notebooks/camoes_phase5_muse_colab.ipynb`)** — **DPO de Edição Mínima *on-policy* + *Token-Focused Minimal-Edit DPO+RPO*** (`diff_bg_weight`), SFT OPCD leve + replay técnico Regra 2, descarte do encoder visual (`~55,6 GB` texto-só), *chunked cross-entropy* de baixa VRAM para `vocab=202k`, LoRA BF16 (`r=32`) em 100% das 52 camadas densas de texto e *merge* cirúrgico de *shards*.
- **Controlo Humano e Ingestão IAVE (`scripts/export_human_review.py`, `scripts/export_blind_ab_human_review.py`, `scripts/score_blind_ab_human_review.py`, `scripts/ingest_iave_pdf.py`)** — formulário HTML offline para leitura humana cega A/B (Regra 3) e extração validada de exames nacionais oficiais IAVE 2024–2026 a partir de PDFs.

---

## Arranque Rápido

```bash
# 1. Instalar em modo editável
pip install -e ".[dev]"

# 2. Correr testes unitários
pytest

# 3. Testar o detetor determinístico de pt-BR (custo 0€)
camoes detect "Estou fazendo o café da manhã e vou te enviar pelo celular."
camoes detect "Estou a preparar o pequeno-almoço e vou enviar-te pelo telemóvel."

# 4. Listar benchmarks do placar
camoes benchmarks

# 5. Avaliar um modelo local via Ollama (ex.: AMALIA ou Qwen3.5-9B)
camoes eval -m configs/models/qwen35_9b_ollama.yaml -b pt_c,p3b3,tool_calling_pt -n 5

# 6. Comparar execuções lado-a-lado
camoes compare results/<run_a> results/<run_b>
```

---

## Estrutura do Repositório

```text
├── configs/
│   ├── data/                 # Registo versionado de fontes da Fase 4 (phase4_35b_sources.yaml)
│   ├── models/               # Perfis YAML dos modelos (Ollama, vLLM, OpenRouter)
│   └── train/                # Hiperparâmetros das Camadas 1 (SFT), 2 (DPO) e 3 (GRPO)
├── data/
│   └── benchmarks/
│       ├── camoes_eval_60/          # 60 conversas multi-turno independentes seladas (conjunto dev a partir do Ciclo 3)
│       ├── camoes_eval_100/         # 100 conversas multi-turno seladas (50 c/ SP, 50 s/ SP — teste cego Ciclo 3)
│       ├── ptpt_minimal_pairs_ruler/# Régua determinística de pares mínimos pt-PT extraída das auditorias v01/v02 (só eval)
│       ├── stratified_mcq/          # IDs fixos selados de `cultura_viva_10d` (50×10=500) e `pt_exams_6s` (50×6=300)
│       ├── iave_2024_2026/          # Exames Nacionais IAVE 2024–2026 (conjunto limpo)
│       ├── tool_calling_pt/         # Suite "10x" de Tool-Calling em pt-PT (20 tarefas)
│       └── tuguesice/               # Instruções de integração Tuguesice-PT / CLARIN-PT-LDB
├── docs/
│   ├── DATA_PROVENANCE.md        # Auditoria legal e proveniência 100% Apache-2.0/permissiva (v1.0 + registo Fase 4)
│   ├── PHASE0_PLAYBOOK.md        # Guia operacional da Fase 0
│   ├── PHASE0_INITIAL_RESULTS.md # Placar oficial Fase 0 (escolha do modelo base)
│   ├── PHASE2_CYCLE1_RESULTS.md  # Placar oficial Fase 2 Ciclo 1 (CAMÕES-v0.1-SFT + Regra 2)
│   ├── PHASE2_CYCLE2_RESULTS.md  # Placar oficial Fase 2 Ciclo 2 (CAMÕES-v0.2-SFT: tool_calling 100%)
│   ├── PHASE2_CYCLE3_RESULTS.md  # Placar oficial Fase 2 Ciclo 3 (CAMÕES-v0.3-DPO: pt_c recorde + xstest + <think>)
│   ├── PHASE3_V1_RESULTS.md      # Placar oficial Fase 3 (CAMÕES-v1.0-BF16: 16-bit, 100% Apache-2.0, avaliação integral)
│   ├── PHASE3_V11_RESULTS.md     # Placar oficial Fase 3 (CAMÕES-v1.1-BF16 + auditoria pré-v1.2)
│   ├── PHASE3_V12_PLAN.md        # Critérios Go/No-Go pré-registados e plano GPU da CAMÕES-v1.2-BF16
│   ├── PHASE3_V12_RESULTS.md     # Relatório causal da retenção de CAMÕES-v1.2 / v1.2b no Gate Pós-SFT
│   ├── PHASE3_V13_RESULTS.md     # Placar oficial Fase 3 (CAMÕES-v1.3-BF16: anti-loop, concisão e P3B3@1024 justo)
│   ├── PHASE3_V13_BLIND_AUDIT.md # Auditoria A/B cega de 50 pares (bloqueio pré-publicação v1.3 por DPO over-optimization)
│   ├── PHASE3_V14_PLAN.md        # Plano pré-registado e critérios Go/No-Go da CAMÕES-v1.4-BF16
│   ├── PHASE3_V14_RESULTS.md     # Placar oficial Fase 3 (CAMÕES-v1.4-BF16: Path A + Path B RS + ortogonalização AO90)
│   ├── PHASE3_V14_BLIND_AUDIT.md # Auditoria A/B cega de 50 pares v1.4 (retido NO-GO HF Hub vs AMALIA)
│   ├── PHASE4_35B_DATA_SOURCING.md # Levantamento auditado de dados e mistura v0 para CAMÕES-35B (Qwen4-35B-A3B)
│   ├── PHASE4_QWEN4_ARCHITECTURE_NOTES.md # Arquitetura verificada (105,84 GiB BF16 / PLE), target_modules LoRA e Qwen4ChatEncoder
│   ├── PHASE4_RESEARCH_BRIEF.md  # Dossiê estratégico: OPCD (TRL GKDTrainer/Tinker), custos reais OpenRouter/H200 e Deucalion
│   ├── PHASE4_DATA_COLLECTION_REPORT.md # Relatório oficial da recolha (155 887 reg. / 19,57M pal.), pools v0 e auditoria anti-Goodhart
│   ├── PHASE4_V01_RESULTS.md     # Placar oficial Fase 4 (CAMÕES-35B-v0.1 BF16 SFT + DPO+RPO vs Qwen4 Base vs AMALIA-9B)
│   ├── PHASE4_V02_RESULTS.md     # Placar oficial Fase 4 (CAMÕES-35B-v0.2 BF16: porteiro ptpt_purity, 7,2k SFT + 584 DPO)
│   ├── PHASE4_V02_BLIND_AUDIT.md # Auditoria cega Neon (n=50) da v0.2 (prova do teto PLE/MoE no Qwen4)
│   ├── PHASE5_MUSE_BASE_AND_PLAN.md # Avaliação zero-shot, auditoria cega (n=60) e plano Fase 5 (`Muse-Glimmer-1.5-30B`)
│   ├── PHASE5_CYCLE1_RESULTS.md  # Relatório Fase 5 Ciclo 1 (`Exp 5A` vs `Exp 5B` vs Base vs AMALIA)
│   ├── PHASE5_V01_BLIND_AUDIT.md # Auditoria cega independente Opus 5.6 xhigh + plano pré-registado do Ciclo 2
│   ├── PHASE5_CYCLE2_RESULTS.md  # Relatório Fase 5 Ciclo 2 (`Exp 6A` dados 100% verificados, `camoes_eval_60`, Neon + Opus 5.6)
│   ├── PHASE5_V02_BLIND_AUDIT.md # Auditoria cega independente Opus 5.6 xhigh (n=120) e plano pré-registado do Ciclo 3
│   ├── PHASE5_CYCLE3_PLAN.md     # Plano pré-registado do Ciclo 3 (etapas, custos, critérios de sucesso e paragem)
│   ├── PHASE5_CYCLE3_RESULTS.md  # Relatório Etapa 1 Ciclo 3 (`v0.3-OPCD-Pilot`: critérios Etapa 2 cumpridos; sem promoção)
│   ├── PHASE5_C3_BLIND_AUDIT.md  # Auditoria cega independente Ciclo 3 Etapa 1 (4 juízes, 120 pares)
│   ├── PHASE5_CYCLE3_CONFIRM_PLAN.md # Pré-registo da corrida de confirmação do `v0.3-OPCD-Pilot`
│   ├── PHASE5_CYCLE3_CONFIRM_RESULTS.md # Resultados da corrida de confirmação (`8/9` critérios; Critério 4 falhado)
│   ├── PHASE5_CYCLE3_CONFIRM_BLIND_AUDIT.md # Auditoria cega da confirmação em `camoes_eval_100` (8 juízes, 200 pares)
│   ├── PHASE5_TUGABENCH_RESULTS.md # Diagnóstico TugaBench (LayerX v0.1.0, 413×3, só avaliação) e protocolo em anexo
│   ├── PHASE5_CYCLE4_PLAN.md     # Plano pré-registado do Ciclo 4 (professor com fontes)
│   └── PHASE5_CYCLE4_RESULTS.md  # Resultados intermédios do Ciclo 4 (parado pela regra pré-registada após o treino)
├── notebooks/
│   ├── camoes_colab_gpu.ipynb         # Notebook Colab GPU linha 9B (`Qwen3.5-9B`)
│   ├── camoes_phase4_qwen4_colab.ipynb # Notebook Colab GPU Fase 4 (`Qwen4-35B-A3B`, PLE em CPU RAM)
│   └── camoes_phase5_muse_colab.ipynb  # Notebook Colab GPU Fase 5 (`Muse-Glimmer-1.5-30B`, DPO Edição Mínima + SFT OPCD)
├── release/                      # Model Cards e NOTICE Apache-2.0 (`v1.1/`, `v1.3/`)
├── scripts/                  # Construção de datasets, self-replay, treino SFT/DPO/GRPO, IAVE e revisão humana
│   └── tugabench/            # Scripts de diagnóstico TugaBench (`export.ts`, `gen_tuga.py`, `score.ts`, `publicado.py`, `analise.py`)
├── src/camoes/
│   ├── cli.py                # CLI `camoes`
│   ├── clients/              # Cliente unificado OpenAI-compatible (Ollama/OpenRouter/vLLM)
│   ├── data/                 # Loaders Hugging Face, Fase 1 lab e descontaminação 13-grams
│   ├── detector/             # Detetor determinístico pt-BR, pré-AO90 (`ao90.py`), pureza pt-PT (`ptpt_purity.py`) e recompensa GRPO
│   └── eval/                 # Benchmarks, extratores, juiz LLM e orquestrador
└── tests/                    # Testes unitários (`pytest`)
```

---

## As 4 Regras de Ouro

1. **Nada conta sem número no placar.**
2. **A inteligência não pode cair** — se matemática, *thinking* ou *tool-calling* piorarem, essa versão não avança (como aconteceu na validação da `v0.1` em `tool_calling_pt`, que bloqueou o avanço direto e gerou o plano da `v0.2`).
3. **Humanos leem antes de publicar** — métricas automáticas (incluindo detetores por regras) podem ser enganadas; toda a release passa por **juízes LLM distintos + leitura humana cega (~100 conversas)**.
4. **Tudo fica registado** — dados, configurações, prompts e resultados para a receita ser 100% reprodutível.

---

## Como Contribuir (100% Opcional)

Este é um projeto aberto e de participação voluntária/modular — consulta [CONTRIBUTING.md](CONTRIBUTING.md) para tarefas independentes (revisão humana de conversas, ingestão de exames IAVE 2024–2026, criação de mais tarefas de *tool-calling* pt-PT ou experiências de SFT/DPO).
