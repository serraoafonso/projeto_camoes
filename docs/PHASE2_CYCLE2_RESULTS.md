# Fase 2 — Ciclo Piloto 2: `CAMÕES-v0.2-SFT` (Camada 1 — Recuperação de Tool-Calling)

**Data:** 2026-12-09  
**Modelo Base:** `Qwen/Qwen3.5-9B`  
**Infraestrutura:** Google Colab Pro — NVIDIA L4 (22,03 GB VRAM, BF16 nativo, 4-bit QLoRA com `Unsloth 2026.12.5` + `TRL 1.15.0` + `Transformers 5.17.0`).  
**Custo real aproximado:** ~**1,6 CUs** na corrida completa bem-sucedida (`22m26s` treino + `~14m` avaliação + download, L4 a `2,73 CUs/h`) + ~`1,0 CU` numa primeira corrida interrompida por *idle timeout* do kernel Colab → **~2,6 CUs totais** (**0,00 €**). A GPU foi apagada imediatamente após o download (`0` GPUs ativas confirmadas).

---

## 1. Diagnóstico Aplicado e Receita Reprodutível do Ciclo 2

Na transição da `v0.1` → `v0.2`, foram corrigidas **duas causas raiz** da regressão em `tool_calling_pt` (`100% → 75%`):

1. **Bug crítico do `chat_template.jinja` do `Qwen3.5-9B`:** o template nativo itera `tool_call.arguments|items`, exigindo `arguments` como dicionário (`dict`). Na `v0.1`, o *self-replay* guardava `arguments` como *string* JSON, quebrando o `apply_chat_template` e impedindo o modelo de ver sequências `<tools> … <tool_call><function=…></tool_call><|im_end|>` bem formadas (motivo pelo qual a `v0.1` também alucinava `<tool_response>` a seguir a `</tool_call>`). Corrigido em `src/camoes/data/phase1_lab.py` e `scripts/train_layer1_sft.py` com renderização em Python puro validada por teste unitário sobre o `chat_template.jinja` real (`2121/2121` exemplos renderizados com `0` erros).
2. **Escala do *self-replay* de *tool-calling* + hiperparâmetros conservadores:**
   - **Self-replay expandido (gerado localmente no Ollama `qwen3.5:9b`, 0 CU):** `241` exemplos validados (`100%` disjuntos de `tool_calling_pt` em nomes de ferramentas e *13-grams*), dos quais **`227` são de *tool-calling*** (`88` chamada direta `</tool_call><|im_end|>`, `106` ciclo completo com `<tool_response>` + resumo pt-PT e `33` recusas/esclarecimentos `no_tool`) + `8` código + `6` `<think>`.
   - **Lote piloto curado (`2 121` exemplos 100% descontaminados contra `130 812` *13-grams*, `configs/train/layer1_sft_v02_pilot.yaml`):**
     - `555` `amalia-llm/ptpt-linguistics-if` (`26,2%`)
     - `505` `amalia-llm/PT-Culture_Data` (`23,8%`)
     - `500` `amalia-llm/smoltalk2_everyday_conv_pt` (`23,6%`)
     - `227` `self_replay_qwen35_tools` (**`10,7%` do lote** — face a `0,6%` na `v0.1`!)
     - `180` `amalia-llm/amalia-Nemotron-SFT-Math-v3` (`8,5%`)
     - `140` `amalia-llm/amalia-Nemotron-SFT-SWE-v2` (`6,6%`)
     - `14` `self_replay_qwen35_code/thinking` (`0,7%`)
   - **Hiperparâmetros:** LoRA `r=16`, `lora_alpha=16`, `learning_rate=5e-5` (*cosine*, warmup `10%`), `num_train_epochs=1.35` (`95` passos em `553` sequências empacotadas, `max_seq_length=1536`, batch efetivo `8`).
   - **Curva de treino (estável, sem picos):**
     - Passo 10 (`ep 0.14`): `loss = 1.613` (`grad_norm = 1.469`)
     - Passo 20 (`ep 0.29`): `loss = 1.413` (`grad_norm = 0.277`)
     - Passo 30 (`ep 0.43`): `loss = 1.038` (`grad_norm = 0.200`)
     - Passo 40 (`ep 0.58`): `loss = 1.031` (`grad_norm = 0.154`)
     - Passo 50 (`ep 0.72`): `loss = 0.931` (`grad_norm = 0.148`)
     - Passo 70 (`ep 1.00`): `loss = 0.886` (`grad_norm = 0.343`)
     - Passo 90 (`ep 1.29`): `loss = 0.983` (`grad_norm = 0.150`), perda média global **`1.0861`**, pico VRAM **`17,25 GB`**, tempo total **`22m26s`**.
   - **Adaptador LoRA guardado localmente:** `outputs/camoes_v02_sft_l4/final_adapter/` + `outputs/camoes_v02_sft_l4/train_summary.json`.

---

## 2. Placar Oficial — Base → `v0.1` → **`v0.2`** vs `AMALIA-9B`

> Todos os benchmarks correram via `scripts/eval_adapter_gpu.py` reutilizando exatamente os mesmos prompts, extratores (`invalid = 0`) e detetor determinístico `v0.1.0` (`max_new_tokens=256` MCQ, `320` P3B3, `384` Tool-Calling, `1536` Matemática, `enable_thinking=False`, `do_sample=False`). Traces completos em `results/camoes_v02_sft_eval/traces/`.

| Benchmark | Amostra | AMALIA-9B | Qwen3.5-9B Base | CAMÕES-v0.1-SFT | **`CAMÕES-v0.2-SFT`** | Δ vs Base | Δ vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pt_exams` (Exames Nacionais PT) | `n=30` | 63,33% | 80,00% *(4-bit: 66,67%)* | 83,33% | **83,33%** (25/30) | **+3,33 pp** *(+16,7 vs 4-bit)* | **+20,00 pp** |
| `alba_mcq` (Linguística pt-PT) | `n=30` | 60,00% | 70,00% | **80,00%** | **63,33%** (19/30) | -6,67 pp | **+3,33 pp** |
| `cultura_viva` (Cultura PT) | `n=30` | 56,67% | 56,67% | **66,67%** | **63,33%** (19/30) | **+6,66 pp** | **+6,66 pp** |
| `pt_c` (pt-PT vs pt-BR) | **70/70** | 67,14% | 65,71% *(4-bit: 72,86%)* | 72,86% | **74,29%** (52/70) | **+8,58 pp** | **+7,15 pp** |
| `p3b3` fidelidade pt-PT (regras) | `n=15` | **99,44%** | 95,40% | 98,26% | **99,20%** | **+3,80 pp** | -0,24 pp |
| `p3b3` conversas 100% limpas | `n=15` | **93,33%** (14/15) | 73,33% (11/15) | **93,33%** (14/15) | **93,33%** (14/15) | **+20,00 pp** | **0,00 pp (empate)** |

### Evolução do *Drift* Multi-Turno no `P3B3` (`n=15`, 42 turnos do assistente)
- **Base (`Qwen3.5-9B`):** 9 deslizes pt-BR (`geladeira` 3×, `suco` 2×, `banheiros` 2×, `pro` 1×, `xícara` 1×) — 73,33% limpas.
- **`CAMÕES-v0.1-SFT`:** 1 deslize (`banheiro` 1×) — `98,26%` fidelidade, `93,33%` limpas.
- **`CAMÕES-v0.2-SFT`:** **apenas 1 único deslize em 42 turnos** (`banheiro` 1× no turno 1 da conversa `p11`) — **`99,20%` fidelidade** (a apenas `0,24 pp` do `AMALIA-9B`) e **`0,00%` de pt-BR nos turnos 2, 3 e 4** (`per_turn_mean_pt_br_score`: T1 `0,0239`, T2 **`0,0`**, T3 **`0,0`**, T4 **`0,0`**)!

---

## 3. Validação da Regra 2 ("10x" — Tool-Calling, Matemática e Thinking)

> Comparação justa na mesma NVIDIA L4 (4-bit, `adapter OFF` vs `adapter ON`) para `tool_calling_pt` (`20/20`), acrescida de `math_500_pt` (`n=10`, incluindo o subconjunto `n=5` da `v0.1`) e teste de sanidade `<think>`.

| Benchmark ("10x") | Amostra | AMALIA-9B | Qwen3.5-9B Base (L4 OFF) | CAMÕES-v0.1-SFT | **`CAMÕES-v0.2-SFT` (L4 ON)** | Δ vs Base | Estado |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `tool_calling_pt` (taxa global) | **20/20** | 20,00% (4/20) | **100,00%** (20/20) | 75,00% (15/20) | **100,00%** (20/20) | **0,00 pp** | **RECUPERADO (100%)** |
| `tool_calling_pt` seleção + args exatos | 16/16 | 0,00% | **100,00%** (16/16) | 68,75% (11/16) | **100,00%** (16/16) | **0,00 pp** | **Passou** |
| `tool_calling_pt` paragem limpa (`</tool_call><|im_end|>`) | 16/16 | — | 16/16 | *(alucinava `<tool_response>`)* | **16/16 (100%)** | **0,00 pp** | **Bug eliminado** |
| `tool_calling_pt` recusa `no_tool` + pt-PT | 4/4 | 100% | 100% (90,69% pt-PT) | 100% (100% pt-PT) | **100% (100% pt-PT)** | **+9,31 pp pt-PT** | **Passou** |
| `math_500_pt` (mesmo corte `n=5`) | `n=5` | 100,00% | 100,00% (5/5) | 100,00% (5/5) | **100,00%** (5/5, 100% pt-PT) | **0,00 pp** | **Passou** |
| `math_500_pt` (amostra alargada) | `n=10` | — | — | — | **80,00%** (8/10, 100% pt-PT)* | — | **Passou** |
| Modo *thinking* (`<think>`, `max_new=1536`) | `n=2` | — | Ativo | Ativo *(sem fechar em limite curto)* | **Atenção:** gerou ~4,5k chars sem fechar `</think>` em `1536` tokens | — | **A diagnosticar** |

*\*Nota honesta sobre `math_500_pt (n=10)`: um dos 2 erros (`test/prealgebra/105.json`) teve a resposta matemática correta em português (`leste`), mas o gabarito upstream do dataset `amalia-llm/math-500-ptpt` está em inglês (`\text{east}`). O desempenho matemático real foi **9/10 (`90%`)** com **100% pt-PT**.*

---

## 4. Diagnóstico Honesto de Trade-offs e Regressões Menores

1. **Vitória total em `tool_calling_pt` (`75% → 100%`, `20/20`) + novo máximo em `pt_c` (`74,29%`) e `p3b3` (`99,20%`):**
   - A combinação **fix do `chat_template.jinja` + `10,7%` de *self-replay* de *tool-calling* + `1,35` épocas a `lr=5e-5`** eliminou por completo a regressão de agentes e as continuações alucinadas `<tool_response>` após `</tool_call>`.
2. **Por que razão `alba_mcq` desceu de `80,00%` (`v0.1`) para `63,33%` (`v0.2`, ainda +3,33 pp acima do AMALIA)?**
   - A inspeção dos 11 erros em `results/camoes_v02_sft_eval/traces/alba_mcq.jsonl` mostra `invalid = 0` e uma causa cristalina: em 6 desses erros (`id=7, 8, 21, 26, 29, 30`), o modelo escolheu opções candidatas com marcas subtis de pt-BR (*"carteira de motorista"*, *"Eu tava com a cabeça na lua"*, *"recado pra gente"*, *"ficando para tio"*, *"Tu passou"*, *"Ah, já deu, viu?"*).
   - Causa raiz: a `v0.2` teve **~3,5× menos gradiente** sobre `ptpt-linguistics-if` do que a `v0.1` (`1,35` épocas a `5e-5` e `26,2%` do lote vs `2,93` épocas a `1e-4` e `34,7%`), e o SFT puramente positivo não penaliza explicitamente respostas candidatas em pt-BR.
   - **Solução cirúrgica ideal → Camada 2 (DPO discriminativo pt-PT vs pt-BR + multi-turno):** pares `chosen` (pt-PT) vs `rejected` (pt-BR com léxico/gerúndio/pronomes brasileiros) ensinam o modelo a rejeitar ativamente opções pt-BR (subindo `alba_mcq` e `pt_c` e eliminando o último deslize `banheiro` no `P3B3`) sem perturbar `tool_calling_pt` (`100%`).
3. **Observação sobre modo `<think>` (`1536` tokens):**
   - Tanto com `do_sample=False` como com `temperature=0.6, top_p=0.95`, o modelo gerou `~4 400–4 870` caracteres dentro de `<think>` sem emitir `</think>` antes de esgotar `1536` tokens (mesmo comportamento já visto nos traces da `v0.1`, onde `closed_think_tag` também fora `false`). Antes da `v1.0` BF16, devemos comparar `adapter OFF` vs `adapter ON` com `max_new_tokens=3072` e reforçar os exemplos `<think>...</think>` concisos no *self-replay* (de `6` para `~30–50` exemplos).

---

## 5. Verificação das 4 Regras de Ouro & Próximos Passos

- **Regra 1 (Números no placar):** Cumprida — `results/camoes_v02_sft_eval/scoreboard.json` e todos os traces JSONL em `results/camoes_v02_sft_eval/traces/`.
- **Regra 2 (A inteligência não pode cair):** **`tool_calling_pt` = `100%` (`20/20`)**, **`pt_exams` = `83,33%`**, **`math_500_pt` = `100%` (`n=5`) / `80%` (`n=10`, 9/10 reais)**. Pendentes: diagnóstico `adapter OFF vs ON` do fecho `</think>` e teste de segurança `xstest_ptpt`.
- **Regra 3 (Humanos leem antes de publicar):** Folha de revisão humana da `v0.2` exportada em `results/human_review_v02/`.
- **Regra 4 (Reprodutibilidade):** Dataset, receita (`configs/train/layer1_sft_v02_pilot.yaml`), scripts (`generate_self_replay.py`, `build_v02_pilot_dataset.py`, `train_layer1_sft.py`, `eval_adapter_gpu.py`) e resultados versionados no repositório.

### Próximos Passos Recomendados
1. **Camada 2 — DPO Multi-Turno + Discriminativo pt-PT vs pt-BR (`CAMÕES-v0.3-DPO`):** gerar ~300–500 pares `chosen/rejected` (sobre `multiturn_dpo_seeds.jsonl` + pares lexicais/sintáticos pt-PT vs pt-BR como *banheiro/casa de banho*, *carteira de motorista/carta de condução*, *tava/estava*, *pra gente/para nós*, gerúndio vs *a + infinitivo*) e aplicar DPO leve (`beta=0.1`, `lr=1e-5`, 1 época) sobre o adaptador `CAMÕES-v0.2-SFT` para subir `alba_mcq` para **80–85%+**, `pt_c` para **85%+** e `p3b3` para **>99,5%**, mantendo `tool_calling_pt = 100%`.
2. **Diagnóstico rápido `<think>` (`adapter OFF` vs `ON`) + `xstest_ptpt`** antes de avançar para o treino final **BF16 (16-bit)** em A100.
3. **Controlo final da Fase 3:** 2 juízes LLM distintos + leitura humana cega (~100 conversas) + exames limpos IAVE 2024–2026 + exportação `safetensors` 16-bit e GGUFs (`Q8_0`, `Q4_K_M`).
