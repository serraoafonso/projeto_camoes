# Fase 2 — Ciclo Curto 1: `CAMÕES-v0.1-SFT` (Camada 1)

**Data:** 2026-12-08 / 2026-12-09  
**Modelo Base:** `Qwen/Qwen3.5-9B`  
**Infraestrutura:** Google Colab Pro — NVIDIA L4 (22,03 GB VRAM, BF16 nativo, 4-bit QLoRA com `Unsloth 2026.12.5` + `TRL`).  
**Custo real aproximado:** ~**3,0 CUs** (~1h06 de L4 total incluindo setup, treino e avaliação = **0,00 €**, ~1,5% da quota mensal de 200 CUs).

---

## 1. Receita Reprodutível do Ciclo 1

- **Dataset curado (1 600 exemplos 100% descontaminados contra 130 812 *13-grams*):**
  - `555` `amalia-llm/ptpt-linguistics-if` (100% do dataset linguístico pt-PT)
  - `445` `amalia-llm/PT-Culture_Data` (cultura portuguesa)
  - `360` `amalia-llm/smoltalk2_everyday_conv_pt` (conversas multi-turno quotidianas em pt-PT)
  - `240` Replay técnico (**15,0%**): `120` `Nemotron-SFT-Math-v3` + `100` `Nemotron-SFT-SWE-v2` + `20` `self_replay_qwen35`
- **Hiperparâmetros:** LoRA `r=16`, `lora_alpha=16`, `learning_rate=1e-4` (*cosine*, warmup 10%), `max_steps=120` (~2,93 épocas com `packing=True`, `max_length=1536`, batch efetivo `8`), `chat_template` nativo do `Qwen3.5-9B` preservado integralmente.
- **Curva de treino (estável, sem picos):**
  - Passo 20: `loss = 1.4672` (`grad_norm = 0.145`)
  - Passo 40: `loss = 1.1262` (`grad_norm = 0.155`)
  - Passo 60: `loss = 1.0601` (`grad_norm = 0.163`)
  - Passo 100: `loss = 0.9607` (`grad_norm = 0.198`)
  - Passo 120: `loss = 0.9555` (`grad_norm = 0.214`), perda média global `1.0931`, pico VRAM **16,32 GB**, tempo total **30m00s**.
- **Adaptador LoRA guardado localmente:** `outputs/camoes_v01_sft_l4/final_adapter/` (`adapter_model.safetensors`, 111 MB).

---

## 2. Placar Oficial — ANTES vs DEPOIS vs `AMALIA-9B`

> Todos os benchmarks abaixo correram com exatamente os mesmos prompts, extratores (`invalid = 0`) e detetor determinístico `v0.1.0`. Na avaliação do `CAMÕES-v0.1-SFT` usou-se `max_new_tokens=256` (MCQ) e `320` (`P3B3`), `enable_thinking=False` e `do_sample=False`.

| Benchmark | Amostra | AMALIA-9B | Qwen3.5-9B Base (Ollama) | **CAMÕES-v0.1-SFT (L4)** | Δ vs Base | Δ vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `pt_exams` (Exames Nacionais) | `n=30` | 63,33% | 80,00% *(4-bit: 66,67%)* | **83,33%** (25/30) | **+3,33 pp** *(+16,7 vs 4-bit)* | **+20,00 pp** |
| `alba_mcq` (Linguística pt-PT) | `n=30` | 60,00% | 70,00% | **80,00%** (24/30) | **+10,00 pp** | **+20,00 pp** |
| `cultura_viva` (Cultura PT) | `n=30` | 56,67% | 56,67% | **66,67%** (20/30) | **+10,00 pp** | **+10,00 pp** |
| `pt_c` (pt-PT vs pt-BR) | **70/70** | 67,14% | 65,71% *(4-bit: 72,86%)* | **72,86%** (51/70) | **+7,15 pp** | **+5,72 pp** |
| `p3b3` fidelidade pt-PT (regras) | `n=15` | **99,44%** | 95,40% | **98,26%** | **+2,86 pp** | -1,18 pp |
| `p3b3` conversas 100% limpas | `n=15` | **93,33%** (14/15) | 73,33% (11/15) | **93,33%** (14/15) | **+20,00 pp** | **0,00 pp (empate)** |

### Evolução Cirúrgica do *Drift* no `P3B3` (`n=15`, ~50 turnos)

- **Antes (`Qwen3.5-9B` Base):** 9 deslizes pt-BR (`geladeira` 3×, `suco` 2×, `banheiros` 2×, `pro` 1×, `xícara` 1×) — 11/15 conversas limpas (`73,33%`).
- **Depois (`CAMÕES-v0.1-SFT`):** **apenas 1 único deslize** em ~50 turnos (`banheiro`, 1×) — **14/15 conversas 100% limpas (`93,33%`, empate exato com o AMALIA-9B)**.

---

## 3. Validação da Regra 2 ("10x" — Tool-Calling, Matemática e Thinking)

> Executado em NVIDIA A100-SXM4-80GB (4-bit, mesmo ambiente `Unsloth 2026.12.5` + `Transformers 5.17.0`, `do_sample=False`), comparando `Qwen3.5-9B` Base (`adapter OFF`) vs `CAMÕES-v0.1-SFT` (`adapter ON`). Traces em `results/camoes_v01_sft_rule2_eval/`.

| Benchmark ("10x") | Amostra | AMALIA-9B | Qwen3.5-9B Base | **CAMÕES-v0.1-SFT** | Δ vs Base | Estado |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| `math_500_pt` (Matemática pt-PT) | `n=5` | 100,00% | 100,00% (5/5) | **100,00%** (5/5, 100% pt-PT) | 0,00 pp | **Passou** |
| Modo *thinking* nativo (`<think>`) | `n=2` | — | Ativo | **Ativo** (0% pt-BR) | — | **Passou** |
| `tool_calling_pt` (Agentes / APIs) | **20/20** | 20,00% (4/20) | **100,00%** (20/20, 90,69% pt-PT) | **75,00%** (15/20, **100,00% pt-PT**) | **-25,00 pp** | **Regressão detetada** |

### Diagnóstico da queda em `tool_calling_pt` (`15/20`)
- **Seleção/argumentos quando chama ferramenta:** `11/11` (**100%** exatos); recusa sem ferramenta (`no_tool_needed`): `4/4` (**100%**); fidelidade pt-PT das respostas visíveis: subiu de `90,69%` → **`100,00%`**.
- **Os 5 erros (`tc_02`, `tc_06`, `tc_11`, `tc_13`, `tc_16`):** em vez de emitir `<tool_call>`, o modelo respondeu diretamente em texto corrido.
- **Causa raiz:** o lote piloto de 1 600 exemplos tinha apenas **10 exemplos de *tool calling* (`0,6%`)** treinados durante **2,93 épocas** (`lr=1e-4`), enviesando o modelo para texto corrido.
- **Correção para `CAMÕES-v0.2-SFT`:** aumentar o *self-replay* de *tool calling* para **~150–250 exemplos (~5–10% da mistura)** e reduzir épocas/LR (`1–1,5` épocas, `lr=5e-5`).

---

## 4. Verificação das 4 Regras de Ouro & Próximos Passos

- **Regra 1 (Números no placar):** Cumprida — traces completos em `results/camoes_v01_sft_eval/traces/` e `results/camoes_v01_sft_rule2_eval/traces/`.
- **Regra 2 (A inteligência não pode cair):** `pt_exams` (**83,33%**) e `math_500_pt` (**100%**) passaram; `tool_calling_pt` caiu de `100%` → `75%` (causa identificada e correção definida para `v0.2`). Pendente teste de segurança `xstest_ptpt`.
- **Regra 3 (Humanos leem antes de publicar):** Folha de revisão humana gerada em `results/human_review_v01/conversations_to_read.md` e `review_sheet.csv`.
- **Próximos passos de alto impacto:**
  1. **Ciclo 2 (`CAMÕES-v0.2-SFT`):** reforçar *self-replay* de *tool calling* (~150–250 exemplos), baixar épocas/LR (`1–1,5` épocas, `lr=5e-5`) e validar recuperação para **95–100%** em `tool_calling_pt` mantendo os ganhos de pt-PT (`P3B3` ≥ 93%, `PT-Exams` ≥ 83%, `ALBA` ≥ 80%).
  2. **Camada 2 (DPO multi-turno)** + **Camada 3 (GRPO verificável opcional)** sobre os casos residuais (como *banheiro* -> *casa de banho* e os 19 itens restantes do `PT-C`) para empurrar `P3B3` acima de **99%** e `PT-C` acima de **85%**.
  3. **Treino final BF16 (16-bit) em A100** + exportação `safetensors` e GGUFs (`Q8_0`, `Q4_K_M`) para Ollama após validar a receita no Ciclo 2.
