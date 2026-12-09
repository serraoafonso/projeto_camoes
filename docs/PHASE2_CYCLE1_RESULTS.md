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

## 3. Verificação das 4 Regras de Ouro & Próximos Passos

- **Regra 1 (Números no placar):** Cumprida — traces completos em `results/camoes_v01_sft_eval/traces/`.
- **Regra 2 (A inteligência não pode cair):** Cumprida em `pt_exams` (**83,33%**, subiu!). **Pendente validar no próximo ciclo:** `tool_calling_pt` (20/20) e `math_500_pt` no `CAMÕES-v0.1-SFT` (após merge/GGUF para Ollama ou vLLM) + teste de segurança `xstest_ptpt`.
- **Regra 3 (Humanos leem antes de publicar):** Folha de revisão humana gerada em `results/human_review_v01/conversations_to_read.md` e `review_sheet.csv`.
- **Próximos passos de alto impacto:**
  1. Fazer **merge do LoRA + exportação GGUF** para correr o `CAMÕES-v0.1-SFT` diretamente no **Ollama local** (para testar `tool_calling_pt` 20/20, `math_500_pt` e `p3b3` completo 74/74 a 0 CUs!).
  2. **Camada 2 (DPO multi-turno)** + **Camada 3 (GRPO verificável)** sobre os casos residuais (como *banheiro* -> *casa de banho* e os 19 itens restantes do `PT-C`) para empurrar `P3B3` acima de **99%** e `PT-C` acima de **85%**.
