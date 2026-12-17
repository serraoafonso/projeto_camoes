# Fase 4 — Dossiê de Investigação Técnica & Estratégia de Execução (`CAMÕES-35B`)

> **Data:** 2026-12-17 · **Modelo alvo:** `Qwen/Qwen4-35B-A3B` (`Apache-2.0`) · **Âmbito:** síntese de investigação verificada sobre arquitetura/VRAM real, técnicas de pós-treino de fronteira (2025–2026) para MoE esparsos com LoRA, custos reais de API/GPU para execução económica de ponta a ponta e novos benchmarks pt-PT.

---

## 1. Achado Arquitetural Crítico: Os `105,84 GiB` Reais do `Qwen4-35B-A3B` e a Tabela PLE (`20,5B`)

A verificação direta do manifesto oficial `model.safetensors.index.json` (33 shards) em `Qwen/Qwen4-35B-A3B` revelou um facto que evita um erro imediato de dimensionamento em GPU:

- **Tamanho real em BF16:** **`105,84 GiB` (`113,65 GB`)** — correspondendo a **~56,8B parâmetros armazenados** (não ~35B / ~70 GB):
  - ~35B *backbone* híbrido (30 camadas **Gated DeltaNet** linear + 10 camadas **Qwen Sparse Attention**, 256 *experts* MoE com 8 ativos + 1 *shared expert* denso → ~3B ativos/token);
  - **+ 20,5B tabela PLE / Engram** (`layers.1.ple.ple_embedding.ngram_embedding.shard_0..127`, lookup esparso de 16 linhas/token para bigramas/trigramas);
  - **+ ~2B** cabeça **MTP** (Multi-Token Prediction) + torre de visão (`model.visual`, 27 camadas).
- **Consequência prática para o treino:**
  - **1× H100 80 GB faz OOM em BF16 puro** sem *offload* da tabela PLE.
  - **Produção BF16 LoRA (`CAMÕES-35B` final):** correr em **1× H200 141 GB**, **1× B200 180 GB**, **2× H100 80 GB**, ou 1× H100 80 GB fazendo *offload* da tabela PLE congelada para RAM de sistema (lookup esparso `O(1)` de 16 linhas/token, sem perda de precisão BF16).
  - **Pilotos rápidos de formato (`pilot_2k`):** o **`Unsloth` (dez. 2026)** já suporta `qwen4_moe` com `offload_layers = "auto"` (mantendo visão, *experts* roteados e tabela PLE congelados/em *offload* e aplicando LoRA em atenção), permitindo *smoke tests* em 1× GPU de 24 GB. Para o checkpoint final continua obrigatório **BF16 16-bit**.
  - **Servir em inferência:** `vLLM` (com Automatic Prefix Caching) e `SGLang` (com RadixAttention + parser oficial `qwen4_detector.py` + decodificação especulativa via cabeça MTP nativa) suportam `Qwen4-35B-A3B` em FP8 (~35–40 GB, cabe em 1× H100) ou BF16.

Ver detalhes completos de `target_modules` e `Qwen4ChatEncoder.render_tokens_and_labels(...)` em [PHASE4_QWEN4_ARCHITECTURE_NOTES.md](PHASE4_QWEN4_ARCHITECTURE_NOTES.md).

---

## 2. Estratégia de Pós-Treino de Fronteira: *On-Policy Context Distillation* (OPCD) + SFT Factual

A auditoria cega da Fase 3 (`v1.4`, [PHASE3_V14_BLIND_AUDIT.md](PHASE3_V14_BLIND_AUDIT.md)) mostrou exatamente o limite da receita clássica (SFT estático pequeno + DPO offline): mesmo sem *likelihood displacement*, persistiu uma lacuna de fluência quotidiana pt-PT multi-turno face a modelos pré-treinados em pt-PT (`AMALIA-9B`).

A literatura de pós-treino de 2025–2026 (Thinking Machines Lab — *On-Policy Distillation*, *On-Policy Context Distillation* / OPCD, e `GKDTrainer` no Hugging Face `TRL`) aponta uma receita de **3 camadas** que resolve esta limitação preservando 100% a Regra 2 em arquiteturas MoE:

### Arquitetura da Receita Recomendada para o `CAMÕES-35B`

1. **Camada 1 — SFT Cirúrgico de Factos de Portugal & Linguística Humana (`train_on_responses_only` nativo via `Qwen4ChatEncoder.render_tokens_and_labels`):**
   - **Objetivo único:** injetar o que o `Qwen4-35B-A3B` **não consegue produzir só com um *system prompt*** — factos verificados de Portugal (`Wikidata CC0`, `PT-Culture_Data`, `dados.gov.pt`, `Your Europe`, `Bagaço3` temático PT), linguística humana (`amalia-llm/ptpt-linguistics-if`, `desacordo_ortografico`), e *self-replay* técnico (`>= 10%` *tool-calling*, matemática, SWE, IF multi-turno nos 3 níveis de `reasoning_effort`: `off`, `low`, `high`).
   - **Dados:** `pilot_2k.jsonl` primeiro → escala para `sft_pool_24k.jsonl` com respostas geradas *on-policy* pelo próprio `Qwen4-35B-A3B` (ver orçamento em §3).

2. **Camada 2 — *On-Policy Context Distillation* (OPCD / Reverse KL com LoRA via `TRL GKDTrainer` ou `Tinker`):**
   - **Mecanismo:** o **estudante** (`Qwen4-35B-A3B + LoRA`, **sem** *system prompt* pt-PT) gera os seus próprios *rollouts* nos prompts multi-turno dos Blocos A/B/C/G; o **professor** (o **próprio `Qwen4-35B-A3B` base congelado com o *system prompt* pt-PT AO90 + exemplos de registo em contexto**) avalia cada token exato gerado pelo estudante e atualiza o LoRA minimizando a **divergência KL reversa** ($\text{KL}(p_{\text{student}} \parallel p_{\text{teacher}})$, configurável diretamente em `TRL GKDTrainer` com `lmbda=1.0` e `beta=1.0`).
   - **Por que resolve simultaneamente a Regra 2 e o teto da `v1.4`:**
     - **Zero *exposure bias* multi-turno (`P3B3`):** supervisiona exatamente as trajetórias onde o estudante começa a derivar para pt-BR nos turnos 2–4 (*forking tokens* como *"estou faz..."* vs *"estou a faz..."*, *"celular"* vs *"telemóvel"*, *"acção"* vs *"ação"*).
     - **Proteção automática de inteligência e *routing* MoE:** em matemática, código, inglês e XML `<tool_call>`, o professor e o estudante têm distribuições quase idênticas (`KL ≈ 0`), gerando gradiente mínimo fora do estilo/variedade pt-PT.
     - **Soberania legal 100% `Apache-2.0`:** é *self-distillation* pura do próprio `Qwen4-35B-A3B` (nenhum professor proprietário nem zona cinzenta).
     - **Eficiência com LoRA:** estudos recentes mostram retenção próxima de *full fine-tuning* com `rank 16–32` e `9×–30×` menos computação do que RL/GRPO com recompensas esparsas, e resolve a questão da tabela PLE congelada (empurrando as camadas de atenção + `shared_expert` a corrigir de forma precisa quaisquer colocações pt-BR vindas da camada 2).
   - **Alternativa gerida sem gestão de cluster GPU:** a plataforma **Tinker** (Thinking Machines Lab) expõe primitivas programáticas (`forward_backward`, `optim_step`, `sample`) desenhadas especificamente para **OPCD com LoRA** e faturadas ao token + armazenamento de checkpoints (`~$0,10/GB/mês`). Vale a pena comparar custo/disponibilidade de `Qwen4-35B-A3B` no Tinker vs `TRL GKDTrainer` em 1× H200 / 2× H100.

3. **Camada 3 — DPO+RPO Cirúrgico (Apenas se o Gate Pós-OPCD ainda mostrar *drift* residual em `P3B3@1024`):**
   - Pares *on-policy* sobre `dpo_pool_4k.jsonl` (`0%` Bloco D metalinguístico), âncora RPO (`loss_weights=[1.0, rpo_alpha]`), margem controlada (`+1,0 a +1,8`), `beta >= 0,15`, seguido de auditoria pré-AO90 + 2 juízes distintos + leitura humana cega de 100 conversas (Regra 3).

---

## 3. Orçamento Real Verificado (Dezembro 2026) — API OpenRouter vs GPU vs Deucalion

### A. Preços ao Vivo no OpenRouter (verificados em `/api/v1/models` a 2026-12-17)

| Modelo (ID OpenRouter) | Papel no Projeto CAMÕES | Input (`/1M` tok) | Output (`/1M` tok) | Contexto | Notas |
|---|---|---:|---:|---:|---|
| **`qwen/qwen4-35b-a3b`** | **Baseline + Gerador *on-policy*** | **`$0,020`** | **`$0,150`** | `1M` | Suporta `reasoning`, `tools`, `structured_outputs`. Perfil pronto em [qwen4_35b_openrouter.yaml](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/configs/models/qwen4_35b_openrouter.yaml). |
| `deepseek/deepseek-v4.1-flash-1214:batch` | Juiz LLM #1 (família DeepSeek, económico) | `$0,050` | `$0,150` | `1M` | Ideal para triagem em massa / *bake-off*. |
| `deepseek/deepseek-v4-pro-0813` | Juiz LLM #1 de fronteira (auditoria cega A/B) | `$0,660` | `$1,980` | `1M` | Família distinta de Qwen e GLM. |
| `z-ai/glm-5.3-flash:batch` | Juiz LLM #2 (família GLM, económico) | `$0,023` | `$0,068` | `1M` | Excelente relação custo/qualidade em batch. |
| `z-ai/glm-5.2` | Juiz LLM #2 de fronteira (auditoria cega A/B) | `$0,620` | `$2,420` | `1M` | Família distinta de Qwen e DeepSeek. |
| `openai/gpt-oss-120b:batch` | Juiz LLM #3 opcional (`Apache-2.0`) | `$0,030` | `$0,136` | `128k` | Alternativa aberta ultra-barata para 3.º juiz. |

### B. Estimativa de Custo Completo da Geração *On-Policy* & Avaliação (via OpenRouter)

| Etapa | Volume estimado | Custo OpenRouter estimado |
|---|---|---:|
| **1. Baseline *zero-shot* completo `Qwen4-35B-A3B`** (10+ benchmarks) | ~2M in + ~1,5M out | **`~$0,27`** |
| **2. Geração *on-policy* `pilot_2k.jsonl`** (`2 000` conversas) | ~2M in + ~2M out | **`~$0,34`** |
| **3. Geração *on-policy* `sft_pool_24k.jsonl`** (`24 000` conversas) | ~24M in + ~24M out | **`~$4,08`** |
| **4. *Best-of-3* para `dpo_pool_4k.jsonl`** (`12 000` rollouts) | ~10M in + ~10M out | **`~$1,70`** |
| **5. *Bake-off* + 2 Juízes distintos de fronteira** (`DeepSeek-V4` + `GLM-5`, 500 pares) | ~1,5M in + ~0,4M out | **`~$1,50–$2,50`** |
| **SUBTOTAL DADOS + BASELINE + JUÍZES** | — | **`~$8–$9` (~€7–€8)** |

> **Conclusão operacional:** separar **geração/avaliação via OpenRouter (`< €9` no total)** de **treino BF16 LoRA em GPU dedicada** elimina 100% do tempo ocioso de GPU em inferência!

### C. Custo de GPU para Treino BF16 LoRA (`105,84 GiB` pesos → `1× H200 141 GB` ou `1× B200 180 GB`)

| Fornecedor (dez. 2026) | `1× H200 (141 GB)` | `1× B200 (180–192 GB)` | Faturação |
|---|---:|---:|---|
| **RunPod** | `$3,59/h` (Comm) · `$5,29/h` (Secure) | `$5,98/h` (Comm) · `$8,99/h` (Secure) | Por segundo, sem compromisso |
| **Modal** | `$4,54–$4,99/h` | `~$6,25/h` | *Serverless* ao segundo (0 ociosidade) |
| **Vast.ai** | `$3,29–$4,96/h` (mediana) | `$7,59–$8,13/h` (mediana) | *Marketplace* P2P |
| **FCT / Deucalion & BSC AI Factory (Portugal/EU)** | **€0** (acesso competitivo A2/A3) | **€0** (EuroHPC / AI Factories) | Concursos periódicos FCT/FCCN para projetos de ciência aberta e IA em português |

- **Orçamento realista total para o `CAMÕES-35B-v0` em cloud comercial:**
  - Piloto `2k` (~1–1,5h em `1× H200`): **`~$5–$8`**
  - Treino completo SFT `24k` + OPCD/DPO `4k` + avaliação BF16 local (~5–8h em `1× H200`): **`~$22–$40`**
  - **Total de ponta a ponta (geração + juízes + piloto + treino completo BF16):** **`~$35–$57` (~€32–€52)** — ou praticamente apenas os `~€8` da API se submetermos candidatura de computação aberta via **FCT/Deucalion / AI Factory**!

---

## 4. Novos Benchmarks PT-PT Descobertos e Registados (`78 → 83` Fontes)

A varredura complementar do Hugging Face Hub identificou 5 benchmarks pt-PT relevantes (todos registados em Tier `E` — `eval_only` + descontaminação — em [phase4_35b_sources.yaml](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/configs/data/phase4_35b_sources.yaml)):

1. **`duarteocarmo/ptcore-eval` (`PTCORE`)**: suite padronizada *CORE-style* de escolha múltipla em pt-PT (`alba_mcq`, `cultura_viva_pt_mcq`, `openbookqa_mt_pt`, `portugal_basic_qa`, exames).
2. **`amalia-llm/aime-2024-ptpt` (`30` problemas)**: benchmark de ouro para validar a preservação do modo **`reasoning_effort="high"`** no `Qwen4-35B-A3B` (Regra 2).
3. **`amalia-llm/aime-1983-2024-ptpt` (`930` problemas)** e **`amalia-llm/hendrycks-math-ptpt` (`~12,5k` problemas)**: suites matemáticas avançadas em pt-PT (sem licença explícita no cartão → estritamente avaliação e descontaminação, nunca treino).
4. **`amalia-llm/SCIERC-PT`**: extração de informação científica (NER/relações) em pt-PT (`amalia-bench`).

*(Foram igualmente inspecionados `MaNmAxImO/arquivo-pt-news-index` — metadados sem licença com notícias de 2007–2008 em pré-AO90 — e `rzayanov/pt_PT-agnes-ljspeech` — 566 frases TTS sintéticas —, ambos corretamente descartados do treino.)*

---

## 5. Sequência Recomendada de Execução (Baixo Risco, Máximo Retorno)

1. **Hoje / Custo `~$0,27`:** Correr o **baseline *zero-shot*** do `Qwen/Qwen4-35B-A3B` via [qwen4_35b_openrouter.yaml](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/configs/models/qwen4_35b_openrouter.yaml) (`pt_c`, `alba_mcq`, `cultura_viva`, `pt_exams`, `p3b3@1024`, `tool_calling_pt`, `math_500_pt`, `xstest_ptpt`) para medir exatamente o ponto de partida `Base` vs `AMALIA-9B`.
2. **A seguir / Custo `~$0,34` + `~$1` juízes:** Gerar respostas *on-policy* para `data/phase4/prompt_pool_v0/pilot_2k.jsonl` via OpenRouter (com destilação de contexto pt-PT AO90) e correr o *bake-off* de juízes (`DeepSeek-V4` + `GLM-5`).
3. **1.º Ensaio GPU (`~$6–$8` em `1× H200`):** Comparar num piloto controlado sobre `pilot_2k`: **(A) SFT clássico** vs **(B) SFT factual + OPCD (`TRL GKDTrainer`, Reverse KL `lmbda=1.0, beta=1.0`)** no placar completo + `P3B3@1024` + pré-AO90 + leitura humana cega.
4. **Escala (`~$25–$40` ou Deucalion FCT):** Escalar a receita vencedora para `sft_pool_24k.jsonl` + `dpo_pool_4k.jsonl`, validar com **2 juízes distintos + leitura humana cega de 100 conversas (Regra 3)** e publicar `CAMÕES-35B` em `BF16` + GGUFs derivados.
