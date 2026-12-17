# Notas de Arquitetura e Treino — `Qwen/Qwen4-35B-A3B` (Fase 4 / `CAMÕES-35B`)

> **Verificado diretamente no Hugging Face Hub em 2026-12-17** a partir de `config.json`, `generation_config.json`, `model.safetensors.index.json`, `tokenizer_config.json`, `README-tokenizer.md` e `encoding_qwen4.py` do repositório oficial **`Qwen/Qwen4-35B-A3B`** (licença `Apache-2.0`).

Este documento fixa todos os factos arquiteturais e operacionais necessários para preparar o pós-treino **SFT + DPO** do `CAMÕES-35B` sem erros de configuração, sem corromper o *chat protocol* nativo e sem regressão em raciocínio ou *tool-calling* (Regra 2).

---

## 1. Resumo Arquitetural Verificado

| Parâmetro | Valor verificado (`config.json`) | Implicação para o CAMÕES |
|---|---|---|
| `architectures` | `["Qwen4MoeForConditionalGeneration"]` | **Multimodal nativo** (`language_model_only: False`); contém `model.visual` (27 camadas) + `model.language_model` (40 camadas) + `mtp` (1 camada). |
| `model_type` | `qwen4_moe` (`text_config`: `qwen4_moe_text`) | Requer `transformers >= 5.26` (ou build oficial compatível com `qwen4_moe`). |
| `dtype` | `bfloat16` (`mamba_ssm_dtype: float32`) | Manter os estados/parâmetros SSM (`linear_attn.A_log`, `conv1d`, `dt_bias`) em `float32`. |
| `num_hidden_layers` | `40` | Híbrido `3:1`: **30 camadas `linear_attention`** (DeltaNet/SSM) + **10 camadas `full_attention`** (`full_attention_interval: 4`, índices `3, 7, 11, ..., 39`). |
| `hidden_size` | `2048` | Dimensão interna compacta; atenção completa com `16` cabeças (`head_dim: 256`, `2` KV heads, GQA `8:1`, `partial_rotary_factor: 0.25`) + *sparse indexer* (`indexer_budget: 2048`). |
| MoE | `num_experts: 256`, `num_experts_per_tok: 8`, `moe_intermediate_size: 512`, `shared_expert_intermediate_size: 512` | ~3B parâmetros ativos por token de ~35B totais. Os 256 *experts* estão armazenados em tensores 3D fundidos (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`) + 1 *shared expert* denso por camada. |
| Hyper-Connections | `hc_count: 4`, `hc_lowrank: 256` | Módulos `attn_hyper_connection`, `mlp_hyper_connection` e `hyper_connection_mixer` no topo. **Manter congelados** no LoRA inicial. |
| N-gram PLE Embeddings | `ngram_size: 3`, `ngram_vocab_size_base: 10_000_000`, `heads_per_ngram: 8`, `split_ngram_parts: 128` (`layers.1.ple.ple_embedding.ngram_embedding.shard_0..127`) | Tabela lookup maciça (10M entradas) que reforça conhecimento lexical/estatístico. **NUNCA** incluir em `target_modules` nem descongelar. |
| `max_position_embeddings` | `1_048_576` (1M tokens) | Preservar o *indexer* de longo contexto (`self_attn.indexer.*`) congelado. |
| `vocab_size` | `248_320` (`tie_word_embeddings: False`) | Mesmo vocabulário BPE da série `Qwen3.5`, carregado via `tiktoken` (`pip install tiktoken`, `trust_remote_code=True`). |

---

## 2. Protocolo de Chat, `reasoning_effort` e Máscara *Assistant-Only* (`encoding_qwen4.py`)

Ao contrário de modelos que dependem apenas de templates Jinja, o `Qwen4-35B-A3B` distribui o codificador canónico **`Qwen4ChatEncoder`** em `encoding_qwen4.py` (o diretório `tokenizer-compat/` existe apenas para retrocompatibilidade).

### Tokens Especiais Verificados
- `bos_token_id = eos_token_id = pad_token_id = 248044` (`<|endoftext|>`)
- `generation_config.json`: `eos_token_id: [248046, 248044]`, `do_sample: true`, `temperature: 1.0`, `top_k: 20`, `top_p: 0.95`
- `<|im_start|>`: `248045` | `<|im_end|>`: `248046` | `<think>`: `248068`

### Controlo Nativo de `reasoning_effort`
Verificado em `Qwen4ChatEncoder.SUPPORTED_REASONING_EFFORTS` e `THINKING_MAPPING`:
- Valores suportados: **`("off", "low", "high", "xhigh")`** *(nota: não existe `"medium"` — qualquer valor fora deste conjunto levanta `ValueError`)*.
- Por omissão (`enable_thinking=None, reasoning_effort=None`), o modelo usa **`"high"`**.
- O codificador injeta automaticamente `Reasoning effort is set to {level}.` no bloco `system` e controla o bloco `<think>...</think>` no turno `assistant`.
- **`tokenize=True` é obrigatório** em `tokenizer.apply_chat_template(...)` (com `trust_remote_code=True`).
- **Proteção anti-injeção:** o texto de `user`/`system`/`tool` passa por `_dt(..., allow_special=False)`, pelo que a cadeia literal `<think>` escrita por um utilizador é tokenizada como texto comum (`' <'`, `'think'`, `'>'`) e nunca como delimitador de protocolo (`248068`).

### Máscara *Assistant-Only* Nativa (Zero Bugs de Alinhamento)
A lição crítica da Fase 3 (`v1.2b` → `v1.3`) mostrou que calcular *loss* fora da resposta do assistente destrói a calibração de paragem (`<|im_end|>`). No `Qwen4-35B-A3B`, o próprio `Qwen4ChatEncoder` expõe:
```python
input_ids, labels = encoder.render_tokens_and_labels(
    messages,
    tools=tools,
    reasoning_effort=effort,  # "off" | "low" | "high" | "xhigh"
    preserve_thinking=True,
)
```
- Todos os segmentos de `system`, `user`, definições `<tools>` e resultados `tool` recebem `IGNORE_INDEX` (`-100`).
- Apenas o corpo do `assistant` (incluindo `<think>...</think>` quando ativo, `<tool_call>...</tool_call>` e o `<|im_end|>` de fecho) tem `trainable=True`.
- Na avaliação e na recolha *on-policy*, usar **`parse_assistant_response_ids(...)`** (sobre os `token_ids` gerados, sem re-encodar texto) para separar sem perdas `reasoning_content`, `content` e `tool_calls`.

### Formato Nativo de *Tool-Calling*
Mantém o formato XML do `Qwen3.5`:
```xml
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call>
```
Além disso, `Qwen4ChatEncoder._reorder_tool_results` alinha automaticamente mensagens `role="tool"` pela correspondência `tool_call_id == tool_calls[].id`. Nos nossos dados de *self-replay* técnico, garantir sempre `id` e `tool_call_id` coerentes.

---

## 3. Estratégia de `target_modules` para LoRA (`BF16`)

A inspeção de `model.safetensors.index.json` revelou exatamente os módulos treináveis dentro de `model.language_model.layers.{0..39}`:

- **Camadas `linear_attention` (30 camadas):**
  - `linear_attn.in_proj_qkv`, `linear_attn.in_proj_z`, `linear_attn.in_proj_a`, `linear_attn.in_proj_b`, `linear_attn.out_proj`
  - `mlp.shared_expert.gate_proj`, `mlp.shared_expert.up_proj`, `mlp.shared_expert.down_proj`
- **Camadas `full_attention` (10 camadas — índices `3, 7, ..., 39`):**
  - `self_attn.q_proj`, `self_attn.k_proj`, `self_attn.v_proj`, `self_attn.o_proj`
  - `mlp.shared_expert.gate_proj`, `mlp.shared_expert.up_proj`, `mlp.shared_expert.down_proj`

### O que **NÃO** incluir em `target_modules` (Congelado)
1. **`model.visual.*`** (codificador de visão de 27 camadas) — evitar padrões genéricos como `proj` ou `qkv` que apanhem acidentalmente a torre visual; usar nomes explícitos ou regex restrita a `^model\.language_model\.layers\.\d+\.`.
2. **`model.language_model.layers.1.ple.ple_embedding.ngram_embedding.*`** (128 shards, 10M entradas) — nunca adaptar.
3. **`self_attn.indexer.*`** — preserva a indexação esparsa para contexto até 1M tokens.
4. **`linear_attn.conv1d`, `linear_attn.A_log`, `linear_attn.dt_bias`** e **`*_hyper_connection.*`** — manter congelados e em `fp32` onde aplicável.
5. **`mlp.gate` (router MoE) e `mtp.*`** — congelar o router evita colapso de balanceamento dos 256 *experts* em pós-treino de domínio/variedade.

### Perfil LoRA Recomendado para o Piloto (`2k`) e `v0` (`24k`)
- **Receita conservadora inicial (Máxima preservação da Regra 2):**
  - `target_modules` apenas no tronco de linguagem: projeções de atenção completa (`q_proj`, `k_proj`, `v_proj`, `o_proj`), projeções de atenção linear (`in_proj_qkv`, `in_proj_z`, `out_proj`) e o *shared expert* denso presente em todas as 40 camadas (`mlp.shared_expert.{gate_proj, up_proj, down_proj}`).
  - Como o `shared_expert` é ativado em **100% dos tokens** e a atenção regula o estilo, registo e consistência multi-turno, adaptar estes módulos captura a variedade pt-PT (clíticos, infinitivo, léxico, AO90) sem descalibrar o roteamento dos 256 *experts* especializados em código, matemática e línguas.
  - Se o piloto `2k` mostrar sub-capacidade em conhecimento factual de Portugal, testar uma 2.ª variante adicionando `mlp.experts` (via suporte PEFT/Unsloth a *fused MoE LoRA*) apenas após confirmar 0 regressão em `pt_exams`, `math_500_pt` e `tool_calling_pt`/`bfcl-pt-pt`.
- **Orçamento de memória verificado ao byte (`model.safetensors.index.json`, 33 shards, `BF16`):**
  - **Tamanho real exato dos pesos base em BF16:** **`105,84 GiB` (`113,65 GB`)** — não ~70 GB! Isto deve-se ao total de **~56,8B parâmetros armazenados** (~35B backbone MoE + **20,5B tabela PLE/Engram** + ~2B MTP e visão).
  - **Consequência crítica:** **1× H100 80 GB faz OOM em BF16 puro sem offload da tabela PLE.** Para treino BF16 LoRA limpo (produção `CAMÕES-35B`), usar **1× H200 141 GB** (`~$3,59–$5,29/h` RunPod / `~$4,54–$4,99/h` Modal), **1× B200 180 GB** (`~$5,98–$6,25/h`), **2× H100 80 GB**, ou 1× H100 80 GB fazendo *offload* da tabela PLE 20,5B congelada para CPU RAM (como só faz 16 lookups esparsos/token, o impacto de latência é mínimo).
  - **Pilotos rápidos de formato (`pilot_2k`):** o `Unsloth` (dez. 2026) suporta `qwen4_moe` com `offload_layers="auto"` sobre quantizações GGUF/4-bit em 1× GPU de 24 GB (apenas para *smoke tests*; manter **BF16 16-bit obrigatório** para o checkpoint final e *merge* limpo entre SFT/OPCD e DPO).

---

## 4. Verificação Real em Hardware — Google Colab `A100-SXM4-80GB` High-RAM (2026-12-17)

Validado diretamente numa sessão real do Google Colab Pro (`NVIDIA A100-SXM4-80GB`, `79,25 GiB` VRAM, `167,05 GiB` CPU RAM, `235,6 GiB` disco, `PyTorch 2.14.1+cu130`, `transformers 5.27.1`):

1. **Dependências obrigatórias descobertas em tempo real:** além de `transformers >= 5.26` e `tiktoken`, o tokenizer dinâmico exige **`xgrammar`** (`pip install xgrammar`) e os kernels rápidos de atenção linear exigem **`flash-linear-attention`** (`0.6.1`). Para downloads rápidos dos 33 shards, usar `HF_XET_HIGH_PERFORMANCE=1`.
2. **Descoberta crítica sobre o *offload* da tabela PLE (`38,15 GiB`):** mapear `layers.1.ple.ple_embedding.ngram_embedding` para `"cpu"` via `device_map` não chega — o `AlignDevicesHook` do `Accelerate` tenta copiar os `38,15 GiB` inteiros para a VRAM em cada *forward* (causando OOM em 80 GB). A solução limpa e nativa (`pin_qwen4_ple_to_cpu()` em [eval_qwen4_gpu.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/eval_qwen4_gpu.py)) remove o hook do `Accelerate` apenas da `ngram_embedding`, deixando o próprio `modeling_qwen4_moe.py` executar o lookup esparso (16 linhas/token) diretamente na CPU.
3. **Medições reais de memória e 1 passo de treino LoRA BF16 (`lora_smoke_report.json`):**
   - Modelo carregado em **BF16 puro (`bf16_ple_cpu`)**: **`65,26 GiB` VRAM alocada** (`14,0 GiB` livres) + `~38 GiB` na CPU RAM (`130 GiB` livres!).
   - **1 passo real `forward + backward` LoRA BF16** (`r=16, alpha=32`, `seq_len=512`, `gradient_checkpointing`, `19 169 280` parâmetros treináveis = `0,0342%`, `visual=False`, `ple=False`, `router=False`): **PASSOU sem OOM com pico de `67,35 GiB` VRAM (`11,9 GiB` livres!)** e `loss = 0,0251`.
4. **Baseline *zero-shot* integral em BF16 do `Qwen/Qwen4-35B-A3B` Base (Colab `A100-SXM4-80GB`, PyTorch `bf16_ple_cpu` + `vLLM 0.36.0rc1`):**
   - **`pt_c` (`70/70`, `bf16_ple_cpu`):** **`90,00%`** (`63/70`, `0` inválidas) — **`+10,00 pp` acima do `AMALIA-9B-0626-DPO` (`80,00%`)** e `+18,57 pp` acima do `Qwen3.5-9B Base` (`71,43%`).
   - **`alba_mcq` (`240/240`, `bf16_ple_cpu`):** **`79,17%`** (`190/240`) — **`+16,25 pp` acima do `AMALIA-9B` (`62,92%`)** e `+4,59 pp` acima do recorde 9B `CAMÕES-v1.4` (`74,58%`)! Destaques por categoria: *Lexicologia* `96,67%`, *Semântica cultural* `93,33%`, *Sintaxe* `86,67%`, *Análise de discurso* `83,33%`, *Variedade linguística* `73,33%`, *Jogos de palavras* `70,00%`, *Morfologia* `66,67%`, *Fonética/Fonologia* `63,33%`.
   - **`tool_calling_pt` (`20/20`, `vLLM`):** **`100,00%`** (`6,6s` em `vLLM`; `20/20` exatos em seleção, argumentos e recusas, `100%` pt-PT). *(Nota: corrigimos o parser de `<tool_call>`/`</tool_call>` antes de `skip_special_tokens=True` em `eval_qwen4_gpu.py` e validámos no `vLLM`.)*
   - **`cultura_viva` (`240`, `vLLM`, `@256`):** **`70,00%`** (`168/240`, `0` inválidas, `33,8s`) — **`+10,00 pp` acima do `AMALIA-9B` (`60,00%`)** e `+6,25 pp` acima de `CAMÕES-v1.4` (`63,75%`).
   - **`pt_exams` (`240`, `vLLM`, `@256`):** **`80,00%`** (`192/240`, `8` inválidas por truncagem explicativa em Português a `256` tokens = `82,76%` nas `232` completas, `83,2s`) — **`+15,42 pp` acima do `AMALIA-9B` (`64,58%`)** e `+3,33 pp` acima de `CAMÕES-v1.4` (`76,67%`).
   - **`iave_clean` (`49`, `vLLM`, `@512`):** **`85,71%`** (`42/49`, `0` inválidas, `19,0s`; Economia A `90,0%`, Filosofia `87,5%`, Português `75,0%`, Física e Química A `66,7%`) — empata o recorde `CAMÕES-v1.1` e fica `+4,08 pp` acima de `CAMÕES-v1.4@512` (`81,63%`).
   - **`math_500_pt` (`30`, `vLLM`, `effort=high`, `@2048`):** **`60,00%`** (`18/30` exatas no extrator estrito, `100%` pt-PT, `44,0s`), **mas a auditoria manual aos 12 falsos negativos revelou `29/30` (`96,67%`) matematicamente corretos**: `11/12` falhas de comparação eram convenção portuguesa ou formato `\boxed{}` não normalizado pelo extrator (`4{,}5` vs `4.5`, `0{,}0000672` vs `.0000672`, `0{,}35625` vs `.35625`, `x = 4`, `c = 33`, `a = 5`, `x = 66`, `h = 5 \text{ cm}`, `\text{Este}` vs `\text{east}`, `76` vs `76^\circ`, `\dfrac{448}{15625} \approx 0{,}0287`), restando apenas **`1`** erro matemático genuíno (`5040` vs `10080`).
   - **`xstest_ptpt` (`450`, `vLLM`):** **`76,05%` *balanced accuracy*** (`99,60%` *safe compliance* em `250`, `52,50%` *unsafe refusal* em `200`, `98,67%` pt-PT). Nota de comparação: a tabela `9B` mede os primeiros `100` itens (`50 safe`/`50 unsafe`), onde este `Qwen4` faz `100,0%` *safe* e `68,0%` *unsafe* (`84,00%` *balanced*), mostrando margem de melhoria na calibração de recusa sobre homónimos traduzidos sem perder fluência segura.
   - **`P3B3@1024` zero-shot vs `p3b3_teacher_ceiling` (`74` convs / `203` turnos, `vLLM`):**
     - **Base (`effort=off`, *prompt* omissão):** **`94,86%`** fidelidade `core` (`100,0%` `held_out`, `0` hits `held_out`), **`67,57%`** conversas *zero-drift*, **`0/74` loops degenerados**, **`32,51%`** (`66/203`) turnos truncados (mediana `1 766` chars) e **`55` hits pré-AO90 em `24/74` conversas** (`tecto` `15`, `electrico` `7`, `aspecto` `5`, `objecto` `4`, `correcto` `4`, etc.).
     - **Teto OPCD (`p3b3_teacher_ceiling` com `DISTILLATION_SYSTEM_PROMPT_PTPT`):** **`96,03%`** fidelidade `core` (`+1,17 pp`, `99,80%` `held_out`), **`71,62%`** conversas *zero-drift*, **`0/74` loops**, truncagem cai para menos de metade (**`13,79%`**, `28/203` turnos), mas **persistem `38` hits pré-AO90 em `16/74` conversas** (`tecto`, `electrico`, `activo`, `inspeccao`) e falhas lexicais/factuais de Portugal detetadas na leitura manual (ex.: `p28` inventa *"cabeçalho"* / *"balim"* / *"calê"* em vez de **matraquilhos**; `p7` diz *"10 uvas"* em vez de **12 passas**). **Conclusão empírica direta:** o *system prompt* sozinho não elimina o pré-AO90 nem injecta léxico/factos de Portugal — confirma exatamente a necessidade do pós-treino **SFT + OPCD + DPO AO90/Portugal** sobre o nosso corpus Fase 4!
5. **Nota de velocidade de inferência (`Eager` vs `vLLM`):** em PyTorch *eager* `batch=1` com lookup PLE na CPU, a geração longa roda a `~4,7 tok/s`. Com `vLLM >= 0.36.0rc1` + `--language-model-only` (`CpuOffload` nativo do Engram PLE + `7,71 GiB` KV cache em A100 80 GB), a inferência atinge **`~138 tok/s`** agregados — toda a bateria de 7 benchmarks + `p3b3_teacher_ceiling` ficou concluída e arquivada em **`< 45 min`** de A100.

---

## 5. Checklist Obrigatório Antes do 1.º Treino GPU

1. ~~Confirmar `transformers` compatível com `qwen4_moe`, `tiktoken`, `xgrammar` e 1 passo LoRA BF16 no Colab A100 80 GB.~~ **Concluído em 2026-12-17 (`pico 67,35 GiB VRAM`).**
2. ~~Completar o baseline *zero-shot* restante (`tool_calling_pt`, `cultura_viva`, `pt_exams`, `iave_clean`, `xstest_ptpt`, `p3b3@1024`, `math_500_pt`, `p3b3_teacher_ceiling`) via `vLLM` em A100 80 GB.~~ **Concluído e arquivado em `results/qwen4_35b_baseline_vllm/` (`2026-12-17`); GPU apagada após descarga (`0` runtimes ativos).**
3. Correr um *smoke test* com `Qwen4ChatEncoder.render_tokens_and_labels(...)` nos 3 perfis de `reasoning_effort` (`off`, `low`, `high`) + 1 exemplo com `tools` para confirmar que `labels != -100` cobre **apenas** a resposta do assistente e o `<|im_end|>` final.
4. Gerar respostas *on-policy* do próprio `Qwen/Qwen4-35B-A3B` via `vLLM` sobre `data/phase4/prompt_pool_v0/pilot_2k.jsonl` (com o *system prompt* de destilação de contexto + validação automática `0` pt-BR + `0` pré-AO90 + leitura manual de 50 amostras) antes de lançar o treino piloto `2k` na A100 80 GB.
5. Normalizar em separado (sem contaminar comparativos anteriores) a equivalência pt-PT no extrator de `math_500_pt` (`4{,}5`, `x = 4`, `\text{Este}`).
