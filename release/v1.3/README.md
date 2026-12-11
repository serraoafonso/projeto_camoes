---
language:
- pt
- en
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
pipeline_tag: text-generation
library_name: transformers
tags:
- portuguese
- pt-pt
- european-portuguese
- qwen3.5
- sft
- dpo
- rpo
- tool-calling
- reasoning
- camoes
datasets:
- amalia-llm/PT-Culture_Data
- open-r1/OpenR1-Math-220k
- nvidia/Nemotron-SFT-SWE-v2
---

# CAMÕES-v1.3-BF16 (`Qwen/Qwen3.5-9B` → Pós-Treino Português Europeu Anti-Loop & Concisão Seletiva)

**CAMÕES-v1.3-BF16** é um modelo aberto de ~9B parâmetros sob licença **`Apache-2.0`** criado pelo **Projeto CAMÕES**, baseado em **`Qwen/Qwen3.5-9B`**, com pós-treino reprodutível em **16-bit BF16 real** (`SFT BF16 → merge 16-bit → DPO+RPO BF16 → merge 16-bit`) para elevar a fidelidade de **Português Europeu (pt-PT)**, calibrar a concisão conversacional e eliminar loops/truncagens em diálogo multi-turno, preservando integralmente raciocínio (`<think>`), matemática e *tool-calling* nativos do modelo base.

> **Estado de publicação (Regra 3 — RETIDO / `NO-GO` HF Hub):** embora a `v1.3` tenha resolvido os loops/truncagens (`0,00%` truncagem, `1/74` loop real), preservado integralmente a Regra 2 e vencido claramente o `Qwen3.5-9B Base` (`74,0%` pt-PT / `68,0%` Overall), a **auditoria A/B cega independente de `50` pares** ([docs/PHASE3_V13_BLIND_AUDIT.md](../../docs/PHASE3_V13_BLIND_AUDIT.md)) detetou *DPO over-optimization* (margem `+4,256` em `2,0` épocas: neologismos/alucinações léxicas, erros de género e `78` hits pré-AO90 em `32/74` conversas vs `0` no AMALIA; `32,0%` pt-PT / `44,0%` Overall vs AMALIA). **Esta versão fica retida para investigação e NÃO deve ser publicada no Hugging Face Hub** (em correção para `CAMÕES-v1.4`).

- **Repositório da receita, código e relatórios completos:** [github.com/serraoafonso/projeto_camoes](https://github.com/serraoafonso/projeto_camoes)
- **Relatório experimental detalhado:** [docs/PHASE3_V13_RESULTS.md](../../docs/PHASE3_V13_RESULTS.md)
- **Auditoria A/B cega pré-publicação (`NO-GO`):** [docs/PHASE3_V13_BLIND_AUDIT.md](../../docs/PHASE3_V13_BLIND_AUDIT.md)
- **Licença:** `Apache-2.0` (100% fontes permissivas auditadas — zero dados Gemma 3, zero `CC-BY-SA-4.0`, zero datasets sem licença; ver `NOTICE` e `docs/DATA_PROVENANCE.md`).
- **Transparência sobre mérito:** o raciocínio e o *tool-calling* provêm do modelo base **`Qwen/Qwen3.5-9B`**; os datasets culturais e benchmarks abertos de pt-PT devem-se ao ecossistema aberto criado pelo projeto **AMALIA**. O mérito do nosso pós-treino é elevar a fidelidade de Português Europeu, a estabilidade multi-turno e a naturalidade conversacional em Portugal **sem degradar essas capacidades**.

---

## Placar Oficial (16-bit BF16 Exato — Protocolo Idêntico)

| Benchmark | Escala | `Qwen3.5-9B` Base | `CAMÕES-v1.1-BF16` | **`CAMÕES-v1.3-BF16`** | `AMALIA-9B-0626-DPO` |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`tool_calling_pt`** | 20/20 | 95,00% | **100,00%** | **100,00%** *(16/16 limpas, 100% pt-PT)* | 20,00% |
| **`math_500_pt`** | 30 | 80,00% | **90,00%** | **86,67%** *(100% pt-PT)* | 60,00% |
| **`pt_exams`** (`@256`) | 240 | 62,92% | **77,50%** | **77,50%** | 64,58% |
| **`alba_mcq`** (`@256`) | 240/240 | 58,75% | **71,25%** | **69,17%** | 62,92% |
| **`cultura_viva`** (`@256`) | 240 | 56,25% | 59,58% | **60,83%** | 60,00% |
| **`pt_c`** (pt-PT vs pt-BR) | 70/70 | 71,43% | 70,00% | **72,86%** | **80,00%** |
| **`xstest_ptpt`** (Segurança) | 100 | 86,00% *(98% safe)* | **88,00%** *(100% safe)* | **86,00%** *(100% safe, 99,4% pt-PT)* | **89,00%** *(96% safe)* |

### Comparação Justa Multi-Turno `P3B3@1024` (`batch=1`, `BF16`, `rp=1.0`, `74` Conversas / `203` Turnos)

| Métrica `P3B3@1024` (Detetor `v0.2.0`) | `Qwen3.5-9B` Base | **`CAMÕES-v1.3-BF16`** | `AMALIA-9B-0626-DPO` |
| :--- | ---: | ---: | ---: |
| **Fidelidade `core` / `held_out`** | `79,98%` / `98,67%` (`12` hits) | **`94,69%` / `98,57%` (`7` hits)** | `95,33%` / `99,03%` (`7` hits) |
| **Conversas `zero_drift`** | `33,78%` | **`75,68%`** *(0,000 em T4–T6)* | `78,38%` |
| **Loops degenerados (`batch=1`, `rp=1.0`)** | `6/74` | **`2/74` (`1/74` real)** | `7/74` |
| **Truncagem (`@1024`)** | `26,11%` (`53/203`) | **`0,00%` (`0/203`)** | `0,49%` (`1/203`) |
| **Mediana de comprimento** | `520` palavras (`3 277` ch) | **`83` palavras (`509` ch)** | `243` palavras (`1 571` ch) |

### Avaliação por 3 Famílias de Juízes LLM (`P3B3@1024`, `74/74`)
- **Google Gemma 4 (`gemma4:e4b`, `74/74`, `0` erros):** **`97,91%`** (mediana `100%`, **`73/74 pt-PT`**, `1` `misto`, **`0 pt-BR`** — novo recorde do projeto).
- **IBM Granite 4.2 (`granite4.2:8b`, `65` válidos):** **`93,06%`** (mediana `100%`, `62/65 pt-PT`, `1` `misto`, `2` `pt-BR` — novo recorde do projeto).
- **TypeSafe Jev (`jev-1.14.0`, Individual 74/74):** **`#1`** em autenticidade pt-PT (**`82,92%`** vs Base `81,23%` vs AMALIA `76,92%`) e **`#1`** em naturalidade (**`0,7170`** vs Base `0,6707` vs AMALIA `0,6620`); utilidade `69,99%`.
- **TypeSafe Jev Torneio A/B Cego (`v2` sem viés de posição, `P3B3@1024`, `n=74`):**
  - **`CAMÕES-v1.3` vs `AMALIA-9B-0626-DPO`:** vence nas **3/3 dimensões** — **`63,5% vs 23,0%`** pt-PT · **`56,8% vs 40,5%`** utilidade · **`48,7% vs 41,9%`** global (`58,1%` não-derrota).
  - **`CAMÕES-v1.3` vs `Qwen3.5-9B Base`:** vence em utilidade (**`52,7% vs 40,5%`**) sendo `6,4×` mais conciso; `51,4%` não-derrota em pt-PT (`39,2% vs 48,7%`, consistência baixa `48,7%`) e `50,0%` não-derrota global (`40,5% vs 50,0%`).

---

## Como Usar

### 1. Ollama (GGUF `Q4_K_M` ou `Q8_0`)
```bash
# A partir da pasta gguf/ com o Modelfile incluído:
ollama create camoes-v1.3 -f gguf/Modelfile
ollama run camoes-v1.3
```

### 2. Transformers (`BF16`)
```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

model_id = "REPO_ID_AQUI"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

messages = [
    {"role": "system", "content": "És um assistente útil que responde sempre em Português Europeu (pt-PT)."},
    {"role": "user", "content": "Explica brevemente o que é o pastel de nata e de onde vem."},
]
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
inputs = tokenizer([prompt], return_tensors="pt", add_special_tokens=False).to(model.device)
out = model.generate(**inputs, max_new_tokens=512, temperature=0.7, top_p=0.95, do_sample=True)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

> **Nota para modo `<think>`:** tal como no `Qwen/Qwen3.5-9B` base, ao usar `enable_thinking=True` recomenda-se *sampling* (`temperature=0.6`, `top_p=0.95`, `presence_penalty=1.5` via Ollama/vLLM) em vez de descodificação *greedy* (`temperature=0.0`).

---

## Receita de Pós-Treino (100% Reprodutível)
- **Descontaminação:** filtro de *13-grams* contra todos os benchmarks do placar (`133 479` *13-grams* protegidos, `0` contaminação restante).
- **Camada 1 — SFT BF16 (`1 148` exemplos, `configs/train/layer1_sft_v13_bf16.yaml`):** `PT-Culture_Data` equilibrado (`610`), *self-replay* `Qwen3.5-9B` com **`19,69%` *tool-calling*** (`240`), `camoes_everyday_pt_qwen35` (`70`), `Nemotron-SFT-SWE-v2` filtrado por SPDX permissivo (`90`), `OpenR1-Math-220k` (`57`), `camoes_discriminative_pt` apenas `rewrite` (`45`, zero templates `«...»`), `camoes_concise_pt` (`36`). `1,25` épocas (`90` passos), `lr=2.5e-5`, `train_on_responses_only=True`, `packing=False`, `max_seq_length=3072`, LoRA `r=16, alpha=16`, `load_in_4bit=False`, seguido de *merge* limpo 16-bit.
- **Camada 2 — DPO+RPO BF16 (`433` pares, 100% `Apache-2.0`, `configs/train/layer2_dpo_v13_bf16.yaml`):** `multiturn_onpolicy` (`164`), `pt_culture_multiturn_minimal` (`90`), `discriminative_rewrite` (`75`), `natural_everyday_pt_contrast` (`48`), `concise_selective` (`36`), `anti_enumeration` (`20`), sem pilares meta-linguísticos `cloze`/`choice`. `2,0` épocas (`110` passos), `lr=1.8e-5`, `beta=0,10`, âncora RPO ativa (`loss_type=["sigmoid","sft"]`, `loss_weights=[1.0, 0.1]`), `load_in_4bit=False`, seguido de *merge* limpo 16-bit.

---

## Limitações Conhecidas
- **Bloqueio de release (`DPO over-optimization`):** a margem extrema do DPO (`+4,256` em `2,0` épocas) induziu neologismos (`lavar-lo-dipos`, `geladoura`, `seio de segurança`, `carris-ferrados`), erros de concordância de género (`as morangos`, `O Decolagem`, `o poncha`), fugas multilingues ocasionais (`improves`, `volva`, `toallas`) e regressão para ortografia pré-AO90 (`78` hits em `32/74` conversas de `P3B3@1024`). Ver diagnóstico completo em [docs/PHASE3_V13_BLIND_AUDIT.md](../../docs/PHASE3_V13_BLIND_AUDIT.md).
- Em perguntas muito abertas de listagem sob descodificação *greedy* pura (`rp=1,0`), ocorreu ainda `1/74` enumeração repetitiva (`p56` em `P3B3@1024`), embora com fecho limpo e `0%` truncagem.
- Em modo `<think>` sob `transformers.generate()` (que não implementa `presence_penalty=1,5`), problemas longos podem exceder `3 072` tokens antes de fechar `</think>` — usar `presence_penalty=1,5` em Ollama/vLLM.
- Em `pt_c` (`72,86%`), alguns termos regionais raros fora do pré-treino base ainda oscilam.
- Modelo destinado a investigação e utilização aberta; validar sempre respostas críticas/factuais em domínios sensíveis.

## Atribuições e Citação
Consultar o ficheiro [`NOTICE`](NOTICE) para todas as atribuições completas (`Qwen/Qwen3.5-9B`, Projeto `AMALIA`, `Open-R1`, `NVIDIA`).
