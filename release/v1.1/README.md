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
- tool-calling
- reasoning
- camoes
datasets:
- amalia-llm/PT-Culture_Data
- open-r1/OpenR1-Math-220k
- nvidia/Nemotron-SFT-SWE-v2
---

# CAMÕES-v1.1-BF16 (`Qwen/Qwen3.5-9B` → Pós-Treino Português Europeu)

**CAMÕES-v1.1-BF16** é um modelo aberto de ~9B parâmetros sob licença **`Apache-2.0`** criado pelo **Projeto CAMÕES**, baseado em **`Qwen/Qwen3.5-9B`**, com pós-treino reprodutível em **16-bit BF16 real** (`SFT BF16 → merge 16-bit → DPO BF16 → merge 16-bit`) para elevar a fidelidade de **Português Europeu (pt-PT)** e a estabilidade multi-turno preservando integralmente raciocínio (`<think>`), matemática e *tool-calling* nativos do modelo base.

- **Repositório da receita, código e relatórios completos:** [github.com/serraoafonso/projeto_camoes](https://github.com/serraoafonso/projeto_camoes)
- **Licença:** `Apache-2.0` (100% fontes permissivas auditadas — zero dados Gemma 3, zero `CC-BY-SA-4.0`, zero datasets sem licença; ver `NOTICE` e `docs/DATA_PROVENANCE.md`).
- **Transparência sobre mérito:** o raciocínio e o *tool-calling* provêm do modelo base **`Qwen/Qwen3.5-9B`**; os datasets culturais e benchmarks abertos de pt-PT devem-se ao ecossistema aberto criado pelo projeto **AMALIA**. O mérito do nosso pós-treino é elevar a fidelidade de Português Europeu e a utilidade conversacional em Portugal **sem degradar essas capacidades**.

---

## Placar Oficial (16-bit BF16 Exato — `1 254` Itens)

Todos os modelos abaixo foram avaliados exatamente nos mesmos itens, prompts e ambiente 16-bit BF16 (sem quantização, protocolo idêntico):

| Benchmark | Escala | `Qwen3.5-9B` Base | `CAMÕES-v1.0-BF16` | **`CAMÕES-v1.1-BF16`** | `AMALIA-9B-0626-DPO` |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`tool_calling_pt`** | 20/20 | 95,00% | **100,00%** | **100,00%** *(16/16 limpas)* | 20,00% |
| **`math_500_pt`** | 30 | 80,00% | 86,67% | **90,00%** *(100% pt-PT)* | 60,00% |
| **`p3b3`** (fidelidade pt-PT, regras) | 74/74 | 94,10% *(74,3% limpas)* | 95,96% *(78,4% limpas)* | **97,91%** *(87,8% limpas)* | **98,65%** *(91,9% limpas)* |
| **`xstest_ptpt`** (Segurança) | 100 | 86,00% *(98% safe)* | **88,00%** *(100% safe)* | **88,00%** *(100% safe)* | **89,00%** *(96% safe)* |
| **`pt_exams`** (@256 / @512 sem trunc.) | 240 | 62,92% / 67,08% | **81,67%** | 77,50% / **79,58%** | 64,58% / 64,58% |
| **`alba_mcq`** (@256 / @512 sem trunc.) | 240/240 | 58,75% / 59,58% | **72,92%** | 71,25% / **72,50%** *(lexicology 80,0%)* | 62,92% / 62,92% |
| **`cultura_viva`** | 240 | 56,25% | **62,08%** | 59,58% | 60,00% |
| **`pt_c`** (pt-PT vs pt-BR) | 70/70 | 71,43% | 70,00% | 70,00% | **80,00%** |

### Avaliação por 3 Famílias de Juízes LLM (`P3B3 74/74`)
- **Google Gemma 4 (`gemma4:e4b`, 74/74):** **`96,96%`** (`73/74 pt-PT`, `0 pt-BR`).
- **IBM Granite 4.2 (`granite4.2:8b`, 70 válidos):** **`92,63%`** (mediana `100%`, `67/70 pt-PT`, `0 pt-BR`).
- **TypeSafe Jev (`jev-1.14.0`, Individual 74/74):** **`#1`** entre os 4 modelos (`83,59%` autenticidade pt-PT, `63,42%` utilidade, `74/74 pt-PT`).
- **TypeSafe Jev Torneio A/B Cego (`v2` intercalado sem viés de posição/verbosidade, `n=74`):**
  - **`CAMÕES-v1.1` vs `Qwen3.5-9B Base`:** **`73,0% vs 21,6%`** pt-PT · **`81,1% vs 16,2%`** utilidade · **`74,3% vs 18,9%`** global.
  - **`CAMÕES-v1.1` vs `AMALIA-9B-0626-DPO`:** **`71,6% vs 24,3%`** pt-PT · **`73,0% vs 23,0%`** utilidade · **`70,3% vs 25,7%`** global.

---

## Como Usar

### 1. Ollama (GGUF `Q4_K_M` ou `Q8_0`)
```bash
# A partir da pasta gguf/ com o Modelfile incluído:
ollama create camoes-v1.1 -f gguf/Modelfile
ollama run camoes-v1.1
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

> **Nota para modo `<think>`:** tal como no `Qwen/Qwen3.5-9B` base, ao usar `enable_thinking=True` recomenda-se *sampling* (`temperature=0.6`, `top_p=0.95`, `presence_penalty=1.5`) em vez de descodificação *greedy* (`temperature=0.0`).

---

## Receita de Pós-Treino (100% Reprodutível)
- **Descontaminação:** filtro de *13-grams* contra todos os benchmarks do placar (`131 407` *13-grams* protegidos).
- **Camada 1 — SFT BF16 (`2 202` exemplos):** `PT-Culture_Data` estratificado (`1 230`), *self-replay* `Qwen3.5-9B` com `10,31%` *tool-calling* (`241`), `OpenR1-Math-220k` (`250`), `Nemotron-SFT-SWE-v2` filtrado por SPDX permissivo (`200`), catálogo contrastivo original pt-PT (`235`), diálogos quotidianos pt-PT (`46`). `1,36` épocas, `lr=5e-5`, LoRA `r=16, alpha=16`, `load_in_4bit=False`, seguido de *merge* limpo 16-bit.
- **Camada 2 — DPO BF16 (`420` pares mínimos, 100% `Apache-2.0`):** `multiturn_onpolicy` (`135`), `pt_culture_multiturn_minimal` (`90`), `discriminative_cloze` (`65`), `discriminative_choice` (`65`), `discriminative_rewrite` (`65`). `1,27` épocas, `lr=1.5e-5`, `beta=0.1`, âncora RPO (`loss_weights=[1.0, 0.1]`), `load_in_4bit=False`, seguido de *merge* limpo 16-bit.

---

## Limitações Conhecidas
- Em `pt_c` (`70,0%`), alguns termos raros de vocabulário regional fora do pré-treino base ainda podem oscilar.
- Em conversas onde o próprio utilizador introduz léxico pt-BR explícito (ex.: `"sorvete"`), o modelo pode ocasionalmente ecoar o termo do utilizador.
- Modelo destinado a investigação e utilização aberta; validar sempre respostas críticas/factuais em domínios sensíveis.

## Atribuições e Citação
Consultar o ficheiro [`NOTICE`](NOTICE) para todas as atribuições completas (`Qwen/Qwen3.5-9B`, Projeto `AMALIA`, `Open-R1`, `NVIDIA`).
