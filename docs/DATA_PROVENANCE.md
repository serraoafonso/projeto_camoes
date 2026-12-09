# Proveniência de Dados e Auditoria de Licenças — `CAMÕES-v1.0` (Apache-2.0 Limpo)

> **Princípio orientador:** o lançamento público `CAMÕES-v1.0` é distribuído sob licença **`Apache-2.0`** pura, com atribuição explícita ao modelo base (**`Qwen/Qwen3.5-9B`**) e aos recursos abertos do projeto **AMALIA** e da comunidade open-source — **sem zonas cinzentas, sem copyleft (`CC-BY-SA`), sem termos proprietários (ex.: Gemma / OpenAI) e sem datasets sem licença declarada.**

---

## 1. Matriz de Fontes Autorizadas na Fase 3 (`CAMÕES-v1.0`)

Todos os registos dos datasets finais (`data/phase1/camoes_sft_v10_bf16.jsonl` e `data/phase1/camoes_dpo_v10_bf16.jsonl`) incluem os campos explícitos `source` e `license` e são auditados automaticamente pela função `assert_v10_record_compliant()` em [v10_clean.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/src/camoes/data/v10_clean.py).

| Componente | Repositório / Origem | Licença SPDX Verificada | Modelo Gerador / Notas | Uso na `v1.0` |
|---|---|---|---|---|
| **Modelo Base** | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) | **`Apache-2.0`** | Alibaba Qwen Team | Pesos base + `<think>` + `<tool_call>` |
| **Cultura e Multi-turno pt-PT** | [`amalia-llm/PT-Culture_Data`](https://huggingface.co/datasets/amalia-llm/PT-Culture_Data) (`v1` Provérbios + `v2` estratificado nos 9 domínios + `MultiTurn`) | **`Apache-2.0`** | Projeto AMALIA (PROPOR 2026) | SFT (single-turn + `MultiTurn` + Provérbios) e DPO (`pt_culture_multiturn_minimal`) |
| **Conversas Quotidiano pt-PT** | `camoes_everyday_pt_qwen35` ([everyday_pt_v10_seeds.jsonl](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/data/seeds/everyday_pt_v10_seeds.jsonl) + [multiturn_dpo_seeds.jsonl](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/data/seeds/multiturn_dpo_seeds.jsonl)) | **`Apache-2.0`** | Gerado localmente pelo próprio `Qwen/Qwen3.5-9B` (`Apache-2.0`) | SFT (diálogos quotidianos 4 turnos) e DPO (`multiturn_onpolicy`) |
| **Self-Replay Técnico (Tools / Código / `<think>`)** | `camoes_self_replay_qwen35` ([self_replay_catalog.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/src/camoes/data/self_replay_catalog.py)) | **`Apache-2.0`** | Gerado localmente pelo próprio `Qwen/Qwen3.5-9B` (`Apache-2.0`) | SFT (`>= 10%` tool-calling para proteger `tool_calling_pt = 20/20`) |
| **Pares Contrastivos pt-PT vs pt-BR** | `camoes_discriminative_pt` ([dpo_builder.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/src/camoes/data/dpo_builder.py)) | **`Apache-2.0`** | Catálogo original CAMÕES, filtrado automaticamente contra `pt_c` e `alba_mcq` | SFT (reescrita pt-PT) e DPO (`discriminative_choice` + `discriminative_rewrite`) |
| **Replay Matemática** | [`open-r1/OpenR1-Math-220k`](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) (`default`, `correctness_count >= 1`, `</think>` fechado) | **`Apache-2.0`** | Hugging Face Open-R1 (traços DeepSeek-R1, `MIT`) | SFT (replay matemático + fecho limpo de `</think>`) |
| **Replay Código / SWE** | [`nvidia/Nemotron-SFT-SWE-v2`](https://huggingface.co/datasets/nvidia/Nemotron-SFT-SWE-v2) (`agentless`, filtrado linha a linha por licença) | **`CC-BY-4.0` / `Apache-2.0` / `MIT` / `BSD-2/3-Clause`** | NVIDIA Corporation (comercialmente pronto; `Qwen3-Coder` / `DeepSeek-R1`) | SFT (replay de engenharia de software) |

---

## 2. Fontes dos Pilotos Antigos Excluídas da `v1.0` (e Porquê)

Os scripts dos Ciclos Piloto 1–3 (`build_phase1_datasets.py`, `build_v02_pilot_dataset.py`, `build_v03_dpo_dataset.py`) mantêm-se inalterados no repositório apenas para reprodutibilidade científica dos pilotos 4-bit (que **não** são distribuídos como release final). Para a release final `CAMÕES-v1.0`, as seguintes fontes são **bloqueadas programaticamente**:

1. **`amalia-llm/amalia-Nemotron-SFT-Math-v3`** — continha linhas com licença `cc-by-sa-4.0` (ShareAlike). **Substituído por** `open-r1/OpenR1-Math-220k` (`apache-2.0` explícito).
2. **`amalia-llm/smoltalk2_everyday_conv_pt`** — gerado com Gemma 3 (sujeito aos Termos de Utilização Gemma da Google). **Substituído por** diálogos `MultiTurn` de `amalia-llm/PT-Culture_Data` (`apache-2.0`) + diálogos quotidianos gerados localmente pelo próprio `Qwen/Qwen3.5-9B` (`apache-2.0`).
3. **`amalia-llm/ptpt-linguistics-if`** — não possui metadados de licença no Hugging Face Hub à data desta auditoria. **Excluído por omissão** na `v1.0`; só poderá entrar mediante *opt-in* explícito (`--include-linguistics-if`) caso a equipa do AMALIA confirme `Apache-2.0` ou `CC-BY-4.0`.

---

## 3. Atribuições Obrigatórias no Model Card (`CAMÕES-v1.0`)

Ao publicar o `CAMÕES-v1.0` no Hugging Face Hub sob licença `Apache-2.0`, incluir o ficheiro `NOTICE` / secção de atribuição referindo:
- **Qwen/Qwen3.5-9B** (Alibaba Cloud, `Apache-2.0`) — modelo base de onde provêm o raciocínio (`<think>`) e o *tool-calling*.
- **AMALIA Project** (`amalia-llm/PT-Culture_Data`, `Apache-2.0`; Simplício et al., PROPOR 2026 / arXiv:2603.26511) e benchmarks públicos de avaliação pt-PT (`PT-C`, `ALBA MCQ`, `Cultura Viva`, `PT-Exams`, `P3B3`, `MATH-500-PT`, `XSTest pt-PT`).
- **Hugging Face Open-R1** (`open-r1/OpenR1-Math-220k`, `Apache-2.0`).
- **NVIDIA Corporation** (`nvidia/Nemotron-SFT-SWE-v2`, `CC-BY-4.0` / `Apache-2.0` / `MIT` / `BSD`).

---

## 4. Mensagem Sugerida para a Equipa do AMALIA (`ptpt-linguistics-if`)

Caso se pretenda confirmar a licença de `amalia-llm/ptpt-linguistics-if` antes de decidir se entra na `v1.0`:

> Olá equipa AMALIA! Antes de mais, parabéns pelo trabalho extraordinário e por abrirem os datasets e benchmarks de Português Europeu. Estamos a construir um projeto open-source (`Apache-2.0`) de pós-treino focado em pt-PT (`Projeto CAMÕES`) com atribuição explícita ao AMALIA. Reparei que `amalia-llm/PT-Culture_Data` está explicitamente licenciado sob `Apache-2.0`, mas `amalia-llm/ptpt-linguistics-if` não tem campo `license` no cartão do Hugging Face. Poderiam confirmar se `ptpt-linguistics-if` também é `Apache-2.0` (ou `CC-BY-4.0`)? Muito obrigado!
