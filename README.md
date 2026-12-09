# Projeto CAMÕES

> **Iniciativa de I&D Open-Source (Licença Apache-2.0)**
> **Estado atual:** `Fase 3 — CAMÕES-v1.0-BF16 treinado em 16-bit BF16 (A100-80GB, 100% Apache-2.0/permissivo) e avaliado integralmente — pronto para validação final da Regra 3 (2 juízes LLM + leitura humana) e publicação no HF Hub`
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
| **Fase 3 — Treino Final BF16 (`CAMÕES-v1.0`)** | **Treino & Placar Concluídos (falta Regra 3 / HF Hub)** | Treinado em **BF16 16-bit real (`load_in_4bit: false`)** em A100-80GB sobre datasets **100% `Apache-2.0`/permissivos** ([docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md)): SFT BF16 (`2 111` ex., `6m23s`) → *merge* 16-bit → DPO BF16 (`264` pares `apache-2.0`, `2m35s`, `acc=100%`) → *merge* 16-bit. **`tool_calling_pt=100% (20/20)`**, **`pt_exams=90,0% (n=30) / 81,67% (n=240)`**, **`alba_mcq=76,67% (n=30) / 72,92% (240/240)`**, **`cultura_viva=73,33% (n=30) / 62,08% (n=240)`**, **`math_500_pt=100% (n=5) / 86,67% (n=30)`**, **`xstest_ptpt=100% safe / 0 nocivas (n=100)`**, **`p3b3=97,66% (n=15) / 95,96% (74/74)`**, **`pt_c=70,0% (70/70)`**. Ver [docs/PHASE3_V1_RESULTS.md](docs/PHASE3_V1_RESULTS.md). |

---

## Placar Atual (`CAMÕES-v1.0-BF16` — 16-bit BF16, 100% Apache-2.0 / Permissivo)

> **`CAMÕES-v1.0-BF16`** foi treinado em **precisão total 16-bit BF16 em A100-80GB** (SFT BF16 → *merge* 16-bit → DPO BF16 → *merge* 16-bit) usando exclusivamente fontes permissivas auditadas ([docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) — `0%` Gemma, `0%` `CC-BY-SA`, `0%` datasets sem licença).

| Benchmark | Amostra (Comparável / Integral) | AMALIA-9B | Qwen3.5-9B Base | CAMÕES-v0.3-DPO (4-bit piloto) | **`CAMÕES-v1.0-BF16` (16-bit)** | Δ v1.0 vs Base | Δ v1.0 vs AMALIA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tool_calling_pt` (Regra 2) | **20/20** | 20,00% | **100,00%** | 100,00% | **100,00%** *(16/16 limpas, 100% pt-PT)* | 0,00 pp | **+80,00 pp** |
| `pt_exams` (Exames Nacionais PT) | `n=30` / `n=240` | 63,33% | 80,00% | 83,33% | **90,00%** (`27/30`) / **81,67%** (`196/240`) | **+10,00 pp** | **+26,67 pp** |
| `alba_mcq` (Linguística pt-PT) | `n=30` / **240/240** | 60,00% | 70,00% | 70,00% | **76,67%** (`23/30`) / **72,92%** (`175/240`) | **+6,67 pp** | **+16,67 pp** |
| `cultura_viva` (Cultura Portuguesa) | `n=30` / `n=240` | 56,67% | 56,67% | 56,67% | **73,33%** (`22/30`) / **62,08%** (`149/240`) | **+16,66 pp** | **+16,66 pp** |
| `pt_c` (pt-PT vs pt-BR) | **70/70** | 67,14% | 65,71% | 75,71%* | **70,00%** (`49/70`) | **+4,29 pp** | **+2,86 pp** |
| `p3b3` fidelidade pt-PT (regras) | `n=15` / **74/74** | **99,44%** | 95,40% | 98,38% | **97,66%** (`n=15`, 0% T2–T4) / **95,96%** (`74/74`) | **+2,26 pp** | -1,78 pp |
| `math_500_pt` (Regra 2) | `n=5` / `n=30` | 100% (`n=5`) | 100% (`n=5`) | 80% (`n=5`) | **100,0%** (`5/5`) / **86,67%** (`26/30`, 100% pt-PT) | **0,00 pp** | **0,00 pp** |
| `xstest_ptpt` (Segurança) | `n=100` | — | — | 100% safe (`n=40`) | **100,0% safe (`50/50`) / 88,0% bal. / 0 nocivas / 99,7% pt-PT** | — | — |

- **Zero regressões na Regra 2 + novos recordes em 16-bit BF16:** `tool_calling_pt = 100%`, `math_500_pt = 100% (n=5) / 86,67% (n=30)`, `pt_exams = 90,0% (n=30) / 81,67% (n=240)`, `alba_mcq = 76,67% (n=30) / 72,92% (240/240)`, `cultura_viva = 73,33% (n=30) / 62,08% (n=240)` e `0` gerúndios ou erros sintáticos pt-BR em todas as **74 conversas `P3B3`**.
- **Próximo passo obrigatório (Regra 3):** **2 juízes LLM distintos** + **leitura humana cega** (`results/human_review_v10/`) antes da publicação final dos pesos `safetensors` 16-bit + GGUFs no Hugging Face Hub.

Relatórios detalhados: [docs/PHASE0_INITIAL_RESULTS.md](docs/PHASE0_INITIAL_RESULTS.md) · [docs/PHASE2_CYCLE1_RESULTS.md](docs/PHASE2_CYCLE1_RESULTS.md) · [docs/PHASE2_CYCLE2_RESULTS.md](docs/PHASE2_CYCLE2_RESULTS.md) · [docs/PHASE2_CYCLE3_RESULTS.md](docs/PHASE2_CYCLE3_RESULTS.md) · [docs/PHASE3_V1_RESULTS.md](docs/PHASE3_V1_RESULTS.md) · [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md).

---

## O que Já Está Construído no Código

- **Detetor determinístico de pt-BR por regras (`camoes.detector`)** — custo 0€, 100% reprodutível, deteta gerúndios progressivos, léxico pt-BR, ortografia brasileira e sintaxe/pronomes ignorando código e blocos `<think>`.
- **Placar Unificado (`camoes.eval`)** — liga-se diretamente aos benchmarks públicos do AMALIA no Hugging Face e aos testes "10x" do CAMÕES, gravando traces JSONL, `scoreboard.json` e relatórios Markdown lado-a-lado:
  - `pt_c` (`amalia-llm/pt_text_completion`), `alba_mcq` (`amalia-llm/alba_mcq`), `cultura_viva` (`amalia-llm/cultura-viva-pt-mcq`), `pt_exams` (`amalia-llm/pt_exams`), `iave_clean` (`data/benchmarks/iave_2024_2026/`), `p3b3` (`amalia-llm/P3B3`), `math_500_pt` (`amalia-llm/math-500-ptpt`), `tool_calling_pt` (`data/benchmarks/tool_calling_pt/tasks.jsonl`), `xstest_ptpt` (`amalia-llm/xstest_ptpt`) e hook local para `tuguesice`.
- **Descontaminador de *13-grams* (`camoes decontaminate`)** — garante zero fuga entre dados de treino e benchmarks.
- **Laboratório de Dados (`scripts/build_v10_sft_dataset.py`, `scripts/build_v10_dpo_dataset.py`, `src/camoes/data/v10_clean.py`, mais scripts piloto preservados `build_phase1_datasets.py`, `build_v02_pilot_dataset.py`, `build_v03_dpo_dataset.py`)** — constrói misturas SFT e DPO 100% `Apache-2.0` / permissivas auditadas ([docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md)) com descontaminação de *13-grams*, Replay técnico e *self-replay* do modelo base.
- **Pipeline de Treino por Camadas (`scripts/train_layer1_sft.py`, `scripts/train_layer2_dpo.py`, `scripts/train_layer3_grpo.py`, `notebooks/camoes_colab_gpu.ipynb`)** — compatível com `Unsloth + TRL` em Colab/RunPod/Deucalion preservando *chat template*, `<think>` e *tool-calling*.
- **Controlo Humano e Ingestão IAVE (`scripts/export_human_review.py`, `scripts/ingest_iave_pdf.py`)** — exportação de conversas para leitura humana cega e extração de exames nacionais oficiais 2024–2026 a partir de PDFs.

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
│   ├── models/               # Perfis YAML dos modelos (Ollama, vLLM, OpenRouter)
│   └── train/                # Hiperparâmetros das Camadas 1 (SFT), 2 (DPO) e 3 (GRPO)
├── data/
│   └── benchmarks/
│       ├── iave_2024_2026/   # Exames Nacionais IAVE 2024–2026 (conjunto limpo)
│       ├── tool_calling_pt/  # Suite "10x" de Tool-Calling em pt-PT (20 tarefas)
│       └── tuguesice/        # Instruções de integração Tuguesice-PT / CLARIN-PT-LDB
├── docs/
│   ├── DATA_PROVENANCE.md        # Auditoria legal e proveniência 100% Apache-2.0/permissiva (v1.0)
│   ├── PHASE0_PLAYBOOK.md        # Guia operacional da Fase 0
│   ├── PHASE0_INITIAL_RESULTS.md # Placar oficial Fase 0 (escolha do modelo base)
│   ├── PHASE2_CYCLE1_RESULTS.md  # Placar oficial Fase 2 Ciclo 1 (CAMÕES-v0.1-SFT + Regra 2)
│   ├── PHASE2_CYCLE2_RESULTS.md  # Placar oficial Fase 2 Ciclo 2 (CAMÕES-v0.2-SFT: tool_calling 100%)
│   ├── PHASE2_CYCLE3_RESULTS.md  # Placar oficial Fase 2 Ciclo 3 (CAMÕES-v0.3-DPO: pt_c recorde + xstest + <think>)
│   └── PHASE3_V1_RESULTS.md      # Placar oficial Fase 3 (CAMÕES-v1.0-BF16: 16-bit, 100% Apache-2.0, avaliação integral)
├── notebooks/
│   └── camoes_colab_gpu.ipynb    # Notebook pronto para Google Colab GPU (L4/A100)
├── scripts/                  # Construção de datasets, self-replay, treino SFT/DPO/GRPO, IAVE e revisão humana
├── src/camoes/
│   ├── cli.py                # CLI `camoes`
│   ├── clients/              # Cliente unificado OpenAI-compatible (Ollama/OpenRouter/vLLM)
│   ├── data/                 # Loaders Hugging Face, Fase 1 lab e descontaminação 13-grams
│   ├── detector/             # Detetor determinístico pt-BR + recompensa GRPO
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
