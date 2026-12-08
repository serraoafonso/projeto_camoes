# Projeto CAMÕES

> **Iniciativa de I&D Open-Source — Departamento de IA (JuniorAI)**
> **Meta Principal:** Ter o primeiro modelo **CAMÕES (~9B)** a cumprir todos os critérios do placar até **abril de 2027**, deixando uma **receita aberta** e um **benchmark limpo** reutilizáveis para qualquer modelo futuro.

## A Tese

Os modelos abertos modernos (~9B, com raciocínio *thinking* e *tool-calling* nativos) já raciocinam muito melhor do que o AMALIA — falta-lhes apenas escrever consistentemente em **Português Europeu (pt-PT)**, sobretudo em diálogos multi-turno. O Projeto CAMÕES corrige essa falha com engenharia cirúrgica (SFT leve + DPO multi-turno + GRPO verificável) sem destruir inteligência nem capacidades de agente.

---

## O que já está construído (Fase 0 — A Bússola)

- **Detetor determinístico de pt-BR por regras (`camoes.detector`)** — custo 0€, 100% reprodutível e pronto para servir como recompensa verificável em GRPO (Camada 3). Deteta gerúndios progressivos, vocabulário lexical pt-BR, ortografia brasileira e colocação pronominal/sintaxe, ignorando código e blocos `<think>`.
- **Placar Unificado (`camoes.eval`)** — liga-se diretamente aos benchmarks públicos do AMALIA no Hugging Face e aos testes "10x" do CAMÕES, gravando traces completos em JSONL, `scoreboard.json` e relatórios Markdown lado-a-lado:
  - `pt_c` (`amalia-llm/pt_text_completion`)
  - `alba_mcq` (`amalia-llm/alba_mcq` — 8 categorias linguísticas)
  - `cultura_viva` (`amalia-llm/cultura-viva-pt-mcq`)
  - `pt_exams` (`amalia-llm/pt_exams` — 2006–2023)
  - `iave_clean` (`data/benchmarks/iave_2024_2026/` — exames limpos 2024–2026 fora da janela do paper AMALIA)
  - `p3b3` (`amalia-llm/P3B3` — *drift* multi-turno com detetor determinístico + suporte a 1 ou 2 juízes LLM)
  - `math_500_pt` (`amalia-llm/math-500-ptpt` — teste "10x" de matemática e raciocínio)
  - `tool_calling_pt` (`data/benchmarks/tool_calling_pt/tasks.jsonl` — teste "10x" de agentes/JSON em pt-PT)
  - `tuguesice` (integração preparada para Tuguesice-PT da PORTULAN CLARIN)
- **Descontaminador de *n-grams* (`camoes decontaminate`)** — garante zero fuga entre dados de treino e benchmarks.
- **Smoke-test Go/No-Go de infraestrutura (`scripts/verify_unsloth_trl.py`)** — confirma `Unsloth + TRL` em BF16 LoRA (incluindo libertação automática de GPU em Google Colab).
- **Ingestor de PDFs oficiais do IAVE (`scripts/ingest_iave_pdf.py`)** — extrai e valida escolhas múltiplas dos exames nacionais 2024–2026 diretamente dos PDFs de enunciado e critérios de classificação.

## Pipeline Fase 1 (Laboratório de Dados) e Fase 2 (Treino por Camadas)

- **Fase 1 — Dataset SFT limpo + Replay (`scripts/build_phase1_datasets.py`)**: filtra `amalia-llm/ptpt-linguistics-if` e `amalia-llm/PT-Culture_Data` com o detetor de pt-BR, remove qualquer sobreposição de *n-grams* com os benchmarks e mistura 10%–20% de Replay técnico (`AMALIA-LLM-0626-SFT-Dataset` ou self-replay local).
- **Fase 1 — Pares DPO multi-turno (`scripts/generate_multiturn_dpo.py`)**: gera conversas longas no modelo base, deteta *drift* nos turnos 3–5 e aplica reescrita mínima com modelos abertos grandes.
- **Fase 2 — Treino por Camadas (`scripts/train_layer1_sft.py`, `scripts/train_layer2_dpo.py`, `scripts/train_layer3_grpo.py`)**:
  - Camada 1: SFT BF16 LoRA preservando *chat template* e *thinking* (`configs/train/layer1_sft.yaml`).
  - Camada 2: DPO multi-turno (`configs/train/layer2_dpo.yaml`).
  - Camada 3 (Bónus R&D): GRPO com recompensa determinística pt-PT (`camoes.detector.pt_pt_grpo_reward`).
- **Controlo Final Obrigatório (`scripts/export_human_review.py`)**: exporta ~100 conversas em Markdown + CSV para leitura humana pela equipa JuniorAI.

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

# 5. Correr um smoke-test rápido no AMALIA local (Ollama)
camoes eval -m configs/models/amalia_ollama.yaml -b pt_c,p3b3,tool_calling_pt -n 5

# 6. Comparar dois ou mais modelos lado-a-lado
camoes compare results/<run_amalia> results/<run_qwen3>
```

---

## Estrutura do Repositório

```text
├── configs/models/          # Perfis YAML dos modelos (Ollama, vLLM, OpenRouter)
├── data/
│   └── benchmarks/
│       ├── iave_2024_2026/  # Exames Nacionais IAVE 2024–2026 (conjunto limpo)
│       ├── tool_calling_pt/ # Suite "10x" de Tool-Calling em pt-PT
│       └── tuguesice/       # Instruções de integração Tuguesice-PT / CLARIN-PT-LDB
├── docs/
│   └── PHASE0_PLAYBOOK.md   # Guia passo-a-passo da Fase 0 (A Bússola)
├── results/                 # Execuções versionadas (scoreboard.json, report.md, traces/)
├── scripts/
│   └── verify_unsloth_trl.py # Smoke-test Go/No-Go para GPU (Colab/RunPod/Deucalion)
├── src/camoes/
│   ├── cli.py               # CLI `camoes`
│   ├── clients/             # Cliente unificado OpenAI-compatible (Ollama/OpenRouter/vLLM)
│   ├── data/                # Loaders Hugging Face + descontaminação n-grams
│   ├── detector/            # Detetor determinístico pt-BR + recompensa GRPO
│   └── eval/                # Benchmarks, extratores, juiz LLM opcional e runner
└── tests/                   # Testes unitários (pytest)
```

---

## As 4 Regras de Ouro

1. **Nada conta sem número no placar.**
2. **A inteligência não pode cair** — se matemática ou *tool-calling* piorarem de forma visível, essa versão não avança.
3. **Humanos leem antes de publicar** — métricas automáticas enganam (~100 conversas lidas pela equipa).
4. **Tudo fica registado** — dados, configurações, prompts e resultados para a receita ser 100% reprodutível.

Consulta [CONTRIBUTING.md](CONTRIBUTING.md) e [docs/PHASE0_PLAYBOOK.md](docs/PHASE0_PLAYBOOK.md) para pegar numa tarefa independente.
