# Contribuir para o Projeto CAMÕES (Laboratório Aberto JuniorAI)

O Projeto CAMÕES funciona em formato de **laboratório aberto**, assíncrono e com zero impacto nos projetos de clientes da JuniorAI. Qualquer membro do Departamento de IA pode pegar numa tarefa pequena e independente sem ficar bloqueado à espera de ninguém.

## Tarefas Independentes Prontas para Pegar (Fase 0)

1. **Enriquecer o Detetor de pt-BR (`src/camoes/detector/rules.py`)**
   - Ler respostas reais em `results/*/traces/p3b3.jsonl`, identificar falsos positivos ou falsos negativos em pt-PT/pt-BR, adicionar regras + casos de teste em `tests/test_detector.py`.
2. **Construir o Benchmark Limpo IAVE 2024–2026 (`data/benchmarks/iave_2024_2026/`)**
   - Transcrever e rever questões de escolha múltipla dos Exames Nacionais de 2024, 2025 e 2026 (Português, Matemática A, Filosofia, História A, Geografia A, Biologia e Geologia) seguindo `example_schema.jsonl`.
3. **Expandir a Suite de Tool-Calling pt-PT (`data/benchmarks/tool_calling_pt/tasks.jsonl`)**
   - Adicionar novos cenários de agentes em Portugal (multi-argumento, validação de JSON, recusa quando faltam dados).
4. **Correr o Placar em Candidatos ~9B**
   - Avaliar `AMALIA-9B` (local), `Qwen3-8B`, `Qwen3.5-9B` e outros modelos abertos com exatamente os mesmos prompts e publicar a tabela `camoes compare`.
5. **Validar Infraestrutura GPU (Go / No-Go)**
   - Correr `scripts/verify_unsloth_trl.py` no Google Colab (A100), RunPod/Vast.ai ou Deucalion e guardar o relatório de VRAM e tempo.

## Método de Trabalho com IA

- **Aprender fazendo**: usa IA para acelerar scripts e limpeza de dados, mas percebe sempre o porquê de cada decisão.
- **IA contra IA**: antes de gastar horas de GPU, pede a um segundo modelo para tentar encontrar falhas no plano, nas métricas ou no código.
- **Humanos no leme**: nenhum modelo avança de fase sem leitura humana crítica do português gerado.

## Qualidade de Código

Antes de abrir Pull Request:

```bash
pytest
```
