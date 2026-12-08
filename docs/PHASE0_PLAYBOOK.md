# Playbook da Fase 0: A Bússola (Medir antes de treinar)

Este guia operacionaliza os 5 marcos da Fase 0 antes de gastar a primeira hora de GPU em treino.

## 1. Reavaliar o AMALIA com o mesmo juiz (nunca copiar números do paper)

Com o Ollama a correr e o modelo `amalia:latest` disponível localmente:

```bash
# Smoke-test rápido (5 itens por benchmark)
camoes eval -m configs/models/amalia_ollama.yaml -b pt_c,alba_mcq,cultura_viva,p3b3,tool_calling_pt -n 5 --tag smoke

# Avaliação completa Fase 0
camoes eval -m configs/models/amalia_ollama.yaml --tag baseline_full
```

## 2. Comparar candidatos ~9B só com prompt

Puxar candidatos no Ollama (ou configurar via OpenRouter/vLLM em `configs/models/`):

```bash
ollama pull qwen3.5:9b
ollama pull mimo-v2.6
ollama pull gemma4:e4b
ollama pull granite4.2:8b

camoes eval -m configs/models/qwen35_9b_ollama.yaml --tag baseline_prompt
camoes eval -m configs/models/mimo_v26_ollama.yaml --tag baseline_prompt
camoes eval -m configs/models/gemma4_e4b_ollama.yaml --tag baseline_prompt
camoes eval -m configs/models/granite42_8b_ollama.yaml --tag baseline_prompt
```

Gerar a tabela comparativa oficial:

```bash
camoes compare results/<run_amalia> results/<run_qwen35> results/<run_mimo> results/<run_gemma4> results/<run_granite42> -o results/phase0_comparison.md
```

## 3. Adicionar Juiz LLM (opcional na Fase 0, obrigatório com 2 juízes na Fase 2)

```bash
camoes eval -m configs/models/qwen3_8b_ollama.yaml -b p3b3 \
  -j configs/models/openrouter_candidate.yaml
```

## 4. Validar Infraestrutura GPU (Go / No-Go)

Num ambiente CUDA (Colab A100, RunPod, Vast.ai ou Deucalion):

```bash
pip install unsloth trl datasets
python scripts/verify_unsloth_trl.py --model Qwen/Qwen3-8B --steps 2 --colab-unassign
```

## 5. Critérios de Decisão para Avançar para a Fase 1

1. Placar completo de `AMALIA-9B` + 2–3 candidatos ~9B registado em `results/`.
2. Se algum candidato já atingir fidelidade pt-PT > 92–95 em P3B3 multi-turno só com prompt, reavaliar a necessidade de SFT/DPO.
3. Confirmar *GO* em `Unsloth + TRL` na infraestrutura escolhida e congelar os números-alvo exatos do placar.
