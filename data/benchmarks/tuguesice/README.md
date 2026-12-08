# Tuguesice-PT (PORTULAN CLARIN / CLARIN-PT-LDB)

O benchmark **Tuguesice-PT** não está disponível como dataset público descarregável no Hugging Face para proteger o conjunto de teste contra contaminação.

## Como integrar no Placar CAMÕES

1. **Via Leaderboard oficial**: Submeter o modelo CAMÕES à *CLARIN-PT Leaderboard* (`PORTULAN/portuguese-llm-leaderboard`) para avaliação oficial fechada.
2. **Via acesso local para investigação**: Caso a equipa obtenha acesso justificado junto da PORTULAN CLARIN, converter o conjunto de teste para `data/benchmarks/tuguesice/tuguesice.jsonl` com campos `id`, `subject`, `question`, `choices`, `answer` (0-based) — o comando `camoes eval -b tuguesice` deteta-o e corre-o automaticamente.
