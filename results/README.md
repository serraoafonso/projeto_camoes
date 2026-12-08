# Resultados do Placar CAMÕES

Cada execução do comando `camoes eval` gera uma diretoria com timestamp contendo:

- `scoreboard.json`: métricas agregadas e metadados reprodutíveis (modelo, prompt, versão do detetor, hash git).
- `report.md`: resumo legível em Markdown.
- `traces/<benchmark>.jsonl`: registo completo de cada prompt, resposta bruta, extração e análise pt-BR.

> **Regra de Ouro 1**: Nada conta sem número no placar.
> **Regra de Ouro 4**: Tudo fica registado para a receita ser 100% reprodutível.
