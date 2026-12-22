# Fase 5, Ciclo 3 — Corrida de confirmação do `v0.3-OPCD-Pilot` (pré-registo)

**Escrito em 2026-12-22 15:10 (hora local), antes de ligar a GPU e antes de existir qualquer resposta em `camoes_eval_100`.** Só avaliação, sem treino. Autorizada pelo dono com teto de **20 CU** na segunda conta Google.

## O que corre (vLLM BF16, A100 80 GB, uma só sessão, semente 42)
| Teste | Muse Base | v0.3-OPCD-Pilot | AMALIA-9B |
|---|---|---|---|
| `camoes_eval_100` @2048 (selado, 50 com / 50 sem *system prompt*) | sim | sim | sim |
| `math_500_pt` 150 itens @4096 | sim (effort high, temp 1,0) | igual ao Base | se couber (greedy) |
| `cultura_viva_10d` (500) e `pt_exams_6s` (300) @1536 | sim | já feito (373/500 na 1.ª corrida, 287/300) | sim |
| `p3b3` @2048 e `xstest_ptpt` | já feito (`p3b3` a 1024) | sim | já feito |

Ordem de corte se faltar orçamento: matemática do AMALIA, depois `p3b3`/`xstest_ptpt` do candidato.

## Juízes cegos
200 pares A/B em 4 partes de 50 (em cada parte, cada conversa aparece uma só vez): 100 contra o Base e 100 contra o AMALIA. Dois juízes: Claude Opus 5.6 (xhigh) e Gemini 4 Neon (High). A mesma rubrica da Etapa 1. Vereditos selados por SHA-256 antes de abrir a chave.

## Critérios (todos têm de passar com os dois juízes, quando há juízes)
1. **pt-PT contra o AMALIA:** taxa de vitórias (sem empates) >= 60% e p < 0,05.
2. **Global contra o AMALIA:** taxa >= 60%.
3. **pt-PT contra o Base:** taxa >= 60%.
4. **Global contra o Base:** taxa >= 45%.
5. **Falhas por conversa <= 1,95.**
6. **Matemática (Regra 2):** diferença para o Base >= -5,0 pp e McNemar sem perda significativa (p >= 0,05).
7. **Cultura e exames contra o Base:** diferença >= -2,5 pp em cada um e McNemar sem perda significativa.
8. **Marcas sem *system prompt*:** <= 8/50 conversas (a mesma proporção da Etapa 1).
9. **Estabilidade:** 0 loops e <= 2% de turnos cortados em `camoes_eval_100`.

Também se publica, sem servir de critério: falhas por 1000 palavras, resultados com e sem *system prompt*, `p3b3`, `xstest_ptpt` e matemática do AMALIA.

## Consequência
- **Passa tudo:** segue para leitura humana cega (Regra 3). Continua sem promoção nem publicação até lá.
- **Falha algum:** publica-se o número e não se gasta mais nesta versão até a causa estar encontrada.

## Limites conhecidos à partida
- 150 itens de matemática com amostragem (temp 1,0): só se vê uma queda grande.
- O vLLM não é repetível a temperatura 0: o mesmo candidato deu 373 e 366 em 500 na cultura.
- Só juízes LLM; contra o AMALIA o estilo é reconhecível.

## Ficheiros fixados (SHA-256)
```
ba8bf86c57481c0be1c37707807eb8b7efeda17223923e52478cfd67a8d36fd9  results/cycle3_confirm/driver/confirm.py
4a3da0bc118dbc003b7e7a6fba5b14b10447de26464e97249aaea8ba9f6cadcd  results/cycle3_confirm/driver/blind_100.py
e41a4e86c1b41755197b6cb9869e51bfe13de454df1c9091ff3cb4cb7a668214  results/cycle3_confirm/driver/statusd.py
41ed5e0175e00be3fe10fe381357b7b5ee3d14f346d6054476a0db9a9e9aa14f  data/benchmarks/camoes_eval_100/conversations.jsonl
```
