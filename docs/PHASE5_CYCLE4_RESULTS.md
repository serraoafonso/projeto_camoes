# Fase 5, Ciclo 4 — «Professor com fontes»: resultados

**2026-12-22. Estado: parado pela regra pré-registada, depois do treino. O modelo treinado (`v0.4-Fontes-Pilot`) não foi aprovado.** O teste selado continua por julgar e serve para o próximo candidato.

Plano: [PHASE5_CYCLE4_PLAN.md](PHASE5_CYCLE4_PLAN.md), publicado em `ad4992e` antes de ligar a GPU. Gasto: **25,8 CU** (A100 80 GB, uma sessão).

> Os números abaixo são testes intermédios: 50 conversas de `camoes_eval_100` (já não é cego) e 40 perguntas práticas, com **um** juiz automático (Opus 5.5). Servem para decidir se se continua, não para anunciar resultados. O AMALIA não chegou a correr.

## Resumo
| Configuração | Global contra o Base | pt-PT contra o Base | Global contra a v0.3 | Palavras por resposta |
|---|---|---|---|---|
| Professor: 6A + instrução calibrada + raciocínio `medium` | **82%** | **85%** | **86%** | 398 |
| Professor com rascunho e revisão (`v2`) | 80% | 89% | 92% | 383 |
| Modelo treinado, sem instrução, raciocínio `low` | **40%** (mínimo: 45%) | 92% | 54% | 201 |
| Referência: `v0.3-OPCD-Pilot`, mesmas 50 conversas | 36% | — | — | — |

Perguntas práticas, contra a 6A sem ajuda:
| | Ganha | Erros graves (40 perguntas) | Erros graves por 1000 palavras |
|---|---|---|---|
| 6A sem ajuda | — | 101 | 4,5 |
| Professor com as leis à frente | 97,5% | 1 | 0,1 |
| Modelo treinado, sem leis | 70% | 39 | 5,9 |

## O que aprendemos
1. **Ver a lei resolve o problema dos factos.** De 101 erros graves para 1.
2. **Treinar não passou esses factos para o modelo.** O modelo treinado erra menos porque escreve menos: por 1000 palavras erra até um pouco mais. Uma exposição por facto não chega. Confirma o receio da H3 e não dá apoio à H2.
3. **O modelo voltou a ficar curto demais.** O professor escrevia 398 palavras por resposta nestas conversas; o aluno ficou em 201.
4. **O professor de conversas não tinha leis à frente.** O ganho de 82% veio só da instrução e do raciocínio mais longo, sem treino novo. É uma configuração que se pode usar tal como está.

## Causa da perda
- **Mistura de dados curta:** 94 das 243 respostas escritas pelo professor tinham menos de 100 palavras (mediana geral: 137; práticas: 155; pedidos simples: 18; cultura: 76). O aluno aprendeu «curto» como hábito geral, não como resposta a pedidos simples.
- **Aluno sem meios para copiar o professor:** o professor decidia o tamanho com a instrução à vista e ~437 palavras de raciocínio. O aluno não via a instrução e tinha ~93.
- **Onde perde:** o juiz diz quase sempre que o português é mais limpo, mas que a resposta do Base é mais útil. Pior com *system prompt* (7 em 27) do que sem (13 em 23).
- **Estabilidade:** 1 conversa em 50 com repetição em ciclo e 1 turno cortado, a temperatura 0.

## O que correu e o que não correu
| Etapa | Estado | CU acumulados |
|---|---|---|
| Preparação e fusão da 6A | feito | 4,5 |
| Perguntas, teste do professor e dados | feito (variante `v1` escolhida: a `v2` só tinha +2 pontos) | 15,1 |
| Treino: 605 exemplos, 76 passos, `lr` 2e-5, 1776 s, pico 68,1 GiB | feito | 22,3 |
| Teste intermédio do modelo treinado | feito, **falhou** | 25,8 |
| Regra 2, TugaBench, Base, AMALIA, modo biblioteca, juízes cegos | não correu | — |

O modelo novo chegou a responder ao teste selado antes da paragem. Essas respostas não foram lidas nem julgadas.

**Desvio operacional:** a meio do treino o teto passou de 34 para 37 CU, com um programa de retoma (`c4_retoma.py`) que não altera o `c4.py` fixado. Não foi preciso usar a folga.

## Dados
605 exemplos: 243 com KL direta e 362 com KL reversa. Por fonte: Muse com legislação oficial (247), Muse (206), `bagaco3-shuffle` com pergunta gerada pelo Muse, `odc-by` (50), `PT-Culture_Data`, `apache-2.0` (40), ferramentas `camoes/self_replay_catalog` (36), `OpenR1-Math-220k`, `apache-2.0` (26). Rejeitados: 11, dos quais 2 por sobreposição de 13-gramas. SHA-256 do dataset: `59a35b43a12dc507eedbde604e9f7ff12c02e1b8340ffbe0253cb0e170425615`.

## Próximo passo proposto
Não treinar mais para já. Testar a configuração que ganhou, **6A + instrução embutida + raciocínio `medium`**, e responder primeiro à pergunta que falta: quanto do ganho é da 6A e quanto é só da instrução. Se o Base com a mesma instrução fizer igual, o treino feito até aqui não acrescenta valor nesta configuração e isso tem de ficar escrito.
