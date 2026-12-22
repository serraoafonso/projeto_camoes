# Fase 5, Ciclo 4 — «Professor com fontes» (pré-registo)

**Escrito em 2026-12-22, antes de ligar a GPU e antes de existir qualquer resposta.** Teto: **34 CU** na segunda conta Google (saldo estimado: ~58 CU). Uma só sessão, com paragens automáticas.

## Porquê
O `v0.3-OPCD-Pilot` ganhou ao AMALIA e ficou melhor do que o Base em pt-PT, mas não foi aprovado: ficou curto demais. No TugaBench, nas perguntas de vida prática, desceu de 48,0 para 35,9, com respostas de 154 palavras em vez de 376.

**Causa encontrada:** a instrução do professor breve mandava responder «cerca de 30% a 40% mais curtas» em tudo. O aluno aprendeu a cortar também quando não devia.

**Segundo problema, comum ao Base:** nas perguntas práticas sobre Portugal faltam factos (prazos, valores, regras). Encurtar ou alongar não resolve isso.

## Ideia
O professor passa a ver o que o aluno não vê:
1. **Fontes oficiais.** Nas perguntas práticas, o professor (6A) recebe os artigos da lei em vigor. O aluno recebe só a pergunta.
2. **Tamanho conforme o pedido.** Curto no que é simples; completo quando a pessoa tem de decidir ou tratar de algo.
3. **Rascunho e revisão (variante `v2`).** O professor escreve, revê factos e gramática e só depois entrega. A variante `v1` responde de uma vez. Escolhe-se por teste, não por opinião.

O treino é destilação (OPCD), como no Ciclo 3, com uma mudança: aluno e professor têm raciocínios separados e a perda incide só no corpo da resposta (`scripts/train_muse_opcd.py`).
- **Metade dos exemplos:** o aluno escreve e o professor corrige as probabilidades (KL reversa, sem âncora no texto do aluno, que pode ter factos errados).
- **Outra metade:** o professor escreve (KL direta).
- **Replay:** escolha múltipla, matemática e ferramentas, com o Base como professor, para proteger a Regra 2.

## Biblioteca de leis
`scripts/build_cycle4_library.py`: 3332 artigos de 49 diplomas e 5 códigos fiscais, em vigor, retirados da PGDL e do Portal das Finanças. Os textos oficiais não têm proteção de direito de autor (CDADC, art. 8.º, n.º 1). A Lei do RSI ficou de fora porque foi revogada pelo DL n.º 166/2026, com efeitos a 31/12/2026.

As leis foram escolhidas por área da vida (trabalho, casa, impostos, consumo, saúde, documentos, família, carro, estrangeiros, apoios), não a partir de perguntas de benchmarks. **Mas a escolha foi feita por quem já conhecia os resultados do TugaBench**, por isso o teste principal é um conjunto novo e selado.

Os 69 temas foram sorteados (semente 20261222) em dois grupos: **A** (1771 artigos), que pode entrar em treino, e **B** (1561), que nunca entra. A diferença entre os dois mostra se o modelo aprendeu factos ou só a responder melhor.

Falta na biblioteca: subsídio de desemprego, subsídios de parentalidade e doença, e o código contributivo (não estão na PGDL).

## Proveniência
Todas as perguntas e respostas de treino são escritas pelo próprio Muse, exceto perguntas da `PT-Culture_Data` (`apache-2.0`) e replay já usado no Ciclo 3. As *seeds* `camoes/*` ficam de fora por não terem autoria registada, exceto as 36 de ferramentas do replay. Gemini e Claude só avaliam. Descontaminação: 13-gramas contra todos os benchmarks, incluindo TugaBench e os testes selados, e 8-gramas contra os conversacionais.

## Dados previstos (~560 exemplos)
| Parte | Exemplos | Professor |
|---|---|---|
| Vida prática com fontes (125 artigos do grupo A, 1 pergunta e 1 conversa de 2 turnos cada) | ~250 | 6A + fontes |
| Conversas do dia a dia (2 a 3 turnos) | ~150 | 6A |
| Cultura portuguesa | ~40 | 6A |
| Pedidos simples | ~64 | 6A |
| Replay: escolha múltipla (~50), ferramentas (36), matemática (26) | ~112 | Base |

Aluno de partida: 6A. 1 época, `lr` 2e-5, acumulação de 8, âncora NLL 0,05 só nas respostas do professor. Os mesmos valores do Ciclo 3.

## Paragens automáticas
Juiz: Opus 5.5, ordem sorteada, só para decidir se se continua. Calibrado nas 100 conversas antigas: dá à v0.3 39% global contra o Base (os juízes cegos deram 58% e 42%) e 98% contra o AMALIA. É, portanto, mais severo com respostas curtas do que o Opus cego.

1. **Antes de treinar (~8 CU).** Em 50 conversas de `camoes_eval_100` e 40 perguntas práticas de artigos que não entram em treino. Um professor passa se tiver: global ≥ 50% contra o Base e ≥ 50% contra a v0.3; pt-PT ≥ 45% contra a v0.3; ≥ 60% nas práticas contra o aluno de partida. Se passarem os dois, `v2` só ganha com 3 pontos de vantagem. **Se nenhum passar, não se treina.**
2. **Depois de treinar (~20 CU).** Nas mesmas perguntas, o modelo novo precisa de: global ≥ 45% e pt-PT ≥ 55% contra o Base; ≥ 50% nas práticas contra o aluno de partida. **Se falhar, a corrida acaba ali.**

`camoes_eval_100` já não é cego: serve aqui só como conjunto de desenvolvimento.

## Teste final (novo, selado)
Escrito por um agente isolado (Opus 5.6), sem acesso a dados de treino nem a resultados. Quem conduz a corrida não leu o conteúdo.
- **100 conversas:** 40 de vida prática, 20 pedidos simples, 40 gerais; metade com *system prompt*.
- **60 perguntas práticas** com grelha assente nos artigos: 30 do grupo A e 30 do B, 3 respostas por pergunta.

Correm Base, modelo novo e AMALIA, a temperatura 0,7. Mais:
- **Base + instrução:** o Base só com a instrução calibrada, sem treino. Se igualar o modelo novo, o treino não vale a pena e isso fica escrito.
- **Modo biblioteca:** o modelo escreve pesquisas, procura nos 3332 artigos e responde com os textos à frente. É um sistema, não o modelo sozinho, e publica-se à parte. O Base e o AMALIA recebem os mesmos textos.
- **Regra 2:** matemática (150), exames (300), cultura (500), ferramentas (20) e IAVE; no Base usam-se os resultados da corrida de confirmação.
- **TugaBench**, parte útil (413 × 3), só no modelo novo.

## Critérios (todos; onde há juízes, com os dois)
Juízes cegos: Claude Opus 5.6 (xhigh) e Gemini 4 Neon (High), 200 pares, vereditos selados antes de abrir a chave.
1. pt-PT contra o AMALIA ≥ 60%, com p < 0,05.
2. Global contra o AMALIA ≥ 60%.
3. pt-PT contra o Base ≥ 60%.
4. Global contra o Base ≥ 45%.
5. Falhas de português por 1000 palavras: não mais do que o Base.
6. Matemática: ≥ −5,0 pp contra o Base e McNemar sem perda significativa.
7. Exames e cultura: ≥ −2,5 pp em cada um e McNemar sem perda significativa.
8. Ferramentas: 20/20.
9. Práticas seladas: diferença para o Base ≥ 0, com limite inferior do intervalo de 95% acima de −5.
10. TugaBench: exames ≥ −1,0 pp e vida prática ≥ −3,0 pp contra o Base.
11. Estabilidade: 0 ciclos repetidos e ≤ 2% de turnos cortados nas conversas seladas.

## O que esperamos
- **H1 (provável):** o modelo novo deixa de perder nas práticas por ser curto.
- **H2 (possível):** ganha factos no grupo A.
- **H3 (duvidoso):** ganha no grupo B. Uma exposição por facto não ensina leis que não viu.
- **H4 (provável):** o modo biblioteca é o maior ganho de todos, nos dois grupos.

## Consequência
- **Passa tudo:** segue para leitura humana cega (Regra 3). Sem publicação até lá.
- **Falha algum:** publica-se o número e a causa antes de gastar mais.

## Limites conhecidos
- As grelhas e as perguntas seladas foram escritas por um modelo, a partir da lei; não houve jurista.
- O modelo que escreveu o teste é o mesmo que serve de um dos juízes; o segundo juiz é de outra família.
- A lei muda. O que o modelo aprende fica preso à data; o modo biblioteca não.
- Só juízes LLM até à leitura humana.

## Ficheiros fixados (SHA-256)
```
66e44aea818a7544e0e9bd0076775143c0c655f2a39e311f8c2cb5a9e13d2c27  results/cycle4/selado/conversas.jsonl
8467d6d7989c7c91042d687a9b846c72e11afad9345bf1dcc100b6f72233108e  results/cycle4/selado/praticas.jsonl
48c084e3e1a382c4be58bc410a116f18bda5ddad42e05a19db4806df4fca768b  results/cycle4/driver/c4.py
f5f49f51e4cf6d84a8fa039a8103e9739b33c38a7deaadd9e9f6c2af26486d7d  results/cycle4/driver/juiz.py
7e5e43e3ccfbd3b8a0afc2b3690143d8726b95702eb31dec60f0d0283b0d650a  results/cycle4/driver/cego.py
0ae3c987352519647c119a009a8f16c0d1e1c16ff0d1e4db66f14d46f491f5ba  results/cycle4/driver/praticas.py
627d80f4e7d42931737dc5463295f6c3f4833ea27c54345ad76df0c95f9c0802  data/phase5/cycle4/biblioteca/artigos.jsonl
4ac200a69cc0f22952343726ad47cb6fce33d4ab614b78256e901cfe7287f680  data/phase5/cycle4/geracao/onda0_jobs.jsonl
6de665f3c085221c2f060f8f52241d5fa6853e3ec58b55502614ff1b907197f8  scripts/build_cycle4_jobs.py
3dba2810c710b0eb7878e9878bb9a14fe3d50517ac6da21a5aa79024cd6dd8d1  scripts/generate_cycle4_data.py
9f2b676b4479deb0c4f85cbf9fc9b885409daa52d74c4d45dcf7c65a4fa74eb3  scripts/train_muse_opcd.py
fcf6bbdbbe051d248cd310a1aeed1a8cd7452cd65e3716160502f8a251bec5d7  scripts/muse_utils.py
cb1da4ab5b97a844d5386c9f888ed930e1070aa9073710ef22c3c820d723a53e  src/camoes/data/law_library.py
```
