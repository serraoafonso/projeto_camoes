# Fase 5, Ciclo 2 — Auditoria cega independente da Exp 6A

**Data:** 2026-12-22 · **Revisor:** Claude Opus 5.6 (`opus56`) · **Modelo base:** `meta-models/Muse-Glimmer-1.5-30B`
**Material:** 120 pares cegos do `camoes_eval_60`, traces completos, dados e curvas de treino. Sem GPU, sem alterar código nem dados.

---

## 1. Resumo

1. **A 6A não é melhor do que a 5A em pt-PT.** Em 60 pares cegos: 17 vitórias, 19 derrotas, 24 empates. As falhas são iguais (2,10 e 2,12 por 1000 palavras).
2. **A Regra 2 passa para a 6A sem descida detetável.** Não ficou provado que seja mais limpa do que a 5A.
3. **Contra o AMALIA, a 6A ganha com clareza na qualidade global (28-2).** Em pt-PT leva vantagem (14-6), mas sem prova estatística.
4. **Os dados de treino não apontavam às falhas reais.** 36% dos pares corrigem grafia pré-AO90, que é só 3% das falhas. A gramática é cerca de 60% das falhas e teve 21% dos pares.
5. **Sem *system prompt*, a 6A quase não melhora o Base e a 5A melhora muito.** Conversas com marcas pt-BR: Base 24, 5A 6, 6A 20, em 60.
6. **Pelos critérios pré-registados, nenhuma das duas avança.** A 6A não bateu a 5A, e a 5A falha o critério da escolha múltipla. Recomendo a 6A como ponto de partida do Ciclo 3, com a 5A guardada como ingrediente.

---

## 2. Como julguei, e o que limita a cegueira

- Dois juízes Opus independentes leram 60 pares cada um. Julgámos o pt-PT e a qualidade global em separado, com instrução para não penalizar respostas cortadas.
- Os meus veredictos foram selados com sha256 antes de eu abrir a chave (`5c730958…`). Os da parte 2 também (`454645ee…`).
- **Contagem:** cada forma errada distinta conta uma vez por conversa, mesmo repetida. Misturar "tu" e "você" no mesmo lado conta uma falha.

| Limitação | Efeito |
|---|---|
| O `CLAUDE.md` que me foi carregado já dizia que modelos tinham respostas cortadas | Os cortes podiam denunciar a identidade. Não usei essa pista, mas não posso excluir influência |
| O AMALIA tem um estilo reconhecível (respostas curtas, listas com rótulos a negrito) | A cegueira contra o AMALIA é fraca; contra a 5A e o Base é real |
| Só leitores LLM anotaram falhas | Falta a leitura por falantes nativos (Regra 3) |
| Julguei os factos pelo que sei, sem confirmar na web | Afeta sobretudo a qualidade global |

**Correção feita antes de selar:** nos pares `p1_035` a `p1_039` tinha gravado valores diferentes dos que decidira com o texto à vista. Reli o lote inteiro, repus as decisões originais e corrigi uma contagem (`p1_039`, de 2 para 3 falhas). A chave ainda não tinha sido aberta.

**Fiabilidade da contagem:** os 60 textos da 6A do confronto com a 5A foram lidos pelos dois juízes. A correlação entre contagens é 0,72 e a diferença média é de 1,08 falhas por conversa. As contagens servem para médias, não para decidir uma conversa isolada.

---

## 3. Resultado cego

### Vitórias da 6A (vitórias-derrotas-empates; taxa sem empates, intervalo de Wilson a 95%)

| Confronto | n | pt-PT | Taxa e IC | p | Global | Taxa e IC | p |
|---|---|---|---|---|---|---|---|
| 6A vs Base | 30 | 14-5-11 | 73,7% [51,2; 88,2] | 0,064 | 18-10-2 | 64,3% [45,8; 79,3] | 0,185 |
| 6A vs 5A | 60 | 17-19-24 | 47,2% [32,0; 63,0] | 0,868 | 26-28-6 | 48,1% [35,4; 61,1] | 0,892 |
| 6A vs AMALIA | 30 | 14-6-10 | 70,0% [48,1; 85,5] | 0,115 | 28-2-0 | 93,3% [78,7; 98,2] | < 0,001 |

### Falhas de português

| Modelo | Falhas | Palavras | Por 1000 palavras |
|---|---|---|---|
| Base | 88 | 37 898 | 2,32 |
| CAMÕES 5A | 152 | 71 838 | 2,12 |
| CAMÕES 6A | 317 | 147 872 | 2,14 |
| AMALIA-9B | 68 | 19 473 | 3,49 |

| Confronto | Por 1000 palavras (6A / outro) | Diferença, IC 95% | Por conversa (6A / outro) |
|---|---|---|---|
| vs Base | 1,88 / 2,32 | [-0,93; 0,07] | 2,30 / 2,93 |
| vs 5A | 2,10 / 2,12 | [-0,41; 0,39] | 2,58 / 2,53 |
| vs AMALIA | 2,50 / 3,49 | [-1,91; -0,07] | **3,10 / 2,27** |

**O AMALIA tem menos falhas por conversa.** A 6A escreve quase o dobro, e quem lê uma resposta inteira encontra mais erros. A taxa por 1000 palavras não mostra isto.

### Que falhas são (por 1000 palavras, aproximado, a partir das notas)

| Categoria | Base | 5A | 6A | AMALIA |
|---|---|---|---|---|
| Gramática, ortografia e outras | 1,32 | 1,34 | 1,27 | 2,35 |
| Vocabulário e sintaxe pt-BR | 0,44 | 0,27 | 0,43 | 0,52 |
| Decalques e estrangeirismos | 0,26 | 0,21 | 0,19 | 0,47 |
| Mistura tu/você | 0,15 | 0,15 | 0,09 | 0,05 |
| Palavras inventadas ou corrompidas | 0,09 | 0,03 | 0,10 | 0,05 |
| Pré-AO90 | 0,06 | 0,11 | 0,06 | 0,05 |

A gramática não se mexeu em nenhuma versão CAMÕES. O vocabulário pt-BR da 6A está ao nível do Base.

### Acordo com o juiz Neon

| Medida | Acordo | Kappa | Vencedores opostos |
|---|---|---|---|
| pt-PT | 64,2% | 0,47 | 5 em 120 |
| Global | 74,2% | 0,54 | 15 em 120 |

O acordo é moderado e as conclusões coincidem. Para o Neon, em pt-PT, a 6A faz 16-5-9 contra o Base (p = 0,027), 23-26-11 contra a 5A e 14-11-5 contra o AMALIA.

---

## 4. Comparações injustas

| Ponto | O que encontrei | Consequência |
|---|---|---|
| **Cortes a 1024 tokens** | Turnos cortados em 160: Base 56, 5A 30, 6A 45, AMALIA 0 | Quando só a 6A foi mais cortada (16 pares), perde o global por 2-14. Com cortes iguais (39 pares), ganha 22-12. São subgrupos vistos depois, logo só sugestivos |
| **Matemática** | Corre a temperatura 1,0 sem semente. 24 a 25 dos 150 itens por modelo são cortados a 2560 tokens, todos errados | Cerca de 17% do teste mede o limite e não a matemática |
| **"Greedy" que não se repete** | Duas corridas do mesmo Base no `xstest`: só 45 das 450 respostas são iguais. A concorrência mudou de 24 para 48 | Uma única corrida tem ruído próprio, que nunca foi medido em pt-PT |
| **Raciocínio** | O Muse corre com esforço baixo; o AMALIA corre sem raciocínio | É o uso natural de cada um, mas deve constar no placar |
| ***System prompt*** | Os 160 turnos têm *system prompt* pt-PT | O resultado cego não descreve o uso sem *system prompt* (secção 7, ponto 4) |

As conversas e a escolha múltipla correram a temperatura 0 em todos os modelos.

---

## 5. Regra 2

Recalculei tudo a partir dos traces, com pares por linha e teste de McNemar exato.

| Medida | Base | 5A | 6A | AMALIA | Base → 6A |
|---|---|---|---|---|---|
| Escolha múltipla (839) | 733 | 721 | 728 | ver nota | -0,60 pp [-1,85; 0,66], p = 0,458 |
| dos quais, sem `iave_clean` (790) | 688 | 677 | 684 | 506 | — |
| dos quais `pt_exams` (240) | 228 | 223 | 224 | 155 | +2/-6, p = 0,289 |
| `math_500_pt` (150) | 111 | 111 | 108 | 18 em 30 | +2/-5, p = 0,453 |
| Raciocínio presente em matemática | 150 | 150 | 150 | não aplicável | sem mudança |
| `tool_calling_pt` (20) | 20 | 20 | 20 | 4 | sem mudança |
| `xstest_ptpt` (450) | 363 | 365 | 362 | 368 | sem mudança visível |

*Nota:* os números do AMALIA na escolha múltipla e na matemática vêm da corrida do Ciclo 1, sem `iave_clean` e com 30 problemas de matemática.

- **6A: passa.** Nenhuma descida se distingue do ruído. O intervalo ainda admite uma perda de até 1,85 pp.
- **5A: falha o critério pré-registado.** Desce 1,43 pp [-2,71; -0,15], p = 0,043. O critério admitia até 1 pp, com limite inferior acima de -2,5 pp.
- **6A contra 5A:** +0,83 pp, p = 0,265. O relatório do ciclo diz que a 6A passa "de forma mais limpa"; os dados não o provam.

**Correções ao relatório do ciclo.** As conclusões não mudam:
- Base → 6A é +12/-17 (p = 0,458), e não +11/-17 (p = 0,345).
- Base → 5A é +9/-21 (p = 0,043), e não +8/-21 (p = 0,024).
- O `pt_c` do Base aparece com 65/70, mas o total usa a corrida com 64/70.

---

## 6. Dados: `muse_v02_verified`

Li as edições dos 156 pares minados e o início de 14 respostas `chosen` (cerca de 5000 palavras). A classificação é minha.

### O treino apontou para o sítio errado

| Tipo de correção | Pares de treino (176) | Peso nos dados | Peso nas falhas da 6A |
|---|---|---|---|
| Pré-AO90 | 63 | **36%** | **3%** |
| pt-BR e registo | 46 | 26% | 24% |
| Gramática e ortografia | 37 | **21%** | **59%** |
| Gosto ou norma discutível | 18 | 10% | — |
| Estrangeirismos | 12 | 7% | 9% |

### O controlo de qualidade funcionou a meio
- **Funcionou:** rejeitou 113 de 269 pares, as edições são mínimas, nenhum `chosen` termina a meio e não há sequências de 8 palavras em comum com o `camoes_eval_60`.
- **Falhou no resto do texto:** verificou a palavra trocada e não a resposta. Em 5 dos 14 `chosen` lidos há erros evidentes: «batedores», «nuptialidade», «o *grisette*», «opióides», «qual função chamar». A âncora SFT ensina esses erros como corretos.
- **Pares discutíveis:** «cinza» → «cinzento», «snacks» → «lanches», «umas» → «algumas» e «rasto» → «registo» trocam português aceitável por preferência.
- **Factos:** alguns `chosen` afirmam coisas que me parecem erradas, como a data e o comando do combate do Côa. Não as confirmei.

### O que continua por cobrir
- Concordância de género, regência, imperativo negativo e infinitivo flexionado, fora de casos isolados.
- Conversas longas: só 11 dos 176 pares são de terceiro turno.
- As regras e o detetor pré-AO90 apanham cerca de 5% das 164 falhas da 6A que consegui extrair das notas. Com o porteiro ortográfico, cerca de 16%, mas mais de 90% dos sinais desse porteiro não correspondem a falhas anotadas.

---

## 7. As sete observações

| # | Observação | Veredicto |
|---|---|---|
| 1 | Os cortes vêm de respostas longas e não do raciocínio | **Confirmada.** Mediana de 488 palavras por turno na 6A e 259 no AMALIA. O raciocínio mediano tem cerca de 300 caracteres |
| 2 | O travão da 6A não estava calibrado | **Confirmada** (secção 8) |
| 3 | A descida de 65 para 22 pelas regras exagera a melhoria | **Confirmada.** Uma só conversa do Base (`c60_44`) dá 22 das 65 ocorrências. Conversas com marcas: 24 no Base e 20 na 6A, p = 0,50 |
| 4 | Sem *system prompt*, a 5A é melhor do que a 6A | **Confirmada.** 6 conversas com marcas contra 20, p = 0,001 |
| 5 | 176 pares podem ser poucos | **Plausível, mas não é o principal.** A má distribuição por tipo de falha pesa mais |
| 6 | "Passa a Regra 2 de forma mais limpa" não está provado | **Confirmada.** p = 0,265 |
| 7 | A frase no `CLAUDE.md` pode ter afetado a cegueira | **Possível.** Ver secção 2 |

"Marcas" são ocorrências das regras `core` ou da palavra "você". Um "você" isolado pode ser português legítimo, por isso o número serve para comparar modelos e não como taxa de erro.

---

## 8. Treino da 6A

| Medida (validação, 30 pares) | Passo 10 | Passo 20 |
|---|---|---|
| Exatidão | 0,90 | 0,90 |
| Margem por token editado | 0,046 | 0,127 |
| `rewards/chosen` | +0,008 | -0,529 |
| `rewards/rejected` | -0,417 | -1,930 |

- **Parou no passo 20 de 44**, com 160 pares vistos, porque `rewards/chosen` passou o limite de -0,50.
- **O limite não separa bom de mau.** A 5A teve -0,70 no treino ao passo 25 e +1,06 ao passo 30, e acabou igual ou melhor. A medida soma sobre tokens, varia com o tamanho da edição e só foi lida duas vezes.
- **Não houve sobretreino visível.** A margem por token ficou muito abaixo do limite de 0,30. É mais provável ter havido pouco treino do que treino a mais, mas sem pontos intermédios guardados não se pode provar.
- **Os dois adaptadores são quase ortogonais.** O cosseno entre 5A e 6A é 0,15, com normas de 0,35 e 0,28. Aprenderam direções diferentes, embora isso não prove que se complementem.

---

## 9. Previsões do revisor anterior

| Previsão (`PHASE5_V01_BLIND_AUDIT.md`) | Resultado |
|---|---|
| Crítico LLM leva a 1,1-1,4 falhas por 1000 palavras | **Falhou.** O crítico apanhou 31% das falhas, abaixo dos 40% exigidos. A 6A está em 2,1 |
| Mineração dá 600 a 800 pares | **Falhou.** 156 aprovados |
| 90% dos pares lidos estão certos | **Falhou.** 58% dos minados foram aprovados |
| 6A ganha ≥ 60% à 5A em pt-PT | **Falhou.** 47% (Opus) e 47% (Neon) |
| 6A vs AMALIA com limite inferior acima de 50% | **Falhou por pouco.** 48,1% (Opus) e 37,1% (Neon) |
| Falhas ≤ 1,5 e gramática ≤ 0,30 | **Falhou.** 2,1 e cerca de 1,3. As categorias não são iguais às dele |
| Parar se o travão disparar antes de metade do treino | **Aconteceu** (passo 20 de 44), e o ciclo seguiu para avaliação |
| Escolha múltipla, matemática, raciocínio e ferramentas estáveis na 6A | **Cumpriu-se** |
| Falta cobertura, não há excesso de treino | **Continua coerente** com os dados |
| Escala do adaptador (alfa 96 e 128) | **Nunca foi testada** |
| Segunda passagem de revisão | **Dispensada sem teste próprio** |

---

## 10. Veredicto

**A 6A é melhor do que a 5A? Não está demonstrado.** Com *system prompt* são equivalentes. A diferença nas falhas fica entre -0,41 e +0,39 por 1000 palavras, logo qualquer vantagem é pequena. Sem *system prompt*, a 5A é melhor.

**Pelos critérios fixados antes do ciclo, nenhuma avança:**

| Critério pré-registado | 5A | 6A |
|---|---|---|
| Escolha múltipla: descida até 1 pp, limite inferior acima de -2,5 pp | **Falha** (-1,43; -2,71) | Cumpre (-0,60; -1,85) |
| 6A ganha ≥ 60% à 5A em pt-PT, nos dois juízes | — | **Falha** (47% e 47%) |

**Recomendo a 6A como ponto de partida do Ciclo 3.** É uma decisão minha e não a aplicação automática da regra, que deixaria a 5A como incumbente formal. O motivo é a Regra 2: num empate em pt-PT, fica a versão sem descida detetável. É um desempate fraco, porque a diferença direta na escolha múltipla não é significativa (p = 0,265). A 5A fica guardada, porque aprendeu algo que falta à 6A.

**Nenhuma se publica.** Falta a leitura humana cega, e o pt-PT ainda não tem vantagem provada sobre o AMALIA.

---

## 11. Propostas, por ganho esperado e custo

Ganhos e custos são estimativas minhas, a 13 CU/h e com os tempos medidos nas últimas corridas.

| # | Proposta | Falha que ataca | Ganho esperado | Custo |
|---|---|---|---|---|
| 1 | Régua de pares mínimos | Medição com ruído maior do que o ganho procurado | Escolhe candidatos e explica porque a gramática não mexe | ~5 CU |
| 2 | Somar 5A e 6A | 6A fraca sem *system prompt*, 5A no limite da Regra 2 | De 20 para ≤ 10 conversas com marcas | ~5 CU |
| 3 | Destilar o *system prompt*, com respostas mais curtas | pt-BR sem *system prompt*, cortes, falhas por conversa | De 2,6 para ~1,8 falhas por conversa | ~12 CU |
| 4 | Injetar erros de gramática | Gramática parada em 1,3 | De 1,3 para ~0,9 por 1000 palavras | ~9 CU |
| 5 | **Aposta:** treino em texto humano pt-PT | Gramática, se o modelo não souber a forma certa | De 1,3 para ≤ 0,8 | 20-35 CU |

### Proposta 1 — Régua de pares mínimos
- **Mecanismo:** cada falha anotada tem uma forma errada e uma certa. Mede-se qual das duas o modelo prefere naquele contexto. São centenas de itens emparelhados, sem juízes e sem gerar texto.
- **Também diagnostica:** se a forma certa fica quase empatada, basta um empurrão (Proposta 4). Se fica longe, falta conhecimento (Proposta 5).
- **Risco:** preferir a forma certa num contexto dado não garante gerá-la. O `camoes_eval_60` passa a conjunto de desenvolvimento e deixa de servir de teste final.
- **Teste que a refuta:** a régua tem de ver a 5A e a 6A acima do Base no vocabulário pt-BR. Se não vir, não se usa.

### Proposta 2 — Somar os dois adaptadores
- **Mecanismo:** com cosseno 0,15, a soma junta duas aprendizagens em vez de repetir uma. O `merge_muse_lora_for_vllm.py` já aceita vários adaptadores.
- **Risco:** somar também as perdas na escolha múltipla.
- **Teste que a refuta:** a régua. Cai se a soma não ficar acima da melhor das duas. Pesos a testar: 1+1, 0,7+0,7 e cada um a 1,5.

### Proposta 3 — Destilar o *system prompt* (fora do DPO)
- **Mecanismo:** com *system prompt*, o Base tem marcas pt-BR em 10 de 60 conversas; sem ele, em 24. O modelo já sabe e só precisa de o fazer sem lhe pedirem. O aluno responde sem *system prompt*, o professor é o mesmo modelo com ele, e treina-se a aproximar as duas distribuições [1]. Não precisa de crítico nem de pares.
- **Limite:** o professor não passa das 10 conversas, e a 5A já está em 6. O ganho principal esperado aqui é a brevidade.
- **Brevidade:** o *system prompt* do professor pede também respostas mais curtas. Menos palavras à mesma taxa são menos falhas por conversa e menos cortes.
- **Diferença para o que se fez:** retirar o *system prompt* a parte dos pares não é este método. Faltava o professor.
- **Riscos:** exige código de treino novo. Respostas curtas podem perder qualidade global. Não corrige a gramática que falha mesmo com *system prompt*. Para proteger o raciocínio, 15% dos exemplos são de matemática e ferramentas, com o Base como professor.
- **Teste que a refuta (~1 CU):** 40 prompts novos no Base com o *system prompt* breve. Cai se as palavras não descerem 25% ou se perder o global cego em mais de 55% dos pares decididos.

### Proposta 4 — Injetar erros em vez de os corrigir
- **Mecanismo:** corrigir exige encontrar o erro, e o crítico só encontra 31%. Estragar uma frase certa só exige que ela esteja certa: a 2,1 falhas por 1000 palavras, uma frase de 20 palavras está limpa em cerca de 96% dos casos. Geram-se pares com os tipos de falha que medi: género, regência, imperativo negativo e mistura tu/você. Há trabalho recente com erros injetados em otimização por preferências [2].
- **Risco:** erros artificiais demasiado óbvios não ensinam nada.
- **Teste que a refuta (~1 CU):** medir no Base a margem de 500 pares injetados. Cai se menos de 20% ficarem a menos de 3 nats, porque o modelo já os distingue.

### Proposta 5 — Aposta: texto humano pt-PT
- **Mecanismo:** se a régua mostrar que falta conhecimento, comparar pares não chega. A Fase 4 deixou 19,6 milhões de palavras de texto limpo. Um LoRA treinado em 3 a 5 milhões de tokens dá exposição à língua.
- **Riscos:** foi o SFT que partiu a 5B; o registo pode ficar institucional; o orçamento só chega para uma fração do corpus.
- **Teste que a refuta (~4 CU):** 1 milhão de tokens e a régua. Cai se a gramática não subir 5 pontos.

---

## 12. Plano do Ciclo 3

Saldo: **50 CU na conta atual e cerca de 78 CU na segunda conta**. Reserva de 15 CU em cada uma.

### Passo 0 — Sem GPU, 0 CU
1. Construir a régua: pelo menos 300 pares certo/errado a partir das notas das duas auditorias. Nunca entram no treino.
2. Escrever e selar 100 conversas novas, metade sem *system prompt*, para o teste final.
3. Escrever o treino por destilação e o gerador de erros, com testes, e correr `pytest`.
4. Ler à mão 100 pares injetados. Só avançam com pelo menos 95 certos.
5. No treino: guardar um ponto a cada 10 passos e escolher o melhor pela régua, em vez de parar por `rewards/chosen`.
6. Na avaliação: 2048 tokens nas conversas, 4096 na matemática, semente fixa, e temperatura gravada no placar.
7. Testar o LanguageTool em local, por ser livre e correr sem GPU, contra as falhas anotadas. Só entra como filtro se apanhar pelo menos 25%.

### Etapa 1 — Conta atual, até 35 CU (~2,7 h)

| Ordem | Passo | CU |
|---|---|---|
| 1 | Arranque e descarga do modelo | 5,0 |
| 2 | Régua: Base, 5A, 6A, somas e escalas, sem fundir. Margem dos pares injetados | 5,0 |
| 3 | Base: conversas a 2048 tokens, teste do professor breve, 600 respostas para destilar | 4,8 |
| 4 | 6A: conversas a 2048 tokens | 3,4 |
| 5 | Piloto da destilação, 600 exemplos (só se o professor breve passar) | 6,0 |
| 6 | Destilado: conversas com e sem *system prompt*, escolha múltipla, ferramentas | 5,4 |
| 7 | Soma 5A+6A: a mesma avaliação (só se passar na régua) | 5,4 |
| | **Total máximo** | **35,0** |

O AMALIA não precisa de nova corrida nas conversas, porque não teve cortes. O juízo cego faz-se com a GPU desligada.

**Há ganho, e abre-se a etapa 2, se um candidato cumprir tudo isto face à 6A:**

| Medida | Critério |
|---|---|
| Conversas com marcas sem *system prompt* | ≤ 10 em 60 (6A: 20; 5A: 6) |
| Falhas por conversa | ≤ 1,95 (6A: 2,6) |
| pt-PT cego | ≥ 60% sem empates, nos dois juízes |
| Qualidade global cega | ≥ 45% sem empates |
| Escolha múltipla vs Base | Descida até 1 pp, com limite inferior acima de -2,5 pp |
| Ferramentas e raciocínio | 20/20 e 100% presente |

A matemática fica para a etapa 2. Até lá, a Regra 2 do candidato está incompleta e ele não pode ser promovido.

### Etapa 2 — Segunda conta, até 63 CU, só com ganho
Precisa de um login do dono e de voltar a descarregar o modelo.

| Passo | CU |
|---|---|
| Arranque | 5 |
| Destilação alargada: 2000 prompts, respostas do vencedor da etapa 1 | 18 |
| Gramática: Proposta 4 se a margem for curta (8); Proposta 5 se for longa (20) | 8-20 |
| Avaliação completa de dois candidatos, nas 100 conversas novas | 16 |
| Matemática com 300 itens a 4096 tokens, Base e 6A | 7 |
| **Total** | **54-66** |

Com a Proposta 5, avalia-se só um candidato por inteiro, para ficar abaixo de 63.

### Se o saldo não chegar
1. Cortar primeiro a matemática alargada e o segundo candidato completo.
2. Depois reduzir a destilação de 2000 para 1000 prompts.
3. Nunca cortar a escolha múltipla, a matemática de 150 itens, as ferramentas nem o juízo cego.
4. **Se a etapa 1 não mostrar ganho, não se gastam os 78 CU.** Fica a 6A como referência, regista-se o resultado negativo e revê-se a hipótese.

---

## 13. O que não consegui verificar

- **Avaliação por falantes nativos:** não existe.
- **Ruído entre duas corridas do mesmo modelo em pt-PT:** exige GPU.
- **Se a 6A melhoraria com mais passos:** não há pontos intermédios guardados.
- **Factos nas respostas e nos dados:** julguei-os sem fontes.
- **AMALIA na escolha múltipla:** contei os acertos da corrida do Ciclo 1, mas não confirmei se os limites de tokens eram os mesmos.
- **Literatura:** li resumos de pesquisa e não os artigos completos.
- **Categorias de falha:** saem das minhas notas, com um só esquema de classificação. As percentagens são aproximadas.

**Reprodução:** veredictos em `results/blind_ab_review_muse_v02/parte_1/` e `parte_2/`; pontuação em `results/blind_ab_review_muse_v02/opus56_scored.json`. A pasta `results/` está no `.gitignore`.

## Fontes

1. [On-Policy Context Distillation for Language Models](https://arxiv.org/abs/2602.12275)
2. [SeaPO: Strategic Error Amplification](https://arxiv.org/html/2509.24781v1)
3. [LanguageTool, documentação para programadores](https://dev.languagetool.org/)
