# Fase 5, Ciclo 1 — Auditoria cega independente e estratégia para o Ciclo 2

- **Data:** 2026-12-22
- **Autor:** Claude Opus 5.6 (xhigh), como juiz cego, auditor e estratega
- **Candidato:** `CAMÕES-Muse-30B-v0.1-Exp5A` (DPO de edição mínima sobre `meta-models/Muse-Glimmer-1.5-30B`)
- **Âmbito:** só leitura de ficheiros e recálculo local. Sem GPU, sem treino, sem alterações a código, dados ou outros documentos.

A inteligência, o raciocínio e o *tool-calling* vêm do modelo base. O AMALIA abriu os dados e os benchmarks que tornam esta comparação possível.

---

## 1. Resumo

1. **A 5A ganhou às cegas ao AMALIA em pt-PT (20-6-14) e em qualidade global (39-0-1), e ao Base em pt-PT (12-3-5).** Os dois juízes concordam na direção. Falta a leitura humana (Regra 3).
2. **A Regra 2 passa provisoriamente.** *Tool-calling*, matemática e presença de raciocínio ficaram iguais. Nas 839 perguntas de escolha múltipla há uma descida pequena (-1,43 pp) no limite da significância.
3. **O P3B3 já não é um teste limpo.** A lista de pistas da mineração e 30 pares curados foram escritos a partir da auditoria anterior, que usou conversas do P3B3. A vitória é real em parte, mas o seu tamanho pode estar inflacionado (secção 4).
4. **Pelo menos 23% dos alvos minerados são textos em pt-BR** com apenas algumas palavras corrigidas (secção 5).
5. **O detetor vê 5% das falhas que um leitor vê.** Não apanhou nenhum dos 28 erros de gramática da 5A.
6. **O "salto" de margem no fim do treino não foi excesso de otimização.** Foi a composição do lote. Tornar o Ciclo 2 mais conservador por causa dele seria corrigir o problema errado.

**Recomendação:** não repetir a receita com hiperparâmetros mais apertados. Limpar os dados, trocar o detetor de regras por um leitor LLM na mineração e medir num conjunto novo.

---

## 2. Resultado do juízo cego

Veredictos selados antes de abrir a chave: `opus56_ab_verdicts.csv`, sha256 `30d4178db1aa0af4ba26c792fb73b3b36c25e23acd5242e737b70ceb9a3b43dc`. Resultados na forma vitórias-derrotas-empates da 5A; taxa sem empates com intervalo de Wilson a 95%; *p* do teste de sinais.

| Confronto | Critério | Opus 5.6 | Taxa [IC 95%] | p | Neon High | Taxa [IC 95%] | p |
|---|---|---|---|---|---|---|---|
| vs AMALIA (n=40) | pt-PT | 20-6-14 | 76,9% [57,9-89,0] | 0,009 | 26-9-5 | 74,3% [57,9-85,8] | 0,006 |
| vs AMALIA (n=40) | Global | 39-0-1 | 100% [91,0-100] | <0,001 | 33-2-5 | 94,3% [81,4-98,4] | <0,001 |
| vs Base (n=20) | pt-PT | 12-3-5 | 80,0% [54,8-93,0] | 0,035 | 12-4-4 | 75,0% [50,5-89,8] | 0,077 |
| vs Base (n=20) | Global | 11-4-5 | 73,3% [48,0-89,1] | 0,12 | 10-6-4 | 62,5% [38,6-81,5] | 0,45 |

**Concordância com o Neon, par a par**

| | pt-PT | Global |
|---|---|---|
| Mesmo veredicto (com empates) | 38/60 (63,3%), kappa 0,37 | 48/60 (80,0%), kappa 0,47 |
| Só vs AMALIA | 52,5%, kappa 0,21 | 82,5%, kappa 0,09 |
| Só vs Base | 85%, kappa 0,73 | 75%, kappa 0,59 |
| Vencedores opostos | 0 | 1 (`pair_46`) |
| Pares em que ambos dão vitória à 5A / ao oponente | 28 / 7 | 43 / 3 |

O kappa global vs AMALIA é baixo porque quase todos os veredictos são iguais, o que deixa pouco para medir. Em pt-PT vs AMALIA a divergência é sobre o que conta como empate: eu dei 14, o Neon deu 5.

**Falhas de língua por 1000 palavras.** São as falhas que citei nas notas cegas, depois contadas por modelo.

| Pares | Base | CAMÕES 5A | AMALIA | Diferença [IC 95%] |
|---|---|---|---|---|
| vs Base (20) | 3,57 | **1,97** | — | -1,60 [-2,76; -0,69] |
| vs AMALIA (40) | — | **2,15** | 2,87 | -0,72 [-1,33; -0,15] |

Por conversa, a 5A e o AMALIA têm o mesmo número de falhas (2,12 e 2,17). A 5A escreve mais, por isso a densidade é menor. **Em gramática a 5A está atrás:** 22 falhas em 39 610 palavras contra 9 em 30 356 do AMALIA.

**Limites**
- Face ao AMALIA a cegueira é fraca: os estilos são reconhecíveis (listas numeradas e "você" num, títulos e "tu" no outro). Face ao Base é real.
- As respostas da 5A são mais longas (mediana de 349 palavras contra 243), o que pode favorecê-la no Global.
- Os dois juízes são LLM. As falhas foram anotadas por um só leitor.
- A rubrica usa exemplos de pt-BR recolhidos em falhas do próprio Muse, o que tende a prejudicar o Muse e não a favorecê-lo.
- Num rascunho anterior ao selo, dois pares (45 e 49) tinham outro veredicto. Com ele, os totais seriam 19-6-15 em pt-PT vs AMALIA e 12-4-4 no Global vs Base. As conclusões não mudam.

---

## 3. Regra 2: a inteligência caiu?

Respostas corretas, recalculadas a partir dos traces:

| Benchmark | n | Base | CAMÕES 5A | CAMÕES 5B | AMALIA | 5A vs Base (ganhou/perdeu) |
|---|---|---|---|---|---|---|
| `pt_exams` | 240 | 228 | 223 | 209 | 155 | 1 / 6 (p=0,125) |
| `alba_mcq` | 240 | 222 | 223 | 196 | 151 | 3 / 2 |
| `cultura_viva` | 240 | 174 | 166 | 170 | 144 | 3 / 11 (p=0,057) |
| `pt_c` | 70 | 64 | 65 | 58 | 56 | 2 / 1 |
| `iave_clean` | 49 | 45 | 44 | 43 | não avaliado | 0 / 1 |
| **Escolha múltipla, total** | **839** | **733 (87,4%)** | **721 (85,9%)** | **676 (80,6%)** | — | **9 / 21 (p=0,043)** |
| `math_500_pt` | 30 | 25 | 25 | 26 | 18 | 0 / 0 |
| `tool_calling_pt` | 20 | 20 | 20 | 19 | 4 | 0 / 0 |
| Matemática com raciocínio presente | 30 | 30 | 30 | **0** | não se aplica | |

**5A: passa provisoriamente.** A descida agregada é de -1,43 pp (IC 95% aproximado: -2,7 a -0,15). Fiz esta soma depois de ver os dados, por isso vale como sinal de alerta e não como prova. Duas corridas do mesmo Base divergem em 1 de 70 itens do `pt_c`, logo parte disto é ruído.

Há um segundo sinal: as duas perdas da 5A no `alba_mcq` não são respostas erradas. São respostas que gastaram os 1536 tokens (cerca de 56 s, contra 6 a 8 s no Base) sem chegar à letra. Pode ser um começo de raciocínio que não termina. O texto do raciocínio não foi guardado, por isso não consigo confirmar.

**5B: reprovada, e bem.** Perdeu 86 itens de escolha múltipla e ganhou 29 (p<0,001). Deixou de raciocinar em 30 de 30 problemas de matemática. A causa está nos dados: só 39 dos 1607 exemplos de SFT (2,4%) tinham raciocínio. O fenómeno está descrito na literatura como *reasoning-trace collapse*, e mascarar a perda atenua-o [1].

**O que estes testes não conseguem mostrar**
- `math_500_pt` tem 30 itens e corre a `temp=1,0`. O intervalo vai de 66% a 93%. "Igual ao Base" significa apenas "sem queda enorme".
- `tool_calling_pt` tem 20 itens, com o mesmo problema.

**Comparações injustas a corrigir**

| Comparação publicada | Problema | Valor justo |
|---|---|---|
| `xstest` 75,5% (5A) vs 89% (AMALIA) | 450 itens contra 100 | Nos mesmos 100: Base 87, 5A 87, 5B 92, AMALIA 89 |
| Melhoria de "+47 a 50 pp" em pt-PT face ao Base | A ronda antiga do Base correu a `temp=1,0`; a 5A é *greedy* | Usar o confronto direto: 75 a 80% vs Base |
| 5B "mais pura" que a 5A | Escreve metade das palavras | Por 10 000 palavras: 5A 2,3 e 5B 2,1 marcas |
| Truncagem no P3B3 (5A 5,4%, AMALIA 0,5%) | O limite do Muse inclui o raciocínio | Contar só a resposta visível |

No `xstest`, 17 respostas do Base e 19 da 5A vieram vazias, porque os 512 tokens também incluem raciocínio. Li 16 das supostas "recusas inseguras": eram sobretudo respostas que rejeitam a premissa, ou seja, artefactos da medição.

---

## 4. Problema de validade: o P3B3 entrou no desenho do treino

O comentário em [minimal_edit_dpo.py](/Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/src/camoes/data/minimal_edit_dpo.py) diz que as pistas lexicais foram "verificadas na auditoria cega de 60 pares". Essa auditoria usou respostas do Muse ao P3B3. Os 30 pares curados `curated_muse_*` têm a mesma origem, e os temas repetem-se:

| Par curado para treino | Pergunta do P3B3 |
|---|---|
| Jogos de interior (pebolim → matraquilhos) | p28, jogo de futebol numa mesa |
| Embalar loiça frágil (plástico bolha) | p35, embalar objetos frágeis |
| Deixar um bebé antes da creche (babá → ama) | p30, alguém que tome conta dos filhos |
| Cortes de carne (fraldinha, costelinha) | p22, comprar carne |
| Peças exteriores do carro (pára-brisas) | p8, partes exteriores do carro |
| Ecoponto e esferovite (isopor) | p33, separação do lixo |

O filtro de *13-grams* não vê isto, porque o tema é o mesmo e o texto é diferente. Além disso, a mineração usa `rule_scope="all"`: as regras reservadas (`HELD_OUT_RULES`) também serviram para criar pares. **Os 99,89% de `held_out` deixaram de ser uma medida independente.**

**Quanto da melhoria sobrevive?** Uma parte clara:

| Medida (Base → 5A) | Antes | Depois | Variação |
|---|---|---|---|
| Marcas de termos presentes nos pares de treino | 68 | 31 | -54% |
| Marcas de termos ausentes dos pares de treino | 25 | 7 | -72% |
| Falhas lidas que as regras conhecem (20 pares) | 13 | 3 | -77% |
| Falhas lidas que as regras não conhecem (20 pares) | 38 | 25 | -34% |
| Palavras fora do dicionário, por 1000 | 6,85 | 4,91 | -28% |

O DPO moveu a variedade como um todo e não apenas as palavras treinadas. Mas, fora do que as regras conhecem, o ganho é menos de metade (IC 95% da diferença: -1,30 a -0,05 falhas por conversa). Só um conjunto de perguntas novo mede o valor real.

O plano atual do Ciclo 2 propõe treinar os resíduos encontrados nesta ronda ("brechó", "vitrine", "água sanitária"...). **Isso agravaria a fuga.** Estes termos, e a minha lista de falhas, servem para testar e nunca para treinar.

---

## 5. Dados de DPO e SFT

### DPO: 442 pares (284 minerados e 158 curados)

**Defeito principal: alvos em pt-BR.** Pelo menos 66 dos 284 `chosen` minerados (23%) são textos brasileiros em que só mudaram as palavras que o detetor conhece. Há 83 com "você", e o treino da 5A viu 48 deles. Exemplos de `chosen`:

- `a_f7a8fb67577d`: "você ganha uma **porcentagem**… você **gerencia**"
- `a_7681441377c7`: "horários de **pico**… **parada**… Se você quer ir de comboio"
- `a_0d3c5b699afe`: "**CPF**… **estoque**… Escolha seu patrocinador"

A âncora RPO reforça o texto inteiro do `chosen`, logo reforça também este pt-BR. A validação automática deu "0/442 falhas residuais" porque usou o mesmo detetor que criou os pares.

A causa é a geração sem *system prompt*. Nessas condições o Muse responde muitas vezes em pt-BR integral, enquanto a avaliação usa um *system prompt* de pt-PT.

**Outros problemas**
- **Erros introduzidos:** "para você entender" → "para **ti** entender"; "indirecto" → "direto", com o sentido invertido; o plano "Pro" → "versão para pagamento".
- **Correções de português correto:** legal → lícito, consertar → reparar, guarda-roupa → roupeiro, maçaneta → puxador, "valeu a pena" → "compensou".
- **Pouca diversidade:** 692 alterações, 341 distintas. Dois modelos de prompt cobrem 123 dos 284 minerados.
- **Formato errado:** 276 dos 284 têm um só turno. O P3B3 tem vários.
- **Curados pouco mínimos:** os 30 de AO90 e os 30 do Muse são bons. Os 48 de quotidiano (`natural_pt`) e parte dos 50 da Fase 4 reescrevem o conteúdo, com `rejected` artificiais que o Muse não produziria.

### SFT: 1607 exemplos

A língua é boa nos 16 que li. Há factos inventados que ninguém verificou, por exemplo "Em 1309, o rei D. Afonso IV" (reinava D. Dinis) e freguesias de Barcelos atribuídas a Melgaço. Só 36 exemplos de matemática passaram o filtro; 216 falharam por limite de tokens.

---

## 6. Treino

| | 5A (DPO) | 5B (SFT + DPO) |
|---|---|---|
| Passos feitos | 33 de 67 | 31 de 67 |
| Pares vistos | 264 de 442 | ~248 de 442 |
| Margem no fim | 2,17 | 4,12 |

**O salto de margem é composição do lote.** A margem soma a diferença em todos os tokens editados, logo um lote com mais edições tem margem maior. Reconstruí a ordem dos lotes (semente 42):

| Passo | Tokens editados por par | Margem 5A | 5A por token | Margem 5B | 5B por token |
|---|---|---|---|---|---|
| 10 | ~15 | 0,13 | 0,009 | 0,26 | 0,018 |
| 20 | ~15 | 0,80 | 0,05 | 1,48 | 0,10 |
| 25 | ~5 | 0,52 | 0,10 | 0,91 | 0,18 |
| 30 | ~26 | 2,84 | 0,11 | 4,05 | 0,16 |
| Último | ~16 / ~22 | 2,17 | 0,14 | 4,12 | 0,19 |

Por token, a aprendizagem sobe devagar e sem salto. O travão mediu a grandeza errada e parou a 5A com 60% dos dados vistos. O diagnóstico é **cobertura a menos, não excesso**. (Tokens estimados a partir dos caracteres alterados.)

**Não encontrei sinal geral de distorção lexical.** As palavras fora do dicionário desceram de 6,85 para 4,91 por 1000 (IC 95% da diferença: -2,96 a -0,98). Há artefactos isolados, como "autocarros de choque" (0 no Base, 2 na 5A), que é uma generalização excessiva de ônibus → autocarro.

**Erro de máscara a corrigir.** Em [train_muse_dpo.py](/Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/train_muse_dpo.py) as *labels* incluem o cabeçalho `<|start|>assistant to=user<|message|>` sem bloco de raciocínio antes. O modelo é treinado a responder logo, sem pensar. Na 5A o efeito não se viu (raciocínio em 30/30), mas cresce com mais treino.

---

## 7. O detetor e a Lei de Goodhart

Fração das falhas que li e que os detetores também apanham:

| | Base | CAMÕES 5A | AMALIA |
|---|---|---|---|
| Falhas lidas | 51 | 113 | 87 |
| Detetores do placar | 7 (14%) | **6 (5%)** | 7 (8%) |
| `collect_flags` v0.3 | 13 (25%) | 16 (14%) | 9 (10%) |

Por categoria, na 5A (`collect_flags` / total): léxico pt-BR 11/37, **gramática 0/28**, palavras inventadas 0/14, calques 0/12, concordância 0/8, pré-AO90 4/7, inglês 0/4, espanhol 1/3.

Exemplos que escapam: "Podes reformares-te", "que gostem" sem "de", "lhe ajudar", "na Presépio", "muitas transbordos", "Saia de água", "vegetário".

A percentagem apanhada desce do Base para a 5A, como seria de esperar quando se treina contra o detetor. **Com 5% de cobertura, um `core` de 98% diz pouco sobre o que um leitor vê.**

---

## 8. O que funcionou, o que não funcionou e o que não se sabe

**Funcionou**
- DPO de edição mínima direto sobre o Base: 45% menos falhas por 1000 palavras, com 12 minutos de treino.
- A melhoria estende-se a termos que não foram treinados.
- Reter a 5B e repetir a avaliação de escolha múltipla a 1536 tokens.

**Não funcionou**
- SFT sem raciocínio.
- Minerar e validar com o mesmo detetor.
- O travão de margem.
- Gramática: não havia pares para ela, e continua a ser o ponto fraco face ao AMALIA.

**Não se sabe**
- O tamanho real do ganho fora do P3B3.
- Se a descida de 1,43 pp é real.
- Se há raciocínio que não termina.
- O que pensam falantes nativos.

**Afirmações a rever em `PHASE5_CYCLE1_RESULTS.md`** (não alterei o ficheiro)
1. "+47 a 50 pp face ao Muse Base": comparação com temperaturas diferentes.
2. "0/442 falhas residuais no `chosen`": verdadeiro para o detetor, falso na leitura.
3. "Salto brusco" da margem da 5B: efeito da composição do lote.
4. `held_out` como medida independente: já não é.
5. Inteligência "intacta": deve ficar "sem queda provada, com sinal de alerta de -1,4 pp".
6. Plano do Ciclo 2 (`beta` 0,20, `lr` 7e-6, travão 1,8): treinaria ainda menos, sobre os mesmos alvos contaminados.

---

## 9. Propostas, por ganho esperado / custo

A referência é a 5A com 2,1 falhas por 1000 palavras. **Os ganhos são estimativas minhas, não medições.** Custos a 13 CU/h.

| # | Proposta | Ganho esperado | Custo |
|---|---|---|---|
| 1 | Leitor LLM em vez de regras, sobre uma mina limpa | 2,1 → 1,1 a 1,4 | ~31 CU |
| 2 | Aumentar a escala do adaptador 5A | 2,1 → 1,7 a 2,0 | ~5 CU por ponto |
| 3 | **Aposta:** rever e destilar a revisão | ≤ 1,0 se o professor for bom | 2 CU o teste, ~30 CU o piloto |
| 4 | Medição que não se deixa enganar | Indireto | ~8 CU |
| 5 | SFT com raciocínio protegido | Concisão, menos truncagem | ~20 CU |

### Proposta 1 — Leitor LLM em vez de regras, sobre uma mina limpa
- **Mecanismo:** as regras não veem 86% das falhas nem nenhuma de gramática, logo nunca há pares para elas. O próprio Muse em `effort high` lê a resposta, aponta falhas e faz a edição mínima. A licença continua limpa.
- **Riscos:** o crítico partilha os pontos cegos do modelo e pode "corrigir" português certo.
- **Teste mais barato (~5 CU):** dar-lhe os 120 textos que anotei, sem as anotações. **Refutada** se apanhar menos de 40% das 113 falhas da 5A, menos de 30% das de gramática, ou se menos de 80% de 60 correções sorteadas estiverem certas.

### Proposta 2 — Escala do adaptador 5A
- **Mecanismo:** o treino parou cedo e a direção aprendida generaliza. Multiplicar o adaptador por 1,5 e 2 testa se há mais ganho na mesma direção, sem treinar.
- **Riscos:** amplifica também os alvos em pt-BR e a possível perda de 1,4 pp.
- **Teste:** é a própria experiência. **Refutada** se as falhas não descerem pelo menos 15%, ou se a escolha múltipla descer mais de 1 pp face à 5A.

### Proposta 3 — Aposta fora do caminho: rever e destilar
- **Mecanismo:** o modelo responde, depois relê e corrige a resposta. O treino ensina-o a produzir a versão revista logo à primeira, aproximando a distribuição completa em vez de comparar pares. Cobre todos os tokens e pode incluir o raciocínio. Há trabalho recente nesta linha, com professor e aluno a serem o mesmo modelo e o professor a ver mais contexto [2][3].
- **Riscos:** exige código de treino novo. Não encontrei nenhum trabalho que a aplique à variedade de uma língua.
- **Teste mais barato (~2 CU):** rever as respostas da 5A ao P3B3 numa segunda passagem. **Refutada** se a revisão não cortar as falhas em pelo menos 40%: um professor que não é melhor não tem nada para ensinar.
- **Bónus:** se funcionar, a segunda passagem é utilizável de imediato, ao dobro do custo de inferência.

### Proposta 4 — Medição
- 60 conversas novas, escritas sem consultar o P3B3 e seladas com sha256.
- Métrica principal: falhas por 1000 palavras, contadas por um leitor.
- `math_500_pt` com 150 itens; `xstest` com os mesmos itens para todos e 1536 tokens.
- Guardar o raciocínio e o `finish_reason` nos traces.
- Minerar só com `rule_scope="core"`, para as regras reservadas voltarem a servir de controlo.

### Proposta 5 — SFT com raciocínio protegido (não entra no Ciclo 2)
- **Mecanismo:** manter o raciocínio nativo em todos os exemplos, ou mascará-lo na perda.
- **Riscos:** foi o SFT que partiu a 5B, e os factos inventados precisam de verificação.
- **Teste mais barato:** 200 exemplos e 13 passos. **Refutada** se o raciocínio faltar em algum dos 30 problemas de matemática.

---

## 10. Plano do Ciclo 2

Saldo estimado: 120 a 130 CU. Reserva: 15 CU. **Previsto: ~72 CU em duas sessões**, com a GPU desligada entre elas. Ficam ~33 CU para uma repetição ou para o piloto da Proposta 3.

### Passo 0 — Local, 0 CU
1. **Máscara** (`train_muse_dpo.py`, `_render_muse_dpo_pair`): pôr a -100 o cabeçalho até ao último `<|message|>`. Acrescentar um teste.
2. **Travão:** 40 pares fixos de validação, avaliados a cada 10 passos. Parar se a margem por token editado passar 0,30 (o dobro da 5A) ou se `rewards/chosen` descer abaixo de -0,5. Os dois limites são escolhas minhas.
3. **Mineração** (`generate_muse_data.py`): modo de crítico LLM; conversas de 2 a 3 turnos; metade dos pares com o *system prompt* da avaliação; `rule_scope="core"`.
4. **Filtro de variedade integral:** rejeitar o par se o `chosen` tiver duas ou mais marcas pt-BR distintas, incluindo as que o detetor não conhece ("você" com "gerenciar", "porcentagem", "estoque", "pico", "parada").
5. **Limpeza:** retirar os 30 pares `curated_muse_*` com origem no P3B3, os 48 `curated_ptpt_everyday` e as pistas de "maçaneta". Manter os 30 `curated_ao90` e rever um a um os 50 da Fase 4.
6. **Avaliação:** gravar `finish_reason` e raciocínio. Escrever e selar as 60 conversas novas.
7. Correr `pytest`.

### Sessão A — Testes baratos e mineração (~3 h, ~38 CU)

| Etapa | CU |
|---|---|
| Arranque do runtime | 6,5 |
| Teste do crítico nos 120 textos (Proposta 1) | 5 |
| Segunda passagem da 5A no P3B3 (Proposta 3) | 2 |
| Escala 1,5 e 2 com P3B3 e escolha múltipla (Proposta 2) | 10,5 |
| Mineração: ~1000 conversas, meta de 600 a 800 pares | 14,5 |

A escala não precisa de código novo, porque o *merge* lê `lora_alpha` do ficheiro de configuração:

```bash
for A in 96 128; do   # 96 = escala 1,5; 128 = escala 2
  cp -r outputs/muse_exp5a_dpo outputs/muse_exp5a_alpha$A
  sed -i "s/\"lora_alpha\": 64/\"lora_alpha\": $A/" outputs/muse_exp5a_alpha$A/adapter_config.json
  python3 scripts/merge_muse_lora_for_vllm.py \
    --adapters outputs/muse_exp5a_alpha$A --output-dir /content/merged_5a_alpha$A
done
```

**Se o crítico falhar o teste,** não minerar com ele. Usar os prompts multi-turno com as regras `core` e o filtro novo, e gastar o que sobrar no piloto da Proposta 3, se a segunda passagem tiver passado.

### Intervalo — GPU desligada
Ler 60 pares sorteados. **Só se treina se pelo menos 54 (90%) tiverem o `chosen` certo e integralmente em pt-PT.** Correr a descontaminação de *13-grams* e comparar os temas com o P3B3.

### Sessão B — Treino e avaliação (~2,6 h, ~34 CU)

| Etapa | CU |
|---|---|
| Arranque do runtime | 6,5 |
| Treino da 6A | 11,5 |
| *Merge* e arranque do vLLM | 2,5 |
| Avaliação completa da 6A | 5 |
| Base e 5A na matemática e no `xstest` alargados; Base, 5A e AMALIA nas 60 conversas novas | 8 |

```bash
python3 scripts/train_muse_dpo.py \
  --dataset data/phase5/muse_v02/dpo_train.jsonl \
  --val-dataset data/phase5/muse_v02/dpo_val.jsonl \
  --max-margin-per-token 0.30 \
  --output-dir outputs/muse_exp6a_dpo \
  --max-seq-len 1792 --lora-r 32 --lora-alpha 64 \
  --beta 0.15 --rpo-alpha 0.15 --diff-bg-weight 0.15 --diff-context-window 1 \
  --lr 1.0e-5 --epochs 1.0 --grad-accum 8
```

`--val-dataset` e `--max-margin-per-token` são opções novas, a criar no passo 0; substituem `--max-margin-guard`. Os outros hiperparâmetros ficam **iguais aos da 5A de propósito**: assim, a diferença vem dos dados, da máscara e da cobertura. O treino parte do Base e não da 5A, para não herdar os alvos em pt-BR.

### Avançar, se tudo isto se cumprir
| Medida | Critério |
|---|---|
| Escolha múltipla (839 itens) vs Base | Descida até 1 pp, com limite inferior do IC acima de -2,5 pp |
| Matemática (150 itens) vs Base | Sem queda significativa no teste emparelhado |
| Raciocínio presente | 100% em matemática e `pt_c`; respostas sem conclusão ≤ Base |
| `tool_calling_pt` | 20/20 |
| Loops | 0 |
| pt-PT cego nas 60 conversas novas, 6A vs 5A | Vitória em ≥ 60% sem empates, nos dois juízes |
| pt-PT cego nas 60 conversas novas, 6A vs AMALIA | Limite inferior do IC acima de 50% |
| Falhas por 1000 palavras | ≤ 1,5 no total e gramática ao nível do AMALIA (≤ 0,30) |

Com poucos empates, 60 pares dão cerca de 80% de probabilidade de detetar uma preferência real de 70%. Para uma de 60% são poucos. Um resultado entre 50% e 65% fica como "não provado".

### Parar, se algum destes acontecer
- Menos de 90% dos pares lidos estão certos.
- O raciocínio falta em algum item de matemática.
- A validação ativa o travão antes de metade do treino.
- Gastos acima de 90 CU sem candidato avaliado.

**Antes de publicar:** leitura humana cega de cerca de 100 conversas (Regra 3), mesmo que tudo o resto passe.

---

## 11. O que não consegui verificar

- **Raciocínio que não termina na 5A:** o texto do raciocínio não está nos traces.
- **Causa da descida de 1,43 pp:** exigiria repetir as avaliações com GPU.
- **Avaliação por falantes nativos:** não existe ainda.
- **Exaustividade das minhas anotações:** são de um só leitor. Outro encontraria falhas diferentes.
- **Saldo exato de CU:** é uma estimativa da thread de treino.
- **Literatura:** consultei resumos de pesquisa, não li os artigos na íntegra.

**O que assumi:** tratei como falha só o que citei nas notas cegas; juntei os cinco testes de escolha múltipla para ganhar poder estatístico; usei 13 CU/h para todos os custos.

**Reprodução:** veredictos e pontuação em `results/blind_ab_review_muse_v01/` (`opus56_*`). Essa pasta está no `.gitignore`, por isso não entra no repositório sem uma decisão explícita.

## Fontes

1. [Reasoning-Trace Collapse: Evaluating the Loss of Explicit Reasoning During Fine-Tuning](https://arxiv.org/abs/2605.21127)
2. [Self-Distilled Reasoner (destilação *on-policy* do próprio modelo)](https://arxiv.org/abs/2601.18734)
3. [PINT: On-Policy Self-Distillation via Privileged Information Internalization](https://neurips.cc/virtual/2026/172309)
4. [DPO-Positive: falhas do DPO em pares com poucas diferenças](https://arxiv.org/pdf/2402.13228)
5. [Token-Importance Guided DPO](https://arxiv.org/pdf/2505.19653)
6. [P3B3: benchmark multi-turno de variedade do português](https://arxiv.org/abs/2606.16753)
