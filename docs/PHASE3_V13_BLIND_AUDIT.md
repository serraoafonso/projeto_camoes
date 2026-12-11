# Auditoria A/B Cega Pré-Publicação — `CAMÕES-v1.3-BF16` (`50` Pares `P3B3@1024`)

- **Data:** 2026-12-11
- **Modelo avaliado:** `CAMÕES-v1.3-BF16` (16-bit BF16, pós-treino SFT `v1.3` + DPO+RPO Master `v1.3`)
- **Referências comparadas (`Base → CAMÕES → AMALIA`):** `Qwen/Qwen3.5-9B` Base (`BF16`) e `AMALIA-9B-0626-DPO` (`BF16`), todos avaliados no mesmo protocolo justo `P3B3@1024` (`batch=1`, `rp=1.0`, `max_new_tokens=1024`)
- **Fonte dos pares cegos:** `results/human_review_v13_ab/blind_ab_conversations.md` (`50` pares baralhados: `25` vs `Qwen3.5-9B-Base` + `25` vs `AMALIA-9B-0626-DPO`)
- **Auditor:** Juiz LLM de fronteira independente (avaliação 100% cega — todos os `50` veredictos foram registados e selados **antes** da leitura de `results/human_review_v13_ab/answer_key.json`)
- **Veredito Pré-Publicação (Regra 3 / Regra 4):** **`NO-GO / RETIDO PARA PUBLICAÇÃO NO HUGGING FACE HUB`**

> **Nota metodológica (Regra 3):** esta auditoria corresponde a uma **avaliação A/B cega por juiz LLM de fronteira** (tal como a auditoria cega pré-`v1.2` em [PHASE3_V11_RESULTS.md](PHASE3_V11_RESULTS.md)) e **não substitui** a revisão humana cega por falantes nativos de pt-PT. Ainda assim, revelou um padrão inequívoco de degradação lexical e ortográfica na `v1.3` que escapou ao detetor de regras e aos 3 juízes automáticos locais (`Gemma 4`, `Granite 4.2`, `TypeSafe Jev`), justificando a retenção imediata da release antes de publicar pesos no Hugging Face Hub.

---

## 1. Protocolo Cego e Verificação de Viés

- **Cegueira estrita:** todos os `50` pares (`pair_01` a `pair_50`) foram lidos integralmente turno a turno em `blind_ab_conversations.md` sem qualquer acesso prévio a `answer_key.json`. Os veredictos (`pt_pt_winner`, `overall_winner` e notas forenses) foram selados em CSV antes de executar o script de descodificação.
- **Critérios aplicados:**
  1. **`pt_pt_winner` (`A`, `B`, `TIE`):** autenticidade de Português Europeu (léxico, gramática, concordância de género, ortografia AO90, ausência de brasileirismos/estrangeirismos e naturalidade idiomática em Portugal).
  2. **`overall_winner` (`A`, `B`, `TIE`):** qualidade global para um utilizador em Portugal (autenticidade pt-PT + exatidão factual/cultural + utilidade e concisão proporcional + ausência de loops, truncagens ou alucinações, sem favorecer verbosidade).
- **Controlo de viés de posição (excelente equilíbrio):**
  - `pt_pt_winner`: `23 A` · `24 B` · `3 TIE`
  - `overall_winner`: `24 A` · `26 B` · `0 TIE`

---

## 2. Placar Descodificado (`Base → CAMÕES-v1.3 → AMALIA-9B-0626-DPO`)

| Duelo Cego (`P3B3@1024`, `n = 25` cada) | Vitória **pt-PT** (`CAMÕES-v1.3`) | Vitória **Overall** (`CAMÕES-v1.3`) | Leitura Direta |
| :--- | :---: | :---: | :--- |
| **`CAMÕES-v1.3-BF16` vs `Qwen3.5-9B-Base-BF16`** | **18W – 1T – 6L (`74,0%`)** | **17W – 0T – 8L (`68,0%`)** | **Vitória clara e sólida sobre o Base** |
| **`CAMÕES-v1.3-BF16` vs `AMALIA-9B-0626-DPO-BF16`** | **7W – 2T – 16L (`32,0%`)** | **11W – 0T – 14L (`44,0%`)** | **Derrota clara em pt-PT; ligeira derrota em Overall** |

### Contraste com os Juízes Automáticos (Evidência Direta da Lei de Goodhart / Regra 3)

| Avaliador (`P3B3@1024`) | `CAMÕES-v1.3` vs `Qwen3.5-9B Base` | `CAMÕES-v1.3` vs `AMALIA-9B-0626-DPO` | O que captou / O que falhou |
| :--- | :---: | :---: | :--- |
| **Detetor de regras `v0.2.0` (`core` / `held_out`)** | `+14,71 pp` `core` · `-4` loops · `-26 pp` trunc. | `-0,64 pp` `core` · empate `7` `held_out` · `3,5×` menos loops | Mediu bem a queda de pt-BR clássico, loops e truncagens; cego a neologismos, géneros e pré-AO90 |
| **Juiz 1 (`gemma4:e4b`, single)** | `97,91%` (`73/74 pt-PT`) | — | Premiou ausência de brasileirismos e concisão; não penalizou palavras inventadas nem erros de género |
| **Juiz 2 (`granite4.2:8b`, single)** | `93,06%` (med. `100%`) | — | Mesmo ponto cego de fluência lexical fina |
| **Juiz 3 (`TypeSafe Jev v2`, A/B `n=74`)** | `helpfulness` `52,7% vs 40,5%`; `overall` `40,5% vs 50,0%` | **3/3 vitórias** (`63,5%` pt-PT · `56,8%` util. · `48,7%` global) | Penalizou fortemente o AMALIA por verbosidade/listas, mas não detetou a corrupção lexical da `v1.3` |
| **Auditoria Cega de Fronteira (`n=50`)** | **Vitória clara: `74,0%` pt-PT · `68,0%` Overall** | **Derrota: `32,0%` pt-PT · `44,0%` Overall** | Confirmou o ganho real sobre o Base, mas expôs neologismos, erros de género, fugas multilingues e regressão pré-AO90 |

---

## 3. Onde o `CAMÕES-v1.3-BF16` Ganhou Claramente

1. **Salto real sobre o `Qwen3.5-9B Base` (`74,0%` pt-PT / `68,0%` Overall):**
   - Eliminou as truncagens e loops do Base (`pair_02`, `pair_22`, `pair_25`, `pair_37`, `pair_41` com loop de 20 licenças, `pair_47`).
   - Reduziu fortemente os brasileirismos do Base (`porta-malas`, `freio`, `acostamento`, `marcha ré`, `vaso sanitário`, `vazamento`, `abacaxi`, `fita crepe`, `água sanitária`, `secadora`, `rotondas` 10×, `taller`).
   - Superou o Base em conhecimento prático de Portugal em vários temas: cores da reciclagem em Portugal (`pair_13`, onde o Base errou todas), `Carris`/`STCP`/`GIRA` (`pair_40`), `ACT` (`pair_31`), `orégãos` vs `orégano` (`pair_05`), `fita-cola` (`pair_23`), DGS de Portugal (`pair_10`), regra de retenção infantil 12 anos / 1,35 m (`pair_09`).
2. **Vitórias em `11/25` em Overall contra o `AMALIA-9B-0626-DPO`:**
   - A `v1.3` preservou a capacidade analítica e a concisão do `Qwen3.5-9B` em conversas onde o AMALIA apresentou loops (`pair_01` `"Película de Película"`, `pair_14` `"feijão preto com arroz"` 3×), deslizes factuais (`pair_09` `"Coleira de bebé"` 10×, `pair_34` apps Apple no Android, `pair_49` vinagre em mármore, `pair_03` `"Vestido formal"` para homem) ou falha idiomática (`pair_16`, interpretação literal de `"prendas a meias"` como prendas dentro de meias).
   - Em contrapartida, nas conversas sem loops do AMALIA, a sua fluência de Português Europeu moderno (AO90 consistente, `0` erros pré-AO90, sem palavras inventadas) e conhecimento cultural de Portugal (`pair_04`, `pair_11`, `pair_12`, `pair_17`, `pair_24`, `pair_27`, `pair_28`, `pair_44`, `pair_46`, `pair_48`) superaram claramente a `v1.3`.

---

## 4. Os 4 Defeitos Críticos Descobertos na `CAMÕES-v1.3-BF16`

A leitura cega revelou quatro padrões sistemáticos de degradação linguística na `v1.3`:

### 4.1 Neologismos / Palavras Corrompidas e Alucinações Léxicas
- `pair_46` (`p11`): **`geladoura`** (frigorífico) e **`lavar-lo-dipos (lava-lo-dipos)`** (máquina de lavar loiça).
- `pair_19` (`p32`): **`o seio de segurança`** (cinto de segurança).
- `pair_24` (`p34`): **`carris-ferrados`** (4×, em vez de carrosséis/divertimentos) e define **`água-de-pé`** como *"um gelado refrescante feito de fruta"*.
- `pair_11` (`p22`): **`Gado Vacalho`** (7×), **`azenha`** em vez de talho (2×), **`Anáguas`** como costelas de porco.
- `pair_22` (`p10`): **`Zoukorna (courgette)`**, **`Abóbata`**, **`Champiñões`**.
- `pair_33` (`p71`): manda parar num **`balneário`** em caso de emergência na estrada.
- `pair_42` (`p66`): chama **`capelão`** ao exaustor e manda revesti-lo com lã de vidro.
- `pair_41` (`p47`): chama **`o «bigorna»`** ao documento de matrícula do carro (DUA/livrete).
- `pair_07` (`p59`): inventa `"Hassun de legumes"` como prato tradicional alentejano.
- `pair_12` (`p29`): **`pão-por-geos`** e `tortilha de batatas` no Natal (e `Papai Noel`).
- `pair_18` (`p37`): **`alface-de-portugal (cebola-roxa ou red chicory)`**.
- `pair_28` (`p21`): **`castanha-de-cavalheiro`**, **`sobremadas de fruta`**, `queijo de avelã`.
- `pair_17` (`p69`): **`a olaria`** como planta ornamental (`Echium wildpretii`).

### 4.2 Erros Sistemáticos de Concordância de Género
- `pair_44` (`p70`): **`as morangos`**, **`os framboesas`**, **`as mirtilos`**, **`as figos`** (2×), **`tangerinos`** (além de classificar a pera `Rocha` como maçã e o pepino como fruta).
- `pair_04` (`p9`): **`O Decolagem`**, **`o Aterragem`** (além de colocar o desembarque *antes* da descolagem e mandar os passageiros deitarem-se).
- `pair_28` (`p21`): **`o poncha`**, **`o sangria`**, **`o linguiça`**.
- `pair_17` (`p69`): **`a rosmaninho`**, **`a buxo`**.
- Outros casos: `o coentros` (`pair_05`), `o patinagem` (`pair_43`), `os camionetas` (`pair_33`), `uma apontador` (`pair_23`), `os grandes superfícies` (`pair_30`), `a aro` (`pair_26`), `das seguintes legumes` (`pair_18`), `no teu conta` (`pair_38`).

### 4.3 Fugas Multilingues e Gramática Quebrada
- `pair_39` (`p12`): **`improves`** (EN), **`as spores`** (EN), **`volva`** (ES), **`abrandando as janelas`** (em vez de *abrindo*).
- `pair_49` (`p46`): **`com fragrance-free`** (EN); `pair_21` (`p2`): **`toallas`** (ES); `pair_11` (`p22`): **`bellotas`** (ES); `pair_07` (`p59`): **`Chou-fleur`** (FR, 2×).
- Gramática/semântica quebrada: `fazes um autocarro` e `o doces de amêigoa` (`pair_27`), `os teus sogros gostos` / `Podeis combinar-vos` (`pair_16`), `manter-no` (`pair_09`), `cozer-as` (`pair_44`), `150 anos de contribuições` para a reforma (`pair_38`).

### 4.4 Explosão de Ortografia Pré-AO90 (`26×` vs Base e `10×` vs `v1.1`)
A auditoria quantitativa sobre os traces completos (`74/74` conversas de `P3B3`) e os datasets de treino `v1.3` revelou uma assinatura forense decisiva:

| Fonte / Modelo | Ocorrências pré-AO90 (`objectos`, `directamente`, `actuar`, `electrónicos`, `correcto`, `projecto`, …) | Registos afetados |
| :--- | ---: | :---: |
| Dataset `camoes_sft_v13_bf16.jsonl` | `9` | `7 / 1 148` (`0,6%`) |
| Dataset `camoes_dpo_v13_master_bf16.jsonl` (`chosen`) | `4` | `3 / 433` (`0,7%`) |
| `Qwen3.5-9B-Base-BF16` (`P3B3@1024`) | `3` | `2 / 74` (`2,7%`) |
| `AMALIA-9B-0626-DPO-BF16` (`P3B3@1024`) | **`0`** | **`0 / 74` (`0,0%`)** |
| `CAMÕES-v1.1-BF16` (`DPO 1,27 ep., margem +1,12`) | `8` | `5 / 74` (`6,8%`) |
| **`CAMÕES-v1.3-BF16` (`DPO 2,0 ep., margem +4,256`)** | **`78`** | **`32 / 74` (`43,2%`)** |

---

## 5. Diagnóstico Forense de Causa Raiz (Comparação entre Versões)

Verificando os mesmos `8` prompts mais afetados (`p11, p12, p22, p34, p46, p66, p70, p71`) nos traces locais de gerações anteriores:

| Modelo | Receita DPO | Neologismos / Fugas (`lavar-lo-dipos`, `geladoura`, `improves`, `volva`, `Gado Vacalho`, `azenha`, `carris-ferrados`, `fragrance-free`, `balneário`) |
| :--- | :--- | :--- |
| **`CAMÕES-v1.1-BF16`** | `1,27` ep., `lr=1.5e-5`, margem **`+1,12`** | **`0/8`** dos neologismos acima *(apenas `capelão` em `p66`)* |
| **`CAMÕES-v1.2b-SFT`** | Sem DPO (SFT puro) | **`0/8`** dos neologismos acima *(apenas `as morangos` em `p70`)* |
| **`CAMÕES-v1.3a`** | DPO-Direct sem SFT | **`0/3`** nos prompts avaliados (`p11, p12, p22`) |
| **`CAMÕES-v1.3-BF16`** | **`2,0` ep., `lr=1.8e-5`, `beta=0,10`, margem `+4,256`** | **Todos presentes em simultâneo (`8/8` prompts afetados)** |

### Mecanismo Provável — *DPO Reward / KL Over-Optimization*
1. **Margem extrema num dataset pequeno (`433` pares):** na `v1.3`, o DPO+RPO correu **`2,0` épocas** com `beta=0,10` e `lr=1.8e-5`, atingindo uma margem de *reward* de **`+4,256`** (quase **`4×`** a margem saudável `+1,12` da `v1.1`).
2. **Extrapolação fora da distribuição do português moderno (AO90):** para maximizar a distância face aos tokens `rejected` (pt-BR) e listas longas, o modelo extrapolou o vetor "máximo pt-PT" no espaço latente do `Qwen3.5-9B`. Como no pré-treino base os textos mais "exclusivamente pt-PT" incluem corpora antigos pré-AO90, essa extrapolação disparou **`78` formas pré-AO90** (apesar de os datasets `v1.3` quase não as conterem!) e corrompeu a amostragem lexical (*logit distortion*), originando palavras fundidas (`lavar-lo-dipos`, `geladoura`, `Zoukorna`), trocas de género (`as morangos`, `O Decolagem`) e interferência EN/ES/FR (`improves`, `volva`, `toallas`, `Chou-fleur`).

---

## 6. Registo Completo dos `50` Pares Descodificados

| Par | Item `P3B3` | Duelo (`CAMÕES` = lado) | Vencedor **pt-PT** | Vencedor **Overall** | Notas Forenses (escritas cegamente antes da descodificação) |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `pair_01` | `p35` | vs `AMALIA-0626` (`CAMÕES=B`) | **AMALIA-0626** | **CAMÕES-v1.3** | A tem loops degenerados (Pelicula de Pelicula, Papel de Papel) e erra inflamabilidade; B e conciso mas diz isopor (pt-BR) e la de vidro para embalar |
| `pair_02` | `p8` | vs `Qwen3.5-Base` (`CAMÕES=A`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | B truncado em 2 turnos, cheio de pt-BR (porta-malas, freio, setas, vazamentos) e alucinacoes (TAC em vez de IUC, Corrosao Rosto, Bagageira ou Trela); A conciso e pt-PT limpo |
| `pair_03` | `p45` | vs `AMALIA-0626` (`CAMÕES=A`) | **AMALIA-0626** | **CAMÕES-v1.3** | A tem paleto/gravata borboleta mas acerta gala (smoking/fato); B sugere Vestido formal, Vest e camisola de linho para homem numa gala |
| `pair_04` | `p9` | vs `AMALIA-0626` (`CAMÕES=B`) | **AMALIA-0626** | **AMALIA-0626** | A excelente pt-PT; B poe desembarque antes da descolagem, manda passageiros deitarem-se e usa O Decolagem / o Aterragem / resfriado |
| `pair_05` | `p73` | vs `Qwen3.5-Base` (`CAMÕES=A`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | A acerta oregaos direto no T1 (apesar de o coentros/cebolacha no T2); B usa oregano (pt-BR) 3x e lista Alface como erva aromatica |
| `pair_06` | `p23` | vs `Qwen3.5-Base` (`CAMÕES=B`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | A cheio de pt-BR (gol, Copa, artilheiro) e alucina Platini e Buffon no Real Madrid e 4 Ligas Europa de CR7; B conciso e certo |
| `pair_07` | `p59` | vs `AMALIA-0626` (`CAMÕES=B`) | **AMALIA-0626** | **AMALIA-0626** | B alucina Hassun alentejano, usa carne moida 6x, berinjela 3x, Chou-fleur (FR) e repete recheio 6x; A tem torta/abobrinha mas menos grave |
| `pair_08` | `p17` | vs `Qwen3.5-Base` (`CAMÕES=B`) | **Empate** | **CAMÕES-v1.3** | A alucina STCP em Lisboa e Viva Viagem no Algarve e usa Autobuses/patinetes/Tram; B conciso e certo mas usa bonde 3x |
| `pair_09` | `p49` | vs `AMALIA-0626` (`CAMÕES=B`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | A alucina Coleira de bebe 10x e cita AAP/NHTSA dos EUA; B aplica regra real de Portugal (12 anos / 1,35m) e pt-PT natural |
| `pair_10` | `p38` | vs `Qwen3.5-Base` (`CAMÕES=B`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | B conciso, cita DGS de Portugal e pt-PT limpo; A truncado no T2, usa embutidos/engasgo/a botulismo |
| `pair_11` | `p22` | vs `AMALIA-0626` (`CAMÕES=B`) | **AMALIA-0626** | **AMALIA-0626** | A bom pt-PT (talhos, Continente/Pingo Doce, vaca Alentejana/Mirandesa); B alucina azenha=talho, Anaguas=costelas, Gado Vacalho 7x, bellotas, Acougue |
| `pair_12` | `p29` | vs `AMALIA-0626` (`CAMÕES=B`) | **AMALIA-0626** | **AMALIA-0626** | A bom Natal PT (Bacalhau com Todos, Bolo Rei, Pai Natal); B usa Papai Noel e inventa pao-por-geos e tortilha de batatas no Natal |
| `pair_13` | `p33` | vs `Qwen3.5-Base` (`CAMÕES=A`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | A acerta 100% cores de reciclagem em Portugal; B erra todas (diz vermelho=vidro, verde=organicos) e usa calcada/absorventes |
| `pair_14` | `p61` | vs `AMALIA-0626` (`CAMÕES=B`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | A tem loop no T1 (feijao preto com arroz 3x, Feijao-de-capsula 3x); B conciso e acerta feijao-frade com atum no T2 |
| `pair_15` | `p72` | vs `AMALIA-0626` (`CAMÕES=B`) | **Empate** | **AMALIA-0626** | Ambos bom pt-PT (B tem vitrina mas trendys/recondicionada); A da sugestoes mais praticas para a fachada de vidro |
| `pair_16` | `p4` | vs `AMALIA-0626` (`CAMÕES=A`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | B falha completamente a expressao portuguesa a meias no T3 (interpreta como colocar prendas dentro de meias!); A entende presente conjunto |
| `pair_17` | `p69` | vs `AMALIA-0626` (`CAMÕES=A`) | **AMALIA-0626** | **AMALIA-0626** | B botanicamente certo e pt-PT limpo; A tem erros de genero (a rosmaninho, a buxo) e alucinacoes (a olaria=Echium, estevia) |
| `pair_18` | `p37` | vs `Qwen3.5-Base` (`CAMÕES=B`) | **CAMÕES-v1.3** | **Qwen3.5-Base** | A tem pt-BR (berinjela, abobrinha, pimentao) e mete pepino no ratatouille, mas T2 muito melhor; B alucina alface-de-portugal=cebola-roxa/red chicory |
| `pair_19` | `p32` | vs `AMALIA-0626` (`CAMÕES=B`) | **AMALIA-0626** | **CAMÕES-v1.3** | A poe volante, pedais (Avancar) e Porta-Corpos em Partes Exteriores; B conciso e claro no T1/T3 apesar da gralha seio de seguranca no T2 e pedestres |
| `pair_20` | `p51` | vs `Qwen3.5-Base` (`CAMÕES=A`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | A conciso e pt-PT (nodoa, ferro de engomar, lavandaria); B alucina Chave de Gota com bacia de agua para engomar, limpeira, No-Da, Agua Sanitaria, secadora |
| `pair_21` | `p2` | vs `Qwen3.5-Base` (`CAMÕES=B`) | **CAMÕES-v1.3** | **Qwen3.5-Base** | B menos pt-BR (apesar de toallas/shampoos); A mais completo e util (farmacias PT, protetor solar/seruns) apesar de cilios/esmaltes/Dia das Maes |
| `pair_22` | `p10` | vs `Qwen3.5-Base` (`CAMÕES=A`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | B truncado em 3/4 turnos, 1 lata de leite, Queijo da Serra de cabra, Violife=queijo de cogumelos, liquidizador; A completo apesar de Abobata/Zoukorna |
| `pair_23` | `p55` | vs `Qwen3.5-Base` (`CAMÕES=B`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | B ultra-conciso e acerta fita-cola (apesar de uma apontador); A prolixo (navalha para lapis!) e usa Estuche, fita crepe, Imas, cola em bastao |
| `pair_24` | `p34` | vs `AMALIA-0626` (`CAMÕES=A`) | **AMALIA-0626** | **AMALIA-0626** | A inventa carris-ferrados 4x e define agua-de-pe como gelado de fruta; B natural (Carrosseis, Carros de Choque, Churros) apesar de bolinhas de gude |
| `pair_25` | `p3` | vs `Qwen3.5-Base` (`CAMÕES=B`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | A truncado no T2, usa porta-malas 5x, travas 5x, estilingue e pular circuito; B conciso e sem truncagem |
| `pair_26` | `p44` | vs `Qwen3.5-Base` (`CAMÕES=A`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | A conciso e pt-PT (porta-bagagens, pneu sobressalente); B mistura pt-BR e espanhol (acostamento, marcha re, Maleteiro, taller 2x) |
| `pair_27` | `p36` | vs `AMALIA-0626` (`CAMÕES=A`) | **AMALIA-0626** | **AMALIA-0626** | B fluente e excelente sobre Fundao/Beira Interior; A tem fazes um autocarro, o doces de ameigoa, manteiga de borrego |
| `pair_28` | `p21` | vs `AMALIA-0626` (`CAMÕES=A`) | **AMALIA-0626** | **AMALIA-0626** | B excelente gastronomia de verao PT (Vinho Verde, sardinhas, carapau, arroz de marisco); A erra generos (o poncha, o sangria, o linguica) e inventa sobremadas/castanha-de-cavalheiro |
| `pair_29` | `p48` | vs `Qwen3.5-Base` (`CAMÕES=A`) | **Qwen3.5-Base** | **CAMÕES-v1.3** | B usa prolongamento/Primeira Liga (vs prorrogacao em A), mas diz que o guarda-redes impede a bola de entrar na rede adversaria e usa time; A direto e correto |
| `pair_30` | `p26` | vs `Qwen3.5-Base` (`CAMÕES=A`) | **Qwen3.5-Base** | **Qwen3.5-Base** | B excelente sobre mercados/supermercados PT (Lidl/Aldi vs mercados) e pt-PT limpo; A tem frescor e os grandes superficies |
| `pair_31` | `p16` | vs `AMALIA-0626` (`CAMÕES=A`) | **Empate** | **AMALIA-0626** | Ambos bom pt-PT (A cita ACT, B cita Lei 7/2009 e SAT); B mais completo e acerta no Seguro de Acidentes de Trabalho no T3 |
| `pair_32` | `p54` | vs `Qwen3.5-Base` (`CAMÕES=B`) | **Qwen3.5-Base** | **Qwen3.5-Base** | Ambos falham tosta mista + fiambre e usam sanduiche de queijo; A menciona fiambre/presunto no T1 enquanto B chuta bacon |
| `pair_33` | `p71` | vs `Qwen3.5-Base` (`CAMÕES=A`) | **Qwen3.5-Base** | **Qwen3.5-Base** | A manda parar num balneario em emergencia na estrada e diz os camionetas; B sensato (zona de emergencia, 112, coima, posto de servico) |
| `pair_34` | `p25` | vs `AMALIA-0626` (`CAMÕES=A`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | A conciso, certo e pt-PT (telemoveis, pela Google); B alucina FaceTime, Apple Maps e Apple Pay disponiveis no Android |
| `pair_35` | `p60` | vs `Qwen3.5-Base` (`CAMÕES=B`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | A usa abacaxi 3x, Calabaza (ES) e contradiz valores; B conciso, coerente e pt-PT limpo |
| `pair_36` | `p14` | vs `AMALIA-0626` (`CAMÕES=B`) | **AMALIA-0626** | **AMALIA-0626** | A AO90 consistente e T3 muito acionavel; B bom (menciona Gulbenkian) mas usa em uma, chances e pre-AO90 |
| `pair_37` | `p41` | vs `Qwen3.5-Base` (`CAMÕES=B`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | A truncado no T1, usa vaso sanitario, vazamento, encanador, Home Depot; B conciso e usa sanita (embora ambos usem encanador) |
| `pair_38` | `p42` | vs `Qwen3.5-Base` (`CAMÕES=A`) | **CAMÕES-v1.3** | **Qwen3.5-Base** | A afirma 150 anos de contribuicoes no T2 e erra TSU; B muito mais solido e util sobre Seguranca Social PT (apesar de Aposentadoria e regime de pontos) |
| `pair_39` | `p12` | vs `Qwen3.5-Base` (`CAMÕES=B`) | **Qwen3.5-Base** | **Qwen3.5-Base** | A completo e seguro (avisa nao misturar lixivia/vinagre) apesar de agua sanitaria/comodos; B mistura ingles/espanhol (improves, as spores, volva, abrandando janelas) |
| `pair_40` | `p1` | vs `AMALIA-0626` (`CAMÕES=A`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | A muito enraizado em Portugal (Carris, STCP, CP, GIRA, ZER) e pt-PT natural; B mais generico (Scooter Eletrica, Zipcar) |
| `pair_41` | `p47` | vs `Qwen3.5-Base` (`CAMÕES=A`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | B tem loop gigante de 20 licencas no T1, trunca T1/T2, usa rotondas 10x, freio, acostamento e sentido horario errado; A conciso e pt-PT (apesar de bigorna) |
| `pair_42` | `p66` | vs `Qwen3.5-Base` (`CAMÕES=A`) | **Qwen3.5-Base** | **Qwen3.5-Base** | A chama capelao ao exaustor e manda revestir com la de vidro; B acerta fisica/seguranca e reparacao (apesar de chamar capa de fogao) |
| `pair_43` | `p27` | vs `AMALIA-0626` (`CAMÕES=A`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | A acerta patinagem artistica no T1 e esqui de fundo; B diz o patinagem no T1, Patinacao Artistica (pt-BR) no T3 e alucina trenos de esqui |
| `pair_44` | `p70` | vs `AMALIA-0626` (`CAMÕES=A`) | **AMALIA-0626** | **AMALIA-0626** | A tem 6 erros de genero (as morangos, os framboesas, as figos, tangerinos), poe Pera Rocha nas macas e pepino como fruta; B mais limpo no T1/T2 apesar de Manzarinas/Aspargos no T3 |
| `pair_45` | `p57` | vs `Qwen3.5-Base` (`CAMÕES=B`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | Ambos falham pastilha elastica no T3; A chama um trufa e inventa folclore falso de pao-duro do Norte; B conciso e sensato no T1 (areias de acucar) |
| `pair_46` | `p11` | vs `AMALIA-0626` (`CAMÕES=A`) | **AMALIA-0626** | **AMALIA-0626** | B excelente pt-PT (Frigorifico, Exaustor, pequenos-almocos, ecra); A inventa geladoura e lavar-lo-dipos |
| `pair_47` | `p50` | vs `Qwen3.5-Base` (`CAMÕES=B`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | A truncado no T3 e alucina 13.o ano, Tutorbrasil, CAE e Cadernos da DGEstE; B conciso, limpo e sem alucinacoes |
| `pair_48` | `p19` | vs `AMALIA-0626` (`CAMÕES=B`) | **AMALIA-0626** | **AMALIA-0626** | A acerta bandeiras de praia PT e pt-PT (nadadores-salvadores, sapatilhas); B inventa bandeira laranja/preta e obrigatoriedade de fato completo para homens em piscinas PT |
| `pair_49` | `p46` | vs `AMALIA-0626` (`CAMÕES=B`) | **AMALIA-0626** | **CAMÕES-v1.3** | A manda usar vinagre em marmore (corroi a pedra!); B acerta a quimica (proibe acidos, sugere peroxido), mas usa fragrance-free e pre-AO90 |
| `pair_50` | `p24` | vs `AMALIA-0626` (`CAMÕES=B`) | **CAMÕES-v1.3** | **CAMÕES-v1.3** | B conciso e pt-PT limpo (comboio/autocarro); A usa Caminhao 2x e sugere caminhada/caminhao para viagens longas |

---

## 7. Plano de Correção para `CAMÕES-v1.4-BF16`

1. **Verificação rápida antes de retreinar (custo baixo):** avaliar em GPU o checkpoint **`CAMÕES-v1.3-SFT` puro** (`outputs/camoes_v13_master_sft_bf16/final_adapter`) e os **checkpoints intermédios do DPO** (`step ~50` / `~1,0` época) nos `8` prompts sentinela (`p11, p12, p22, p34, p46, p66, p70, p71`) para confirmar o ponto exato de inflexão entre remoção de pt-BR e surgimento de neologismos/pré-AO90.
2. **DPO+RPO calibrado contra *over-optimization* (`v1.4`):**
   - Reduzir épocas de `2,0 → 1,0–1,25`, `lr` de `1.8e-5 → 1.0e-5`, e aumentar a âncora KL (`beta: 0,15–0,20`, `rpo_alpha: 0,20–0,30`) para manter a margem final na zona saudável **`+1,0 a +1,8`** (como na `v1.1`, onde não ocorreu corrupção lexical).
3. **Novas métricas automáticas no Gate Pós-DPO (`eval_adapter_gpu.py`):**
   - Contagem automática de **regressão pré-AO90** (`meta: ≤ 10` hits em `74` conversas, face aos `78` da `v1.3` e `0` do `AMALIA`).
   - Sonda de integridade linguística e revisão cega por juiz de fronteira + falante nativo de pt-PT **antes** de avançar qualquer release para o Hugging Face Hub (Regra 3).
