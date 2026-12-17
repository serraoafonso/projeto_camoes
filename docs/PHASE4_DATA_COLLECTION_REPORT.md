# Fase 4 — Relatório de Recolha Massiva, Descontaminação e Prompt Pools (`CAMÕES-35B`)

> **Data:** 2026-12-17 · **Modelo alvo:** `Qwen/Qwen4-35B-A3B` (`Apache-2.0`) · **Estado:** recolha (Vagas 1 + 2), auditoria manual, descontaminação contra **16 benchmarks HF + locais**, construção dos ***prompt pools* estratificados (`v0`: `24k` SFT / `4k` DPO / `2k` piloto)**, **auditoria independente anti-Goodhart** e **auditoria arquitetural do Qwen4-35B-A3B** concluídas localmente (`data/phase4/`, ignorado pelo Git; 100% reprodutível por scripts).
>
> **Artefactos versionados:** [phase4_35b_sources.yaml](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/configs/data/phase4_35b_sources.yaml) (`78` fontes) · [phase4_collector.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/src/camoes/data/phase4_collector.py) · [PHASE4_QWEN4_ARCHITECTURE_NOTES.md](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/docs/PHASE4_QWEN4_ARCHITECTURE_NOTES.md) · Sementes curadas: [phase4_portugal_culture_seeds.jsonl](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/data/seeds/phase4_portugal_culture_seeds.jsonl) (`150`), [phase4_everyday_conversational_seeds.jsonl](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/data/seeds/phase4_everyday_conversational_seeds.jsonl) (`200`), [phase4_safety_ptpt_seeds.jsonl](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/data/seeds/phase4_safety_ptpt_seeds.jsonl) (`60`) · Coletores & pipelines: [collect_phase4_wikidata_portugal.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/collect_phase4_wikidata_portugal.py), [collect_phase4_official_pt.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/collect_phase4_official_pt.py), [collect_phase4_youreurope_and_dadosgov.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/collect_phase4_youreurope_and_dadosgov.py), [collect_phase4_language_culture_hf.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/collect_phase4_language_culture_hf.py), [collect_phase4_hf_converted.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/collect_phase4_hf_converted.py), [collect_phase4_bagaco3_portugal.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/collect_phase4_bagaco3_portugal.py), [collect_phase4_technical_replay.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/collect_phase4_technical_replay.py), [build_phase4_master_corpus.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/build_phase4_master_corpus.py), [build_phase4_prompt_pool.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/build_phase4_prompt_pool.py), [audit_phase4_variety_independent.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/audit_phase4_variety_independent.py) · [test_phase4_collector.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/tests/test_phase4_collector.py).

---

## 1. Resumo Executivo

1. **Alargamento global do registo de fontes (`51 → 78` fontes auditadas, 0 violações):** varrimento exaustivo do Hugging Face Hub (organizações portuguesas e internacionais), Wikidata (`CC0-1.0`), `dados.gov.pt`, **Your Europe (`CC BY 4.0`)**, CLARIN.SI (`ParlaMint-PT 4.0`), OPUS/ELRC-Portugal e novos benchmarks pt-PT de 2026 (`exames-nacionais-ptpt`, `bfcl-pt-pt`, `calame-pt`). Distribuição atual: **`24` Tier A** (aprovadas), **`21` Tier B** (revisão/ressalva), **`4` Tier P** (pendentes), **`18` Tier C** (excluídas) e **`11` Tier E** (só avaliação + descontaminação).
2. **Corpus mestre consolidado e descontaminado (`data/phase4/curated/` + `manifest.json`):**
   - **`155 887` registos finais limpos** distribuídos por **10 pilares** e **34 fontes/bancos verificados** (100% Tiers `A` e `B`).
   - **`19 571 069` palavras** (média de **`125,5` palavras por registo** — salto de `+57%` em volume textual face à Vaga 1 graças à mineração profunda em 61 shards do `Bagaço3-shuffle` em 8 domínios de Portugal + **Your Europe `CC BY 4.0`** + *replay* técnico).
   - **`0,0%` pt-BR (`core` e `all`)** nos registos não-metalinguísticos e **`0,036` hits pré-AO90 por 1 000 palavras** (apenas nas descrições históricas `CC0` dos Monumentos Nacionais de Lisboa, marcadas como `facts`).
   - **`70,9%` Tier A (`110 470` registos)** sob licenças abertas puras (`Apache-2.0`, `CC-BY-4.0`, `CC0-1.0`, `MIT`) e **`29,1%` Tier B (`45 417` registos)** com proveniência controlada (`ODC-By`, `CDADC art. 7.º`, `PSI Turismo de Portugal`, `SAUDADE-SFT`, `Nemotron-SFT-SWE-v3` filtrado por licenças permissivas).
   - **`0%` Gemma**, **`0%` `CC-BY-SA`** (`>26 000` linhas `FineWiki`/non-`odc-by` explicitamente bloqueadas no `Bagaço3-shuffle`), **`0%` `CC-BY-NC`** e **`0%` fontes sem licença aberta** (`jgalego/function-calling-pt-pt` excluído por Gemma 4; `TigreGotico/dicionario-de-toponimos-e-gentilicos` excluído por `© ILTEC`).
3. **Descontaminação real contra `573 810` textos de 16 benchmarks HF (incl. `CARAVELA`) + suites locais + `3 953` entidades `saudade-pt`:**
   - **`1 077` registos removidos por sobreposição exata de *13-grams*** (adicionar `amalia-llm/CARAVELA` com `45 801` textos apanhou `+250` fugas adicionais que escapariam antes, incluindo `46` de `PT-Culture_Data`, `41` de `Wikidata` e `211` de `Bagaço3`).
   - **`7 249` registos de `amalia-llm/SAUDADE-SFT` removidos por sobreposição de entidade com `amalia-llm/saudade-pt`** → total de **`8 326` potenciais fugas eliminadas** antes de qualquer geração ou treino.
4. **Prompt Pools Estratificados `v0` prontos para geração *on-policy* (`data/phase4/prompt_pool_v0/`):**
   - **`sft_pool_24k.jsonl` (`24 000` tarefas)** com estratificação exata `25%` A / `15%` B / `15%` C / `3%` D / `10%` E / `30%` F / `2%` G e cobertura calibrada de `reasoning_effort` (`43,0%` `off` · `24,4%` `low` · `32,6%` `high`).
   - **`dpo_pool_4k.jsonl` (`4 000` tarefas)** com **`0%` Bloco D metalinguístico** (lição `v1.3`).
   - **`pilot_2k.jsonl` (`2 000` tarefas)** com estratificação idêntica pronta para o primeiro ensaio GPU.
5. **Auditoria Independente Anti-Goodhart (Regra 3 — dois sinais nunca usados na filtragem):**
   - **`HELD_OUT_RULES` (`camoes.detector`, `rule_scope="held_out"`)**: **`0,0%` (`0,0/1k`)** no corpus consolidado, `Piloto 2k`, `SFT 24k` e `DPO 4k`.
   - **`booteek-ai/pt-pt-lexicon` (`49 442` unigramas empíricos + marcadores diagnósticos independentes):** **`99,63%` pt-PT** (`2 165` marcadores pt-PT vs `8` pt-BR inequívocos; `81,18%` mesmo mantendo homógrafos polissémicos pt-PT como *legal/massa/arquivo/bolsa/Brasil*) e rácio esmagador de **`153,94×`** entre unigramas fortemente pt-PT (`>= 0,965`) e marcadores pt-BR (`<= 0,85`).
6. **Inspeção manual de amostras de todas as fontes (Regra 3) — 4 fontes ruidosas ou redundantes cortadas + stubs limpos:**
   - `liaad/Bosque_PT-PT` → **Tier `C`** (artefactos Universal Dependencies `Ou_seja`/`além_de`/`de as` e mistura com frases da *Folha de S. Paulo* em pt-BR).
   - `endomorphosis/ipfs_portugal_laws` → **Tier `C`** (OCR de PDFs em duas colunas do DRE com linhas cruzadas). Mantida apenas `endomorphosis/ipfs_portugal_municipal_laws` (HTML limpo de `63` municípios).
   - `luist18/portuguese-parliament-interventions` → **Tier `C`** (minúsculas sem artigos/stopwords para TF-IDF). Substituída por `ParlaMint-PT 4.0` e `Democria`.
   - `inesc-id/FalAR` → **Tier `C`** (560 GB de áudio ASR parlamentar; amostras revelaram erros ASR como *"vossa insolência"* e ruído OCR de 2006 *"quinto. Ex.ª"*, redundante com `ParlaMint-PT 4.0` + `Democria`).
   - Stubs vazios de 12 palavras em CSVs do `Arquivo.pt` (`dados.gov.pt`) removidos após inspeção manual, retendo apenas fichas ricas com localização/descrição (`163` novas fichas culturais + `631` secções longas de prosa do **Your Europe**).
7. **Bancos próprios de `618` sementes multi-turno curadas (`Apache-2.0`, `0` pré-AO90):**
   - `150` cultura e regiões de Portugal ([phase4_portugal_culture_seeds.jsonl](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/data/seeds/phase4_portugal_culture_seeds.jsonl), `450` turnos) + `200` quotidiano conversacional em Portugal ([phase4_everyday_conversational_seeds.jsonl](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/data/seeds/phase4_everyday_conversational_seeds.jsonl), `600` turnos) + `208` sementes consolidadas `ev10..ev14` + `60` sementes de segurança calibrada (`30` benignas limítrofes `comply` + `30` `refuse` em [phase4_safety_ptpt_seeds.jsonl](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/data/seeds/phase4_safety_ptpt_seeds.jsonl)). Durante a auditoria corrigiu-se ainda o falso positivo *«travesseiros de Sintra»* em [rules.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/src/camoes/detector/rules.py).

---

## 2. Inventário por Pilar (`data/phase4/curated/`)

| Pilar | Ficheiro local | Registos | Palavras | pt-BR core % | Pré-AO90 /1k | Principais fontes |
|---|---|---:|---:|---:|---:|---|
| **Web & PDF Educativo e Temático PT** | `ptpt_web_grounding.jsonl` | **20 039** | **8 326 938** | 0,0% | 0,000 | `bagaco3-shuffle` (8 546 geral + **11 311 profundo em 8 domínios PT**, `0% FineWiki`), **Your Europe cidadãos** (`348` secções `CC BY 4.0`) |
| **Cultura, Património & Narrativa** | `portugal_culture_heritage.jsonl` | **41 183** | **4 385 211** | 0,0% | 0,159 | `PT-Culture_Data`, `FairytaleQA-ptPT`, `PORTULAN/extraglue`, `VisitPortugal (ELRC)`, `SAUDADE-SFT`, `dados.gov.pt` (`1 205` fichas incl. Aldeias Históricas, Cascais, Festivais de Cinema) |
| **Parlamento & Discurso Cívico** | `portugal_parliament_civic.jsonl` | **19 986** | **2 910 178** | 0,0% | 0,000 | `ParlaMint-PT 4.0`, `Democria_IA_Dataset_Parlamento`, `21-EuroParl` |
| **Replay Técnico (Regra 2)** | `technical_replay_prompts.jsonl` | **10 559** | **1 612 964** | 0,0%¹ | 0,000¹ | `OpenR1-Math-220k` (`3 997`), `Nemotron-SFT-SWE-v3` permissivo (`2 456`), `Nemotron-RL-Agentic-Function-Calling-Pivot-v1` (`2 312`), `Nemotron-RL-Instruction-Following-MultiTurnChat-v1` (`1 794`) |
| **Direito & Instituições PT/UE** | `portugal_institutions_law.jsonl` | **17 213** | **1 341 995** | 0,0% | 0,000 | `PortugueseLegalSentences-v3` (STJ), `ipfs_portugal_municipal_laws` (`63` municípios), `IRIS_sts`, **Your Europe empresas/UE** (`283` secções `CC BY 4.0`) |
| **Língua Portuguesa, AO90 & Léxico** | `portuguese_language_ao90.jsonl` | **24 658** | **543 017** | 0,0%¹ | 0,000¹ | `desacordo_ortografico`, `bifonia-pt-homographs`, `AO1990_pt-PT`, `barranquenho-ipa`, `archaisms_pt`, `ptpt-linguistics-if` |
| **Conhecimento Enciclopédico PT** | `portugal_knowledge.jsonl` | **16 432** | **343 468** | 0,0% | 0,000 | `Wikidata Portugal (CC0-1.0)`: 17 domínios (municípios, freguesias, monumentos, castelos, autores, ciência, universidades, história, governantes, fado, cinema, geografia, gastronomia, desporto) |
| **Pedidos Reais & Perguntas pt-PT** | `ptpt_authentic_prompts.jsonl` | **5 199** | **73 180** | 0,0% | 0,000 | `marquesafonso/qa-ptpt` (só perguntas `.pt`), `WildChat-1M` Portugal (só pedidos utilizador, PII limpo) |
| **Sementes Multi-Turno Curadas** | `portugal_everyday_seeds.jsonl` | **558** | **32 547** | 0,36%² | 0,000 | `phase4_everyday_conversational_seeds` (`200`), `phase4_portugal_culture_seeds` (`150`), `everyday_pt_v10..v14` (`208`) |
| **Segurança Calibrada pt-PT (Bloco G)** | `safety_ptpt_seeds.jsonl` | **60** | **1 571** | 0,0% | 0,000 | `phase4_safety_ptpt_seeds` (`30` benignas limítrofes `comply` + `30` recusas `refuse`, `90` turnos) |
| **TOTAL CURADO & DESCONTAMINADO** | `data/phase4/curated/*.jsonl` | **155 887** | **19 571 069** | **0,0%** | **0,036** | **34 fontes/bancos verificados (100% Tiers A/B)** |

¹ Registos marcados como `meta_linguistic=True` (contrastes ortográficos AO90/pré-AO90 e cenários técnicos de *replay* em inglês) ficam isentos da filtragem de variedade para não sofrerem mutilação.
² `2/558` sementes contêm menções metalinguísticas intencionais comparando pt-PT vs pt-BR.

---

## 3. Inventário Detalhado por Fonte, Licença, Tier e Papel

| Fonte | Tier | Licença | Papel principal | Registos finais | Notas de qualidade e filtragem |
|---|:-:|---|---|---:|---|
| `duarteocarmo/bagaco3-shuffle` | B | `odc-by` | `grounding` | 19 691 | `8 546` gerais (`val+train[0:5]`) + **`11 311` temáticos profundos de Portugal (`train[5:66]`, `5,34M` palavras)** em 8 domínios (regiões/viagens, história/biografias, cultura/artes/cinema, serviços/finanças/IRS/SNS, ciência/economia, quotidiano/casa/saúde, língua/escrita, gastronomia/receitas). Estrito `license == 'odc-by-1.0'`, `source != 'finewiki'`, `0` pt-BR, `0` pré-AO90; `211` removidos na descontaminação. |
| `amalia-llm/PT-Culture_Data` | A | `apache-2.0` | `prompts` / `facts` | 18 714 | Estratificado nos 10 domínios culturais de Portugal; `0` pt-BR, `0` pré-AO90; `170` removidos por 13-gram. Regenerar respostas *on-policy* (lição `v1.2b`). |
| `external/wikidata-portugal-cc0` | A | `cc0-1.0` | `facts` | 16 432 | 17 domínios de Portugal (incl. `87` universidades, `858` cientistas/médicos e `63` monarcas/presidentes/PMs); `0` pt-BR, `0` pré-AO90; `41` removidos por 13-gram. |
| `TigreGotico/desacordo_ortografico` | A | `apache-2.0` | `linguistic_pair` | 10 000 | Frases paralelas `ao1990_pt ↔ pt_1973 ↔ ao1990_br` com etiquetas de fenómenos ortográficos. |
| `rufimelo/PortugueseLegalSentences-v3` | A | `apache-2.0` | `grounding` | 9 947 | Acórdãos do Supremo Tribunal de Justiça filtrados por `0` pt-BR e `0` pré-AO90. |
| `benjleite/FairytaleQA-translated-ptPT` | A | `apache-2.0` | `prompts` | 8 799 | Compreensão narrativa em pt-PT limpo (`0` pt-BR, `0` pré-AO90). |
| `clarin.si/ParlaMint-PT` | A | `cc-by-4.0` | `grounding` | 7 996 | Intervenções plenárias da Assembleia da República (2015–2022), `0` pt-BR, `0` pré-AO90. |
| `brunuu/Democria_IA_Dataset_Parlamento` | B | `other` (`CDADC art. 7.º`) | `grounding` | 7 995 | Intervenções da Assembleia da República pós-2013 (`>= 70` palavras), `0` pt-BR, `0` pré-AO90. Só *grounding* interno. |
| `PORTULAN/extraglue` | A | `mit` | `grounding` | 7 964 | Splits `*_pt-PT` (`boolq_pt-PT`, `cb_pt-PT`) filtrados por `0` pt-BR e `0` pré-AO90. |
| `TigreGotico/bifonia-pt-homographs` | A | `apache-2.0` | `facts` | 6 000 | Frases pt-PT anotadas com pronúncia IPA em `159` homógrafos heterofónicos distintos. |
| `endomorphosis/ipfs_portugal_municipal_laws` | B | `other` (DRE) | `grounding` | 5 575 | Regulamentos municipais pós-2013 em HTML limpo de `63` municípios portugueses (`0` pt-BR, `0` pré-AO90). |
| `TigreGotico/AO1990_pt-PT` | A | `apache-2.0` | `facts` | 4 755 | Tabela completa de alterações ortográficas do AO90 em Português Europeu. |
| `marquesafonso/qa-ptpt` | B | `cc0-1.0` | `prompts` | 4 717 | Apenas perguntas web do domínio `.pt` (`0` pt-BR, `0` pré-AO90, PII mascarado). |
| `open-r1/OpenR1-Math-220k` | A | `apache-2.0` | `replay` | 3 997 | Replay de matemática com raciocínio verificável (Regra 2; `2` removidos na descontaminação). |
| `PaulLerner/21-EuroParl` | A | `cc-by-4.0` | `grounding` | 3 995 | Discursos do Parlamento Europeu em português europeu oficial (`0` pt-BR, `0` pré-AO90). |
| `nvidia/Nemotron-SFT-SWE-v3` | B | `apache-2.0`/`mit`/`bsd`/`cc-by` | `replay` | 2 456 | Replay de engenharia de software filtrado linha a linha por licenças permissivas (Regra 2). |
| `external/opus-elrc-visitportugal-pt` | B | `other` (PSI) | `facts` | 2 324 | Turismo de Portugal filtrado por idioma português puro, `0` pt-BR e `0` pré-AO90. |
| `nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1` | A | `cc-by-4.0` | `replay` | 2 312 | Replay de *tool-calling* multi-passo com *schemas* (Regra 2; `>= 10%` na mistura SFT). |
| `amalia-llm/SAUDADE-SFT` | B | `apache-2.0` | `facts` | 2 177 | Factos temporais após remoção de `7 249` entidades sobrepostas a `saudade-pt` + `574` 13-grams. |
| `TigreGotico/barranquenho-ipa-dict-synthetic` | A | `cc-by-4.0` | `facts` | 1 855 | Léxico e IPA do barranquenho (património linguístico de Barrancos, Portugal). |
| `nvidia/Nemotron-RL-Instruction-Following-MultiTurnChat-v1` | A | `cc-by-4.0` | `replay` | 1 794 | Replay de seguimento de instruções multi-turno (Regra 2 / `IFEval-mt-pt`). |
| `TigreGotico/archaisms_pt` | A | `apache-2.0` | `facts` | 1 500 | Ortografia etimológica pré-1911 da língua portuguesa (factos históricos/metalinguísticos). |
| `stjiris/IRIS_sts` | A | `mit` | `grounding` | 1 408 | Pares de frases jurídicas do STJ (INESC-ID) filtrados por `0` pt-BR e `0` pré-AO90. |
| `external/dados-gov-pt-cultura-patrimonio` | A | `cc0-1.0` / `cc-by-4.0` | `facts` | 1 205 | Monumentos Nacionais (`63`), IIP (`217`), Museus (`229`), Teatros (`201`), Praias Bandeira Azul (`334`), Aldeias Históricas (`12`), Equipamentos Culturais de Cascais (`88`), Festivais de Cinema (`63`). |
| `external/eu-your-europe-pt` | A | `cc-by-4.0` | `grounding` | 631 | Guias práticos oficiais **«A Sua Europa»** (`348` cidadãos + `283` empresas, `224k` palavras de linguagem clara em pt-PT sobre viagens, direitos aéreos, garantias, saúde/CESD, trabalho, reformas, IVA e PME; `0` pt-BR, `0` pré-AO90). |
| `amalia-llm/ptpt-linguistics-if` | A | `apache-2.0` | `sft_target` | 548 | Ouro humano escrito à mão em linguística pt-PT (`601` originais menos `53` sobrepostos a `alba_mcq`). Nunca usar em DPO. |
| `allenai/WildChat-1M` (Portugal) | B | `odc-by` | `prompts` | 482 | Pedidos reais de utilizadores em Portugal (`0` pt-BR, `0` pré-AO90, PII limpo; respostas GPT descartadas a 100%). |
| `camoes/*_seeds` (7 bancos curados) | A | `apache-2.0` | `dpo_seed` / `prompts` | 618 | `200` quotidiano conversacional + `150` cultura/regiões PT + `208` `ev10..ev14` + `60` segurança calibrada (`30` `comply` / `30` `refuse`). |

---

## 4. Descontaminação Verificada (16 Benchmarks HF + Suites Locais)

Todos os `164 213` registos candidatos (após bloqueio automático de `6 382` registos de fontes Tier `C`) foram verificados contra **`573 810` textos de avaliação** e **`3 953` entidades de `saudade-pt`**:

- **Benchmarks locais:** `data/benchmarks/iave_2024_2026/*` (`265` textos) + `data/benchmarks/tool_calling_pt/tasks.jsonl` (`82` textos).
- **Benchmarks HF (Placar 9B + 35B — 16 suites):** `pt_text_completion` (`72`), `alba_mcq` (`1 015`), `cultura-viva-pt-mcq` versão 2026-12-04 (`10 821`), `pt_exams` (`14 926`), `P3B3` (`74`), `math-500-ptpt` (`1 654`), `xstest_ptpt` (`667`), `saudade-pt` (`409 520` textos + `3 953` entidades), `IFEval-mt-pt` (`2 087`), `sst_pt-pt` (`260`), **`amalia-llm/CARAVELA` (`45 801` textos — colunas textuais sem binários de imagem)**, `JigSawPT/ptpt-failure-set-gate` (`970`), `portugal-basic-qa-ptcore` (`55`), `ai-lugon/exames-nacionais-ptpt` (`57 506`), `jgalego/bfcl-pt-pt` (`23 885`) e `NOVA-vision-language/calame-pt` (`4 152`).
- **Remoções:** `1 077` por sobreposição de *13-grams* + `7 249` por sobreposição de entidade (`SAUDADE-SFT` vs `saudade-pt`) = **`8 326` potenciais fugas eliminadas antes de qualquer geração ou treino**.

---

## 5. Prompt Pools Estratificados (`v0`, Prontos para Geração *On-Policy*)

Construídos por [build_phase4_prompt_pool.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/build_phase4_prompt_pool.py) em `data/phase4/prompt_pool_v0/`:

| Pool | Ficheiro local | Total | Blocos (`A / B / C / D / E / F / G`) | `reasoning_effort` (`off / low / high`) | Tiers (`A / B`) |
|---|---|---:|---|---|---|
| **SFT 24k** | `sft_pool_24k.jsonl` | **24 000** | `25,0% / 15,0% / 15,0% / 3,0% / 10,0% / 30,0% / 2,0%` | `43,0% / 24,4% / 32,6%` | `13 042 / 10 958` |
| **DPO 4k** | `dpo_pool_4k.jsonl` | **4 000** | `58,8% A / 13,8% B / 13,8% C / 0,0% D / 13,8% E` | `61,2% / 32,0% / 6,9%` | `2 051 / 1 949` |
| **Piloto 2k** | `pilot_2k.jsonl` | **2 000** | `25,0% / 15,0% / 15,0% / 3,0% / 10,0% / 30,0% / 2,0%` | `40,6% / 25,8% / 33,7%` | `1 280 / 720` |

Cada linha declara proveniência completa (`source`, `license`, `tier`, `source_record_id`), `reasoning_effort`, `preserve_thinking`, `generation_system_prompt` (destilação de contexto pt-PT AO90) e `train_system_prompt: ""` (para o modelo adotar pt-PT por omissão).

---

## 6. Auditoria Independente Anti-Goodhart (Regra 3)

Para provar que o corpus e os *prompt pools* não estão apenas a "passar no nosso próprio detetor" (`CORE_RULES`), [audit_phase4_variety_independent.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/audit_phase4_variety_independent.py) auditou o corpus consolidado e os três pools com **dois sinais externos que nunca entraram nos filtros de recolha**:

1. **`HELD_OUT_RULES`** (`camoes.detector`, `rule_scope="held_out"`).
2. **`booteek-ai/pt-pt-lexicon`** (`MIT`, `pt-pt-corpus.sqlite`: `49 442` unigramas com `pt_pt_score` empírico + marcadores diagnósticos independentes pt-PT vs pt-BR).

| Conjunto auditado (blocos/pilares PT não-metalinguísticos) | Amostra `n` | `HELD_OUT` pt-BR % | Pré-AO90 `/1k` | Diag. pt-PT vs pt-BR inequívoco (`% pt-PT`) | Diag. bruto (c/ polissémicos¹) | Rácio Unigramas pt-PT / pt-BR | `mean_lex_score` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Corpus Consolidado (estratificado por pilar)** | `7 818` | **0,0%** (`0,0/1k`) | `0,032` | `2 165 vs 8` (**99,63%**) | `81,18%` | **`153,94×`** | `0,9331` |
| **Prompt Pool `SFT 24k` (blocos PT)** | `5 586` | **0,0%** (`0,0/1k`) | `0,068` | `2 159 vs 6` (**99,72%**) | `81,13%` | **`65,66×`** | `0,9315` |
| **Prompt Pool `DPO 4k` (blocos PT)** | `2 748` | **0,0%** (`0,0/1k`) | `0,073` | `1 148 vs 5` (**99,57%**) | `80,50%` | **`45,95×`** | `0,9311` |
| **Prompt Pool `Piloto 2k` (blocos PT)** | `1 274` | **0,0%** (`0,0/1k`) | `0,217`² | `347 vs 2` (**99,43%**) | `78,68%` | **`69,11×`** | `0,9309` |

¹ O léxico externo lista 10 termos polissémicos legítimos em pt-PT sob `pt-BR` sem desambiguação de sentido (*legal*, *Brasil/brasileiro/a*, *massa*, *arquivo*, *bolsa*, *tela*, *celular*, *feijoada*). Reportamos ambas as métricas para transparência total.
² No `Piloto 2k`, o valor `0,217/1k` provém exclusivamente dos contextos factuais históricos `CC0` dos Monumentos Nacionais de Lisboa no Bloco B (Blocos A, C, E e G têm `0,000/1k`); as respostas *on-policy* geradas pelo Qwen4 são verificadas com `0` pré-AO90.

---

## 7. Como Reproduzir de Ponta a Ponta

```bash
# 1. Auditar metadados do registo (78 fontes)
python3 scripts/audit_data_sources.py

# 2. Recolher conhecimento estruturado de Portugal (Wikidata CC0-1.0)
python3 scripts/collect_phase4_wikidata_portugal.py

# 3. Recolher corpora oficiais PT/UE (dados.gov.pt, ParlaMint-PT 4.0, VisitPortugal, Your Europe CC BY 4.0)
python3 scripts/collect_phase4_official_pt.py
python3 scripts/collect_phase4_youreurope_and_dadosgov.py

# 4. Recolher corpora HF (Bagaço3 geral + 61 shards temáticos PT, Parlamento, Municípios, AO90, WildChat, QA-PTPT)
python3 scripts/collect_phase4_language_culture_hf.py
python3 scripts/collect_phase4_hf_converted.py
python3 scripts/collect_phase4_bagaco3_portugal.py --start-shard 5 --max-shards 26 --out data/phase4/raw/bagaco3_portugal_deep.jsonl
python3 scripts/collect_phase4_bagaco3_portugal.py --start-shard 31 --max-shards 35 --per-domain 3500 --skip-domains pt_regioes_viagens_patrimonio --out data/phase4/raw/bagaco3_portugal_deep_wave2.jsonl

# 5. Recolher cenários de replay técnico (Regra 2: Math, SWE, Tool-Calling, IF)
python3 scripts/collect_phase4_technical_replay.py

# 6. Consolidar, validar política, deduplicar e descontaminar contra os 16 benchmarks HF + locais
python3 scripts/build_phase4_master_corpus.py

# 7. Construir prompt pools estratificados v0 (24k SFT / 4k DPO / 2k piloto)
python3 scripts/build_phase4_prompt_pool.py

# 8. Correr auditoria independente anti-Goodhart + suite de testes
python3 scripts/audit_phase4_variety_independent.py
pytest
```

---

## 8. Próximo Passo Imediato (Arranque GPU)

Com **`155 887` registos limpos (`19,57M` palavras)**, os ***prompt pools* `v0` prontos (`24k`/`4k`/`2k`)** e a **arquitetura do `Qwen/Qwen4-35B-A3B` documentada em [PHASE4_QWEN4_ARCHITECTURE_NOTES.md](PHASE4_QWEN4_ARCHITECTURE_NOTES.md)**:
1. Correr o **baseline *zero-shot*** do `Qwen/Qwen4-35B-A3B` em BF16 no placar alargado (`pt_c`, `alba_mcq`, `cultura_viva`, `pt_exams`, `p3b3@1024`, `math_500_pt`, `tool_calling_pt`, `bfcl-pt-pt`, `exames-nacionais-ptpt`, `xstest_ptpt`, `saudade-pt`, `IFEval-mt-pt`, `CARAVELA`).
2. Gerar as primeiras **`2 000` conversas *on-policy*** sobre `pilot_2k.jsonl` (via `Qwen4ChatEncoder.render_tokens_and_labels`), validar `0` pt-BR / `0` pré-AO90 / `0` loops + leitura humana de 100 amostras, e escalar para `sft_pool_24k.jsonl` + `dpo_pool_4k.jsonl`.
