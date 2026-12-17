# Fase 4 — Levantamento e Estratégia de Dados para o `CAMÕES-35B` (`Qwen/Qwen4-35B-A3B`)

> **Data:** 2026-12-12 (atualizado 2026-12-14: licença do `ptpt-linguistics-if` confirmada; atualizado 2026-12-17: alargamento global para **78 fontes**, recolha massiva descontaminada de **`155 887` registos / `19,57M` palavras** contra 16 benchmarks incl. `CARAVELA`, construção dos ***prompt pools* `v0` (`24k`/`4k`/`2k`)**, auditoria independente anti-Goodhart e notas arquiteturais verificadas do `Qwen4-35B-A3B`, ver [PHASE4_DATA_COLLECTION_REPORT.md](PHASE4_DATA_COLLECTION_REPORT.md) e [PHASE4_QWEN4_ARCHITECTURE_NOTES.md](PHASE4_QWEN4_ARCHITECTURE_NOTES.md)) · **Estado:** levantamento, recolha, descontaminação, *prompt pools* `v0` e auditoria arquitetural concluídos; pronto para baseline *zero-shot* e geração *on-policy* em GPU · **Nenhum treino foi feito nesta etapa.**
>
> **Artefactos:** registo versionado [phase4_35b_sources.yaml](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/configs/data/phase4_35b_sources.yaml) · auditoria automática [audit_data_sources.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/audit_data_sources.py) · auditoria anti-Goodhart [audit_phase4_variety_independent.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/audit_phase4_variety_independent.py) · construtor de pools [build_phase4_prompt_pool.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/build_phase4_prompt_pool.py) · módulo [source_registry.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/src/camoes/data/source_registry.py) · motor de recolha [phase4_collector.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/src/camoes/data/phase4_collector.py) · notas arquiteturais [PHASE4_QWEN4_ARCHITECTURE_NOTES.md](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/docs/PHASE4_QWEN4_ARCHITECTURE_NOTES.md) · relatório de recolha [PHASE4_DATA_COLLECTION_REPORT.md](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/docs/PHASE4_DATA_COLLECTION_REPORT.md) · testes [test_source_registry.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/tests/test_source_registry.py) e [test_phase4_collector.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/tests/test_phase4_collector.py).

---

## 1. Resumo Executivo

1. **Modelo alvo confirmado:** `Qwen/Qwen4-35B-A3B` (publicado a 2026-12-03, `Apache-2.0`, MoE 35B / 3B ativos, 1M de contexto, multimodal, *n-gram embeddings*). Substitui o `Qwen3.5-35B-A3B` previsto no fim da `v1.4`.
2. **`amalia-llm/ptpt-linguistics-if` tem licença `Apache-2.0` confirmada (atualização 2026-12-14).** À data do levantamento (2026-12-12) não tinha licença no Hub; a equipa AMALIA confirmou por email que é `Apache-2.0` (a ausência do campo foi uma falha do cartão) e o Hub passou a declará-la. É a fonte mais valiosa do levantamento (escrita à mão por especialista em linguística pt-PT) e foi promovida de `P` para `A` (só alvo SFT humano, nunca DPO). Ver [DATA_PROVENANCE.md §5](DATA_PROVENANCE.md).
3. **Foram auditadas 51 fontes** (metadados do Hub para todas e sonda de qualidade com o detetor do projeto em 300 linhas espalhadas por cada uma das 11 fontes de texto mais relevantes): **10 aprovadas (`A`)**, **17 em revisão (`B`)**, **4 pendentes (`P`)**, **12 excluídas (`C`)** e **8 só para avaliação (`E`)** (contagem após a promoção do `ptpt-linguistics-if`; no levantamento original eram `9 A` / `5 P`).
4. **A conclusão principal não é "que dataset usar", é "como usar":** quase nenhuma fonte aberta em pt-PT tem respostas prontas para servir de alvo SFT sem regressão. As medições mostram respostas telegráficas (SAUDADE-SFT), pt-BR residual (EGSciQA, persona_*), grafia pré-AO90 em massa na web e na jurisprudência (Bagaço2, STJ) e pt-BR dominante nas respostas do WildChat. A estratégia proposta é **"pedidos e factos autênticos + respostas *on-policy* do próprio Qwen4 + verificação dupla"**, coerente com a lição da `v1.2b` (*off-policy* em massa colapsou a paragem) e da `v1.4` (*rejection sampling on-policy* eliminou o *likelihood displacement*).
5. **O detetor foi corrigido durante a auditoria** (`v0.2.0 → v0.2.1`): `synt_ter_existencial` marcava como pt-BR textos pt-PT reais com `"..., tem como objetivo"` e posse depois de vírgula (`"O Porto, por exemplo, tem muitos turistas"`). Há testes novos positivos e negativos em `tests/test_detector.py`.

---

## 2. O Modelo Alvo e o Que Muda nos Dados

Factos verificados no cartão oficial e em `README-tokenizer.md` de [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B):

| Facto | Implicação para os dados |
|---|---|
| Tokenizer de referência em Python (`encoding_qwen4.py`, `tiktoken`, `trust_remote_code=True`). O Jinja em `tokenizer-compat/` gera **o mesmo texto mas IDs diferentes** (tokens de controlo). | Renderizar e mascarar **sempre** com o encoder oficial. O `render_sft_example()` da linha 9B não pode ser reaproveitado tal como está. Validar a máscara *assistant-only* no 1.º batch (`sft_masking.py`) com o tokenizer de referência. |
| `<think>` dentro do conteúdo do utilizador é texto normal. O pensamento vai para `reasoning_content`. | Os dados multi-turno guardam `reasoning_content` à parte e nunca injetam `<think>` à mão. |
| `reasoning_effort ∈ {xhigh, high, low, off}`, com `high` por omissão. O template injeta `"Reasoning effort is set to …"` no *system*. `enable_thinking=False ≡ off`. | Cada exemplo tem de declarar o esforço. A mistura tem de cobrir `off`, `low` e `high`, senão o LoRA pode desalinhar níveis que o modelo base distingue bem. |
| `preserve_thinking` ativo por omissão: o raciocínio dos turnos anteriores fica no histórico. | No SFT multi-turno, guardar o `reasoning_content` de cada turno nos exemplos com *thinking*. Misturar com histórico sem raciocínio criaria um formato que o modelo nunca viu. |
| Argumentos de ferramentas tipados pelo *schema* (`parse_response(..., tools=…)`). | O *self-replay* de *tool-calling* tem de ser gerado e verificado com os mesmos *schemas*, comparando tipos (string vs inteiro) e não só texto. |
| Multimodal (texto + imagem + vídeo). | LoRA só de texto com a torre de visão congelada. Avaliar visão antes e depois com `amalia-llm/CARAVELA` (benchmark VL pt-PT, `Apache-2.0`). |
| MoE com 256 especialistas (8 + 1 ativos) e *n-gram embeddings* de 10M bigramas/trigramas na camada 2. | **Hipóteses a verificar, não factos:** (a) uma mistura estreita demais pode concentrar o *routing* e degradar domínios ausentes, por isso o *replay* técnico continua obrigatório; (b) se a tabela de *n-gram embeddings* não estiver nos `target_modules` do LoRA, as colocações pt-BR ficam lá codificadas e só se corrigem nas camadas seguintes. Confirmar no `config.json` e no Unsloth antes do 1.º treino. |
| Amostragem recomendada: *thinking* `T=1.0, top_p=0.95, top_k=20`; *non-thinking* `T=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`. | Usar exatamente estes parâmetros na geração *on-policy*. É a distribuição que o modelo produz de facto. |

---

## 3. Lições da Linha 9B que Determinam a Estratégia

| Ciclo | Evidência | Regra de dados para o 35B |
|---|---|---|
| `v0.1 → v0.2` | `0,6%` de *tool-calling* fez `tool_calling_pt` cair para `75%`; `10,7%` recuperou `100%`. | `>= 10%` de *self-replay* de ferramentas, agora no formato nativo do Qwen4. |
| `v1.2b` | `PT-Culture_Data` *off-policy* em massa + `packing` → `5/5` loops. | Fontes externas entram como **prompts/factos**, não como respostas-alvo. Mantém-se `train_on_responses_only`. |
| `v1.3` | DPO sobre-otimizado → neologismos, erros de género, pré-AO90 `3 → 78`. | Pares DPO *on-policy* com margem controlada. Auditoria pré-AO90 e leitura cega obrigatórias. |
| `v1.4` | *Rejection sampling on-policy* eliminou o *likelihood displacement*, mas houve um teto de fluência face ao AMALIA com `~1,1k` SFT / `442` DPO. | Mais volume *on-policy* e mais diverso (dezenas de milhares de exemplos, não centenas), ancorado em pt-PT autêntico. |

---

## 4. Estratégia: Pedidos Autênticos + Respostas On-Policy + Verificação Dupla

```mermaid
flowchart LR
    subgraph Fontes["Fontes auditadas (tiers A/B)"]
        P1["Pedidos reais pt-PT<br/>WildChat país=Portugal"]
        P2["Prompts e factos<br/>PT-Culture, SAUDADE"]
        P3["Documentos pt-PT<br/>Bagaço2, ParlaMint-PT, STJ, DRE"]
        P4["Cenários de capacidades<br/>Nemotron RL/Agentic, OpenR1"]
        P5["Gold humano<br/>ptpt-linguistics-if (Apache-2.0)"]
    end
    Fontes --> F0["Filtro de entrada<br/>detetor core + fastText euptvid + AO90 + descontaminação"]
    F0 --> G["Geração on-policy Qwen4-35B-A3B<br/>destilação de contexto pt-PT, N=4-8"]
    G --> V["Verificação<br/>detetor core, AO90, loops, truncagem,<br/>factos vs fonte, schemas de ferramentas"]
    V --> J["2 juízes LLM distintos (amostra)<br/>+ held-out só para medição"]
    J --> SFT["SFT: melhor amostra"]
    J --> DPO["DPO: melhor vs pior<br/>da mesma distribuição"]
    SFT --> H["Leitura humana cega<br/>~100 conversas por lote"]
    DPO --> H
```

**Princípios:**

1. **Destilação de contexto:** gerar com um *system prompt* pt-PT forte e exemplos, e treinar **sem** esse *system prompt*. O modelo aprende a comportar-se por omissão como se lhe tivessem pedido pt-PT, com desvio mínimo da sua própria distribuição.
2. **Factos de fora, palavras de dentro:** SAUDADE, PT-Culture e os documentos dão factos e contexto autênticos. A redação final vem do Qwen4 e é verificada contra a resposta de referência (factos) ou contra o documento (*grounding*).
3. **Dois filtros independentes de variedade:** o detetor por regras (`core`) e o classificador estatístico `duarteocarmo/fasttext-euptvid` (MIT). As `HELD_OUT_RULES` e os juízes **nunca** filtram, só medem (anti-Goodhart).
4. **AO90 em todo o lado:** filtrar documentos e respostas com `ao90.py`. A auditoria mostra que a data **não** serve de filtro (ver §6).
5. **O AMALIA nunca é gerador:** é a referência do placar. Treinar com as saídas dele contaminaria a comparação e herdaria a zona cinzenta Gemma 3.

---

## 5. Inventário Auditado

Fonte de verdade: [phase4_35b_sources.yaml](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/configs/data/phase4_35b_sources.yaml). Resumo por tier:

| Tier | Fontes | Uso previsto |
|---|---|---|
| **A — aprovado** | `Qwen/Qwen4-35B-A3B` (gerador), `amalia-llm/PT-Culture_Data`, `stjiris/portuguese-legal-sentences-v0`, ParlaMint-PT (CLARIN.SI, CC BY 4.0), `nvidia/Nemotron-RL-Instruction-Following-MultiTurnChat-v1`, `nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1`, `open-r1/OpenR1-Math-220k`, `duarteocarmo/fasttext-euptvid`, `booteek-ai/pt-pt-lexicon`, `amalia-llm/ptpt-linguistics-if` (só alvo SFT humano; promovido em 2026-12-14) | Prompts, factos, *grounding*, *replay*, filtros, gold humano |
| **B — revisão** | `amalia-llm/SAUDADE-SFT`, `EGSciQA-ptPT-{MedSau,EngTec,ExaNat}`, `duarteocarmo/fineweb2-bagaco2` (ODC-By), `PORTULAN/parlamento-pt`, `ChatNoirAI/jurisprudencia-portuguesa`, Diário da República, EUR-Lex PT, `marquesafonso/qa-ptpt`, `allenai/WildChat-1M` (só pedidos), `nvidia/Nemotron-SFT-Agentic-v2`, `nvidia/Nemotron-SFT-SWE-v3`, professores/juízes MIT/Apache (`DeepSeek-V4-Pro-0813`, `DeepSeek-V4.1-Flash`, `GLM-5.2`, `gpt-oss-120b`) | Só com a ressalva registada em cada fonte |
| **P — pendente** | `EGSciQA-ptPT-V1`, `persona_general`, `persona_instruction_following`, `liaad/PtBrVId` | Esperar pela licença |
| **C — excluído** | `CorEGe-PT` (NC-SA), `smoltalk2_everyday_conv_pt`, `wikipedia_conversations`, `wikipedia-rag` (Gemma 3), `amalia-PTradutor`, `DPO-Dataset`, `AMALIA-LLM-1225-SFT-Dataset` (sem licença), `PleIAs/Portuguese-PD` (ortografia antiga), `Polygl0t/gigaverbo-v2-*` e `Nemotron-SFT-Multilingual-v2` (pt-BR), `AMALIA-9B` como gerador | — |
| **E — só avaliação** | `saudade-pt`, `IFEval-mt-pt`, `CARAVELA`, `xstest_ptpt`, `sst_pt-pt`, `cultura-viva-pt-mcq`, `JigSawPT/ptpt-failure-set-gate`, `portugal-basic-qa-ptcore` | Placar 35B + descontaminação |

### 5.1 Sonda de Qualidade (detetor `v0.2.1` + `ao90.py`, 300 linhas por fonte)

Relatório bruto: `results/data_audit/20261212_195220/` e `results/data_audit/20261212_195428/` (fontes pendentes, via JSONL). As colunas "pt-BR" são a % de linhas com pelo menos uma marca pt-BR no texto do assistente/documento (com o detetor atual, uma marca já basta para a linha ser classificada pt-BR, por isso `core`, `all` e "qualquer marca" coincidem quase sempre). "Pedidos pt-BR" mede só os turnos do utilizador.

| Fonte | Tier | pt-BR (resposta/doc.) | Pedidos pt-BR | Pré-AO90 /1k palavras | Mediana palavras | Turnos < 5 palavras | Veredito |
|---|:-:|---:|---:|---:|---:|---:|---|
| `amalia-llm/ptpt-linguistics-if` | A¹ | 1,0% | 2,0% | 0,58 | — | 2,0% | limpo (as marcas são menções metalinguísticas) |
| `amalia-llm/PT-Culture_Data` (v2) | A | 1,3% | 0,0% | 1,21 | 60 | 0,0% | pré-AO90 residual |
| `amalia-llm/SAUDADE-SFT` | B | 3,7% | 4,0% | 1,43 | **19** | **24,0%** | respostas curtas, pré-AO90 residual |
| `stjiris/portuguese-legal-sentences-v0` | A | 0,3% | — | **7,54** | 36 | 6,0% | variedade limpa, **pré-AO90** |
| `amalia-llm/persona_general` | P | 8,0% | 7,7% | 0,09 | 666 | 0,0% | pt-BR residual |
| `duarteocarmo/fineweb2-bagaco2` | B | 9,3% | — | **4,62** | 210 | 0,0% | pt-BR residual, **pré-AO90** |
| `amalia-llm/EGSciQA-ptPT-V1` | P | 11,7% | 18,7% | 1,74 | — | 0,0% | pt-BR residual, pré-AO90 residual |
| `amalia-llm/EGSciQA-ptPT-MedSau` | B | 14,0% | 1,3% | 1,67 | 843 | 0,0% | pt-BR residual, pré-AO90 residual |
| `marquesafonso/qa-ptpt` | B | 21,0% | 9,7% | 0,13 | 39 | 0,3% | pt-BR residual |
| `Polygl0t/gigaverbo-v2-sft` (general) | C | **48,0%** | **39,0%** | 0,99 | 214 | 0,2% | **pt-BR dominante** |
| `allenai/WildChat-1M` (país = Portugal) | B | **72,7%** | 21,0% | 0,86 | 246 | 1,3% | **respostas pt-BR dominantes**; pedidos maioritariamente pt-PT |

¹ Sondado como `P` em 2026-12-12; promovido a `A` em 2026-12-14 após a confirmação `Apache-2.0` da equipa AMALIA. Os números da sonda não mudam.

Não foi possível medir `PORTULAN/parlamento-pt` (o datasets-server excede o tempo máximo). O ParlaMint-PT é a alternativa recomendada de qualquer forma.

> [!NOTE]
> **Limites estatísticos:** 300 linhas em 10 páginas contíguas por fonte dão uma incerteza da ordem de ±5 pp, e mais nas fontes heterogéneas. Textos longos têm, naturalmente, mais probabilidade de conter uma marca (por exemplo, MedSau tem mediana de 843 palavras). Estes números servem para ordenar e decidir o papel de cada fonte, não como medida final de qualidade.

---

## 6. Achados da Auditoria (com Números)

1. **As primeiras linhas mentem.** Na primeira passagem (as primeiras 500 linhas do Bagaço2), todos os documentos eram dos dumps de 2013–2014. A sonda passou a usar páginas em offsets pseudoaleatórios (semente fixa) em todo o split. No STJ, o pré-AO90 passou de `0,44/1k` (primeiras 200 linhas) para `7,54/1k` (amostra espalhada).
2. **`ptpt-linguistics-if` é de facto excecional:** 601 pares escritos à mão em 9 domínios (sintaxe, fonética e fonologia, semântica cultural, análise do discurso, variedades, lexicologia, morfologia, jogos de palavras e 200 sem domínio). As poucas marcas pt-BR e pré-AO90 são **menções metalinguísticas** legítimas (por exemplo, `"Ele tem um carro muito bacana" está na variedade do Brasil`). Consequência prática: **não** pode passar pelos filtros automáticos de variedade (seria mutilado). Entra como alvo SFT humano e **nunca** em DPO, onde a `v1.3` mostrou que pilares metalinguísticos fazem mal.
3. **SAUDADE-SFT dá factos, não estilo:** mediana de 19 palavras por resposta e 24% dos turnos com menos de 5 palavras (datas ISO soltas, como `1941-12-01`). Logo na 1.ª linha há uma confusão de entidades (pergunta sobre uma "obra póstuma do Guterres" respondida com um livro de Laborinho Lúcio). Usar como factos temporais com verificação e regenerar as respostas.
4. **Bagaço2 é a maior reserva de pt-PT, mas precisa de filtro documento a documento:** numa amostra espalhada de 600 documentos, 32,8% têm grafia pré-AO90 e 17,3% têm pelo menos uma marca pt-BR. **Nem a data nem os metadados resolvem:** o pré-AO90 varia entre 16% (2022) e 45% (2020 e 2024); com `educational_score >= 3` sobe para 43,8%; e, na primeira passagem (amostra enviesada), `ptpt_score >= 0.95` também não o reduziu (`8,38` vs `8,27` hits/1k). O filtro "0 marcas pt-BR e 0 pré-AO90" mantém **~50–57%** dos documentos, ou seja, na ordem de 16M documentos num universo de 33M, muito mais do que o necessário para *grounding*.
5. **Jurisprudência do STJ: variedade impecável, ortografia antiga.** Tem 0,3% de pt-BR, mas 7,54 hits pré-AO90 por mil palavras (acórdãos anteriores a 2012). Filtrar frase a frase com `ao90.py`; nunca usar como alvo verbatim.
6. **WildChat (país = Portugal):** são 619 conversas, e mesmo assim 21% dos pedidos têm marcas pt-BR (utilizadores brasileiros em Portugal, VPN). 72,7% das respostas (GPT) estão em pt-BR. Ficam apenas os pedidos que passam o filtro, o que dá a estimativa grosseira de ~490 pedidos reais pt-PT, valiosos pela autenticidade (`"ajuda-me a tirar o erro"`) e não pelo volume.
7. **EGSciQA (V1 e MedSau):** 11,7–14% de marcas pt-BR nas respostas e 18,7% nos pedidos da V1, apesar de derivarem de teses pt-PT. As respostas são sintéticas e a cadeia de licenças (CorEGe-PT NC-SA) não está clara. Fica na lista de espera.
8. **Fontes "pt" genéricas são pt-BR:** GigaVerbo-v2 SFT (`Apache-2.0`, 4M exemplos) tem 48% das respostas e 39% dos pedidos com marcas pt-BR. Confirma a exclusão: o volume não compensa a variedade errada.
9. **Falso positivo no detetor corrigido (`v0.2.1`):** `synt_ter_existencial` disparava depois de qualquer vírgula. Isso marcava como pt-BR frases pt-PT correntes em textos jurídicos e associativos (`"A associação, fundada em 1990, tem como objetivo…"`, `"O Porto, por exemplo, tem muitos turistas"`). A regra só dispara agora em início de frase, depois de uma interjeição (`"Olha, tem…"`), e com `tem como` + infinitivo/pronome. Há 2 testes novos (4 negativos pt-PT e 4 positivos pt-BR).

---

## 7. Mistura `v0` Proposta (Preliminar)

> [!IMPORTANT]
> Esta mistura é uma **hipótese pré-registada**, não um resultado. As proporções finais dependem do baseline *zero-shot* do `Qwen4-35B-A3B` no placar (Regra 1). Se o modelo base já fizer `P3B3` quase limpo, reduz-se a parte de quotidiano e aumenta-se a de *grounding* e linguística. Se houver *drift* forte, faz-se o contrário.

**SFT (`~24k` conversas, respostas *on-policy* salvo indicação):**

| Bloco | % conversas | Origem dos pedidos/factos | Verificação específica |
|---|---:|---|---|
| A. Quotidiano pt-PT multi-turno (3–6 turnos) | 25% | Sementes próprias (`everyday_pt_v1x`), pedidos reais WildChat-PT (filtrados), personas PT-Culture | *Drift* turno a turno (`analyze_conversation`), loops |
| B. Cultura e factos portugueses | 15% | PT-Culture (prompts), SAUDADE-SFT (factos temporais) | Resposta coerente com o facto de referência (data/entidade) |
| C. Ancorado em documentos pt-PT | 15% | Bagaço2 filtrado, ParlaMint-PT, STJ, DRE | Fidelidade ao documento, registo adequado (explicar "em linguagem simples") |
| D. Linguística e ortografia pt-PT | 3% | `ptpt-linguistics-if` (`Apache-2.0` confirmada; respostas humanas como alvo, sem filtros automáticos de variedade) + catálogo próprio se faltar volume | Revisão humana a 100% |
| E. *Instruction following* multi-turno verificável | 10% | Nemotron RL MultiTurnChat adaptado a pt-PT | Verificadores determinísticos das restrições |
| F. *Self-replay* técnico Qwen4 | 30% | Ferramentas `>= 10%` do total, agentes (Nemotron Agentic), matemática (OpenR1, só problemas), código, contexto longo (16k–64k a partir de documentos) | *Schemas*, resposta matemática correta, `</think>` fechado |
| G. Segurança e recusas calibradas pt-PT | 2% | Sementes próprias (descontaminadas contra `xstest_ptpt`/`sst_pt-pt`) | Nem recusa excessiva, nem cumprimento indevido |

Cobertura de `reasoning_effort` (transversal): `~45% off`, `~20% low`, `~35% high`. A matemática e os agentes ficam sobretudo em `high`; o quotidiano sobretudo em `off`/`low`.

**DPO (`~4k` pares, todos *on-policy*):** mesmos pedidos dos blocos A–E. *Chosen* = melhor amostra que passa em todos os filtros e nos juízes. *Rejected* = amostra do **mesmo modelo** com *drift* pt-BR, pré-AO90, artificialidade ou loop. Inclui pares multi-turno em que o *drift* só aparece no turno 3+. Alvos herdados da `v1.4`: margem `~+1,0 a +1,8`, `beta >= 0,15`, `rewards/chosen > 0`.

---

## 8. Descontaminação para o Placar 35B

Alargar o filtro de *13-grams* (e, para factos, um filtro por **entidade**) a:

- placar atual: `pt_c`, `alba_mcq`, `cultura_viva` (**versão de 2026-12-04**), `pt_exams`, `p3b3`, `math_500_pt`, `xstest_ptpt`, `tool_calling_pt`, `iave_2024_2026`;
- novos: `saudade-pt` (**por entidade**, porque partilha entidades com SAUDADE-SFT), `IFEval-mt-pt`, `CARAVELA` (perguntas), `sst_pt-pt`, `JigSawPT/ptpt-failure-set-gate`, `portugal-basic-qa-ptcore`, e as partições `test`/`eval` de `EGSciQA-ptPT-V1`, se esta fonte for usada.

Os exames nacionais anteriores a 2024 **não** entram como dados de treino: o `pt_exams` do AMALIA é construído a partir deles.

---

## 9. Pedidos Pendentes à Equipa AMALIA (Mensagem de Seguimento Opcional)

> Olá equipa AMALIA! Obrigado mais uma vez pelos datasets e pela confirmação rápida da licença `Apache-2.0` do `ptpt-linguistics-if`. Ao preparar a versão 35B do Projeto CAMÕES (`Apache-2.0`, com atribuição ao AMALIA), surgiram mais três dúvidas:
> 1. **SAUDADE-SFT** (`Apache-2.0`): que modelo gerou os diálogos? Precisamos disto para a cadeia de proveniência.
> 2. **EGSciQA-ptPT-MedSau/EngTec/ExaNat** (`Apache-2.0`) são derivados do **CorEGe-PT** (`CC-BY-NC-SA-4.0`). Confirmam que a evidência incluída pode ser usada em treino comercialmente permissivo? E o **EGSciQA-ptPT-V1** terá licença?
> 3. **persona_general / persona_instruction_following / persona_math**: que licença e que modelo gerador?
>
> Muito obrigado!

---

## 10. Próximos Passos (com Gates)

1. **Baseline *zero-shot*** do `Qwen4-35B-A3B` em BF16 no placar completo + `saudade-pt`, `IFEval-mt-pt`, `CARAVELA` e o *failure set* JigSawPT (`Base → AMALIA-9B`). **Gate:** fixar as proporções da §7.
2. ***Bake-off* de professores e juízes:** 50 pedidos estilo P3B3 × {Qwen4 com *system* pt-PT, DeepSeek-V4-Pro, GLM-5.2, gpt-oss-120b}, medindo `held_out`, pré-AO90 e concordância entre juízes. **Gate:** escolher 2 juízes distintos e decidir se algum professor externo supera o próprio Qwen4 em pt-PT.
3. **`scripts/build_phase4_prompt_pool.py`** (**concluído em 2026-12-17**): pools estratificados `v0` gerados em `data/phase4/prompt_pool_v0/` (`sft_pool_24k.jsonl`, `dpo_pool_4k.jsonl`, `pilot_2k.jsonl`) com proveniência por linha (`source`, `license`, `tier`), `reasoning_effort`, filtros da §4 e validação anti-Goodhart (`99,6%–99,7%` pt-PT no léxico independente, `0,0%` `HELD_OUT_RULES`). Ver também [PHASE4_QWEN4_ARCHITECTURE_NOTES.md](PHASE4_QWEN4_ARCHITECTURE_NOTES.md) para os `target_modules` LoRA e `Qwen4ChatEncoder.render_tokens_and_labels`.
4. **Lote piloto de 2k conversas *on-policy*** → sonda + leitura humana cega de 100. **Gate:** `0` loops, pré-AO90 `<=` Base, *drift* `<=` Base.
5. **Escala para a mistura completa** → SFT → gate pós-SFT (`--sft-gate-only`) → DPO → placar + 2 juízes + leitura humana cega.

---

## 11. Reprodutibilidade

```bash
# Auditoria de metadados (rápida, sem sonda)
python3 scripts/audit_data_sources.py

# Auditoria completa com sonda de qualidade (300 linhas espalhadas por fonte, semente fixa)
python3 scripts/audit_data_sources.py --probe-rows 300

# Vigiar só uma fonte pendente (exit code 3 quando houver alteração acionável)
python3 scripts/audit_data_sources.py --only amalia-llm/EGSciQA-ptPT-V1 --watch
```

Os relatórios ficam em `results/data_audit/<timestamp>/source_audit.{json,md}` (ignorado pelo Git; os números relevantes estão transcritos neste documento).
