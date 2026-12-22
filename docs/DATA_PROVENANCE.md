# Proveniência de Dados e Auditoria de Licenças — `CAMÕES-v1.0` (Apache-2.0 Limpo)

> **Princípio orientador:** o lançamento público `CAMÕES-v1.0` é distribuído sob licença **`Apache-2.0`** pura, com atribuição explícita ao modelo base (**`Qwen/Qwen3.5-9B`**) e aos recursos abertos do projeto **AMALIA** e da comunidade open-source — **sem zonas cinzentas, sem copyleft (`CC-BY-SA`), sem termos proprietários (ex.: Gemma / OpenAI) e sem datasets sem licença declarada.**

---

## 1. Matriz de Fontes Autorizadas na Fase 3 (`CAMÕES-v1.0`)

Todos os registos dos datasets finais (`data/phase1/camoes_sft_v10_bf16.jsonl` e `data/phase1/camoes_dpo_v10_bf16.jsonl`) incluem os campos explícitos `source` e `license` e são auditados automaticamente pela função `assert_v10_record_compliant()` em [v10_clean.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/src/camoes/data/v10_clean.py).

| Componente | Repositório / Origem | Licença SPDX Verificada | Modelo Gerador / Notas | Uso na `v1.0` |
|---|---|---|---|---|
| **Modelo Base** | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) | **`Apache-2.0`** | Alibaba Qwen Team | Pesos base + `<think>` + `<tool_call>` |
| **Cultura e Multi-turno pt-PT** | [`amalia-llm/PT-Culture_Data`](https://huggingface.co/datasets/amalia-llm/PT-Culture_Data) (`v1` Provérbios + `v2` estratificado nos 9 domínios + `MultiTurn`) | **`Apache-2.0`** | Projeto AMALIA (PROPOR 2026) | SFT (single-turn + `MultiTurn` + Provérbios) e DPO (`pt_culture_multiturn_minimal`) |
| **Conversas Quotidiano pt-PT** | `camoes_everyday_pt_qwen35` ([everyday_pt_v10_seeds.jsonl](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/data/seeds/everyday_pt_v10_seeds.jsonl) + [multiturn_dpo_seeds.jsonl](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/data/seeds/multiturn_dpo_seeds.jsonl)) | **`Apache-2.0`** | Gerado localmente pelo próprio `Qwen/Qwen3.5-9B` (`Apache-2.0`) | SFT (diálogos quotidianos 4 turnos) e DPO (`multiturn_onpolicy`) |
| **Self-Replay Técnico (Tools / Código / `<think>`)** | `camoes_self_replay_qwen35` ([self_replay_catalog.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/src/camoes/data/self_replay_catalog.py)) | **`Apache-2.0`** | Gerado localmente pelo próprio `Qwen/Qwen3.5-9B` (`Apache-2.0`) | SFT (`>= 10%` tool-calling para proteger `tool_calling_pt = 20/20`) |
| **Pares Contrastivos pt-PT vs pt-BR** | `camoes_discriminative_pt` ([dpo_builder.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/src/camoes/data/dpo_builder.py)) | **`Apache-2.0`** | Catálogo original CAMÕES, filtrado automaticamente contra `pt_c` e `alba_mcq` | SFT (reescrita pt-PT) e DPO (`discriminative_choice` + `discriminative_rewrite`) |
| **Replay Matemática** | [`open-r1/OpenR1-Math-220k`](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) (`default`, `correctness_count >= 1`, `</think>` fechado) | **`Apache-2.0`** | Hugging Face Open-R1 (traços DeepSeek-R1, `MIT`) | SFT (replay matemático + fecho limpo de `</think>`) |
| **Replay Código / SWE** | [`nvidia/Nemotron-SFT-SWE-v2`](https://huggingface.co/datasets/nvidia/Nemotron-SFT-SWE-v2) (`agentless`, filtrado linha a linha por licença) | **`CC-BY-4.0` / `Apache-2.0` / `MIT` / `BSD-2/3-Clause`** | NVIDIA Corporation (comercialmente pronto; `Qwen3-Coder` / `DeepSeek-R1`) | SFT (replay de engenharia de software) |

---

## 2. Fontes dos Pilotos Antigos Excluídas da `v1.0` (e Porquê)

Os scripts dos Ciclos Piloto 1–3 (`build_phase1_datasets.py`, `build_v02_pilot_dataset.py`, `build_v03_dpo_dataset.py`) mantêm-se inalterados no repositório apenas para reprodutibilidade científica dos pilotos 4-bit (que **não** são distribuídos como release final). Para a release final `CAMÕES-v1.0`, as seguintes fontes são **bloqueadas programaticamente**:

1. **`amalia-llm/amalia-Nemotron-SFT-Math-v3`** — continha linhas com licença `cc-by-sa-4.0` (ShareAlike). **Substituído por** `open-r1/OpenR1-Math-220k` (`apache-2.0` explícito).
2. **`amalia-llm/smoltalk2_everyday_conv_pt`** — gerado com Gemma 3 (sujeito aos Termos de Utilização Gemma da Google). **Substituído por** diálogos `MultiTurn` de `amalia-llm/PT-Culture_Data` (`apache-2.0`) + diálogos quotidianos gerados localmente pelo próprio `Qwen/Qwen3.5-9B` (`apache-2.0`).
3. **`amalia-llm/ptpt-linguistics-if`** — à data da auditoria da `v1.0` não tinha metadados de licença no Hugging Face Hub e foi **excluído por omissão** em todas as releases `v1.0`–`v1.4` (que continuam a não o conter). **Atualização 2026-12-14 — licença resolvida:** a equipa do AMALIA confirmou por escrito que o dataset é **`Apache-2.0`** e que a ausência do campo no cartão foi uma falha do lado deles; o cartão do Hub passou a declarar `license:apache-2.0` (ver §5). Pode agora entrar legalmente (opt-in `--include-linguistics-if` na linha 9B; tier `A` na Fase 4), **só como alvo SFT humano** (nunca em DPO nem pelos filtros automáticos de variedade, por ser conteúdo metalinguístico) e com atribuição no `NOTICE`.

---

## 3. Atribuições Obrigatórias no Model Card (`CAMÕES-v1.0`)

Ao publicar o `CAMÕES-v1.0` no Hugging Face Hub sob licença `Apache-2.0`, incluir o ficheiro `NOTICE` / secção de atribuição referindo:
- **Qwen/Qwen3.5-9B** (Alibaba Cloud, `Apache-2.0`) — modelo base de onde provêm o raciocínio (`<think>`) e o *tool-calling*.
- **AMALIA Project** (`amalia-llm/PT-Culture_Data`, `Apache-2.0`; Simplício et al., PROPOR 2026 / arXiv:2603.26511) e benchmarks públicos de avaliação pt-PT (`PT-C`, `ALBA MCQ`, `Cultura Viva`, `PT-Exams`, `P3B3`, `MATH-500-PT`, `XSTest pt-PT`).
- **Hugging Face Open-R1** (`open-r1/OpenR1-Math-220k`, `Apache-2.0`).
- **NVIDIA Corporation** (`nvidia/Nemotron-SFT-SWE-v2`, `CC-BY-4.0` / `Apache-2.0` / `MIT` / `BSD`).
- **Apenas em releases que o usem** (nenhuma até à `v1.4`): **AMALIA Project** (`amalia-llm/ptpt-linguistics-if`, `Apache-2.0`, confirmada pelos autores em 2026-12-14).

---

## 4. Fase 4 (`CAMÕES-35B`, `Qwen/Qwen4-35B-A3B`) — Registo Versionado de Fontes

A partir da Fase 4, a política deixa de viver só em listas Python e passa a ter um **registo versionado e auditável automaticamente**:

- **Registo:** [phase4_35b_sources.yaml](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/configs/data/phase4_35b_sources.yaml) — cada fonte tem `tier` (`A` aprovado, `B` revisão, `P` pendente, `C` excluído, `E` só avaliação), licença registada, variedade, papel (`prompts`, `facts`, `grounding`, `replay`, `sft_target`, ...) e notas de proveniência (incl. modelo gerador).
- **Auditoria:** [audit_data_sources.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/audit_data_sources.py) compara o registo com os metadados atuais do Hugging Face Hub e assinala `license_now_available` quando uma fonte pendente ganha licença (foi assim que se confirmou a correção do cartão do `ptpt-linguistics-if` em 2026-12-14); com `--probe-rows N` mede ainda pt-BR, pré-AO90 e forma das respostas numa amostra.
- **Política alargada:** além das licenças da `v1.0`, aceita-se `cc0-1.0`/domínio público (tier `A`); `odc-by`, `openmdw-1.1` e `other` exigem revisão caso a caso (tier `B`); `cc-by-sa*`, `cc-by-nc*`, `cc-by-nd*`, GPL e termos Gemma/Llama continuam bloqueados.
- **Novo princípio de uso por papel:** uma fonte com licença limpa **não** entra automaticamente como resposta-alvo. Respostas *off-policy* em massa colapsaram a `v1.2b`; no 35B, a maior parte das fontes entra como **prompts, factos ou documentos de *grounding***, e as respostas são regeneradas *on-policy* pelo próprio `Qwen4-35B-A3B`.
- **Modelos de referência não são geradores:** o `AMALIA-9B` é referência obrigatória do placar e não é usado para gerar dados de treino (contaminaria a comparação e herda a zona cinzenta Gemma 3).

O plano completo e os números da auditoria estão em [PHASE4_35B_DATA_SOURCING.md](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/docs/PHASE4_35B_DATA_SOURCING.md).

---

## 5. Confirmação de Licença da Equipa do AMALIA (`ptpt-linguistics-if`) — Resolvido

| Campo | Registo |
|---|---|
| Pedido | Email do Projeto CAMÕES à equipa AMALIA, 2026-12-12 ("Esclarecimento de licença — dataset amalia-llm/ptpt-linguistics-if") |
| Resposta | Gonçalo Vinagre Martins (equipa AMALIA), 2026-12-14 |
| Conteúdo | *"Relativamente à licença do dataset amalia-llm/ptpt-linguistics-if, confirmamos que é, de facto, Apache-2.0. A ausência do campo license no cartão do Hugging Face deveu-se a uma falha da nossa parte, que agradecemos que nos tenha sinalizado."* |
| Verificação independente | API do Hub (`/api/datasets/amalia-llm/ptpt-linguistics-if`) devolve `license:apache-2.0` (`lastModified` 2026-12-14T10:59:46Z) |
| Consequências | Registo da Fase 4: tier `P → A`, papel só `sft_target`. Linha 9B: o opt-in `--include-linguistics-if` passa a ser legalmente limpo, mas continua desligado por omissão para reproduzir exatamente a `v1.0`–`v1.4`. |

O email original fica guardado fora do repositório (contém endereços pessoais); este quadro é a transcrição canónica para efeitos de proveniência.

---

## 6. Fase 5 (`CAMÕES-Muse-30B`, `meta-models/Muse-Glimmer-1.5-30B`) — Proveniência, Licenças e `NOTICE`

### 6.1 Modelo Base (`Apache-2.0` + `USAGE_POLICY.md`)
- **Repositório:** [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Meta)
- **Licença dos pesos:** **`Apache-2.0`** (`LICENSE`, 11 358 bytes, texto oficial ASF) **acompanhada da [`USAGE_POLICY.md`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md)** da Meta (*Muse Glimmer Usage Policy*).
- **Implicação prática:** os pesos são distribuídos sob `Apache-2.0`, mas o acesso e utilização do modelo base estão sujeitos à política de utilização aceitável da Meta (não destinado a menores de 18 anos; usos proibidos de atividades ilegais, CSAM, assédio, discriminação ilícita, prática não licenciada, etc.). Qualquer futura publicação de derivados `CAMÕES-Muse-30B` tem de incluir tanto a `LICENSE` (`Apache-2.0`) como referência explícita à `USAGE_POLICY.md` da Meta no `NOTICE` e Model Card.

### 6.2 Inventário Exato de Fontes e Licenças (Ciclo 1 `Exp 5A` / `5B` e Ciclo 2 `Exp 6A`)

Contagens extraídas diretamente dos campos `source` e `license` dos ficheiros JSONL efetivamente usados em treino:

#### Ciclo 1 — `Exp 5A` (`data/phase5/muse_v01/dpo_minimal_edit_train.jsonl`, `n = 442` pares)
| Licença | Registos | Fontes (contagem) |
|---|---:|---|
| `apache-2.0` | **192** | `camoes/natural_pt_dpo_catalog` (78), `camoes/phase4_targeted_purity_dpo` (50), `camoes/phase5_muse_minimal_edit_dpo` (30), `amalia-llm/SAUDADE-SFT` (18), `amalia-llm/PT-Culture_Data` (10), `rufimelo/PortugueseLegalSentences-v3` (2), `camoes/everyday_pt_v12_seeds` (2), `camoes/everyday_pt_v10_seeds` (2) |
| `odc-by` | **118** | `duarteocarmo/bagaco3-shuffle` (104), `allenai/WildChat-1M` (14) |
| `cc0-1.0` | **104** | `marquesafonso/qa-ptpt` (99), `external/dados-gov-pt-cultura-patrimonio` (4), `external/wikidata-portugal-cc0` (1) |
| `cc-by-4.0` | **24** | `external/eu-your-europe-pt` (23), `clarin.si/ParlaMint-PT` (1) |
| `mit` | **4** | `PORTULAN/extraglue` (3), `stjiris/IRIS_sts` (1) |

*(A `Exp 5B`, retida por falha na Regra 2, usou ainda `data/phase5/muse_v01/sft_train_clean.jsonl` com `1 607` exemplos: `629` `apache-2.0`, `455` `odc-by` [`bagaco3` 389, `WildChat-1M` 66], `348` `cc0-1.0` [`qa-ptpt` 202, `wikidata` 140, `dados.gov.pt` 6], `144` `cc-by-4.0` [`Your Europe` 85, `dados.gov.pt` 25, `21-EuroParl` 18, `ParlaMint-PT` 12, `barranquenho-ipa` 3, `Nemotron-SFT-SWE-v3` 1] e `31` `mit` [`extraglue` 30, `IRIS_sts` 1].)*

#### Ciclo 2 — `Exp 6A` (`data/phase5/muse_v02_verified/dpo_train.jsonl` + `dpo_val.jsonl`, `n = 206` pares: `176` treino + `30` val.)
| Licença | Treino | Val. | Total | Fontes (treino + val.) |
|---|---:|---:|---:|---|
| `apache-2.0` | **155** | **27** | **182** | `amalia-llm/PT-Culture_Data` (47+10=57), `camoes/natural_pt_dpo_catalog` (27+3=30), `camoes/phase4_everyday_conversational_seeds` (21+1=22), `camoes/phase4_audited_minimal_ao90` (19+1=20), `camoes/phase4_portugal_culture_seeds` (15+4=19), `camoes/everyday_pt_v14_seeds` (11+4=15), `camoes/everyday_pt_v10_seeds` (5+0=5), `camoes/everyday_pt_v12_seeds` (4+0=4), `camoes/phase4_safety_ptpt_seeds` (3+1=4), `camoes/multiturn_dpo_seeds` (2+2=4), `camoes/everyday_pt_v11_seeds` (1+1=2) |
| `odc-by` | **21** | **3** | **24** | `allenai/WildChat-1M` (21+3=24) |
| **Total** | **176** | **30** | **206** | `0` fontes copyleft/proprietárias; `100%` respostas geradas *on-policy* pelo `Muse-Glimmer-1.5-30B` (ou pares curados AO90 abaixo) |

### 6.3 Verificação `allenai/WildChat-1M` (`ODC-BY`): Zero Respostas do GPT em `messages_prompt`
- Em [collect_phase4_language_culture_hf.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/collect_phase4_language_culture_hf.py) (linhas 823–848), o coletor extrai **exclusivamente os turnos de `role == "user"`** (`"note": "Apenas pedidos do utilizador; respostas GPT descartadas"`), com mascaramento prévio de PII.
- Verificação direta em `data/phase5/muse_v02/dpo_prompts.jsonl` (`319` entradas WildChat): **apenas `user_turns`** presentes, **`0` campos `grounding_context`** preenchidos e **`0` turnos `assistant` importados do WildChat**.
- Verificação direta nos `24` pares WildChat de `data/phase5/muse_v02_verified/` (`21` treino + `3` val.): as `3` entradas de validação e `14` de treino têm `0` turnos `assistant` em `messages_prompt`; nas restantes `7` entradas multi-turno (`T2`/`T3`, `9` turnos `assistant` no prefixo), cada turno `assistant` em `messages_prompt` foi **gerado e corrigido *on-policy* pelo próprio `Muse-Glimmer-1.5-30B`** durante `scripts/mine_muse_proposta1b.py` (nenhuma resposta do GPT entrou em disco nem em `messages_prompt`).

### 6.4 Auditoria Honesta de Autoria dos `50` Pares Curados e Seeds `camoes/*`
Os `50` pares curados AO90 usados na `6A` (`30` em `camoes/natural_pt_dpo_catalog` + `20` em `camoes/phase4_audited_minimal_ao90`) e as *seeds* `camoes/*` estão marcados com `license: "apache-2.0"` no repositório. Uma auditoria rigorosa ao histórico Git comprova exatamente o seguinte (sem suposições):
- **O que está provado pelo histórico Git:** todos os ficheiros ([multiturn_dpo_seeds.jsonl](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/data/seeds/multiturn_dpo_seeds.jsonl) `5cb4628`, `everyday_pt_v10..v14_seeds.jsonl` `d43e70d`/`b3ef856`/`a7091ac`/`32449b4`, `phase4_*_seeds.jsonl` `87ce6ef`, [natural_pt_dpo_catalog.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/src/camoes/data/natural_pt_dpo_catalog.py) `2103743`/`32449b4`, `TARGETED_QWEN4_*` em [build_phase4_qwen4_prompts.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/build_phase4_qwen4_prompts.py) `c37b28f`/`38b0ffd` e `TARGETED_MUSE_*` em [build_muse_prompts.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/build_muse_prompts.py) `4711b73`) foram commitados pelo mantenedor do repositório (`Afonso Serrão`) sob a licença `Apache-2.0` do projeto.
- **O que NÃO está registado (marcado explicitamente como «autoria não registada»):** nenhum destes ficheiros regista no histórico Git nem nos metadados quem redigiu individualmente cada frase ou par (se foi escrita manualmente por um humano ou redigida com assistência de um modelo de linguagem — Muse, Qwen, Gemini ou Claude — durante o desenvolvimento). Por rigor, **todos os `50` pares curados e as *seeds* `camoes/*` anteriores ao Ciclo 3 ficam classificados como «autoria não registada»**.

### 6.5 Rascunho de `NOTICE` para Futura Release `CAMÕES-Muse-30B`
```text
Projeto CAMÕES — CAMÕES-Muse-30B (Aviso de Atribuição / NOTICE)

Este modelo e respetiva receita aberta são disponibilizados sob a Licença Apache 2.0
(ver ficheiro LICENSE), com as seguintes atribuições e condições aplicáveis:

1. Modelo Base — Meta (`meta-models/Muse-Glimmer-1.5-30B`)
   Licença: Apache-2.0 + Meta Muse Glimmer Usage Policy
   URL: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B
   Política de Utilização: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md

2. Projeto AMALIA — `amalia-llm/PT-Culture_Data` e benchmarks públicos pt-PT
   Licença: Apache-2.0
   URL: https://huggingface.co/datasets/amalia-llm/PT-Culture_Data

3. Allen Institute for AI (AllenAI) — `allenai/WildChat-1M` (exclusivamente pedidos
   de utilizadores em Portugal; zero respostas GPT incluídas)
   Licença: ODC-BY (Open Data Commons Attribution License)
   URL: https://huggingface.co/datasets/allenai/WildChat-1M

[Incluir adicionalmente APENAS se o modelo final incorporar dados da 5A ou da Fase 4:]
4. `duarteocarmo/bagaco3-shuffle` — Licença: ODC-BY
5. Comissão Europeia — Your Europe (pt-PT) — Licença: CC-BY-4.0
6. CLARIN.SI — ParlaMint-PT — Licença: CC-BY-4.0
7. `marquesafonso/qa-ptpt` / Wikidata / dados.gov.pt — Licença: CC0-1.0
8. PORTULAN/extraglue — Licença: MIT
```

---

## 7. Regra Obrigatória de Proveniência para o Ciclo 3 (e Ciclos Futuros)

Para eliminar qualquer ambiguidade de autoria e licenciamento a partir do **Ciclo 3**:
1. **Origem estrita do texto de treino:** todo o texto que entra em treino (SFT, DPO ou OPCD) só pode provir de:
   - o **próprio modelo base (`meta-models/Muse-Glimmer-1.5-30B`)**,
   - **regras programáticas determinísticas** no código do repositório, ou
   - **fontes humanas com licença permissiva verificada**.
2. **Separação estrita de juízes:** **Gemini e Claude apenas avaliam/auditam — nunca escrevem nem corrigem texto de treino.**
3. **Conjuntos exclusivamente de avaliação:** `data/benchmarks/ptpt_minimal_pairs_ruler/` (régua de pares mínimos) e `data/benchmarks/camoes_eval_100/` (`100` conversas seladas) são **estritamente para avaliação** e nunca entram em treino.
4. **Rastreio de licenças por fonte na Fase 4:** sempre que se utilizarem prompts ou textos do corpus da Fase 4 (`data/phase4/`), o manifesto do dataset tem de registar a **contagem exata por fonte e por licença** (`apache-2.0`, `cc-by-4.0`, `odc-by`, `cc0-1.0`, `mit`), respeitando todas as obrigações de atribuição no `NOTICE`.
5. **Legislação oficial portuguesa no Ciclo 4 (contexto do professor):** textos oficiais de legislação portuguesa em vigor recolhidos da **PGDL** (Procuradoria-Geral Distrital de Lisboa) e do **Portal das Finanças** não beneficiam de proteção de direito de autor nos termos do **CDADC, art. 8.º, n.º 1** (*leis, regulamentos e textos oficiais*). No Ciclo 4 entram **exclusivamente como contexto de leitura do professor** (para fundamentar factos) e **nunca como texto-alvo copiado** para o aluno.
6. **Exclusão de *seeds* `camoes/*` sem autoria registada no Ciclo 4:** as *seeds* `camoes/*` cuja autoria não está documentada (secção 6.4) ficam **excluídas como perguntas de conversa no Ciclo 4**, mantendo-se apenas as tarefas de ferramentas (`tool-calling`) no replay técnico.

---

## 8. Benchmark Local IAVE 2024–2026 (`data/benchmarks/iave_2024_2026/`) — Origem e Nota de Direitos

- **Conteúdo presente no repositório (`49` itens em 13 ficheiros `.jsonl`, commit `a7091ac`):** perguntas de escolha múltipla dos Exames Nacionais do Ensino Secundário de **2025 e 2026** (`Economia A`: 10 itens; `Física e Química A`: 3 itens; `Filosofia`: 32 itens; `Português`: 4 itens), extraídas via [ingest_iave_pdf.py](file:///Users/afonso/prog/projetos/projeto_camoes_prototipo_beta/scripts/ingest_iave_pdf.py) a partir dos PDFs oficiais publicados pelo **IAVE, I.P.** (`https://provas.iave.pt/` / `https://arquivo-provas.s3.eu-west-1.amazonaws.com/Secund%C3%A1rio/...`, com `source_url` registado em cada linha).
- **Situação conhecida de direitos de autor:** os enunciados são documentos públicos oficiais disponibilizados gratuitamente pelo IAVE, I.P. (instituto público do Ministério da Educação), mas **não têm declaração explícita de licença `Apache-2.0`** nem `CC0`. Além disso, exames de disciplinas como *Português* ou *Filosofia* podem conter excertos de textos de autores terceiros usados pelo IAVE ao abrigo de exceções legais para fins de ensino/avaliação (Código do Direito de Autor e dos Direitos Conexos — CDADC).
- **Estado atual:** **nenhum ficheiro foi apagado.** Fica registada esta nota transparente para **decisão do dono do repositório** sobre manter os ficheiros `.jsonl` no repositório público (sob exceção de investigação/avaliação) ou substituí-los no Git por uma lista de URLs oficiais + comando de ingestão local (`scripts/ingest_iave_pdf.py`).
