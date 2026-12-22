# CLAUDE.md — Guia de Operação para Claude Code e Agentes (Projeto CAMÕES)

> **Nota de sincronização:** `CLAUDE.md` e `AGENTS.md` contêm as mesmas instruções canónicas do repositório. Sempre que atualizares um, atualiza o outro no mesmo commit.

---

## 1. Missão e Contexto do Projeto

O **Projeto CAMÕES** (*open-source* sob licença `Apache-2.0`) tem dois objetivos equivalentes:
1. Construir um modelo aberto **~9B** com fidelidade de **Português Europeu (pt-PT)** ao nível do `AMALIA-9B`, preservando integralmente raciocínio (*thinking*), matemática e *tool-calling* do modelo base (**`Qwen/Qwen3.5-9B`**).
2. Deixar uma **receita 100% aberta, documentada e reprodutível** + **benchmark limpo** que possam ser reaplicados a futuros modelos abertos mais fortes.

### Princípio de Comunicação e Narrativa
- **Nunca atacar o AMALIA.** O AMALIA abriu os datasets e benchmarks que tornam este projeto possível; o CAMÕES constrói em cima desse ecossistema.
- **Transparência total sobre mérito:** raciocínio e *tool-calling* vêm do modelo base (`Qwen3.5-9B`); o mérito do nosso pós-treino é **elevar o pt-PT e a consistência multi-turno sem destruir essas capacidades**.
- Nos relatórios e placares, mostrar **sempre as duas referências**: **`Modelo Base → CAMÕES → AMALIA-9B`**.

---

## 2. As 4 Regras de Ouro (Invioláveis)

1. **Nada conta sem número no placar.** Qualquer melhoria ou experiência só é válida com `scoreboard.json` e traces completos em JSONL.
2. **A inteligência não pode cair.** Se `pt_exams`, `math_500_pt`, modo `<think>` ou `tool_calling_pt` (20/20) sofrerem regressão visível, essa versão **não avança** — diagnostica-se a causa raiz e corrige-se a receita.
3. **Humanos leem antes de publicar.** Detetores automáticos por regras podem ser enganados (*reward hacking* / Lei de Goodhart). Nenhuma release avança sem **2 juízes LLM distintos** + **leitura humana cega (~100 conversas)** por falantes nativos de pt-PT (`scripts/export_human_review.py`).
4. **Tudo fica registado e reprodutível.** Datasets, sementes, prompts, configurações YAML, hiperparâmetros, resultados (incluindo falhas!) e commits têm de permitir reproduzir qualquer experiência de ponta a ponta.

---

## 3. Mapa do Repositório

- `src/camoes/detector/` — Detetor determinístico de pt-BR por regras (`rules.py`, `analyzer.py`, `v0.2.1` com separação `CORE_RULES` vs `HELD_OUT_RULES` anti-Goodhart), detetor determinístico de regressão pré-AO90 (`ao90.py`, `v0.2.0`), porteiro estrito de pureza ortográfica/lexical pt-PT (`ptpt_purity.py`, `v0.2.0` com dicionário Hunspell `pt_PT` AO90 via `spylls`, anti-CJK/Portunhol/inglês/género/OOV) e recompensa GRPO (`pt_pt_grpo_reward`, apenas `core`). Ignora blocos de código e `<think>`.
- `src/camoes/eval/` — Placar unificado (`benchmarks.py`, `runner.py`, `stats.py` para loops/truncagem/Wilson/McNemar, `extractors.py`, `prompts.py`, `judge.py`, `jev_judge.py` para juiz A/B calibrado TypeSafe Jev).
- `src/camoes/data/` — Loaders Hugging Face (`loaders.py`, incl. `xstest_ptpt`), laboratório de mistura Fase 1 (`phase1_lab.py`), carregadores/auditoria `Apache-2.0` limpa para a `v1.0` (`v10_clean.py`), construtor DPO (`dpo_builder.py`), catálogo de concisão seletiva, anti-enumeração e diálogos curtos pt-PT (`concise_pt_catalog.py`), catálogo de contraste natural quotidiano pt-PT vs pt-BR (`natural_pt_dpo_catalog.py`), módulo de DPO de edição mínima *on-policy* e ponderação por *diff* de tokens (`minimal_edit_dpo.py`, `v0.4.0`), máscara SFT *assistant-only* e metadados de reprodutibilidade (`sft_masking.py`), catálogo de *self-replay* (`self_replay_catalog.py`), descontaminador de *13-grams* (`decontamination.py`), registo de fontes da Fase 4 com política de licenças por tier e sonda de qualidade (`source_registry.py`) e motor de recolha, limpeza, PII e controlo de qualidade da Fase 4 (`phase4_collector.py`) e biblioteca de legislação oficial (`law_library.py`).
- `src/camoes/clients/` — Cliente OpenAI-compatible unificado para Ollama, vLLM e OpenRouter (`llm.py`).
- `src/camoes/cli.py` — CLI `camoes` (`detect`, `benchmarks`, `eval`, `compare`, `decontaminate`).
- `configs/models/` — Perfis YAML de inferência dos modelos avaliados.
- `configs/data/` — Registo versionado de fontes candidatas da Fase 4 (`phase4_35b_sources.yaml`: tiers `A` aprovado / `B` revisão / `P` pendente / `C` excluído / `E` só avaliação).
- `configs/train/` — Hiperparâmetros versionados de treino (`layer1_sft.yaml`, `layer1_sft_v02_pilot.yaml`, `layer1_sft_v10_bf16.yaml`, `layer1_sft_v11_bf16.yaml`, `layer1_sft_v12_bf16.yaml`, `layer1_sft_v12b_bf16.yaml`, `layer1_sft_v13_bf16.yaml`, `layer1_sft_v13_surgical_bf16.yaml`, `layer1_sft_v14_bf16.yaml`, `layer2_dpo.yaml`, `layer2_dpo_v03_pilot.yaml`, `layer2_dpo_v10_bf16.yaml`, `layer2_dpo_v11_bf16.yaml`, `layer2_dpo_v12_bf16.yaml`, `layer2_dpo_v12b_bf16.yaml`, `layer2_dpo_v13_bf16.yaml`, `layer2_dpo_v13_surgical_bf16.yaml`, `layer2_dpo_v14_bf16.yaml`, `layer2_dpo_v14b_bf16.yaml`, `layer2_dpo_v14c_bf16.yaml`, `layer2_dpo_v14d_bf16.yaml`, `layer2_dpo_v14_pathb_bf16.yaml`, `layer2_dpo_v14_pathb_clean_bf16.yaml`, `layer2_dpo_v14_pathb_clean2_bf16.yaml`, `dpo_direct_v13_bf16.yaml`).
- `scripts/` — Pipelines executáveis: `build_phase1_datasets.py`, `build_v02_pilot_dataset.py`, `build_v03_dpo_dataset.py`, `build_v10_sft_dataset.py`, `build_v10_dpo_dataset.py`, `build_v11_sft_dataset.py`, `build_v11_dpo_dataset.py`, `build_v12_sft_dataset.py`, `build_v12_dpo_dataset.py`, `generate_v12_data_gpu.py`, `generate_v14_rejection_sampling.py`, `generate_self_replay.py`, `generate_multiturn_dpo.py`, `train_layer1_sft.py`, `train_layer2_dpo.py`, `train_layer3_grpo.py`, `eval_adapter_gpu.py`, `eval_qwen4_gpu.py`, `eval_qwen4_vllm.py`, `eval_thinking_mode.py`, `export_release_hf.py`, `run_llm_judges.py`, `run_jev_ab_judge.py`, `verify_unsloth_trl.py`, `ingest_iave_pdf.py`, `export_human_review.py`, `export_blind_ab_human_review.py`, `score_blind_ab_human_review.py`, `audit_data_sources.py`, `collect_phase4_wikidata_portugal.py`, `collect_phase4_official_pt.py`, `collect_phase4_youreurope_and_dadosgov.py`, `collect_phase4_language_culture_hf.py`, `collect_phase4_hf_converted.py`, `collect_phase4_bagaco3_portugal.py`, `collect_phase4_technical_replay.py`, `build_phase4_master_corpus.py`, `build_phase4_prompt_pool.py`, `build_phase4_qwen4_prompts.py`, `generate_phase4_qwen4_data.py`, `train_qwen4_sft.py`, `train_qwen4_dpo.py`, `merge_qwen4_lora_for_vllm.py`, `audit_phase4_variety_independent.py`, `muse_utils.py`, `build_muse_prompts.py`, `build_muse_v02_prompts.py`, `generate_muse_data.py`, `mine_muse_proposta1b.py`, `prepare_muse_v02_dpo_split.py`, `build_verified_v02_dataset.py`, `run_phase5_session_a_tests.py`, `train_muse_sft.py`, `train_muse_dpo.py`, `train_muse_opcd.py`, `merge_muse_lora_for_vllm.py`, `build_stratified_mcq_ids.py`, `build_minimal_pairs_ruler.py`, `score_minimal_pairs_ruler.py`, `generate_grammar_error_pairs.py`, `build_cycle3_opcd_prompts.py`, `generate_cycle3_opcd_rollouts.py`, `verify_muse_real_tokenizer.py`, `run_phase5_cycle3_stage1_driver.py`, `eval_languagetool_ptpt.py`, `regrade_math_format.py`, `build_cycle4_library.py`, `build_cycle4_jobs.py`, `generate_cycle4_data.py`, e `tugabench/` (`export.ts`, `gen_tuga.py`, `score.ts`, `publicado.py`, `analise.py`).
- `release/` — Ficheiros de distribuição pública dos modelos (`release/v1.1/` e `release/v1.3/`: Model Card `README.md` + `NOTICE` com atribuições `Apache-2.0`).
- `data/benchmarks/` — Suites locais (`tool_calling_pt/tasks.jsonl`, `iave_2024_2026/`, `camoes_eval_60/` dev selado por SHA-256, `camoes_eval_100/` conjunto de 100 conversas já aberto na confirmação do Ciclo 3 — deixou de ser cego, `ptpt_minimal_pairs_ruler/` régua determinística só avaliação, `stratified_mcq/` IDs selados de `cultura_viva_10d` e `pt_exams_6s`, `tuguesice/`).
- `data/seeds/` — Sementes multi-turno (`multiturn_dpo_seeds.jsonl`, `everyday_pt_v10_seeds.jsonl`, `everyday_pt_v11_seeds.jsonl`, `everyday_pt_v12_seeds.jsonl`, `everyday_pt_v14_seeds.jsonl`, `phase4_portugal_culture_seeds.jsonl`, `phase4_everyday_conversational_seeds.jsonl`, `phase4_safety_ptpt_seeds.jsonl`).
- `docs/` — Documentação viva, auditoria legal (`DATA_PROVENANCE.md`), planos pré-registados (`PHASE3_V12_PLAN.md`, `PHASE3_V14_PLAN.md`, `PHASE4_35B_DATA_SOURCING.md`, `PHASE5_MUSE_BASE_AND_PLAN.md`, `PHASE5_CYCLE3_PLAN.md`, `PHASE5_CYCLE3_CONFIRM_PLAN.md`, `PHASE5_CYCLE4_PLAN.md`), notas arquiteturais e dossiê de investigação (`PHASE4_QWEN4_ARCHITECTURE_NOTES.md`, `PHASE4_RESEARCH_BRIEF.md`) e relatórios oficiais de cada fase/ciclo (`PHASE0_PLAYBOOK.md`, `PHASE0_INITIAL_RESULTS.md`, `PHASE2_CYCLE1_RESULTS.md`, `PHASE2_CYCLE2_RESULTS.md`, `PHASE2_CYCLE3_RESULTS.md`, `PHASE3_V1_RESULTS.md`, `PHASE3_V11_RESULTS.md`, `PHASE3_V12_RESULTS.md`, `PHASE3_V13_RESULTS.md`, `PHASE3_V13_BLIND_AUDIT.md`, `PHASE3_V14_RESULTS.md`, `PHASE3_V14_BLIND_AUDIT.md`, `PHASE4_DATA_COLLECTION_REPORT.md`, `PHASE4_V01_RESULTS.md`, `PHASE4_V02_RESULTS.md`, `PHASE4_V02_BLIND_AUDIT.md`, `PHASE5_CYCLE1_RESULTS.md`, `PHASE5_V01_BLIND_AUDIT.md`, `PHASE5_CYCLE2_RESULTS.md`, `PHASE5_V02_BLIND_AUDIT.md`, `PHASE5_CYCLE3_RESULTS.md`, `PHASE5_C3_BLIND_AUDIT.md`, `PHASE5_CYCLE3_CONFIRM_RESULTS.md`, `PHASE5_CYCLE3_CONFIRM_BLIND_AUDIT.md`, `PHASE5_TUGABENCH_RESULTS.md`, `PHASE5_CYCLE4_RESULTS.md`).
- `notebooks/` — Notebooks reprodutíveis para Google Colab GPU (`camoes_colab_gpu.ipynb` para 9B, `camoes_phase4_qwen4_colab.ipynb` para Fase 4 `Qwen4-35B-A3B` e `camoes_phase5_muse_colab.ipynb` para Fase 5 `Muse-Glimmer-1.5-30B`).
- `tests/` — Testes unitários (`pytest`).

---

## 4. Protocolo de Documentação Viva e Constante

Documentação desatualizada num projeto de I&D aberto equivale a trabalho perdido. Todos os agentes devem seguir esta disciplina **em cada entrega**:

1. **Relatório por ciclo de treino/avaliação:**
   - Sempre que terminar um ciclo experimental novo, criar ou atualizar `docs/PHASE<N>_CYCLE<K>_RESULTS.md` com: data, modelo base, hardware/custo, composição exata do dataset, hiperparâmetros, curva de *loss*, tabela **Base vs CAMÕES vs AMALIA**, resultados da Regra 2, diagnóstico honesto de regressões e próximos passos.
2. **Atualizar o `README.md` continuamente:**
   - Sempre que uma fase ou ciclo mudar de estado, atualizar a tabela **"Onde Estamos Agora (Roadmap)"** e o **"Placar Atual"** em `README.md` no mesmo commit.
3. **Registar falhas e regressões sem esconder nada:**
   - Se um teste correr mal (ex.: regressão em `tool_calling_pt`, truncagem de respostas, *overfitting*), documentar o número real, a causa raiz e a correção planeada.
4. **Manter código e testes sincronizados com a documentação:**
   - Alteração no detetor (`rules.py`) → adicionar casos positivos e negativos em `tests/test_detector.py` (garantir 0 falsos positivos em pt-PT real, ex.: `"fato"` / `"fato de treino"`).
   - Novo script, benchmark ou config → atualizar a árvore em `README.md` e em `AGENTS.md` / `CLAUDE.md`.
5. **Idioma:**
   - Toda a documentação, comentários explicativos, relatórios e mensagens de commit em **Português Europeu (pt-PT)** (identificadores de código e nomes técnicos padrão em inglês).

---

## 5. Regras Técnicas Críticas e Armadilhas Conhecidas

### Dados, Licenças (`Apache-2.0` Limpo) e Descontaminação
- **Política legal `CAMÕES-v1.0` (`docs/DATA_PROVENANCE.md`):** usar apenas fontes permissivas verificadas (`assert_v10_record_compliant()` em `src/camoes/data/v10_clean.py`): `Qwen/Qwen3.5-9B` (`apache-2.0`), `amalia-llm/PT-Culture_Data` (`apache-2.0`), `open-r1/OpenR1-Math-220k` (`apache-2.0`), `nvidia/Nemotron-SFT-SWE-v2` (filtrado linha a linha por `cc-by-4.0`/`apache-2.0`/`mit`/`bsd`) e dados próprios gerados pelo `Qwen3.5-9B` (`apache-2.0`). Excluir `smoltalk2_everyday_conv_pt` (Gemma 3) e `amalia-Nemotron-SFT-Math-v3` (`cc-by-sa-4.0`). `ptpt-linguistics-if` tem **licença `Apache-2.0` confirmada pela equipa AMALIA (2026-12-14, registo em `DATA_PROVENANCE.md` §5)**: as releases `v1.0`–`v1.4` foram treinadas sem ele e o opt-in (`--include-linguistics-if` / `allow_confirmed_linguistics_if=True`) continua desligado por omissão para reprodutibilidade; quando usado, entra só como alvo SFT humano e exige atribuição no `NOTICE`. Não alterar os scripts piloto antigos (`build_phase1_datasets.py`, `build_v02_pilot_dataset.py`, `build_v03_dpo_dataset.py`).
- **Fase 4 (`Qwen/Qwen4-35B-A3B`) — registo de fontes e uso por papel:** qualquer fonte nova entra primeiro em `configs/data/phase4_35b_sources.yaml` e passa por `scripts/audit_data_sources.py --probe-rows 300` (licença no Hub + pt-BR + pré-AO90 + forma das respostas, com amostragem espalhada — as primeiras linhas de um dataset são enviesadas). Licença limpa **não** significa resposta-alvo: fontes externas entram sobretudo como `prompts`/`facts`/`grounding` e as respostas são regeneradas *on-policy* pelo Qwen4. O `AMALIA-9B` nunca é gerador de dados (é a referência do placar). Conteúdo metalinguístico (ex.: `ptpt-linguistics-if`) não passa por filtros automáticos de variedade nem entra em DPO. Ver `docs/PHASE4_35B_DATA_SOURCING.md`.
- **Regra de proveniência a partir do Ciclo 3 (`docs/DATA_PROVENANCE.md` §7):** todo o texto que entra em treino só pode vir do próprio modelo base (`Muse-Glimmer-1.5-30B`), de regras programáticas ou de fontes humanas com licença permissiva verificada. Gemini e Claude apenas avaliam/auditam — nunca escrevem nem corrigem texto de treino. A régua (`ptpt_minimal_pairs_ruler`) e `camoes_eval_100` são exclusivamente de avaliação. O TugaBench é só avaliação, nunca treino. Sempre que se usem fontes da Fase 4, registar a licença exata por fonte no manifesto.
- **Nunca treinar sem descontaminação:** todos os dados de SFT/DPO têm de passar pelo filtro de sobreposição de *13-grams* contra todos os benchmarks do placar (`scripts/build_v10_sft_dataset.py`, `scripts/build_v10_dpo_dataset.py`).
- **Mistura equilibrada obrigatória:** incluir sempre **Replay técnico** (Math/SWE) + ***self-replay* nativo do modelo base** (incluindo *tool-calling* e `<think>`). Na `v0.1`, ter apenas `0,6%` (10 exemplos) de *tool-calling* em `2,93` épocas fez `tool_calling_pt` cair de `100%` → `75%`; na `v0.2`, **`10,7%` (`227` exemplos) + `1,35` épocas a `lr=5e-5`** recuperaram `tool_calling_pt` para **`100%` (`20/20`, `16/16` paragens limpas)** e subiram `p3b3` para **`99,20%`**.

### Treino (4-bit Piloto vs BF16 Produção)
- **Preservar o `chat_template` nativo e `tool_calls` como `dict`:** nunca substituir nem achatar o *chat template*, tokens `<think>` ou esquema XML `<tool_call>` do `Qwen3.5-9B`. O template Jinja do `Qwen3.5-9B` itera `tool_call.arguments|items` (exige `dict`, não *string* JSON); usar sempre `render_sft_example()` em Python puro antes de `Dataset.from_list(...)` para evitar erros de schema Arrow e garantir paragens limpas `</tool_call><|im_end|>`.
- **4-bit QLoRA é só para ciclos piloto:** usar 4-bit apenas para validar receitas rápido e barato (ex.: L4). O modelo final (`CAMÕES-v1.0`) deve ser treinado em **BF16 LoRA (16-bit)** em A100 (`load_in_4bit: false`), com ***merge* limpo em 16-bit entre SFT e DPO** para ancorar exatamente o KL do DPO ao checkpoint SFT, e publicado em 16-bit (`safetensors`) + GGUFs derivados (`Q8_0`, `Q4_K_M`).
- **SFT só nas respostas do assistente (`train_on_responses_only: true`, `packing: false`) e proteção anti-loop (`v1.3`):** calcular *loss* sobre todo o texto com `packing: true` ou sobrecarregar `PT-Culture_Data` *off-policy* + templates formulaicos `«...»` a `lr=5e-5` colapsa a calibração de paragem (`v1.2b`: `5/5` loops). Usar sempre `train_on_responses_only: true` (validado no 1.º batch via `sft_masking.py`), `lr <= 2.5e-5` (`~1.25` épocas), mistura equilibrada com forte peso *on-policy* `Qwen3.5-9B`, zero templates `«...»` no SFT, e correr o gate pós-SFT (`eval_adapter_gpu.py --sft-gate-only`) antes de iniciar o DPO.
- **DPO em `TRL 1.15–1.19` + `Unsloth` com `Qwen3.5-9B`:** pré-renderizar `(prompt, chosen, rejected)` com `render_dpo_example(..., enable_thinking=False)`, desembrulhar `text_tok = getattr(tokenizer, "tokenizer", tokenizer)` para `processing_class`, usar âncora RPO (`loss_type=["sigmoid", "sft"]`, `loss_weights=[1.0, rpo_alpha]`), inspecionar `DPOConfig.__dataclass_fields__` (porque `PatchDPOTrainer()` no Unsloth esconde campos de `inspect.signature`), evitar pilares meta-linguísticos (`discriminative_cloze`/`choice`) no DPO e verificar `effective_trainer_args` / `ignored_config_keys` no `train_summary.json`. **Cuidado com *DPO over-optimization* (`v1.3`):** correr `2,0` épocas a `beta=0,10` em `~433` pares empurrou a margem para `+4,256` e provocou distorção lexical (neologismos como `lavar-lo-dipos`/`geladoura`, erros de género `as morangos` e explosão pré-AO90 de `3 → 78` hits em `32/74` conversas — invisíveis aos juízes locais `Gemma 4`/`Granite 4.2`/`Jev`). Manter a margem DPO controlada (`~+1,0 a +1,8`, `1,0–1,25` épocas, `beta >= 0,15`, `lr <= 1.2e-5`) e auditar pré-AO90 + leitura cega antes de qualquer release.
- **Camada 3 (GRPO) é opcional e vigiada:** só entra se SFT + DPO multi-turno não eliminarem o *drift*; nunca otimizar só o detetor de regras sem penalização KL/controlo de naturalidade, e validar sempre com juízes LLM + humanos.

### Avaliação e Inferência
- **Evitar truncagem silenciosa:**
  - MCQ (`pt_c`, `alba_mcq`, `cultura_viva`, `pt_exams`): `max_new_tokens >= 256` em modelos sem raciocínio; em **`Muse-Glimmer-1.5-30B`** (onde `reasoning_effort=low` emite tokens internos `to=self` antes da letra final), usar obrigatoriamente **`--mcq-max-tokens 1536 --iave-max-tokens 1536`** (caso contrário `256` cria ~100 extrações inválidas). Em treino SFT no Muse, **nunca** remover `reasoning_content` (`preserve_thinking=False` derrubou `alba_mcq -10,8 pp` e `pt_exams -7,9 pp` na Exp 5B).
  - Multi-turno (`p3b3`, `camoes_eval_60`, `camoes_eval_100`): **`max_new_tokens >= 1024`** em modelos sem raciocínio; em **`Muse-Glimmer-1.5-30B`** usar **`--p3b3-max-tokens 2048`** em conversas longas (para evitar cortes por respostas extensas) e **`--math-max-tokens 4096`** em matemática com semente fixa e temperatura registada no placar. Registar sempre `truncation_rate_pct`, `truncated_turns_finish_length`, `degenerate_loop_conversations` e `pt_pt_held_out_fidelity_pct`.
  - **Higiene anti-fuga para rondas cegas:** nunca escrever resultados, taxas de truncagem ou pistas do ciclo em curso em `AGENTS.md`/`CLAUDE.md` antes de os juízes cegos terminarem, porque estes ficheiros são carregados automaticamente no contexto dos agentes.
  - Matemática (`math_500_pt`): `max_new_tokens >= 1536`.
- **Modo `<think>` do `Qwen3.5-9B`:** nunca usar descodificação *greedy* (`temperature=0.0`) com `enable_thinking=True` (causa ciclos sem fecho de `</think>` mesmo no modelo Base puro `adapter OFF`); usar *sampling* (`temperature=0.6`, `top_p=0.95`, `presence_penalty=1.5`).
- **Processador multimodal do `Qwen3.5-9B` (`Transformers 5.x`):** ao tokenizar texto em GPU (`scripts/eval_adapter_gpu.py`), usar `text_tok = getattr(tokenizer, "tokenizer", tokenizer)` e `add_special_tokens=False` (caso contrário o `Processor` interpreta a lista de strings como `images`).
- **Ollama `/v1/chat/completions` com `Qwen3.5-9B`:** para desativar *thinking* em benchmarks determinísticos, usar `extra_body: {reasoning_effort: "none"}` (o Ollama ignora `think: false` no endpoint `/v1`).
- **Comparação justa:** ao avaliar adaptadores LoRA em GPU, correr sempre **`adapter OFF` (Base) vs `adapter ON` (CAMÕES)** no mesmo ambiente antes de tirar conclusões.

### Gestão de GPUs e Custos (Colab / Cloud)
- **Desligar imediatamente após usar:** sempre que arrancar um runtime GPU (Colab MCP, RunPod, etc.), descarregar os artefactos/traces para o disco local e **terminar/apagar o runtime logo a seguir**, confirmando `0` GPUs ativas.
- **Evitar *idle timeout* no Colab MCP:** em treinos/avaliações longos lançados como processos *detached*, manter um *heartbeat* `execute_code` curto (1s a cada 4–5 min) para o Colab não desligar o kernel por inatividade aos ~20 min.
- **Nunca deixar GPUs ociosas** à espera de resposta humana.

---

## 6. Fluxo de Trabalho, Testes e Git

### Comandos Essenciais
```bash
# Instalar em modo editável (com ferramentas de dev)
pip install -e ".[dev]"

# Correr toda a suite de testes (obrigatório antes de commit)
pytest

# Lint (se ruff estiver instalado)
ruff check src tests scripts

# Testar detetor pt-BR
camoes detect "Estou a preparar o pequeno-almoço."

# Correr avaliação local
camoes eval -m configs/models/qwen35_9b_ollama.yaml -b pt_c,p3b3,tool_calling_pt -n 5
```

### Higiene de Git e Segurança
- **Nunca commitar segredos:** `.env`, `HF_TOKEN`, chaves de API ou tokens de proxy Colab nunca entram no repositório.
- **Nunca commitar pesos nem caches pesados:** `outputs/`, `*.safetensors`, `*.gguf`, `*.bin`, `*.pt`, `data/cache/`, `data/raw/`, `data/phase1/` e `results/*` estão no `.gitignore`. Pesos vão para o **Hugging Face Hub**, não para o Git.
- **Commits atómicos e claros em pt-PT:** usar prefixos convencionais (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`).
- **Não quebrar o ambiente local:** antes de propor ou executar alterações grandes, verificar `git status` e correr `pytest`.
- **Participação aberta e modular:** manter tarefas independentes e bem documentadas em `CONTRIBUTING.md`, sem assumir horários fixos de ninguém.
