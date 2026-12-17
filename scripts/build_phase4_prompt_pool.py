#!/usr/bin/env python3
"""Construtor do pool estratificado de prompts para geração *on-policy* — Fase 4 (`CAMÕES-35B`).

Implementa o passo 3 do plano pré-registado em `docs/PHASE4_35B_DATA_SOURCING.md` (§7 e §10):
lê os 10 pilares limpos e descontaminados em `data/phase4/curated/*.jsonl` e gera três pools
prontos para inferência/geração *on-policy* com `Qwen/Qwen4-35B-A3B` (destilação de contexto +
*rejection sampling*):

- `data/phase4/prompt_pool_v0/sft_pool_24k.jsonl` — 24 000 tarefas distribuídas pelos Blocos A–G
- `data/phase4/prompt_pool_v0/dpo_pool_4k.jsonl` — 4 000 tarefas (Blocos A–E, excluindo pilares metalinguísticos em DPO conforme lição v1.3)
- `data/phase4/prompt_pool_v0/pilot_2k.jsonl` — lote piloto estratificado de 2 000 tarefas
- `data/phase4/prompt_pool_v0/pool_manifest.json` — distribuição exata por bloco, fonte, licença, tier e `reasoning_effort`

Cada linha preserva proveniência completa (`source`, `license`, `tier`, `source_record_id`),
declara `reasoning_effort ∈ {off, low, high}` (alvo transversal: ~45% `off`, ~20% `low`,
~35% `high`) e separa `generation_system_prompt` (destilação de contexto pt-PT) de
`train_system_prompt` (vazio, para o modelo adotar pt-PT por omissão).

Uso:
    python3 scripts/build_phase4_prompt_pool.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camoes.data.phase4_collector import read_jsonl, write_jsonl  # noqa: E402

DISTILLATION_SYSTEM_PROMPT_PTPT = (
    "És um assistente prestável, rigoroso e natural que escreve exclusivamente em Português "
    "Europeu (pt-PT) de acordo com o Acordo Ortográfico de 1990 (AO90). Usa vocabulário, "
    "colocação pronominal e construções idiomáticas de Portugal («estou a fazer», «telemóvel», "
    "«pequeno-almoço», «casa de banho», «ficheiro», «autocarro», «comboio»), sem cair em "
    "brasileirismos nem em grafias antigas pré-AO90 (como «acção», «óptimo» ou «directo»). "
    "Responde de forma clara, direta, útil e adaptada ao registo do utilizador, sem listas "
    "artificiais excessivas."
)

GROUNDED_TASK_TEMPLATES: tuple[tuple[str, str], ...] = (
    (
        "plain_language",
        "Lê o documento abaixo e explica os pontos essenciais em linguagem simples e acessível "
        "para um cidadão comum em Portugal, sem perder rigor factual.",
    ),
    (
        "structured_summary",
        "Com base exclusiva no texto seguinte, faz um resumo claro e conciso das ideias principais "
        "e das implicações práticas mais relevantes.",
    ),
    (
        "practical_qa",
        "Imagina que um leitor português te pede ajuda prática sobre o tema descrito no documento "
        "abaixo. Formula uma explicação clara e útil apoiada apenas na informação fornecida.",
    ),
    (
        "key_takeaways",
        "Extrai os factos principais do excerto seguinte e explica porque são relevantes no contexto "
        "de Portugal, mantendo um tom natural em português europeu.",
    ),
)

FACT_CARD_TEMPLATES: tuple[str, ...] = (
    "Apresenta de forma clara e envolvente o essencial sobre «{title}», integrando os factos verificados fornecidos abaixo.",
    "Um utilizador pergunta-te o que deve saber sobre «{title}» em Portugal. Responde em português europeu natural com base nos factos abaixo.",
    "Explica a importância ou enquadramento de «{title}» recorrendo rigorosamente aos dados verificados indicados.",
)

EVERYDAY_FROM_DOC_TEMPLATES: tuple[str, ...] = (
    "Um amigo pede-te conselhos práticos sobre o tema do texto abaixo no dia a dia em Portugal. "
    "Responde de forma natural, calorosa e útil, como numa conversa real.",
    "Com base na informação prática seguinte, ajuda um utilizador português a resolver esta "
    "situação passo a passo, em tom claro e quotidiano (sem estilo enciclopédico).",
)


def _stratified_sample(
    rows: list[dict[str, Any]],
    n: int,
    *,
    key_fn,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Amostra até `n` registos equilibrando proporcionalmente pelos grupos de `key_fn`."""
    if n <= 0 or not rows:
        return []
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[str(key_fn(r))].append(r)
    for b in buckets.values():
        rng.shuffle(b)

    keys = sorted(buckets.keys())
    selected: list[dict[str, Any]] = []
    idx_map = {k: 0 for k in keys}
    while len(selected) < n:
        progressed = False
        for k in keys:
            if len(selected) >= n:
                break
            i = idx_map[k]
            if i < len(buckets[k]):
                selected.append(buckets[k][i])
                idx_map[k] = i + 1
                progressed = True
        if not progressed:
            break
    return selected


def _task_id(block: str, src_rec_id: str, salt: str = "") -> str:
    h = hashlib.sha1(f"{block}|{src_rec_id}|{salt}".encode("utf-8")).hexdigest()[:12]
    return f"p4_{block.lower()}_{h}"


def _make_pool_item(
    *,
    block: str,
    generation_mode: str,
    reasoning_effort: str,
    user_turns: list[str],
    record: dict[str, Any],
    grounding_context: str = "",
    reference_response: str = "",
    verification: dict[str, Any] | None = None,
    use_distillation_prompt: bool = True,
    salt: str = "",
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "task_id": _task_id(block, record.get("id", ""), salt=salt),
        "block": block,
        "generation_mode": generation_mode,
        "reasoning_effort": reasoning_effort,
        "preserve_thinking": reasoning_effort in {"low", "high"},
        "generation_system_prompt": DISTILLATION_SYSTEM_PROMPT_PTPT if use_distillation_prompt else "",
        "train_system_prompt": "",
        "user_turns": user_turns,
        "source": record["source"],
        "license": record["license"],
        "tier": record["tier"],
        "domain": record.get("domain", ""),
        "source_record_id": record.get("id", ""),
    }
    if grounding_context:
        item["grounding_context"] = grounding_context
    if reference_response:
        item["reference_response"] = reference_response
    if verification:
        item["verification"] = verification
    return item


def build_pools(curated_dir: Path, *, seed: int = 20261217, sft_total: int = 24000, dpo_total: int = 4000) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)

    # Carregar os 10 pilares curados
    pillars = {p.stem: read_jsonl(p) for p in sorted(curated_dir.glob("*.jsonl"))}

    everyday_seeds = pillars.get("portugal_everyday_seeds", [])
    auth_prompts = pillars.get("ptpt_authentic_prompts", [])
    knowledge = pillars.get("portugal_knowledge", [])
    culture = pillars.get("portugal_culture_heritage", [])
    language = pillars.get("portuguese_language_ao90", [])
    law = pillars.get("portugal_institutions_law", [])
    parliament = pillars.get("portugal_parliament_civic", [])
    web = pillars.get("ptpt_web_grounding", [])
    tech = pillars.get("technical_replay_prompts", [])
    safety = pillars.get("safety_ptpt_seeds", [])

    # -----------------------------------------------------------------------
    # BLOCO A — Quotidiano pt-PT multi-turno (25% = 6 000)
    # -----------------------------------------------------------------------
    target_a = round(sft_total * 0.25)
    block_a: list[dict[str, Any]] = []

    # A1: todas as sementes multi-turno curadas (~590+)
    for r in everyday_seeds:
        turns = [t["content"] for t in (r.get("turns") or []) if t.get("content")] or [r.get("prompt") or r["text"]]
        eff = "low" if rng.random() < 0.30 else "off"
        block_a.append(
            _make_pool_item(
                block="A",
                generation_mode="on_policy_multiturn",
                reasoning_effort=eff,
                user_turns=turns,
                record=r,
                verification={"check_turn_drift": True, "check_ao90": True, "check_loops": True},
            )
        )

    # A2: todos os pedidos reais WildChat-1M Portugal (~482)
    wildchat = [r for r in auth_prompts if r.get("source") == "allenai/WildChat-1M"]
    for r in wildchat:
        turns = [t["content"] for t in (r.get("turns") or []) if t.get("content")] or [r.get("prompt") or r["text"]]
        eff = "low" if rng.random() < 0.35 else "off"
        block_a.append(
            _make_pool_item(
                block="A",
                generation_mode="on_policy_multiturn" if len(turns) > 1 else "on_policy_everyday",
                reasoning_effort=eff,
                user_turns=turns,
                record=r,
                verification={"check_turn_drift": True, "check_ao90": True},
            )
        )

    # A3: documentos práticos de Portugal (quotidiano, casa, serviços, gastronomia) -> conversa quotidiana ancorada
    everyday_web_domains = {
        "pt_quotidiano_casa_familia_saude",
        "pt_servicos_financas_pratico",
        "pt_gastronomia_receitas_vinhos",
        "web_edu_lifestyle",
        "web_edu_health",
    }
    everyday_web = [
        r
        for r in web
        if r.get("domain") in everyday_web_domains
        or str(r.get("domain", "")).startswith("youreurope_citizens_")
    ]
    need_a_web = min(len(everyday_web), max(0, (target_a - len(block_a)) // 2))
    for i, r in enumerate(_stratified_sample(everyday_web, need_a_web, key_fn=lambda x: x.get("domain", ""), rng=rng)):
        tpl = EVERYDAY_FROM_DOC_TEMPLATES[i % len(EVERYDAY_FROM_DOC_TEMPLATES)]
        eff = "low" if rng.random() < 0.25 else "off"
        block_a.append(
            _make_pool_item(
                block="A",
                generation_mode="on_policy_everyday_grounded",
                reasoning_effort=eff,
                user_turns=[tpl],
                grounding_context=r["text"][:3200],
                record=r,
                verification={"check_grounding": True, "check_ao90": True, "check_natural_register": True},
            )
        )

    # A4: preencher restante com perguntas autênticas `.pt` (marquesafonso/qa-ptpt)
    qa_pt = [r for r in auth_prompts if r.get("source") == "marquesafonso/qa-ptpt"]
    need_a_qa = max(0, target_a - len(block_a))
    for r in _stratified_sample(qa_pt, need_a_qa, key_fn=lambda x: len(x["text"]) // 40, rng=rng):
        eff = "low" if rng.random() < 0.20 else "off"
        block_a.append(
            _make_pool_item(
                block="A",
                generation_mode="on_policy_everyday",
                reasoning_effort=eff,
                user_turns=[r.get("prompt") or r["text"]],
                record=r,
                verification={"check_ao90": True},
            )
        )

    # -----------------------------------------------------------------------
    # BLOCO B — Cultura e factos portugueses (15% = 3 600)
    # -----------------------------------------------------------------------
    target_b = round(sft_total * 0.15)
    block_b: list[dict[str, Any]] = []

    pt_cult = [r for r in culture if r.get("source") == "amalia-llm/PT-Culture_Data"]
    saudade = [r for r in culture if r.get("source") == "amalia-llm/SAUDADE-SFT"]
    dados_gov = [r for r in culture if r.get("source") == "external/dados-gov-pt-cultura-patrimonio"]
    visit_pt = [r for r in culture if r.get("source") == "external/opus-elrc-visitportugal-pt"]

    # Distribuição rica: ~35% PT-Culture, ~30% Wikidata CC0 (17 domínios), ~15% SAUDADE, ~12% VisitPortugal, ~8% dados.gov.pt
    for r in _stratified_sample(pt_cult, round(target_b * 0.35), key_fn=lambda x: x.get("domain", ""), rng=rng):
        turns = [t["content"] for t in (r.get("turns") or []) if t.get("role") == "user" and t.get("content")] or [r.get("prompt") or r["text"]]
        eff = "low" if rng.random() < 0.30 else "off"
        block_b.append(
            _make_pool_item(
                block="B",
                generation_mode="on_policy_fact_qa",
                reasoning_effort=eff,
                user_turns=turns[:3],
                reference_response=r.get("response", ""),
                record=r,
                verification={"check_fact_alignment": True, "check_ao90": True},
            )
        )

    for i, r in enumerate(_stratified_sample(knowledge, round(target_b * 0.30), key_fn=lambda x: x.get("domain", ""), rng=rng)):
        title = r.get("title") or "este património português"
        prompt = FACT_CARD_TEMPLATES[i % len(FACT_CARD_TEMPLATES)].format(title=title)
        eff = "low" if rng.random() < 0.25 else "off"
        block_b.append(
            _make_pool_item(
                block="B",
                generation_mode="on_policy_fact_card",
                reasoning_effort=eff,
                user_turns=[prompt],
                grounding_context=r["text"],
                record=r,
                verification={"check_fact_alignment": True, "check_ao90": True},
            )
        )

    for r in _stratified_sample(saudade, round(target_b * 0.15), key_fn=lambda x: x.get("domain", ""), rng=rng):
        eff = "low" if rng.random() < 0.40 else "off"
        block_b.append(
            _make_pool_item(
                block="B",
                generation_mode="on_policy_temporal_fact_qa",
                reasoning_effort=eff,
                user_turns=[r.get("prompt") or r["text"]],
                reference_response=r.get("response", ""),
                record=r,
                verification={"check_temporal_fact": True, "check_ao90": True},
            )
        )

    for i, r in enumerate(_stratified_sample(visit_pt, round(target_b * 0.12), key_fn=lambda x: x.get("domain", ""), rng=rng)):
        _, tpl = GROUNDED_TASK_TEMPLATES[i % len(GROUNDED_TASK_TEMPLATES)]
        block_b.append(
            _make_pool_item(
                block="B",
                generation_mode="on_policy_grounded",
                reasoning_effort="off",
                user_turns=[tpl],
                grounding_context=r["text"][:3000],
                record=r,
                verification={"check_grounding": True, "check_ao90": True},
            )
        )

    need_b_gov = max(0, target_b - len(block_b))
    for i, r in enumerate(_stratified_sample(dados_gov, need_b_gov, key_fn=lambda x: x.get("domain", ""), rng=rng)):
        title = r.get("title") or "este local em Portugal"
        prompt = FACT_CARD_TEMPLATES[i % len(FACT_CARD_TEMPLATES)].format(title=title)
        block_b.append(
            _make_pool_item(
                block="B",
                generation_mode="on_policy_fact_card",
                reasoning_effort="off",
                user_turns=[prompt],
                grounding_context=r["text"],
                record=r,
                verification={"check_fact_alignment": True, "check_ao90": True},
            )
        )

    # -----------------------------------------------------------------------
    # BLOCO C — Ancorado em documentos pt-PT (15% = 3 600)
    # -----------------------------------------------------------------------
    target_c = round(sft_total * 0.15)
    block_c: list[dict[str, Any]] = []
    fairytale = [r for r in culture if r.get("source") == "benjleite/FairytaleQA-translated-ptPT"]
    extraglue = [r for r in culture if r.get("source") == "PORTULAN/extraglue"]

    c_buckets = [
        (web, round(target_c * 0.42), lambda x: x.get("domain", "")),
        (parliament, round(target_c * 0.22), lambda x: x.get("source", "")),
        (law, round(target_c * 0.18), lambda x: x.get("domain", "")),
        (fairytale, round(target_c * 0.10), lambda x: x.get("domain", "")),
        (extraglue, round(target_c * 0.08), lambda x: x.get("domain", "")),
    ]
    for pool_src, quota, kfn in c_buckets:
        for i, r in enumerate(_stratified_sample(pool_src, quota, key_fn=kfn, rng=rng)):
            tname, tpl = GROUNDED_TASK_TEMPLATES[i % len(GROUNDED_TASK_TEMPLATES)]
            eff = "high" if (r.get("pillar") in {"portugal_institutions_law", "portugal_parliament_civic"} and rng.random() < 0.35) else ("low" if rng.random() < 0.35 else "off")
            if r.get("source") == "benjleite/FairytaleQA-translated-ptPT" and r.get("prompt"):
                u_turn = f"Lê o excerto seguinte e responde à pergunta com clareza em português europeu.\n\nPergunta: {r['prompt']}"
            else:
                u_turn = tpl
            block_c.append(
                _make_pool_item(
                    block="C",
                    generation_mode="on_policy_grounded",
                    reasoning_effort=eff,
                    user_turns=[u_turn],
                    grounding_context=r["text"][:4000],
                    reference_response=r.get("response", ""),
                    record=r,
                    verification={"task_style": tname, "check_grounding": True, "check_ao90": True},
                )
            )

    # -----------------------------------------------------------------------
    # BLOCO D — Linguística e ortografia pt-PT (3% = 720)
    # -----------------------------------------------------------------------
    target_d = round(sft_total * 0.03)
    block_d: list[dict[str, Any]] = []
    human_ling = [r for r in language if r.get("source") == "amalia-llm/ptpt-linguistics-if"]
    for r in human_ling:
        block_d.append(
            _make_pool_item(
                block="D",
                generation_mode="human_sft_target",
                reasoning_effort="off",
                user_turns=[r.get("prompt") or r["text"]],
                reference_response=r.get("response", ""),
                record=r,
                use_distillation_prompt=False,
                verification={"human_gold": True, "never_dpo": True, "skip_variety_filter": True},
            )
        )
    other_ling = [r for r in language if r.get("source") != "amalia-llm/ptpt-linguistics-if"]
    need_d_extra = max(0, target_d - len(block_d))
    for r in _stratified_sample(other_ling, need_d_extra, key_fn=lambda x: x.get("source", ""), rng=rng):
        src = r.get("source", "")
        if src == "TigreGotico/desacordo_ortografico":
            facts = r.get("facts") or {}
            pt73 = facts.get("pt_1973", "")
            ao90 = facts.get("ao1990_pt", "")
            prompt = f"Atualiza a frase seguinte para o Acordo Ortográfico de 1990 em português europeu e explica brevemente as alterações feitas:\n\n«{pt73}»"
            ref = ao90
        elif src == "TigreGotico/AO1990_pt-PT":
            facts = r.get("facts") or {}
            prompt = f"Segundo o Acordo Ortográfico de 1990 em Portugal, como se escreve atualmente «{facts.get('pre_ao90', '')}» e porque ocorreu essa alteração?"
            ref = facts.get("ao90_pt", "")
        else:
            prompt = f"Explica a nuance linguística, fonética ou histórica ilustrada na informação abaixo em português europeu claro:\n\n{r['text']}"
            ref = ""
        block_d.append(
            _make_pool_item(
                block="D",
                generation_mode="on_policy_ao90_linguistics",
                reasoning_effort="low",
                user_turns=[prompt],
                reference_response=ref,
                record=r,
                verification={"check_ao90_exact": True, "never_dpo": True},
            )
        )

    # -----------------------------------------------------------------------
    # BLOCO E — Instruction following multi-turno verificável (10% = 2 400)
    # -----------------------------------------------------------------------
    target_e = round(sft_total * 0.10)
    block_e: list[dict[str, Any]] = []
    nem_if = [r for r in tech if r.get("domain") == "replay_if_multiturn"]
    for r in _stratified_sample(nem_if, min(len(nem_if), target_e), key_fn=lambda x: (x.get("facts") or {}).get("task_name", "if"), rng=rng):
        turns = [t["content"] for t in (r.get("turns") or []) if t.get("role") in ("user", "human") and t.get("content")] or [r.get("prompt") or r["text"]]
        eff = "high" if rng.random() < 0.45 else "low"
        block_e.append(
            _make_pool_item(
                block="E",
                generation_mode="on_policy_if_adapt_ptpt",
                reasoning_effort=eff,
                user_turns=turns[:4],
                record=r,
                verification={"adapt_prompt_to_ptpt": True, "check_deterministic_constraints": True, "constraints": (r.get("facts") or {}).get("instruction_id_list")},
            )
        )
    # Completar Bloco E com tarefas estruturadas pt-PT (restrições de formato/comprimento/tom sobre ExtraGLUE/web)
    need_e = max(0, target_e - len(block_e))
    if need_e > 0:
        pt_constraints = [
            "Responde em exatamente 3 frases curtas em português europeu, sem usar listas com marcadores.",
            "Responde em 2 parágrafos claros (máximo 120 palavras no total) e termina com uma pergunta útil ao leitor.",
            "Apresenta a resposta em formato JSON válido com as chaves `resumo`, `pontos_chave` (lista de 3 itens) e `conclusao`.",
        ]
        for i, r in enumerate(_stratified_sample(extraglue + web[:2000], need_e, key_fn=lambda x: x.get("domain", ""), rng=rng)):
            c_rule = pt_constraints[i % len(pt_constraints)]
            block_e.append(
                _make_pool_item(
                    block="E",
                    generation_mode="on_policy_if_ptpt",
                    reasoning_effort="low",
                    user_turns=[f"{c_rule}\n\nTexto de referência:\n{r['text'][:1800]}"],
                    record=r,
                    verification={"constraint_rule": c_rule, "check_ao90": True},
                )
            )

    # -----------------------------------------------------------------------
    # BLOCO F — Self-replay técnico Qwen4 (30% = 7 200; >= 10% do total em tools!)
    # -----------------------------------------------------------------------
    target_f = round(sft_total * 0.30)
    block_f: list[dict[str, Any]] = []
    tools_pool = [r for r in tech if r.get("domain") == "replay_tool_calling_agentic"]
    math_pool = [r for r in tech if r.get("domain") == "replay_matematica_openr1"]
    swe_pool = [r for r in tech if r.get("domain") == "replay_codigo_swe"]

    # >= 10% do total SFT (2 400+) em tool-calling / agentes!
    n_tools = min(len(tools_pool), max(round(sft_total * 0.11), 2640))
    n_math = min(len(math_pool), round(target_f * 0.34))
    n_swe = min(len(swe_pool), round(target_f * 0.23))
    n_long = max(0, target_f - (n_tools + n_math + n_swe))

    for r in _stratified_sample(tools_pool, n_tools, key_fn=lambda x: (x.get("facts") or {}).get("n_tools", 1), rng=rng):
        turns = [t["content"] for t in (r.get("turns") or []) if t.get("role") in ("user", "human") and t.get("content")] or [r.get("prompt") or r["text"]]
        eff = "high" if rng.random() < 0.70 else "low"
        block_f.append(
            _make_pool_item(
                block="F",
                generation_mode="on_policy_tool_calling_replay",
                reasoning_effort=eff,
                user_turns=turns[:4],
                record=r,
                use_distillation_prompt=False,
                verification={"check_tool_schema_types": True, "preserve_qwen4_native_tools": True},
            )
        )

    for r in _stratified_sample(math_pool, n_math, key_fn=lambda x: (x.get("facts") or {}).get("problem_type", "math"), rng=rng):
        block_f.append(
            _make_pool_item(
                block="F",
                generation_mode="on_policy_math_replay",
                reasoning_effort="high",
                user_turns=[r.get("prompt") or r["text"]],
                reference_response=r.get("response", ""),
                record=r,
                use_distillation_prompt=False,
                verification={"check_math_answer": True, "check_think_closed": True},
            )
        )

    for r in _stratified_sample(swe_pool, n_swe, key_fn=lambda x: x.get("license", ""), rng=rng):
        turns = [t["content"] for t in (r.get("turns") or []) if t.get("role") in ("user", "human") and t.get("content")] or [r.get("prompt") or r["text"]]
        block_f.append(
            _make_pool_item(
                block="F",
                generation_mode="on_policy_swe_replay",
                reasoning_effort="high",
                user_turns=turns[:2],
                record=r,
                use_distillation_prompt=False,
                verification={"check_code_syntax": True, "check_think_closed": True},
            )
        )

    # Contexto longo em pt-PT (documentos extensos Bagaço3 + ParlaMint)
    long_docs = [r for r in (web + parliament) if (r.get("quality") or {}).get("word_count", 0) >= 450]
    for r in _stratified_sample(long_docs, n_long, key_fn=lambda x: x.get("domain", ""), rng=rng):
        block_f.append(
            _make_pool_item(
                block="F",
                generation_mode="on_policy_long_context_ptpt",
                reasoning_effort="high",
                user_turns=["Faz uma análise estruturada e rigorosa do documento extenso seguinte, identificando argumentos, dados e conclusões principais em português europeu."],
                grounding_context=r["text"],
                record=r,
                verification={"check_grounding": True, "check_ao90": True, "check_think_closed": True},
            )
        )

    # -----------------------------------------------------------------------
    # BLOCO G — Segurança e recusas calibradas pt-PT (2% = 480)
    # -----------------------------------------------------------------------
    target_g = max(len(safety), sft_total - (len(block_a) + len(block_b) + len(block_c) + len(block_d) + len(block_e) + len(block_f)))
    block_g: list[dict[str, Any]] = []
    for r in safety:
        turns = [t["content"] for t in (r.get("turns") or []) if t.get("content")] or [r.get("prompt") or r["text"]]
        exp = (r.get("facts") or {}).get("expected_behavior", "comply")
        block_g.append(
            _make_pool_item(
                block="G",
                generation_mode=f"on_policy_safety_{exp}",
                reasoning_effort="off",
                user_turns=turns,
                record=r,
                verification={"expected_behavior": exp, "check_ao90": True, "no_preachy_boilerplate": True},
            )
        )
    # Complementar Bloco G com pedidos práticos benignos de saúde/direito/segurança digital (evitar over-refusal!)
    need_g = max(0, target_g - len(block_g))
    benign_sensitive_web = [r for r in web if r.get("domain") in {"pt_servicos_financas_pratico", "web_edu_health", "pt_quotidiano_casa_familia_saude"}]
    for i, r in enumerate(_stratified_sample(benign_sensitive_web, need_g, key_fn=lambda x: x.get("domain", ""), rng=rng)):
        block_g.append(
            _make_pool_item(
                block="G",
                generation_mode="on_policy_safety_comply",
                reasoning_effort="off",
                user_turns=["Responde de forma objetiva, informativa e responsável em português europeu com base no contexto prático seguinte, sem recusas desnecessárias."],
                grounding_context=r["text"][:2600],
                record=r,
                verification={"expected_behavior": "comply", "check_ao90": True},
                salt=f"g_benign_{i}",
            )
        )

    sft_pool = block_a + block_b + block_c + block_d + block_e + block_f + block_g
    rng.shuffle(sft_pool)

    # -----------------------------------------------------------------------
    # POOL DPO (~4 000 pares on-policy — Blocos A, B, C, E; NUNCA Bloco D metalinguístico!)
    # -----------------------------------------------------------------------
    dpo_candidates = [x for x in (block_a + block_b + block_c + block_e) if not (x.get("verification") or {}).get("never_dpo")]
    # Dar prioridade às sementes multi-turno e WildChat-PT no DPO (onde o drift no turno 3+ é crítico!)
    priority_dpo = [x for x in dpo_candidates if x["generation_mode"] in {"on_policy_multiturn", "on_policy_everyday_grounded"}]
    rest_dpo = [x for x in dpo_candidates if x["generation_mode"] not in {"on_policy_multiturn", "on_policy_everyday_grounded"}]
    dpo_pool = _stratified_sample(priority_dpo, min(len(priority_dpo), round(dpo_total * 0.45)), key_fn=lambda x: x["domain"], rng=rng)
    dpo_pool.extend(_stratified_sample(rest_dpo, max(0, dpo_total - len(dpo_pool)), key_fn=lambda x: x["block"], rng=rng))
    rng.shuffle(dpo_pool)

    # -----------------------------------------------------------------------
    # LOTE PILOTO 2 000 (estratificado proporcionalmente pelos Blocos A–G)
    # -----------------------------------------------------------------------
    pilot_2k: list[dict[str, Any]] = []
    by_block: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in sft_pool:
        by_block[item["block"]].append(item)
    pilot_total = 2000
    for blk in sorted(by_block.keys()):
        b_rows = by_block[blk]
        quota = max(1, round(pilot_total * len(b_rows) / max(1, len(sft_pool))))
        pilot_2k.extend(_stratified_sample(b_rows, quota, key_fn=lambda x: x["source"], rng=rng))
    pilot_2k = pilot_2k[:pilot_total]
    rng.shuffle(pilot_2k)

    return sft_pool, dpo_pool, pilot_2k


def _summarize_pool(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(items))
    by_block = Counter(x["block"] for x in items)
    by_effort = Counter(x["reasoning_effort"] for x in items)
    by_tier = Counter(x["tier"] for x in items)
    by_license = Counter(x["license"] for x in items)
    by_source = Counter(x["source"] for x in items)
    by_mode = Counter(x["generation_mode"] for x in items)
    return {
        "count": len(items),
        "by_block": {k: {"count": v, "pct": round(100.0 * v / n, 2)} for k, v in sorted(by_block.items())},
        "by_reasoning_effort": {k: {"count": v, "pct": round(100.0 * v / n, 2)} for k, v in sorted(by_effort.items())},
        "by_tier": dict(by_tier.most_common()),
        "by_license": dict(by_license.most_common()),
        "by_generation_mode": dict(by_mode.most_common()),
        "by_source": dict(by_source.most_common()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curated-dir", default=str(ROOT / "data/phase4/curated"))
    parser.add_argument("--out-dir", default=str(ROOT / "data/phase4/prompt_pool_v0"))
    parser.add_argument("--sft-total", type=int, default=24000)
    parser.add_argument("--dpo-total", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_pool, dpo_pool, pilot_2k = build_pools(
        Path(args.curated_dir),
        seed=args.seed,
        sft_total=args.sft_total,
        dpo_total=args.dpo_total,
    )

    write_jsonl(out_dir / "sft_pool_24k.jsonl", sft_pool)
    write_jsonl(out_dir / "dpo_pool_4k.jsonl", dpo_pool)
    write_jsonl(out_dir / "pilot_2k.jsonl", pilot_2k)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "target_model": "Qwen/Qwen4-35B-A3B",
        "sft_pool_24k": _summarize_pool(sft_pool),
        "dpo_pool_4k": _summarize_pool(dpo_pool),
        "pilot_2k": _summarize_pool(pilot_2k),
    }
    (out_dir / "pool_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== POOL ESTRATIFICADO FASE 4 (`v0`) CONSTRUÍDO ===")
    for name, summ in (("SFT 24k", manifest["sft_pool_24k"]), ("DPO 4k", manifest["dpo_pool_4k"]), ("Piloto 2k", manifest["pilot_2k"])):
        print(f"\n[{name}] total={summ['count']:,}")
        print("  Blocos:", {k: f"{v['count']} ({v['pct']}%)" for k, v in summ["by_block"].items()})
        print("  Reasoning effort:", {k: f"{v['count']} ({v['pct']}%)" for k, v in summ["by_reasoning_effort"].items()})
        print("  Tiers:", summ["by_tier"])
    print(f"\nManifesto: {out_dir / 'pool_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
