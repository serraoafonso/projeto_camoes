#!/usr/bin/env python3
"""Recolhedor Hugging Face de alta velocidade (Parquet/JSONL direto) — Fase 4 (`CAMÕES-35B`).

Descarrega diretamente os ficheiros Parquet/JSONL do Hugging Face Hub (via `huggingface_hub` +
`pyarrow`, sem limites 429 do `datasets-server`) e aplica filtros rigorosos de licença linha a
linha, variedade pt-PT, ortografia AO90, remoção de PII e deduplicação.

Fontes recolhidas (todas registadas em `configs/data/phase4_35b_sources.yaml`, apenas tiers A/B):
- Língua & AO90 (Tier A): `amalia-llm/ptpt-linguistics-if`, `TigreGotico/AO1990_pt-PT`,
  `TigreGotico/desacordo_ortografico`, `TigreGotico/bifonia-pt-homographs`,
  `TigreGotico/barranquenho-ipa-dict-synthetic`, `TigreGotico/archaisms_pt`
- Cultura & Narrativa pt-PT (Tier A/B): `amalia-llm/PT-Culture_Data`, `amalia-llm/SAUDADE-SFT`,
  `benjleite/FairytaleQA-translated-ptPT`, `PORTULAN/extraglue`
- Direito & Parlamento PT (Tier A/B): `rufimelo/PortugueseLegalSentences-v3`, `stjiris/IRIS_sts`,
  `luist18/portuguese-parliament-interventions`, `brunuu/Democria_IA_Dataset_Parlamento`,
  `endomorphosis/ipfs_portugal_municipal_laws`
- Grounding Web/PDF Educativo pt-PT (Tier B, estrito `odc-by-1.0`, 0% FineWiki):
  `duarteocarmo/bagaco3-shuffle`
- Pedidos Autênticos pt-PT (Tier B, só prompts + limpeza PII):
  `allenai/WildChat-1M` (país=Portugal), `marquesafonso/qa-ptpt`

Uso:
    python3 scripts/collect_phase4_language_culture_hf.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camoes.data.phase4_collector import (  # noqa: E402
    clean_text,
    deduplicate_records,
    detect_and_scrub_pii,
    looks_portuguese,
    make_record,
    summarize_records,
    write_jsonl,
)

USER_AGENT = "ProjetoCamoes/1.0 (https://github.com/projeto-camoes; open-source pt-PT research)"


def _download(repo_id: str, filename: str, cache_dir: Path) -> Path:
    local = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        cache_dir=str(cache_dir),
    )
    return Path(local)


def _list_repo_files(api: HfApi, repo_id: str) -> list[str]:
    return sorted(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))


def _iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def _iter_parquet(path: Path, columns: list[str] | None = None, batch_size: int = 4096):
    pf = pq.ParquetFile(path)
    avail = set(pf.schema_arrow.names)
    use_cols = [c for c in columns if c in avail] if columns else None
    for batch in pf.iter_batches(batch_size=batch_size, columns=use_cols):
        yield from batch.to_pylist()


# ---------------------------------------------------------------------------
# 1. Língua Portuguesa Europeia, Linguística Humana & Ortografia AO90 (Tier A)
# ---------------------------------------------------------------------------


def collect_linguistics_and_ao90(api: HfApi, cache_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    print("\n=== 1. LÍNGUA PORTUGUESA, LINGUÍSTICA HUMANA & ORTOGRAFIA AO90 (Tier A) ===")

    # 1a. amalia-llm/ptpt-linguistics-if (Apache-2.0 confirmada 2026-12-14 — gold humano, SEM filtros automáticos!)
    try:
        p = _download("amalia-llm/ptpt-linguistics-if", "train.jsonl", cache_dir)
        added = 0
        for idx, row in enumerate(_iter_jsonl(p)):
            msgs = row.get("messages") or []
            user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
            asst = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
            if not user or not asst:
                continue
            dom = clean_text(row.get("domain") or "geral")
            rec = make_record(
                pillar="portuguese_language_ao90",
                role="sft_target",
                domain="lingua_linguistica_humana",
                title=f"Linguística pt-PT ({dom})",
                text=f"Pergunta: {user}\n\nResposta: {asst}",
                prompt=user,
                response=asst,
                turns=[{"role": "user", "content": clean_text(user)}, {"role": "assistant", "content": clean_text(asst)}],
                facts={"linguistic_domain": dom, "human_authored": True},
                source="amalia-llm/ptpt-linguistics-if",
                license_id="apache-2.0",
                tier="A",
                url="https://huggingface.co/datasets/amalia-llm/ptpt-linguistics-if",
                meta_linguistic=True,
                id_seed=f"lingif:{idx}",
            )
            records.append(rec.to_dict())
            added += 1
        print(f"  [OK] amalia-llm/ptpt-linguistics-if: {added} pares humanos gold preservados a 100%")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] ptpt-linguistics-if: {exc}")

    # 1b. TigreGotico/AO1990_pt-PT (4.755 palavras AO90 pt-PT)
    try:
        files = _list_repo_files(api, "TigreGotico/AO1990_pt-PT")
        data_files = [f for f in files if f.endswith((".parquet", ".jsonl", ".csv", ".tsv"))]
        added = 0
        for df in data_files:
            p = _download("TigreGotico/AO1990_pt-PT", df, cache_dir)
            rows = list(_iter_parquet(p)) if df.endswith(".parquet") else list(_iter_jsonl(p)) if df.endswith(".jsonl") else []
            for idx, row in enumerate(rows):
                keys = list(row.keys())
                old_w = clean_text(row.get("pre_ao1990") or row.get("pt_1973") or row.get("before") or row.get("old") or (row[keys[0]] if len(keys) >= 2 else ""))
                new_w = clean_text(row.get("ao1990") or row.get("ao1990_pt") or row.get("after") or row.get("new") or (row[keys[1]] if len(keys) >= 2 else ""))
                if not old_w or not new_w:
                    continue
                text = f"Ortografia AO90 em português europeu: a grafia anterior «{old_w}» passou a escrever-se «{new_w}»."
                rec = make_record(
                    pillar="portuguese_language_ao90",
                    role="facts",
                    domain="lingua_ortografia_ao90",
                    title=f"AO90: {old_w} → {new_w}",
                    text=text,
                    facts={"pre_ao90": old_w, "ao90_pt": new_w, **{k: str(v) for k, v in row.items() if v is not None}},
                    source="TigreGotico/AO1990_pt-PT",
                    license_id="apache-2.0",
                    tier="A",
                    url="https://huggingface.co/datasets/TigreGotico/AO1990_pt-PT",
                    meta_linguistic=True,
                    id_seed=f"ao90pt:{idx}:{old_w}:{new_w}",
                )
                records.append(rec.to_dict())
                added += 1
        print(f"  [OK] TigreGotico/AO1990_pt-PT: {added} regras/palavras AO90 pt-PT")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] AO1990_pt-PT: {exc}")

    # 1c. TigreGotico/desacordo_ortografico (24.194 frases paralelas em 5 normas)
    try:
        p = _download("TigreGotico/desacordo_ortografico", "parallel.jsonl", cache_dir)
        rows = list(_iter_jsonl(p))
        rng = random.Random(20261217)
        rng.shuffle(rows)
        added = 0
        for idx, row in enumerate(rows):
            ao_pt = clean_text(row.get("ao1990_pt", ""))
            pt73 = clean_text(row.get("pt_1973", ""))
            ao_br = clean_text(row.get("ao1990_br", ""))
            feats = row.get("features") or []
            if not ao_pt or not pt73:
                continue
            # Guardar frases onde existe diferença real PT-1973 vs AO90-PT ou AO90-PT vs AO90-BR
            if ao_pt == pt73 and ao_pt == ao_br:
                continue
            text = (
                f"Frase em português europeu (AO90): {ao_pt}\n"
                f"Grafia anterior (pré-AO90): {pt73}"
                + (f"\nVariante brasileira (AO90): {ao_br}" if ao_br and ao_br != ao_pt else "")
            )
            rec = make_record(
                pillar="portuguese_language_ao90",
                role="linguistic_pair",
                domain="lingua_ortografia_ao90",
                title="Contraste ortográfico pt-PT (AO90 vs pré-AO90 / pt-BR)",
                text=text,
                facts={"ao1990_pt": ao_pt, "pt_1973": pt73, "ao1990_br": ao_br, "features": feats},
                source="TigreGotico/desacordo_ortografico",
                license_id="apache-2.0",
                tier="A",
                url="https://huggingface.co/datasets/TigreGotico/desacordo_ortografico",
                meta_linguistic=True,
                id_seed=f"desacordo:{idx}:{ao_pt[:80]}",
            )
            records.append(rec.to_dict())
            added += 1
            if added >= 10000:
                break
        print(f"  [OK] TigreGotico/desacordo_ortografico: {added} pares paralelos de ortografia pt-PT")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] desacordo_ortografico: {exc}")

    # 1d. TigreGotico/bifonia-pt-homographs (estratificado por homógrafo para máxima diversidade)
    try:
        files = _list_repo_files(api, "TigreGotico/bifonia-pt-homographs")
        train_files = [f for f in files if ("train" in f.lower() or f.endswith(".parquet") or f.endswith(".jsonl")) and "test" not in f.lower() and not f.endswith(".md")]
        by_word: dict[str, int] = Counter()
        added = 0
        for tf in train_files[:4]:
            p = _download("TigreGotico/bifonia-pt-homographs", tf, cache_dir)
            it = _iter_parquet(p) if tf.endswith(".parquet") else _iter_jsonl(p) if tf.endswith(".jsonl") else []
            for idx, row in enumerate(it):
                sent = clean_text(row.get("sentence") or row.get("text") or "")
                word = clean_text(row.get("word") or row.get("homograph") or row.get("lemma") or "")
                ipa = clean_text(row.get("ipa") or row.get("pronunciation") or "")
                pos = clean_text(row.get("pos") or row.get("label") or "")
                if not sent or len(sent.split()) < 6:
                    continue
                if word and by_word[word.lower()] >= 40:
                    continue
                desc = f"Frase pt-PT (homógrafo «{word}»" + (f", {pos}" if pos else "") + (f", IPA /{ipa}/" if ipa else "") + f"): {sent}"
                rec = make_record(
                    pillar="portuguese_language_ao90",
                    role="facts",
                    domain="lingua_homografos_lexico",
                    title=f"Homógrafo pt-PT: {word}" if word else "Homógrafo pt-PT",
                    text=desc,
                    facts={"sentence": sent, "word": word, "ipa": ipa, "pos": pos},
                    source="TigreGotico/bifonia-pt-homographs",
                    license_id="apache-2.0",
                    tier="A",
                    url="https://huggingface.co/datasets/TigreGotico/bifonia-pt-homographs",
                    meta_linguistic=True,
                    id_seed=f"bifonia:{tf}:{idx}",
                )
                records.append(rec.to_dict())
                if word:
                    by_word[word.lower()] += 1
                added += 1
                if added >= 6000:
                    break
            if added >= 6000:
                break
        print(f"  [OK] TigreGotico/bifonia-pt-homographs: {added} frases estratificadas ({len(by_word)} homógrafos distintos)")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] bifonia-pt-homographs: {exc}")

    # 1e. TigreGotico/barranquenho-ipa-dict-synthetic & archaisms_pt
    for repo_id, lic, dom, cap in (
        ("TigreGotico/barranquenho-ipa-dict-synthetic", "cc-by-4.0", "lingua_diversidade_portugal", 1900),
        ("TigreGotico/archaisms_pt", "apache-2.0", "lingua_historia_etimologia", 1500),
    ):
        try:
            files = _list_repo_files(api, repo_id)
            data_files = [f for f in files if f.endswith((".parquet", ".jsonl"))]
            added = 0
            for df in data_files:
                p = _download(repo_id, df, cache_dir)
                rows = list(_iter_parquet(p)) if df.endswith(".parquet") else list(_iter_jsonl(p))
                for idx, row in enumerate(rows[:cap]):
                    kvs = [(k, clean_text(str(v))) for k, v in row.items() if v is not None and clean_text(str(v))]
                    if not kvs:
                        continue
                    summary = " | ".join(f"{k}: {v}" for k, v in kvs[:5])
                    prefix = "Vocabulário barranquenho (Barrancos, Portugal)" if "barranquenho" in repo_id else "Arcaísmo / ortografia pré-1911 da língua portuguesa"
                    rec = make_record(
                        pillar="portuguese_language_ao90",
                        role="facts",
                        domain=dom,
                        title=f"{prefix}: {kvs[0][1][:60]}",
                        text=f"{prefix} — {summary}.",
                        facts=dict(kvs),
                        source=repo_id,
                        license_id=lic,
                        tier="A",
                        url=f"https://huggingface.co/datasets/{repo_id}",
                        meta_linguistic=True,
                        id_seed=f"{repo_id}:{idx}",
                    )
                    records.append(rec.to_dict())
                    added += 1
                    if added >= cap:
                        break
            print(f"  [OK] {repo_id}: {added} entradas linguísticas")
        except Exception as exc:  # noqa: BLE001
            print(f"  [ERR] {repo_id}: {exc}")

    return records


# ---------------------------------------------------------------------------
# 2. Cultura Portuguesa, Factos Temporais e Compreensão Narrativa
# ---------------------------------------------------------------------------


def collect_culture_and_narrative(api: HfApi, cache_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    print("\n=== 2. CULTURA PORTUGUESA, FACTOS TEMPORAIS & NARRATIVA PT-PT ===")

    # 2a. amalia-llm/PT-Culture_Data (estratificado nos 10 domínios + Provérbios + MultiTurn)
    try:
        files = _list_repo_files(api, "amalia-llm/PT-Culture_Data")
        parquets = [f for f in files if f.endswith(".parquet")]
        rng = random.Random(20261217)
        per_bucket: dict[str, int] = Counter()
        added = 0
        # Priorizar v2, v1 e multiturn
        for pf_name in parquets:
            if added >= 20000:
                break
            p = _download("amalia-llm/PT-Culture_Data", pf_name, cache_dir)
            rows = list(_iter_parquet(p))
            rng.shuffle(rows)
            for idx, row in enumerate(rows):
                if added >= 20000:
                    break
                msgs = row.get("messages") or row.get("conversations") or []
                if not isinstance(msgs, list) or not msgs:
                    continue
                user_turns = [clean_text(m.get("content", "")) for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
                asst_turns = [clean_text(m.get("content", "")) for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
                if not user_turns or not asst_turns:
                    continue
                dom_raw = clean_text(str(row.get("domain") or row.get("category") or pf_name.split("/")[0]))
                if per_bucket[dom_raw] >= 2200:
                    continue
                prompt = user_turns[0]
                asst_full = "\n".join(asst_turns)
                if len(prompt.split()) < 4 or len(asst_full.split()) < 15:
                    continue
                rec = make_record(
                    pillar="portugal_culture_heritage",
                    role="prompts",
                    domain=f"cultura_pt_{re.sub(r'[^a-z0-9]+', '_', dom_raw.lower()).strip('_')[:28] or 'geral'}",
                    title=prompt[:100],
                    text=f"Pedido: {prompt}\n\nReferência factual: {asst_full}",
                    prompt=prompt,
                    response=asst_full,
                    turns=[{"role": m.get("role", ""), "content": clean_text(m.get("content", ""))} for m in msgs if isinstance(m, dict)],
                    facts={"pt_culture_domain": dom_raw, "file": pf_name, "note": "Usar como prompts/factos; regenerar respostas on-policy (lição v1.2b)"},
                    source="amalia-llm/PT-Culture_Data",
                    license_id="apache-2.0",
                    tier="A",
                    url="https://huggingface.co/datasets/amalia-llm/PT-Culture_Data",
                    id_seed=f"ptcult:{pf_name}:{idx}:{prompt[:80]}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                per_bucket[dom_raw] += 1
                added += 1
        print(f"  [OK] amalia-llm/PT-Culture_Data: {added} registos limpos (0 pt-BR, 0 pré-AO90) em {len(per_bucket)} domínios")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] PT-Culture_Data: {exc}")

    # 2b. amalia-llm/SAUDADE-SFT (factos temporais verificáveis — filtrar respostas telegráficas e repetições!)
    try:
        files = _list_repo_files(api, "amalia-llm/SAUDADE-SFT")
        parquets = [f for f in files if f.endswith(".parquet") and "ready_to_train" in f]
        if not parquets:
            parquets = [f for f in files if f.endswith(".parquet")]
        rng = random.Random(20261217)
        added = 0
        for pf_name in parquets[:3]:
            if added >= 10000:
                break
            p = _download("amalia-llm/SAUDADE-SFT", pf_name, cache_dir)
            rows = list(_iter_parquet(p))
            rng.shuffle(rows)
            for idx, row in enumerate(rows):
                if added >= 10000:
                    break
                msgs = row.get("messages") or []
                if not isinstance(msgs, list) or len(msgs) < 2:
                    continue
                u_turns = [clean_text(m.get("content", "")) for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
                a_turns = [clean_text(m.get("content", "")) for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
                if not u_turns or not a_turns:
                    continue
                # Rejeitar conversas com perguntas repetidas ou respostas telegráficas (<12 palavras na 1ª resposta)
                if len(set(u.lower() for u in u_turns)) < len(u_turns):
                    continue
                if len(a_turns[0].split()) < 12:
                    continue
                combined = "\n".join(f"U: {u}\nA: {a}" for u, a in zip(u_turns[:3], a_turns[:3]))
                rec = make_record(
                    pillar="portugal_culture_heritage",
                    role="facts",
                    domain="historia_factos_temporais",
                    title=u_turns[0][:100],
                    text=combined,
                    prompt=u_turns[0],
                    response=a_turns[0],
                    facts={"note": "Factos temporais SAUDADE-SFT (Tier B); descontaminar por entidade contra saudade-pt"},
                    source="amalia-llm/SAUDADE-SFT",
                    license_id="apache-2.0",
                    tier="B",
                    url="https://huggingface.co/datasets/amalia-llm/SAUDADE-SFT",
                    id_seed=f"saudade:{pf_name}:{idx}:{u_turns[0][:60]}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                added += 1
        print(f"  [OK] amalia-llm/SAUDADE-SFT: {added} factos temporais limpos (sem respostas telegráficas nem repetições)")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] SAUDADE-SFT: {exc}")

    # 2c. benjleite/FairytaleQA-translated-ptPT (compreensão narrativa pt-PT, Apache-2.0)
    try:
        files = _list_repo_files(api, "benjleite/FairytaleQA-translated-ptPT")
        parquets = [f for f in files if f.endswith((".parquet", ".csv")) and "test" not in f.lower()]
        added = 0
        for pf_name in parquets:
            p = _download("benjleite/FairytaleQA-translated-ptPT", pf_name, cache_dir)
            if not pf_name.endswith(".parquet"):
                continue
            for idx, row in enumerate(_iter_parquet(p)):
                story = clean_text(row.get("story_section") or "")
                q = clean_text(row.get("question") or "")
                a = clean_text(row.get("answer1") or row.get("answer") or "")
                sname = clean_text(row.get("story_name") or "Conto")
                if not story or not q or not a:
                    continue
                text = f"Excerto ({sname}): {story}\n\nPergunta: {q}\nResposta de referência: {a}"
                rec = make_record(
                    pillar="portugal_culture_heritage",
                    role="prompts",
                    domain="narrativa_compreensao",
                    title=f"{sname}: {q[:70]}",
                    text=text,
                    prompt=q,
                    response=a,
                    facts={"story_name": sname, "attribute": clean_text(str(row.get("attribute") or ""))},
                    source="benjleite/FairytaleQA-translated-ptPT",
                    license_id="apache-2.0",
                    tier="A",
                    url="https://huggingface.co/datasets/benjleite/FairytaleQA-translated-ptPT",
                    id_seed=f"fairytale:{pf_name}:{idx}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                added += 1
        print(f"  [OK] benjleite/FairytaleQA-translated-ptPT: {added} itens narrativos limpos")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] FairytaleQA: {exc}")

    # 2d. PORTULAN/extraglue (configs *_pt-PT train, MIT)
    try:
        files = _list_repo_files(api, "PORTULAN/extraglue")
        ptpt_train = [f for f in files if f.endswith(".parquet") and "pt-PT" in f and "train" in f]
        added = 0
        for pf_name in ptpt_train:
            p = _download("PORTULAN/extraglue", pf_name, cache_dir)
            for idx, row in enumerate(_iter_parquet(p)):
                if "passage" in row and "question" in row:
                    passage = clean_text(row["passage"])
                    question = clean_text(row["question"])
                    txt = f"Passagem: {passage}\nPergunta: {question}"
                    prompt = question
                elif "premise" in row and "hypothesis" in row:
                    txt = f"Premissa: {clean_text(row['premise'])}\nHipótese: {clean_text(row['hypothesis'])}"
                    prompt = clean_text(row["hypothesis"])
                elif "sentence1" in row and "sentence2" in row:
                    txt = f"Frase 1: {clean_text(row['sentence1'])}\nFrase 2: {clean_text(row['sentence2'])}"
                    prompt = ""
                else:
                    continue
                if len(txt.split()) < 18:
                    continue
                rec = make_record(
                    pillar="portugal_culture_heritage",
                    role="grounding",
                    domain="compreensao_raciocinio_ptpt",
                    title=f"ExtraGLUE pt-PT ({pf_name.split('/')[0]})",
                    text=txt,
                    prompt=prompt,
                    facts={"subset": pf_name.split("/")[0], "label": str(row.get("label", ""))},
                    source="PORTULAN/extraglue",
                    license_id="mit",
                    tier="A",
                    url="https://huggingface.co/datasets/PORTULAN/extraglue",
                    id_seed=f"extraglue:{pf_name}:{idx}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                added += 1
                if added >= 8000:
                    break
            if added >= 8000:
                break
        print(f"  [OK] PORTULAN/extraglue (pt-PT): {added} passagens/pares limpos")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] PORTULAN/extraglue: {exc}")

    return records


# ---------------------------------------------------------------------------
# 3. Direito, Jurisprudência, Regulamentos Municipais & Parlamento Português
# ---------------------------------------------------------------------------


def collect_law_and_parliament(api: HfApi, cache_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    print("\n=== 3. DIREITO PORTUGUÊS, REGULAMENTOS MUNICIPAIS & PARLAMENTO ===")

    # 3a. rufimelo/PortugueseLegalSentences-v3 (Apache-2.0, STJ)
    try:
        files = _list_repo_files(api, "rufimelo/PortugueseLegalSentences-v3")
        parquets = [f for f in files if f.endswith(".parquet") and "train" in f]
        if not parquets:
            parquets = [f for f in files if f.endswith(".parquet")]
        added = 0
        for pf_name in parquets[:2]:
            p = _download("rufimelo/PortugueseLegalSentences-v3", pf_name, cache_dir)
            for idx, row in enumerate(_iter_parquet(p)):
                txt = clean_text(row.get("text") or row.get("sentence") or "")
                wc = len(txt.split())
                if wc < 35 or wc > 450:
                    continue
                rec = make_record(
                    pillar="portugal_institutions_law",
                    role="grounding",
                    domain="direito_jurisprudencia_stj",
                    title="Acórdão do Supremo Tribunal de Justiça (STJ)",
                    text=txt,
                    source="rufimelo/PortugueseLegalSentences-v3",
                    license_id="apache-2.0",
                    tier="A",
                    url="https://huggingface.co/datasets/rufimelo/PortugueseLegalSentences-v3",
                    id_seed=f"stjv3:{pf_name}:{idx}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                added += 1
                if added >= 10000:
                    break
            if added >= 10000:
                break
        print(f"  [OK] rufimelo/PortugueseLegalSentences-v3: {added} frases jurídicas AO90 limpas")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] PortugueseLegalSentences-v3: {exc}")

    # 3b. stjiris/IRIS_sts (MIT)
    try:
        files = _list_repo_files(api, "stjiris/IRIS_sts")
        parquets = [f for f in files if f.endswith(".parquet") and "train" in f]
        added = 0
        for pf_name in parquets:
            p = _download("stjiris/IRIS_sts", pf_name, cache_dir)
            for idx, row in enumerate(_iter_parquet(p)):
                s1 = clean_text(row.get("sentence1") or "")
                s2 = clean_text(row.get("sentence2") or "")
                if len(s1.split()) < 12 or len(s2.split()) < 12:
                    continue
                txt = f"{s1}\n{s2}"
                rec = make_record(
                    pillar="portugal_institutions_law",
                    role="grounding",
                    domain="direito_jurisprudencia_stj",
                    title="Par jurídico STJ (Projeto IRIS)",
                    text=txt,
                    source="stjiris/IRIS_sts",
                    license_id="mit",
                    tier="A",
                    url="https://huggingface.co/datasets/stjiris/IRIS_sts",
                    id_seed=f"iris:{pf_name}:{idx}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                added += 1
        print(f"  [OK] stjiris/IRIS_sts: {added} pares jurídicos AO90 limpos")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] IRIS_sts: {exc}")

    # 3c. luist18/portuguese-parliament-interventions (MIT)
    try:
        files = _list_repo_files(api, "luist18/portuguese-parliament-interventions")
        data_files = [f for f in files if f.endswith((".parquet", ".csv", ".jsonl"))]
        added = 0
        for df in data_files:
            if not df.endswith(".parquet"):
                continue
            p = _download("luist18/portuguese-parliament-interventions", df, cache_dir)
            for idx, row in enumerate(_iter_parquet(p)):
                txt = clean_text(row.get("text") or "")
                wc = len(txt.split())
                if wc < 60 or wc > 1200:
                    continue
                rec = make_record(
                    pillar="portugal_parliament_civic",
                    role="grounding",
                    domain="parlamento_debate",
                    title="Intervenção na Assembleia da República",
                    text=txt,
                    source="luist18/portuguese-parliament-interventions",
                    license_id="mit",
                    tier="A",
                    url="https://huggingface.co/datasets/luist18/portuguese-parliament-interventions",
                    id_seed=f"luist18:{idx}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                added += 1
        print(f"  [OK] luist18/portuguese-parliament-interventions: {added} discursos AO90 limpos")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] luist18/portuguese-parliament-interventions: {exc}")

    # 3d. brunuu/Democria_IA_Dataset_Parlamento (CDADC art. 7.º, Tier B — pós-2013 AO90)
    try:
        p = _download("brunuu/Democria_IA_Dataset_Parlamento", "data/intervencoes.parquet", cache_dir)
        added = 0
        for idx, row in enumerate(_iter_parquet(p)):
            date_s = str(row.get("data") or row.get("date") or "")
            if date_s and date_s[:4].isdigit() and int(date_s[:4]) < 2013:
                continue
            txt = clean_text(row.get("texto") or row.get("text") or "")
            wc = len(txt.split())
            if wc < 70 or wc > 900:
                continue
            orador = clean_text(str(row.get("orador") or row.get("deputado") or ""))
            partido = clean_text(str(row.get("partido") or ""))
            rec = make_record(
                pillar="portugal_parliament_civic",
                role="grounding",
                domain="parlamento_debate",
                title=f"Assembleia da República ({date_s[:10]})" + (f" — {orador}" if orador else ""),
                text=txt,
                facts={"date": date_s[:10], "speaker": orador, "party": partido},
                source="brunuu/Democria_IA_Dataset_Parlamento",
                license_id="other",
                tier="B",
                url="https://huggingface.co/datasets/brunuu/Democria_IA_Dataset_Parlamento",
                id_seed=f"democria:{idx}",
            )
            if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                continue
            records.append(rec.to_dict())
            added += 1
            if added >= 8000:
                break
        print(f"  [OK] brunuu/Democria_IA_Dataset_Parlamento: {added} discursos contemporâneos AO90 limpos")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] Democria_IA_Dataset_Parlamento: {exc}")

    # 3e. endomorphosis/ipfs_portugal_municipal_laws (DRE 2.ª série, 308 municípios, Tier B — pós-2013 AO90)
    try:
        files = _list_repo_files(api, "endomorphosis/ipfs_portugal_municipal_laws")
        parquets = [f for f in files if f.startswith("data/") and f.endswith(".parquet")]
        rng = random.Random(20261217)
        rng.shuffle(parquets)
        added = 0
        muni_seen: set[str] = set()
        # Amostrar por 60 municípios distintos de todo o país!
        for pf_name in parquets[:80]:
            if added >= 6000:
                break
            p = _download("endomorphosis/ipfs_portugal_municipal_laws", pf_name, cache_dir)
            muni_added = 0
            for idx, row in enumerate(_iter_parquet(p)):
                if muni_added >= 100 or added >= 6000:
                    break
                pub = str(row.get("publication_date") or row.get("date") or "")
                if pub and pub[:4].isdigit() and int(pub[:4]) < 2013:
                    continue
                txt = clean_text(row.get("text") or "")
                wc = len(txt.split())
                if wc < 60 or wc > 800:
                    continue
                muni = clean_text(str(row.get("jurisdiction_name") or ""))
                title = clean_text(str(row.get("title") or f"Regulamento Municipal ({muni})"))
                rec = make_record(
                    pillar="portugal_institutions_law",
                    role="grounding",
                    domain="direito_regulamentos_municipais",
                    title=f"{muni}: {title[:90]}" if muni else title[:100],
                    text=txt,
                    facts={"municipality": muni, "date": pub[:10], "act": str(row.get("regeling_work_id") or "")},
                    source="endomorphosis/ipfs_portugal_municipal_laws",
                    license_id="other",
                    tier="B",
                    url="https://huggingface.co/datasets/endomorphosis/ipfs_portugal_municipal_laws",
                    id_seed=f"munilaw:{pf_name}:{idx}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                if muni:
                    muni_seen.add(muni)
                muni_added += 1
                added += 1
        print(f"  [OK] endomorphosis/ipfs_portugal_municipal_laws: {added} regulamentos AO90 limpos de {len(muni_seen)} municípios")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] ipfs_portugal_municipal_laws: {exc}")

    # Nota: endomorphosis/ipfs_portugal_laws (OCR 2 colunas) e luist18 (lowercase sem artigos)
    # foram excluídos (Tier C) após auditoria manual de amostras (Regra 3).
    return records


# ---------------------------------------------------------------------------
# 4. Web & PDF Educativo pt-PT Limpo (Bagaço3-shuffle, estrito odc-by-1.0)
# ---------------------------------------------------------------------------


def collect_bagaco3_clean(api: HfApi, cache_dir: Path, target_docs: int = 15000) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    print("\n=== 4. BAGAÇO3-SHUFFLE (Web/PDF Educativo pt-PT — estrito odc-by-1.0, 0% FineWiki) ===")
    try:
        files = _list_repo_files(api, "duarteocarmo/bagaco3-shuffle")
        # Começar pelo validation + primeiros shards train (já estão baralhados globalmente!)
        shards = [f for f in files if f.endswith(".parquet") and ("validation" in f or "train" in f)]
        # Por ordem: validation primeiro (mais pequeno), depois train-00000, train-00001, ...
        shards.sort(key=lambda s: (0 if "validation" in s else 1, s))
        cat_counts: Counter[str] = Counter()
        per_cat_cap = max(1200, target_docs // 7)
        skipped_ccbysa = 0
        added = 0

        for shard in shards[:6]:
            if added >= target_docs:
                break
            print(f"  A ler shard {shard} ...")
            p = _download("duarteocarmo/bagaco3-shuffle", shard, cache_dir)
            for idx, row in enumerate(_iter_parquet(p, columns=["text", "source", "license", "ptpt_score", "educational_score", "category", "url", "date"])):
                if added >= target_docs:
                    break
                src = str(row.get("source") or "").lower()
                lic = str(row.get("license") or "").lower()
                # BLOQUEIO LEGAL ABSOLUTO: nunca aceitar finewiki ou CC-BY-SA
                if src == "finewiki" or "sa" in lic or lic != "odc-by-1.0":
                    skipped_ccbysa += 1
                    continue
                edu = int(row.get("educational_score") or 0)
                pt_score = float(row.get("ptpt_score") or 0.0)
                if edu < 3 or pt_score < 0.90:
                    continue
                cat = clean_text(str(row.get("category") or "Geral"))
                if cat_counts[cat] >= per_cat_cap:
                    continue
                txt = clean_text(row.get("text") or "")
                wc = len(txt.split())
                if wc < 80 or wc > 1200:
                    continue
                if not looks_portuguese(txt, min_words=20):
                    continue
                rec = make_record(
                    pillar="ptpt_web_grounding",
                    role="grounding",
                    domain=f"web_edu_{re.sub(r'[^a-z0-9]+', '_', cat.lower()).strip('_')[:24] or 'geral'}",
                    title=f"Documento educativo pt-PT ({cat}, edu={edu})",
                    text=txt,
                    facts={"bagaco_source": src, "category": cat, "educational_score": edu, "ptpt_score": round(pt_score, 4), "date": str(row.get("date") or "")[:10]},
                    source="duarteocarmo/bagaco3-shuffle",
                    license_id="odc-by",
                    tier="B",
                    url=str(row.get("url") or ""),
                    id_seed=f"bagaco3:{shard}:{idx}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                cat_counts[cat] += 1
                added += 1
        print(f"  [OK] Bagaço3-shuffle: {added} docs educativos pt-PT limpos (0 pt-BR, 0 pré-AO90; bloqueados non-odc-by/finewiki={skipped_ccbysa})")
        print("       Por categoria:", dict(cat_counts.most_common()))
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] bagaco3-shuffle: {exc}")
    return records


# ---------------------------------------------------------------------------
# 5. Pedidos Reais e Perguntas Autênticas pt-PT (WildChat Portugal + QA-PTPT)
# ---------------------------------------------------------------------------


def collect_authentic_prompts(api: HfApi, cache_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    print("\n=== 5. PEDIDOS AUTÊNTICOS PT-PT (WildChat-1M Portugal + QA-PTPT — só prompts + PII limpo) ===")

    # 5a. allenai/WildChat-1M via /filter SQL (só 619 conversas de Portugal -> 7 páginas rápidas!)
    try:
        added = 0
        pii_scrubbed = 0
        with httpx.Client(timeout=45.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
            offset = 0
            while offset < 700:
                r = client.get(
                    "https://datasets-server.huggingface.co/filter",
                    params={
                        "dataset": "allenai/WildChat-1M",
                        "config": "default",
                        "split": "train",
                        "where": "\"language\"='Portuguese' AND \"country\"='Portugal'",
                        "offset": offset,
                        "length": 100,
                    },
                )
                if r.status_code != 200:
                    break
                rows = r.json().get("rows") or []
                if not rows:
                    break
                for item in rows:
                    row = item["row"]
                    conv = row.get("conversation") or []
                    # Extrair EXCLUSIVAMENTE os turnos do utilizador (NUNCA as respostas GPT!)
                    user_turns = [clean_text(m.get("content", "")) for m in conv if isinstance(m, dict) and m.get("role") == "user"]
                    user_turns = [u for u in user_turns if len(u.split()) >= 5 and len(u) <= 2000]
                    if not user_turns:
                        continue
                    scrubbed_turns = []
                    had_pii = False
                    for u in user_turns[:4]:
                        su, found = detect_and_scrub_pii(u)
                        if found:
                            had_pii = True
                        scrubbed_turns.append(su)
                    if had_pii:
                        pii_scrubbed += 1
                    prompt_text = "\n\n".join(scrubbed_turns)
                    if not looks_portuguese(prompt_text, min_words=5):
                        continue
                    rec = make_record(
                        pillar="ptpt_authentic_prompts",
                        role="prompts",
                        domain="pedidos_reais_portugal",
                        title=scrubbed_turns[0][:95],
                        text=prompt_text,
                        prompt=scrubbed_turns[0],
                        turns=[{"role": "user", "content": t} for t in scrubbed_turns],
                        facts={"country": "Portugal", "n_user_turns": len(scrubbed_turns), "pii_scrubbed": had_pii, "note": "Apenas pedidos do utilizador; respostas GPT descartadas"},
                        source="allenai/WildChat-1M",
                        license_id="odc-by",
                        tier="B",
                        url="https://huggingface.co/datasets/allenai/WildChat-1M",
                        id_seed=f"wildchat_pt:{row.get('conversation_hash') or offset}:{added}",
                    )
                    if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                        continue
                    records.append(rec.to_dict())
                    added += 1
                offset += len(rows)
                if len(rows) < 100:
                    break
                time.sleep(0.8)
        print(f"  [OK] allenai/WildChat-1M (Portugal): {added} pedidos reais pt-PT limpos (PII mascarado em {pii_scrubbed})")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] WildChat-1M: {exc}")

    # 5b. marquesafonso/qa-ptpt (CC0-1.0, apenas perguntas limpas pt-PT!)
    try:
        files = _list_repo_files(api, "marquesafonso/qa-ptpt")
        parquets = [f for f in files if f.endswith(".parquet") and "semhashed" in f]
        if not parquets:
            parquets = [f for f in files if f.endswith(".parquet")]
        added = 0
        for pf_name in parquets[:2]:
            p = _download("marquesafonso/qa-ptpt", pf_name, cache_dir)
            for idx, row in enumerate(_iter_parquet(p)):
                q = clean_text(row.get("question_title") or row.get("question") or "")
                if len(q.split()) < 6 or len(q) > 350 or "?" not in q:
                    continue
                q_clean, had_pii = detect_and_scrub_pii(q)
                if not looks_portuguese(q_clean, min_words=6):
                    continue
                rec = make_record(
                    pillar="ptpt_authentic_prompts",
                    role="prompts",
                    domain="perguntas_web_pt",
                    title=q_clean[:95],
                    text=q_clean,
                    prompt=q_clean,
                    facts={"pii_scrubbed": bool(had_pii), "note": "Apenas pergunta web .pt (CC0); resposta regenerada on-policy"},
                    source="marquesafonso/qa-ptpt",
                    license_id="cc0-1.0",
                    tier="B",
                    url="https://huggingface.co/datasets/marquesafonso/qa-ptpt",
                    id_seed=f"qaptpt:{pf_name}:{idx}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                added += 1
                if added >= 5000:
                    break
            if added >= 5000:
                break
        print(f"  [OK] marquesafonso/qa-ptpt: {added} perguntas .pt limpas (0 pt-BR, 0 pré-AO90)")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] marquesafonso/qa-ptpt: {exc}")

    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "data/phase4/raw/hf_language_culture_ptpt.jsonl"))
    parser.add_argument("--cache-dir", default=str(ROOT / "data/phase4/cache/hf"))
    parser.add_argument("--bagaco3-docs", type=int, default=15000)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    all_records: list[dict[str, Any]] = []
    all_records.extend(collect_linguistics_and_ao90(api, cache_dir))
    all_records.extend(collect_culture_and_narrative(api, cache_dir))
    all_records.extend(collect_law_and_parliament(api, cache_dir))
    all_records.extend(collect_bagaco3_clean(api, cache_dir, target_docs=args.bagaco3_docs))
    all_records.extend(collect_authentic_prompts(api, cache_dir))

    deduped, dropped = deduplicate_records(all_records)
    n_written = write_jsonl(args.out, deduped)
    summary = summarize_records(deduped)
    print("\n=== RESUMO HUGGING FACE PT-PT (FASE 4) ===")
    print(f"Ficheiro: {args.out}")
    print(f"Registos escritos: {n_written} (duplicados removidos: {dropped})")
    print(f"Total palavras: {summary['total_words']:,} | pt-BR core: {summary['pt_br_core_pct']}% | pré-AO90: {summary['pre_ao90_per_1k_words']}/1k")
    print("Por pilar:", summary["by_pillar"])
    print("Por fonte:", summary["by_source"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
