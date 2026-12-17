#!/usr/bin/env python3
"""Recolhedor complementar via `refs/convert/parquet` + CSV + OPUS CORDIS (Fase 4).

Muitos datasets públicos no Hugging Face Hub carregam JSON/CSV/TSV na branch `main` e têm os
ficheiros Parquet auto-convertidos na branch `refs/convert/parquet`. Este script descarrega
diretamente da branch de conversão Parquet (e CSV/JSONL nativos quando mais leve), capturando:

- `amalia-llm/ptpt-linguistics-if` (601 pares humanos gold, `Apache-2.0`)
- `TigreGotico/AO1990_pt-PT` (4.755 palavras AO90 pt-PT, `Apache-2.0`)
- `TigreGotico/barranquenho-ipa-dict-synthetic` (1.855 entradas, `CC-BY-4.0`)
- `TigreGotico/archaisms_pt` (1.500 arcaísmos pré-1911, `Apache-2.0`)
- `amalia-llm/PT-Culture_Data` (20.000 prompts/factos limpos em 10 domínios, `Apache-2.0`)
- `amalia-llm/SAUDADE-SFT` (10.000 factos temporais limpos, `Apache-2.0`, Tier B)
- `benjleite/FairytaleQA-translated-ptPT` (~8.500 itens narrativos pt-PT, `Apache-2.0`)
- `PORTULAN/extraglue` (`*_pt-PT`, até 8.000 itens, `MIT`)
- `rufimelo/PortugueseLegalSentences-v3` (10.000 frases STJ AO90 limpas, `Apache-2.0`)
- `stjiris/IRIS_sts` (pares jurídicos STJ AO90 limpos, `MIT`)
- `luist18/portuguese-parliament-interventions` (discursos AR AO90 limpos, `MIT`)
- `liaad/Bosque_PT-PT` (frases CETEMPúblico/Bosque pt-PT AO90 limpas, `MIT`)
- `PaulLerner/21-EuroParl` (até 4.000 discursos Parlamento Europeu pt-PT AO90 limpos, `CC-BY-4.0`)
- `OPUS / ELRC-CORDIS` (`CC-BY-4.0` — ciência UE em pt-PT oficial)

Uso:
    python3 scripts/collect_phase4_hf_converted.py
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sys
import zipfile
from collections import Counter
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
    looks_portuguese,
    make_record,
    summarize_records,
    write_jsonl,
)

USER_AGENT = "ProjetoCamoes/1.0 (https://github.com/projeto-camoes; open-source pt-PT research)"


def _list_parquet(api: HfApi, repo_id: str) -> tuple[list[str], str]:
    """Devolve `(ficheiros_parquet, revision)` procurando primeiro em `refs/convert/parquet`."""
    for rev in ("refs/convert/parquet", "main"):
        try:
            files = sorted(api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=rev))
            pqs = [f for f in files if f.endswith(".parquet")]
            if pqs:
                return pqs, rev
        except Exception:  # noqa: BLE001
            continue
    return [], "main"


def _dl(repo_id: str, filename: str, cache_dir: Path, revision: str = "main") -> Path:
    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            revision=revision,
            cache_dir=str(cache_dir),
        )
    )


def _iter_pq(path: Path, columns: list[str] | None = None):
    pf = pq.ParquetFile(path)
    avail = set(pf.schema_arrow.names)
    use = [c for c in columns if c in avail] if columns else None
    for batch in pf.iter_batches(batch_size=4096, columns=use):
        yield from batch.to_pylist()


def _extract_turns(row: dict[str, Any]) -> tuple[list[str], list[str], list[dict[str, str]]]:
    """Suporta tanto formato OpenAI (`messages`: role/content) como ShareGPT (`conversations`: from/value)."""
    raw_turns = row.get("messages") or row.get("conversations") or row.get("conversation") or []
    users: list[str] = []
    assts: list[str] = []
    norm_turns: list[dict[str, str]] = []
    if not isinstance(raw_turns, list):
        return users, assts, norm_turns
    for m in raw_turns:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or m.get("from") or "").strip().lower()
        content = clean_text(m.get("content") if "content" in m else m.get("value", ""))
        if not content:
            continue
        if role in ("user", "human"):
            users.append(content)
            norm_turns.append({"role": "user", "content": content})
        elif role in ("assistant", "gpt", "model"):
            assts.append(content)
            norm_turns.append({"role": "assistant", "content": content})
    return users, assts, norm_turns


def collect_human_linguistics_and_csvs(api: HfApi, cache_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    print("\n=== 1. LINGUÍSTICA HUMANA GOLD & LÉXICOS CSV/PARQUET (Tier A) ===")

    # 1a. amalia-llm/ptpt-linguistics-if (601 pares escritos à mão, formato ShareGPT conversations)
    try:
        p = _dl("amalia-llm/ptpt-linguistics-if", "train.jsonl", cache_dir)
        added = 0
        with p.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if not line.strip():
                    continue
                row = json.loads(line)
                users, assts, norm_turns = _extract_turns(row)
                if not users or not assts:
                    continue
                dom = clean_text(row.get("domain") or "geral")
                rec = make_record(
                    pillar="portuguese_language_ao90",
                    role="sft_target",
                    domain="lingua_linguistica_humana",
                    title=f"Linguística pt-PT ({dom}): {users[0][:70]}",
                    text=f"Pergunta: {users[0]}\n\nResposta: {assts[0]}",
                    prompt=users[0],
                    response=assts[0],
                    turns=norm_turns,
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

    # 1b. TigreGotico/AO1990_pt-PT (CSV: old_form,new_form)
    try:
        p = _dl("TigreGotico/AO1990_pt-PT", "acordo_ortografico_pt_PT.csv", cache_dir)
        added = 0
        with p.open("r", encoding="utf-8-sig") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                old_w = clean_text(row.get("old_form") or "")
                new_w = clean_text(row.get("new_form") or "")
                if not old_w or not new_w:
                    continue
                rec = make_record(
                    pillar="portuguese_language_ao90",
                    role="facts",
                    domain="lingua_ortografia_ao90",
                    title=f"AO90 pt-PT: {old_w} → {new_w}",
                    text=f"Ortografia AO90 em português europeu: a grafia anterior «{old_w}» passou a escrever-se «{new_w}».",
                    facts={"pre_ao90": old_w, "ao90_pt": new_w},
                    source="TigreGotico/AO1990_pt-PT",
                    license_id="apache-2.0",
                    tier="A",
                    url="https://huggingface.co/datasets/TigreGotico/AO1990_pt-PT",
                    meta_linguistic=True,
                    id_seed=f"ao90pt:{idx}:{old_w}:{new_w}",
                )
                records.append(rec.to_dict())
                added += 1
        print(f"  [OK] TigreGotico/AO1990_pt-PT: {added} transformações AO90 pt-PT")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] AO1990_pt-PT: {exc}")

    # 1c. TigreGotico/barranquenho-ipa-dict-synthetic & TigreGotico/archaisms_pt (via refs/convert/parquet)
    for repo_id, lic, dom, cap, prefix in (
        ("TigreGotico/barranquenho-ipa-dict-synthetic", "cc-by-4.0", "lingua_diversidade_portugal", 1900, "Barranquenho (Barrancos, Portugal)"),
        ("TigreGotico/archaisms_pt", "apache-2.0", "lingua_historia_etimologia", 1500, "Arcaísmo pré-1911 da língua portuguesa"),
    ):
        try:
            pqs, rev = _list_parquet(api, repo_id)
            added = 0
            for pf in pqs:
                p = _dl(repo_id, pf, cache_dir, revision=rev)
                for idx, row in enumerate(_iter_pq(p)):
                    kvs = [(k, clean_text(str(v))) for k, v in row.items() if v is not None and clean_text(str(v))]
                    if not kvs:
                        continue
                    summary = " | ".join(f"{k}: {v}" for k, v in kvs[:5])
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
                        id_seed=f"{repo_id}:{pf}:{idx}",
                    )
                    records.append(rec.to_dict())
                    added += 1
                    if added >= cap:
                        break
                if added >= cap:
                    break
            print(f"  [OK] {repo_id}: {added} entradas linguísticas")
        except Exception as exc:  # noqa: BLE001
            print(f"  [ERR] {repo_id}: {exc}")

    return records


def collect_converted_culture_law_parliament(api: HfApi, cache_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    print("\n=== 2. CULTURA, NARRATIVA, DIREITO & PARLAMENTO VIA refs/convert/parquet ===")

    # 2a. amalia-llm/PT-Culture_Data (20.000 estratificados em v1 + v2 + MultiTurn)
    try:
        pqs, rev = _list_parquet(api, "amalia-llm/PT-Culture_Data")
        rng = random.Random(20261217)
        per_bucket: Counter[str] = Counter()
        added = 0
        for pf in pqs:
            if added >= 20000:
                break
            p = _dl("amalia-llm/PT-Culture_Data", pf, cache_dir, revision=rev)
            rows = list(_iter_pq(p))
            rng.shuffle(rows)
            cfg_name = pf.split("/")[0] if "/" in pf else "default"
            for idx, row in enumerate(rows):
                if added >= 20000:
                    break
                users, assts, norm_turns = _extract_turns(row)
                if not users or not assts:
                    continue
                dom_raw = clean_text(str(row.get("domain") or row.get("category") or cfg_name))
                if per_bucket[dom_raw] >= 2200:
                    continue
                prompt = users[0]
                asst_full = "\n".join(assts)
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
                    turns=norm_turns,
                    facts={"pt_culture_domain": dom_raw, "config": cfg_name, "note": "Usar como prompts/factos; regenerar respostas on-policy"},
                    source="amalia-llm/PT-Culture_Data",
                    license_id="apache-2.0",
                    tier="A",
                    url="https://huggingface.co/datasets/amalia-llm/PT-Culture_Data",
                    id_seed=f"ptcult:{pf}:{idx}:{prompt[:70]}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                per_bucket[dom_raw] += 1
                added += 1
        print(f"  [OK] amalia-llm/PT-Culture_Data: {added} registos limpos em {len(per_bucket)} domínios ({dict(per_bucket.most_common(6))})")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] PT-Culture_Data: {exc}")

    # 2b. amalia-llm/SAUDADE-SFT (10.000 factos temporais limpos, sem telegráficas nem repetições)
    try:
        pqs, rev = _list_parquet(api, "amalia-llm/SAUDADE-SFT")
        pqs_ready = [f for f in pqs if "ready_to_train" in f] or pqs
        rng = random.Random(20261217)
        added = 0
        for pf in pqs_ready[:3]:
            if added >= 10000:
                break
            p = _dl("amalia-llm/SAUDADE-SFT", pf, cache_dir, revision=rev)
            rows = list(_iter_pq(p))
            rng.shuffle(rows)
            for idx, row in enumerate(rows):
                if added >= 10000:
                    break
                users, assts, _ = _extract_turns(row)
                if not users or not assts:
                    continue
                if len(set(u.lower() for u in users)) < len(users):
                    continue
                if len(assts[0].split()) < 14:
                    continue
                combined = "\n".join(f"U: {u}\nA: {a}" for u, a in zip(users[:3], assts[:3]))
                rec = make_record(
                    pillar="portugal_culture_heritage",
                    role="facts",
                    domain="historia_factos_temporais",
                    title=users[0][:100],
                    text=combined,
                    prompt=users[0],
                    response=assts[0],
                    facts={"note": "Factos temporais SAUDADE-SFT (Tier B); descontaminar por entidade contra saudade-pt"},
                    source="amalia-llm/SAUDADE-SFT",
                    license_id="apache-2.0",
                    tier="B",
                    url="https://huggingface.co/datasets/amalia-llm/SAUDADE-SFT",
                    id_seed=f"saudade:{pf}:{idx}:{users[0][:60]}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                added += 1
        print(f"  [OK] amalia-llm/SAUDADE-SFT: {added} factos temporais limpos")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] SAUDADE-SFT: {exc}")

    # 2c. benjleite/FairytaleQA-translated-ptPT
    try:
        pqs, rev = _list_parquet(api, "benjleite/FairytaleQA-translated-ptPT")
        pqs = [f for f in pqs if "test" not in f.lower()]
        added = 0
        for pf in pqs:
            p = _dl("benjleite/FairytaleQA-translated-ptPT", pf, cache_dir, revision=rev)
            for idx, row in enumerate(_iter_pq(p)):
                story = clean_text(row.get("story_section") or "")
                q = clean_text(row.get("question") or "")
                a = clean_text(row.get("answer1") or row.get("answer") or "")
                sname = clean_text(row.get("story_name") or "Conto")
                if not story or not q or not a:
                    continue
                rec = make_record(
                    pillar="portugal_culture_heritage",
                    role="prompts",
                    domain="narrativa_compreensao",
                    title=f"{sname}: {q[:70]}",
                    text=f"Excerto ({sname}): {story}\n\nPergunta: {q}\nResposta de referência: {a}",
                    prompt=q,
                    response=a,
                    facts={"story_name": sname, "attribute": clean_text(str(row.get("attribute") or ""))},
                    source="benjleite/FairytaleQA-translated-ptPT",
                    license_id="apache-2.0",
                    tier="A",
                    url="https://huggingface.co/datasets/benjleite/FairytaleQA-translated-ptPT",
                    id_seed=f"fairytale:{pf}:{idx}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                added += 1
        print(f"  [OK] benjleite/FairytaleQA-translated-ptPT: {added} itens narrativos pt-PT limpos")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] FairytaleQA: {exc}")

    # 2d. PORTULAN/extraglue (*_pt-PT train)
    try:
        pqs, rev = _list_parquet(api, "PORTULAN/extraglue")
        pqs_pt = [f for f in pqs if "pt-PT" in f and "train" in f]
        added = 0
        for pf in pqs_pt:
            if added >= 8000:
                break
            p = _dl("PORTULAN/extraglue", pf, cache_dir, revision=rev)
            for idx, row in enumerate(_iter_pq(p)):
                if added >= 8000:
                    break
                if row.get("passage") and row.get("question"):
                    txt = f"Passagem: {clean_text(row['passage'])}\nPergunta: {clean_text(row['question'])}"
                    prompt = clean_text(row["question"])
                elif row.get("premise") and row.get("hypothesis"):
                    txt = f"Premissa: {clean_text(row['premise'])}\nHipótese: {clean_text(row['hypothesis'])}"
                    prompt = clean_text(row["hypothesis"])
                elif row.get("sentence1") and row.get("sentence2"):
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
                    title=f"ExtraGLUE pt-PT ({pf.split('/')[0]})",
                    text=txt,
                    prompt=prompt,
                    facts={"subset": pf.split("/")[0], "label": str(row.get("label", ""))},
                    source="PORTULAN/extraglue",
                    license_id="mit",
                    tier="A",
                    url="https://huggingface.co/datasets/PORTULAN/extraglue",
                    id_seed=f"extraglue:{pf}:{idx}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                added += 1
        print(f"  [OK] PORTULAN/extraglue (pt-PT): {added} passagens/pares limpos")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] PORTULAN/extraglue: {exc}")

    # 2e. rufimelo/PortugueseLegalSentences-v3 (10.000 frases STJ AO90)
    try:
        pqs, rev = _list_parquet(api, "rufimelo/PortugueseLegalSentences-v3")
        pqs_tr = [f for f in pqs if "train" in f] or pqs
        added = 0
        for pf in pqs_tr[:2]:
            if added >= 10000:
                break
            p = _dl("rufimelo/PortugueseLegalSentences-v3", pf, cache_dir, revision=rev)
            for idx, row in enumerate(_iter_pq(p)):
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
                    id_seed=f"stjv3:{pf}:{idx}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                added += 1
                if added >= 10000:
                    break
        print(f"  [OK] rufimelo/PortugueseLegalSentences-v3: {added} frases jurídicas AO90 limpas")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] PortugueseLegalSentences-v3: {exc}")

    # 2f. stjiris/IRIS_sts
    try:
        pqs, rev = _list_parquet(api, "stjiris/IRIS_sts")
        pqs_tr = [f for f in pqs if "train" in f] or pqs
        added = 0
        for pf in pqs_tr:
            p = _dl("stjiris/IRIS_sts", pf, cache_dir, revision=rev)
            for idx, row in enumerate(_iter_pq(p)):
                s1 = clean_text(row.get("sentence1") or "")
                s2 = clean_text(row.get("sentence2") or "")
                if len(s1.split()) < 10 or len(s2.split()) < 10:
                    continue
                rec = make_record(
                    pillar="portugal_institutions_law",
                    role="grounding",
                    domain="direito_jurisprudencia_stj",
                    title="Par jurídico STJ (Projeto IRIS)",
                    text=f"{s1}\n{s2}",
                    source="stjiris/IRIS_sts",
                    license_id="mit",
                    tier="A",
                    url="https://huggingface.co/datasets/stjiris/IRIS_sts",
                    id_seed=f"iris:{pf}:{idx}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                added += 1
        print(f"  [OK] stjiris/IRIS_sts: {added} pares jurídicos AO90 limpos")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] IRIS_sts: {exc}")

    # 2g. luist18/portuguese-parliament-interventions excluído (Tier C) após auditoria manual:
    # textos em minúsculas e sem artigos/stopwords (pré-processados para TF-IDF).

    # 2h. liaad/Bosque_PT-PT foi excluído (Tier C) após auditoria manual: artefactos UD (`Ou_seja`,
    # `de as`) e mistura com Folha de S. Paulo em pt-BR. Mantido fora da recolha.

    # 2i. PaulLerner/21-EuroParl (discursos Parlamento Europeu em pt-PT oficial, CC BY 4.0)
    try:
        pqs, rev = _list_parquet(api, "PaulLerner/21-EuroParl")
        pqs_tr = [f for f in pqs if "train" in f] or pqs
        added = 0
        for pf in pqs_tr[:2]:
            if added >= 4000:
                break
            p = _dl("PaulLerner/21-EuroParl", pf, cache_dir, revision=rev)
            for idx, row in enumerate(_iter_pq(p, columns=["pt"])):
                if added >= 4000:
                    break
                txt = clean_text(row.get("pt") or "")
                wc = len(txt.split())
                if wc < 25 or wc > 600 or not looks_portuguese(txt, min_words=12):
                    continue
                rec = make_record(
                    pillar="portugal_parliament_civic",
                    role="grounding",
                    domain="parlamento_europeu_ptpt",
                    title="Intervenção no Parlamento Europeu (pt-PT)",
                    text=txt,
                    source="PaulLerner/21-EuroParl",
                    license_id="cc-by-4.0",
                    tier="A",
                    url="https://huggingface.co/datasets/PaulLerner/21-EuroParl",
                    id_seed=f"europarl21:{pf}:{idx}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                added += 1
        print(f"  [OK] PaulLerner/21-EuroParl: {added} discursos PE pt-PT AO90 limpos")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERR] 21-EuroParl: {exc}")

    return records


def collect_opus_cordis_pt() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    print("\n=== 3. OPUS / ELRC-CORDIS (CC BY 4.0 — Divulgação Científica UE em pt-PT) ===")
    with httpx.Client(timeout=180.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        for cname in ("ELRC-CORDIS_News", "ELRC-CORDIS_Results"):
            try:
                r = client.get("https://opus.nlpl.eu/opusapi/", params={"corpus": cname, "source": "en", "target": "pt", "preprocessing": "moses"})
                zips = [c.get("url") for c in (r.json().get("corpora", []) if r.status_code == 200 else []) if (c.get("url") or "").endswith(".txt.zip")]
                if not zips:
                    print(f"  [SKIP] {cname}: sem zip moses en-pt")
                    continue
                zr = client.get(zips[0])
                zr.raise_for_status()
                with zipfile.ZipFile(io.BytesIO(zr.content)) as zf:
                    pt_files = [n for n in zf.namelist() if n.endswith(".pt")]
                    if not pt_files:
                        continue
                    lines = zf.read(pt_files[0]).decode("utf-8", errors="ignore").splitlines()
                buf: list[str] = []
                added = 0
                for ln in lines[:40000]:
                    ln = clean_text(ln)
                    if len(ln) < 35 or not looks_portuguese(ln, min_words=6):
                        continue
                    buf.append(ln)
                    if len(buf) >= 4:
                        para = " ".join(buf)
                        buf = []
                        if len(para.split()) < 45:
                            continue
                        rec = make_record(
                            pillar="ptpt_web_grounding",
                            role="grounding",
                            domain="ciencia_educacao",
                            title=f"Divulgação científica CORDIS ({cname})",
                            text=para,
                            source="external/opus-elrc-cordis-pt",
                            license_id="cc-by-4.0",
                            tier="A",
                            url="https://cordis.europa.eu/",
                            id_seed=f"cordis:{cname}:{added}:{para[:100]}",
                        )
                        if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                            continue
                        records.append(rec.to_dict())
                        added += 1
                        if added >= 2500:
                            break
                print(f"  [OK] {cname}: {len(lines):,} frases -> {added} parágrafos científicos pt-PT AO90 limpos")
            except Exception as exc:  # noqa: BLE001
                print(f"  [ERR] {cname}: {exc}")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "data/phase4/raw/hf_converted_ptpt.jsonl"))
    parser.add_argument("--cache-dir", default=str(ROOT / "data/phase4/cache/hf"))
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    all_records: list[dict[str, Any]] = []
    all_records.extend(collect_human_linguistics_and_csvs(api, cache_dir))
    all_records.extend(collect_converted_culture_law_parliament(api, cache_dir))
    all_records.extend(collect_opus_cordis_pt())

    deduped, dropped = deduplicate_records(all_records)
    n_written = write_jsonl(args.out, deduped)
    summary = summarize_records(deduped)
    print("\n=== RESUMO RECOLHA COMPLEMENTAR HF + CORDIS ===")
    print(f"Ficheiro: {args.out}")
    print(f"Registos escritos: {n_written:,} (duplicados removidos: {dropped:,})")
    print(f"Total palavras: {summary['total_words']:,} | pt-BR core: {summary['pt_br_core_pct']}% | pré-AO90: {summary['pre_ao90_per_1k_words']}/1k")
    print("Por fonte:", summary["by_source"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
