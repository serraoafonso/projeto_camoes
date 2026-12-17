#!/usr/bin/env python3
"""Recolhedor de corpora oficiais portugueses e europeus (Fase 4 — `CAMÕES-35B`).

Recolhe, normaliza e mede qualidade (pt-BR + pré-AO90) de 4 fontes oficiais:
1. **dados.gov.pt** (`cc-zero` / `cc-by`): Monumentos Nacionais, Imóveis de Interesse Público,
   Museus, Teatros, Bibliotecas, Praias com Bandeira Azul (Turismo de Portugal) e Património
   Arqueológico, convertidos em fichas factuais limpas em pt-PT.
2. **ParlaMint-PT 4.0** (`CLARIN.SI`, `cc-by-4.0`, Tier `A`): discursos contemporâneos da
   Assembleia da República (2015–2022) com orador e data, filtrados por 0 pt-BR e 0 pré-AO90.
3. **OPUS / ELRC-CORDIS** (`cc-by-4.0`, Tier `A`): divulgação científica e inovação europeia em
   português europeu oficial (Comissão Europeia, Decisão 2011/833/UE).
4. **OPUS / ELRC-Portugal (VisitPortugal / Localidades / Museus / Parques / Praias)** (Tier `B`,
   PSI Turismo de Portugal): textos de turismo, património e geografia de Portugal filtrados por
   idioma português puro (`looks_portuguese`) para *grounding* e factos (nunca alvo verbatim SFT
   devido à ortografia de 2006–2007).

Uso:
    python3 scripts/collect_phase4_official_pt.py
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx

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

# Datasets verificados em dados.gov.pt com licenças cc-zero / cc-by
DADOS_GOV_SLUGS: list[tuple[str, str, str]] = [
    ("monumentos-nacionais", "patrimonio_monumentos", "Monumento Nacional (dados.gov.pt)"),
    ("imoveis-de-interesse-publico", "patrimonio_monumentos", "Imóvel de Interesse Público (dados.gov.pt)"),
    ("museus", "museus_teatros_cultura", "Museu em Portugal (dados.gov.pt)"),
    ("museus-bibliotecas-e-arquivos", "museus_teatros_cultura", "Museu, Biblioteca ou Arquivo (dados.gov.pt)"),
    ("teatros", "museus_teatros_cultura", "Teatro em Portugal (dados.gov.pt)"),
    ("praias-com-bandeira-azul", "turismo_regioes", "Praia com Bandeira Azul (Turismo de Portugal)"),
    ("portos-e-marinas-com-bandeira-azul", "turismo_regioes", "Porto/Marina com Bandeira Azul (Turismo de Portugal)"),
    ("patrimonio-arqueologico", "patrimonio_monumentos", "Património Arqueológico (dados.gov.pt)"),
    ("museus-em-portugal-websites-e-historico-preservado-no-arquivo-pt", "museus_teatros_cultura", "Museu em Portugal (Arquivo.pt)"),
    ("teatro-em-portugal-websites-e-historico-no-arquivo-pt", "museus_teatros_cultura", "Teatro em Portugal (Arquivo.pt)"),
]

# Corpora oficiais VisitPortugal / Turismo de Portugal via OPUS ELRC (PSI)
OPUS_VISITPORTUGAL_CORPORA: list[tuple[str, str]] = [
    ("ELRC-2612-Artigos_visitportuga", "turismo_regioes"),
    ("ELRC-2614-Localidades_2007", "turismo_regioes"),
    ("ELRC-2616-Museus_2007", "museus_teatros_cultura"),
    ("ELRC-2642-Praias_2007_Part2", "turismo_regioes"),
    ("ELRC-2639-Parques_e_reservas", "geografia_natureza"),
    ("ELRC-2611-localidades_alentejo", "turismo_regioes"),
    ("ELRC-2623-Patrimnio_Aores_2006", "patrimonio_monumentos"),
]

# Corpora CORDIS (Comissão Europeia, CC BY 4.0) em OPUS
OPUS_CORDIS_CORPORA: list[str] = [
    "ELRC-1117-CORDIS_News",
    "ELRC-1122-CORDIS_Results_Brief",
]

PARLAMINT_HANDLE_URL = "https://www.clarin.si/repository/xmlui/handle/11356/1912"


def _license_map_dados_gov(raw_lic: str) -> str:
    low = (raw_lic or "").strip().lower()
    if low in ("cc-zero", "cc0", "cc0-1.0"):
        return "cc0-1.0"
    if low in ("cc-by", "cc-by-4.0"):
        return "cc-by-4.0"
    if low in ("other-pd", "public-domain"):
        return "public-domain"
    return ""


def _extract_feature_card(props: dict[str, Any], cat_label: str) -> tuple[str, str, dict[str, Any]] | None:
    clean_props: dict[str, str] = {}
    for k, v in props.items():
        if v is None:
            continue
        sv = clean_text(str(v))
        if not sv or sv.lower() in ("null", "none", "nan", "n/a", "-", "0"):
            continue
        if len(sv) > 600:
            sv = sv[:600] + "…"
        clean_props[str(k)] = sv

    # Identificar nome/título principal
    name = ""
    for key_cand in (
        "INF_NOME", "NOME", "Nome", "nome", "DESIGNACAO", "Designacao", "designacao",
        "PRAIA", "Praia", "praia", "TITLE", "title", "Titulo", "titulo", "EQUIPAMENTO",
        "Entidade", "Museu", "Teatro", "Local", "NAME", "name",
    ):
        if key_cand in clean_props and len(clean_props[key_cand]) >= 3:
            name = clean_props[key_cand]
            break
    if not name:
        # fallback: primeiro campo textual não numérico
        for k, v in clean_props.items():
            if not k.lower().startswith(("objectid", "fid", "id", "cod", "globalid", "shape", "x", "y")):
                if any(ch.isalpha() for ch in v) and len(v) >= 3:
                    name = v
                    break
    if not name:
        return None

    # Selecionar atributos informativos (ignorar IDs técnicos GIS)
    skip_prefixes = ("objectid", "fid", "globalid", "shape", "cod_", "id_", "coord", "lat", "lon", "x_", "y_", "orig_")
    facts: dict[str, str] = {"nome": name, "categoria": cat_label}
    desc_parts = [f"{name} ({cat_label})."]
    for k, v in clean_props.items():
        kl = k.lower()
        if any(kl.startswith(p) for p in skip_prefixes) or kl in ("id", "gid", "x", "y"):
            continue
        if v == name or v.startswith("http"):
            continue
        nice_k = k.replace("_", " ").strip().capitalize()
        facts[k] = v
        desc_parts.append(f"{nice_k}: {v}.")
        if len(desc_parts) >= 8:
            break

    if len(desc_parts) < 2:
        return None
    return name, " ".join(desc_parts), facts


def collect_dados_gov(client: httpx.Client) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    print("\n=== 1. DADOS.GOV.PT (Património, Cultura, Turismo Oficial) ===")
    for slug, domain, cat_label in DADOS_GOV_SLUGS:
        try:
            r = client.get(f"https://dados.gov.pt/api/1/datasets/{slug}/")
            if r.status_code != 200:
                print(f"  [SKIP] {slug}: HTTP {r.status_code}")
                continue
            ds = r.json()
            lic = _license_map_dados_gov(ds.get("license") or "")
            if not lic:
                print(f"  [SKIP] {slug}: licença não aprovada ({ds.get('license')})")
                continue
            resources = ds.get("resources") or []
            chosen = None
            for pref_fmt in ("geojson", "csv", "json"):
                for res in resources:
                    if (res.get("format") or "").lower() == pref_fmt and res.get("url"):
                        chosen = (pref_fmt, res["url"])
                        break
                if chosen:
                    break
            if not chosen:
                print(f"  [SKIP] {slug}: sem recurso geojson/csv/json")
                continue
            fmt, url = chosen
            dr = client.get(url, timeout=60.0)
            if dr.status_code != 200:
                print(f"  [SKIP] {slug}: recurso HTTP {dr.status_code}")
                continue
            added = 0
            rows_props: list[dict[str, Any]] = []
            if fmt in ("geojson", "json"):
                payload = dr.json()
                if isinstance(payload, dict) and isinstance(payload.get("features"), list):
                    rows_props = [f.get("properties") or {} for f in payload["features"] if isinstance(f, dict)]
                elif isinstance(payload, list):
                    rows_props = [x for x in payload if isinstance(x, dict)]
            elif fmt == "csv":
                text_csv = dr.content.decode("utf-8-sig", errors="replace")
                sample = text_csv[:4096]
                delim = ";" if sample.count(";") > sample.count(",") else ","
                reader = csv.DictReader(io.StringIO(text_csv), delimiter=delim)
                rows_props = [dict(row) for row in reader]

            for idx, props in enumerate(rows_props[:3000]):
                card = _extract_feature_card(props, cat_label)
                if not card:
                    continue
                name, text, facts = card
                rec = make_record(
                    pillar="portugal_culture_heritage",
                    role="facts",
                    domain=domain,
                    title=name,
                    text=text,
                    facts=facts,
                    source="external/dados-gov-pt-cultura-patrimonio",
                    license_id=lic,
                    tier="A",
                    url=f"https://dados.gov.pt/pt/datasets/{slug}/",
                    id_seed=f"dadosgov:{slug}:{idx}:{name}",
                )
                if rec.quality["pt_br_core"]:
                    continue
                records.append(rec.to_dict())
                added += 1
            print(f"  [OK] {slug:45s} ({lic:8s}, {fmt:7s}) -> {added} fichas limpas")
        except Exception as exc:  # noqa: BLE001
            print(f"  [ERR] {slug}: {exc}")
    return records


def collect_parlamint_pt(client: httpx.Client, cache_dir: Path, max_speeches: int = 8000) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    print("\n=== 2. CLARIN.SI ParlaMint-PT 4.0 (CC BY 4.0 — Assembleia da República 2015–2022) ===")
    tgz_path = cache_dir / "ParlaMint-PT.tgz"
    if not tgz_path.exists():
        r = client.get(PARLAMINT_HANDLE_URL)
        if r.status_code != 200:
            print(f"  [ERR] Handle CLARIN.SI HTTP {r.status_code}")
            return records
        links = re.findall(r'href="([^"]*bitstream[^"]*ParlaMint-PT\.tgz[^"]*)"', r.text)
        if not links:
            print("  [ERR] Link ParlaMint-PT.tgz não encontrado")
            return records
        dl_url = "https://www.clarin.si" + links[0].replace("&amp;", "&")
        print(f"  A descarregar {dl_url} ...")
        tgz_path.parent.mkdir(parents=True, exist_ok=True)
        with client.stream("GET", dl_url, timeout=300.0) as resp:
            resp.raise_for_status()
            with tgz_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    fh.write(chunk)
        print(f"  Descarregado: {tgz_path.stat().st_size / (1024 * 1024):.1f} MB")

    # Ler ficheiros TEI XML (ou .txt) dentro do arquivo .tgz
    kept = 0
    scanned_files = 0
    with tarfile.open(tgz_path, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".xml") and "/ParlaMint-PT_" in m.name]
        # Preferir debates mais recentes (2018–2022 -> AO90 mais consistente) primeiro, depois 2015–2017
        members.sort(key=lambda m: m.name, reverse=True)
        print(f"  Encontrados {len(members)} ficheiros XML de sessões plenárias.")
        for m in members:
            if kept >= max_speeches:
                break
            scanned_files += 1
            fobj = tf.extractfile(m)
            if fobj is None:
                continue
            try:
                raw_xml = fobj.read()
                root = ET.fromstring(raw_xml)
            except ET.ParseError:
                continue
            date_m = re.search(r"(\d{4}-\d{2}-\d{2})", m.name)
            session_date = date_m.group(1) if date_m else ""
            # Iterar elementos <u> (intervenções de deputados/governantes)
            for u in root.iter():
                if not u.tag.endswith("}u") and u.tag != "u":
                    continue
                speaker = (u.attrib.get("who") or "").lstrip("#")
                segs = []
                for el in u.iter():
                    if el.tag.endswith("}seg") or el.tag == "seg":
                        txt = clean_text("".join(el.itertext()))
                        if txt:
                            segs.append(txt)
                if not segs:
                    txt = clean_text("".join(u.itertext()))
                    if txt:
                        segs = [txt]
                speech = clean_text(" ".join(segs))
                words = speech.split()
                # Filtrar intervenções substantivas (50 a 900 palavras)
                if len(words) < 50 or len(words) > 900:
                    continue
                rec = make_record(
                    pillar="portugal_parliament_civic",
                    role="grounding",
                    domain="parlamento_debate",
                    title=f"Intervenção parlamentar ({session_date or 'AR'})",
                    text=speech,
                    facts={"date": session_date, "speaker_id": speaker, "parliament": "Assembleia da República"},
                    source="clarin.si/ParlaMint-PT",
                    license_id="cc-by-4.0",
                    tier="A",
                    url="https://www.clarin.si/repository/xmlui/handle/11356/1912",
                    id_seed=f"parlamint:{m.name}:{u.attrib.get('{http://www.w3.org/XML/1998/namespace}id', kept)}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                kept += 1
                if kept >= max_speeches:
                    break
    print(f"  [OK] ParlaMint-PT: {kept} intervenções limpas (0 pt-BR, 0 pré-AO90) de {scanned_files} sessões")
    return records


def _fetch_opus_pt_lines(corpus_name: str, max_lines: int = 25000) -> list[str]:
    """Descarrega linhas em português de um corpus OPUS usando cliente fresco + retry."""
    import time
    import zipfile

    with httpx.Client(timeout=120.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        for attempt in range(3):
            try:
                # 1) tentar mono pt.txt.gz
                r = client.get("https://opus.nlpl.eu/opusapi/", params={"corpus": corpus_name, "source": "pt", "preprocessing": "mono"})
                items = r.json().get("corpora", []) if r.status_code == 200 else []
                mono_urls = [c.get("url") for c in items if (c.get("url") or "").endswith(".txt.gz")]
                if mono_urls:
                    zr = client.get(mono_urls[0], timeout=120.0)
                    zr.raise_for_status()
                    lines = gzip.decompress(zr.content).decode("utf-8", errors="ignore").splitlines()
                    return [clean_text(ln) for ln in lines[:max_lines] if clean_text(ln)]

                # 2) tentar moses en-pt / de-pt / fr-pt zip
                for params in (
                    {"corpus": corpus_name, "source": "en", "target": "pt", "preprocessing": "moses"},
                    {"corpus": corpus_name, "source": "pt", "preprocessing": "moses"},
                    {"corpus": corpus_name, "target": "pt", "preprocessing": "moses"},
                ):
                    r2 = client.get("https://opus.nlpl.eu/opusapi/", params=params)
                    if r2.status_code != 200:
                        continue
                    zips = [c.get("url") for c in r2.json().get("corpora", []) if (c.get("url") or "").endswith(".txt.zip")]
                    if zips:
                        zr = client.get(zips[0], timeout=180.0)
                        zr.raise_for_status()
                        with zipfile.ZipFile(io.BytesIO(zr.content)) as zf:
                            pt_files = [n for n in zf.namelist() if n.endswith(".pt")]
                            if pt_files:
                                raw = zf.read(pt_files[0]).decode("utf-8", errors="ignore").splitlines()
                                return [clean_text(ln) for ln in raw[:max_lines] if clean_text(ln)]
                return []
            except httpx.HTTPError:
                time.sleep(2 * (attempt + 1))
    return []


def collect_opus_official() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    print("\n=== 3. OPUS / ELRC-CORDIS (CC BY 4.0 — Divulgação Científica UE em pt-PT) ===")
    for cname in OPUS_CORDIS_CORPORA:
        try:
            lines = _fetch_opus_pt_lines(cname, max_lines=30000)
            # Agrupar frases consecutivas em parágrafos informativos (~4–6 frases)
            buf: list[str] = []
            added = 0
            for ln in lines:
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
                        title="Divulgação científica CORDIS (UE)",
                        text=para,
                        source="external/opus-elrc-cordis-pt",
                        license_id="cc-by-4.0",
                        tier="A",
                        url="https://cordis.europa.eu/",
                        id_seed=f"cordis:{cname}:{added}:{para[:120]}",
                    )
                    if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                        continue
                    records.append(rec.to_dict())
                    added += 1
                    if added >= 2500:
                        break
            print(f"  [OK] {cname:36s}: {len(lines)} frases -> {added} parágrafos limpos (0 pt-BR, 0 pré-AO90)")
        except Exception as exc:  # noqa: BLE001
            print(f"  [ERR] {cname}: {exc}")

    print("\n=== 4. OPUS / ELRC-Portugal VisitPortugal (PSI Turismo de Portugal — Factos/Grounding) ===")
    for cname, domain in OPUS_VISITPORTUGAL_CORPORA:
        try:
            lines = _fetch_opus_pt_lines(cname, max_lines=12000)
            buf: list[str] = []
            added = 0
            clean_ao90_n = 0
            for ln in lines:
                if len(ln) < 35 or not looks_portuguese(ln, min_words=6):
                    continue
                buf.append(ln)
                if len(buf) >= 3:
                    para = " ".join(buf)
                    buf = []
                    if len(para.split()) < 30:
                        continue
                    rec = make_record(
                        pillar="portugal_culture_heritage",
                        role="facts",
                        domain=domain,
                        title=f"Turismo e Património de Portugal ({cname})",
                        text=para,
                        facts={"origin_corpus": cname, "note": "Texto Turismo de Portugal 2006–2007 (grounding/factos; regenerar respostas em AO90)"},
                        source="external/opus-elrc-visitportugal-pt",
                        license_id="other",
                        tier="B",
                        url="https://opus.nlpl.eu/",
                        id_seed=f"visitpt:{cname}:{added}:{para[:120]}",
                    )
                    # Exigir 0 marcas pt-BR (variedade pt-PT pura); manter apenas parágrafos AO90 limpos para máxima qualidade!
                    if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                        continue
                    clean_ao90_n += 1
                    records.append(rec.to_dict())
                    added += 1
            print(f"  [OK] {cname:36s}: {len(lines)} linhas -> {added} parágrafos pt-PT & AO90 limpos")
        except Exception as exc:  # noqa: BLE001
            print(f"  [ERR] {cname}: {exc}")

    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "data/phase4/raw/official_pt_eu.jsonl"))
    parser.add_argument("--cache-dir", default=str(ROOT / "data/phase4/cache"))
    parser.add_argument("--max-parlamint", type=int, default=8000)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []

    with httpx.Client(timeout=60.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        all_records.extend(collect_dados_gov(client))
        all_records.extend(collect_parlamint_pt(client, cache_dir, max_speeches=args.max_parlamint))
    all_records.extend(collect_opus_official())

    deduped, dropped = deduplicate_records(all_records)
    n_written = write_jsonl(args.out, deduped)
    summary = summarize_records(deduped)
    print("\n=== RESUMO CORPORA OFICIAIS PT & UE ===")
    print(f"Ficheiro: {args.out}")
    print(f"Registos escritos: {n_written} (duplicados removidos: {dropped})")
    print(f"Total palavras: {summary['total_words']:,} | pt-BR core: {summary['pt_br_core_pct']}% | pré-AO90: {summary['pre_ao90_per_1k_words']}/1k")
    print("Por fonte:", summary["by_source"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
