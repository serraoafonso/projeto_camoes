#!/usr/bin/env python3
"""Recolhedor reprodutível de conhecimento enciclopédico sobre Portugal via Wikidata (CC0-1.0).

Extrai entidades verificadas e descrições em português de 16 domínios de Portugal diretamente do
endpoint público SPARQL da Wikidata (`CC0-1.0`, domínio público, Tier `A`), gerando fichas
factuais estruturadas (`facts` + resumo em pt-PT) para *grounding* e geração *on-policy* do
`CAMÕES-35B`.

Uso:
    python3 scripts/collect_phase4_wikidata_portugal.py
    python3 scripts/collect_phase4_wikidata_portugal.py --out data/phase4/raw/wikidata_portugal.jsonl
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camoes.data.phase4_collector import (  # noqa: E402
    clean_text,
    deduplicate_records,
    make_record,
    summarize_records,
    write_jsonl,
)

WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"
USER_AGENT = "ProjetoCamoes/1.0 (https://github.com/projeto-camoes; open-source pt-PT research)"
SOURCE_ID = "external/wikidata-portugal-cc0"


# Consultas SPARQL rápidas e indexadas (sem travessias profundas P279* que causam timeout).
DOMAIN_QUERIES: list[tuple[str, str, str, str]] = [
    (
        "municipios_geografia",
        "Município de Portugal",
        "municipios",
        """
        SELECT ?item ?itemLabel ?itemDescription ?adminLabel ?pop ?area WHERE {
          ?item wdt:P31 wd:Q13217644 .
          OPTIONAL { ?item wdt:P131 ?admin . }
          OPTIONAL { ?item wdt:P1082 ?pop . }
          OPTIONAL { ?item wdt:P2046 ?area . }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt,en". }
        }
        LIMIT 600
        """,
    ),
    (
        "freguesias_geografia",
        "Freguesia de Portugal",
        "freguesias",
        """
        SELECT ?item ?itemLabel ?itemDescription ?adminLabel ?pop WHERE {
          ?item wdt:P31 wd:Q1131296 .
          OPTIONAL { ?item wdt:P131 ?admin . }
          OPTIONAL { ?item wdt:P1082 ?pop . }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt". }
        }
        LIMIT 4000
        """,
    ),
    (
        "patrimonio_monumentos",
        "Património Classificado / Monumento de Portugal",
        "monumentos_nacionais",
        """
        SELECT ?item ?itemLabel ?itemDescription ?adminLabel ?heritageLabel WHERE {
          ?item wdt:P17 wd:Q45 ;
                wdt:P1435 ?heritage .
          OPTIONAL { ?item wdt:P131 ?admin . }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt". }
        }
        LIMIT 3500
        """,
    ),
    (
        "patrimonio_castelos_palacios",
        "Castelo, Palácio, Mosteiro ou Fortaleza de Portugal",
        "castelos_palacios_mosteiros",
        """
        SELECT DISTINCT ?item ?itemLabel ?itemDescription ?typeLabel ?adminLabel ?inception WHERE {
          ?item wdt:P17 wd:Q45 ;
                wdt:P31 ?type .
          VALUES ?type { wd:Q23413 wd:Q16560 wd:Q44613 wd:Q57821 wd:Q2977 wd:Q16970 }
          OPTIONAL { ?item wdt:P131 ?admin . }
          OPTIONAL { ?item wdt:P571 ?inception . }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt". }
        }
        LIMIT 3000
        """,
    ),
    (
        "museus_teatros_cultura",
        "Museu, Teatro ou Biblioteca de Portugal",
        "museus_teatros",
        """
        SELECT DISTINCT ?item ?itemLabel ?itemDescription ?typeLabel ?adminLabel ?inception WHERE {
          ?item wdt:P17 wd:Q45 ;
                wdt:P31 ?type .
          VALUES ?type { wd:Q33506 wd:Q24354 wd:Q7075 wd:Q207694 wd:Q16735822 }
          OPTIONAL { ?item wdt:P131 ?admin . }
          OPTIONAL { ?item wdt:P571 ?inception . }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt". }
        }
        LIMIT 2500
        """,
    ),
    (
        "literatura_autores",
        "Escritor ou Poeta Português",
        "escritores_poetas",
        """
        SELECT ?item ?itemLabel ?itemDescription ?birth ?death ?birthPlaceLabel WHERE {
          ?item wdt:P27 wd:Q45 ;
                wdt:P106 ?occ .
          VALUES ?occ { wd:Q36180 wd:Q49757 wd:Q6625963 wd:Q214917 }
          OPTIONAL { ?item wdt:P569 ?birth . }
          OPTIONAL { ?item wdt:P570 ?death . }
          OPTIONAL { ?item wdt:P19 ?birthPlace . }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt". }
        }
        LIMIT 2500
        """,
    ),
    (
        "literatura_obras",
        "Obra Literária Portuguesa",
        "obras_literarias",
        """
        SELECT ?item ?itemLabel ?itemDescription ?authorLabel ?pubdate WHERE {
          ?item wdt:P495 wd:Q45 ;
                wdt:P31 ?type .
          VALUES ?type { wd:Q7725634 wd:Q571 wd:Q8261 wd:Q482 wd:Q25379 }
          OPTIONAL { ?item wdt:P50 ?author . }
          OPTIONAL { ?item wdt:P577 ?pubdate . }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt". }
        }
        LIMIT 1800
        """,
    ),
    (
        "artes_arquitetura",
        "Pintor, Escultor ou Arquiteto Português",
        "artistas_arquitetos",
        """
        SELECT ?item ?itemLabel ?itemDescription ?occLabel ?birth ?death WHERE {
          ?item wdt:P27 wd:Q45 ;
                wdt:P106 ?occ .
          VALUES ?occ { wd:Q1028181 wd:Q42973 wd:Q1281618 }
          OPTIONAL { ?item wdt:P569 ?birth . }
          OPTIONAL { ?item wdt:P570 ?death . }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt". }
        }
        LIMIT 2000
        """,
    ),
    (
        "musica_fado",
        "Músico, Fadista, Compositor ou Banda Portuguesa",
        "musica_fado",
        """
        SELECT ?item ?itemLabel ?itemDescription ?occLabel ?birth WHERE {
          ?item wdt:P27 wd:Q45 ;
                wdt:P106 ?occ .
          VALUES ?occ { wd:Q177220 wd:Q36834 wd:Q639669 wd:Q13922437 }
          OPTIONAL { ?item wdt:P569 ?birth . }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt". }
        }
        LIMIT 2000
        """,
    ),
    (
        "cinema_portugues",
        "Filme Português",
        "cinema_portugues",
        """
        SELECT ?item ?itemLabel ?itemDescription ?directorLabel ?pubdate WHERE {
          ?item wdt:P495 wd:Q45 ;
                wdt:P31 wd:Q11424 .
          OPTIONAL { ?item wdt:P57 ?director . }
          OPTIONAL { ?item wdt:P577 ?pubdate . }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt". }
        }
        LIMIT 2200
        """,
    ),
    (
        "historia_portugal",
        "História de Portugal (Governantes, Batalhas e Eventos)",
        "historia_portugal",
        """
        SELECT DISTINCT ?item ?itemLabel ?itemDescription ?typeLabel ?date ?locLabel WHERE {
          {
            ?item wdt:P39 ?pos .
            VALUES ?pos { wd:Q18384454 wd:Q3259469 wd:Q15921518 }
            BIND(?pos AS ?type)
            OPTIONAL { ?item wdt:P569 ?date . }
          } UNION {
            ?item wdt:P17 wd:Q45 ;
                  wdt:P31 ?type .
            VALUES ?type { wd:Q178561 wd:Q131569 wd:Q198 wd:Q10931 wd:Q13418847 }
            OPTIONAL { ?item wdt:P585 ?date . }
            OPTIONAL { ?item wdt:P276 ?loc . }
          }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt". }
        }
        LIMIT 1500
        """,
    ),
    (
        "ciencia_ensino_superior",
        "Instituição de Ensino Superior ou Investigação em Portugal",
        "universidades_investigacao",
        """
        SELECT ?item ?itemLabel ?itemDescription ?adminLabel ?inception WHERE {
          ?item wdt:P17 wd:Q45 ;
                wdt:P31 ?type .
          VALUES ?type { wd:Q3918 wd:Q875538 wd:Q1365560 wd:Q31855 }
          OPTIONAL { ?item wdt:P131 ?admin . }
          OPTIONAL { ?item wdt:P571 ?inception . }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt". }
        }
        LIMIT 800
        """,
    ),
    (
        "ciencia_ensino_superior",
        "Cientista ou Médico Português",
        "cientistas_medicos",
        """
        SELECT ?item ?itemLabel ?itemDescription ?birth ?death WHERE {
          ?item wdt:P27 wd:Q45 ;
                wdt:P106 ?type .
          VALUES ?type { wd:Q901 wd:Q169470 wd:Q170790 wd:Q593644 wd:Q864503 wd:Q39631 }
          OPTIONAL { ?item wdt:P569 ?birth . }
          OPTIONAL { ?item wdt:P570 ?death . }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt". }
        }
        LIMIT 1500
        """,
    ),
    (
        "geografia_natureza",
        "Geografia e Natureza de Portugal (Rios, Serras, Ilhas, Parques e Praias)",
        "geografia_natureza",
        """
        SELECT DISTINCT ?item ?itemLabel ?itemDescription ?typeLabel ?adminLabel WHERE {
          ?item wdt:P17 wd:Q45 ;
                wdt:P31 ?type .
          VALUES ?type { wd:Q4022 wd:Q8502 wd:Q46831 wd:Q23442 wd:Q46169 wd:Q40080 wd:Q185113 wd:Q179049 }
          OPTIONAL { ?item wdt:P131 ?admin . }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt". }
        }
        LIMIT 2500
        """,
    ),
    (
        "gastronomia_vinhos",
        "Gastronomia, Queijos e Vinhos de Portugal",
        "gastronomia_vinhos",
        """
        SELECT DISTINCT ?item ?itemLabel ?itemDescription ?typeLabel ?adminLabel WHERE {
          {
            ?item wdt:P495 wd:Q45 ;
                  wdt:P31 ?type .
            VALUES ?type { wd:Q746549 wd:Q10943 wd:Q282 wd:Q182940 wd:Q2095 wd:Q192783 wd:Q7802 }
          } UNION {
            ?item wdt:P17 wd:Q45 ;
                  wdt:P31 ?type .
            VALUES ?type { wd:Q2140699 wd:Q1584209 }
          }
          OPTIONAL { ?item wdt:P131 ?admin . }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt". }
        }
        LIMIT 1500
        """,
    ),
    (
        "desporto_portugal",
        "Desporto Português (Clubes, Estádios e Provas)",
        "desporto_portugal",
        """
        SELECT DISTINCT ?item ?itemLabel ?itemDescription ?typeLabel ?adminLabel ?inception WHERE {
          ?item wdt:P17 wd:Q45 ;
                wdt:P31 ?type .
          VALUES ?type { wd:Q476028 wd:Q847017 wd:Q483110 wd:Q1154710 }
          OPTIONAL { ?item wdt:P131 ?admin . }
          OPTIONAL { ?item wdt:P571 ?inception . }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt". }
        }
        LIMIT 2000
        """,
    ),
    (
        "tradicoes_patrimonio_imaterial",
        "Tradições, Festas e Património Cultural de Portugal",
        "tradicoes_festas",
        """
        SELECT DISTINCT ?item ?itemLabel ?itemDescription ?typeLabel ?adminLabel WHERE {
          ?item wdt:P17|wdt:P495 wd:Q45 ;
                wdt:P31 ?type .
          VALUES ?type { wd:Q132241 wd:Q27020041 wd:Q82821 wd:Q15275719 wd:Q1197685 }
          OPTIONAL { ?item wdt:P131 ?admin . }
          SERVICE wikibase:label { bd:serviceParam wikibase:language "pt". }
        }
        LIMIT 1200
        """,
    ),
]


def _val(row: dict[str, Any], key: str) -> str:
    obj = row.get(key)
    if not isinstance(obj, dict):
        return ""
    return clean_text(obj.get("value", ""))


def _year(date_str: str) -> str:
    if not date_str:
        return ""
    if date_str.startswith("-"):
        return f"{date_str[1:5].lstrip('0') or '0'} a.C."
    if len(date_str) >= 4 and date_str[:4].isdigit():
        return date_str[:4]
    return ""


def _is_qid(label: str) -> bool:
    return bool(label) and label[0] == "Q" and label[1:].isdigit()


def run_sparql(client: httpx.Client, query: str, retries: int = 3) -> list[dict[str, Any]]:
    for attempt in range(retries):
        try:
            r = client.get(
                WIKIDATA_SPARQL,
                params={"query": query, "format": "json"},
                headers={"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"},
            )
            if r.status_code == 200:
                return r.json().get("results", {}).get("bindings", [])
            if r.status_code in (429, 500, 502, 503, 504):
                wait = 4 * (attempt + 1)
                print(f"    SPARQL HTTP {r.status_code}, a aguardar {wait}s...")
                time.sleep(wait)
                continue
            print(f"    SPARQL HTTP {r.status_code}: {r.text[:160]}")
            return []
        except (httpx.HTTPError, ValueError) as exc:
            wait = 5 * (attempt + 1)
            print(f"    SPARQL erro/JSON truncado ({type(exc).__name__}), tentativa {attempt + 1}/{retries}...")
            time.sleep(wait)
    return []


def aggregate_entity_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Agrupa múltiplas linhas SPARQL do mesmo QID numa ficha única sem perder atributos."""
    entities: dict[str, dict[str, Any]] = {}
    for row in rows:
        uri = _val(row, "item")
        qid = uri.rsplit("/", 1)[-1] if uri else ""
        label = _val(row, "itemLabel")
        if not qid or not label or _is_qid(label):
            continue
        ent = entities.setdefault(
            qid,
            {
                "qid": qid,
                "url": uri,
                "label": label,
                "description": _val(row, "itemDescription"),
                "admins": set(),
                "types": set(),
                "heritages": set(),
                "authors": set(),
                "directors": set(),
                "genres": set(),
                "notables": set(),
                "birth_places": set(),
                "locs": set(),
                "birth_year": "",
                "death_year": "",
                "inception_year": "",
                "pub_year": "",
                "date_year": "",
                "population": "",
                "area_km2": "",
            },
        )
        if not ent["description"]:
            ent["description"] = _val(row, "itemDescription")
        for col, target in (
            ("adminLabel", "admins"),
            ("typeLabel", "types"),
            ("occLabel", "types"),
            ("heritageLabel", "heritages"),
            ("authorLabel", "authors"),
            ("directorLabel", "directors"),
            ("genreLabel", "genres"),
            ("notableLabel", "notables"),
            ("birthPlaceLabel", "birth_places"),
            ("locLabel", "locs"),
        ):
            v = _val(row, col)
            if v and not _is_qid(v):
                ent[target].add(v)
        for col, target in (
            ("birth", "birth_year"),
            ("death", "death_year"),
            ("inception", "inception_year"),
            ("pubdate", "pub_year"),
            ("date", "date_year"),
        ):
            if not ent[target]:
                ent[target] = _year(_val(row, col))
        if not ent["population"]:
            pop = _val(row, "pop")
            if pop:
                try:
                    ent["population"] = str(int(float(pop)))
                except ValueError:
                    pass
        if not ent["area_km2"]:
            area = _val(row, "area")
            if area:
                try:
                    ent["area_km2"] = f"{float(area):.1f}"
                except ValueError:
                    pass
    return entities


def render_entity_card(ent: dict[str, Any], category_label: str) -> tuple[str, dict[str, Any]]:
    """Transforma uma entidade Wikidata numa ficha factual natural em pt-PT + dicionário `facts`."""
    label = ent["label"]
    desc = ent["description"]
    parts: list[str] = []
    if desc:
        parts.append(f"{label} ({category_label}): {desc.rstrip('.')}.")
    else:
        parts.append(f"{label} — {category_label}.")

    facts: dict[str, Any] = {
        "qid": ent["qid"],
        "entity": label,
        "category": category_label,
    }
    if desc:
        facts["description_pt"] = desc

    if ent["types"]:
        vals = sorted(ent["types"])[:4]
        facts["classification"] = vals
        parts.append(f"Classificação/função: {', '.join(vals)}.")
    if ent["heritages"]:
        vals = sorted(ent["heritages"])[:3]
        facts["heritage_status"] = vals
        parts.append(f"Estatuto patrimonial: {', '.join(vals)}.")
    if ent["admins"]:
        vals = sorted(ent["admins"])[:3]
        facts["location"] = vals
        parts.append(f"Localização administrativa em Portugal: {', '.join(vals)}.")
    if ent["locs"]:
        vals = sorted(ent["locs"])[:3]
        facts["place"] = vals
        parts.append(f"Local: {', '.join(vals)}.")
    if ent["authors"]:
        vals = sorted(ent["authors"])[:3]
        facts["author"] = vals
        parts.append(f"Autoria: {', '.join(vals)}.")
    if ent["directors"]:
        vals = sorted(ent["directors"])[:3]
        facts["director"] = vals
        parts.append(f"Realização: {', '.join(vals)}.")
    if ent["genres"]:
        vals = sorted(ent["genres"])[:4]
        facts["genre"] = vals
        parts.append(f"Género: {', '.join(vals)}.")
    if ent["notables"]:
        vals = sorted(ent["notables"])[:5]
        facts["notable_works"] = vals
        parts.append(f"Obras notáveis: {', '.join(vals)}.")
    if ent["birth_places"]:
        vals = sorted(ent["birth_places"])[:2]
        facts["birth_place"] = vals
        parts.append(f"Naturalidade: {', '.join(vals)}.")
    if ent["birth_year"] or ent["death_year"]:
        span = f"{ent['birth_year'] or '?'}–{ent['death_year'] or 'presente'}"
        facts["lifespan"] = span
        parts.append(f"Cronologia biográfica: {span}.")
    if ent["inception_year"]:
        facts["inception_year"] = ent["inception_year"]
        parts.append(f"Data de fundação/criação: {ent['inception_year']}.")
    if ent["pub_year"]:
        facts["publication_year"] = ent["pub_year"]
        parts.append(f"Ano de publicação/estreia: {ent['pub_year']}.")
    if ent["date_year"]:
        facts["year"] = ent["date_year"]
        parts.append(f"Data histórica: {ent['date_year']}.")
    if ent["population"]:
        facts["population"] = int(ent["population"])
        parts.append(f"População registada: {int(ent['population']):,} habitantes.".replace(",", " "))
    if ent["area_km2"]:
        facts["area_km2"] = float(ent["area_km2"])
        parts.append(f"Área aproximada: {ent['area_km2']} km².")

    return " ".join(parts), facts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=str(ROOT / "data/phase4/raw/wikidata_portugal.jsonl"),
        help="Ficheiro JSONL de saída.",
    )
    parser.add_argument("--delay", type=float, default=1.2, help="Pausa entre consultas SPARQL (segundos).")
    args = parser.parse_args()

    all_records: list[dict[str, Any]] = []
    seen_qids: set[str] = set()

    with httpx.Client(timeout=75.0, follow_redirects=True) as client:
        for domain, cat_label, slug, sparql in DOMAIN_QUERIES:
            print(f"→ Wikidata [{slug}] ({domain})...")
            rows = run_sparql(client, sparql)
            entities = aggregate_entity_rows(rows)
            added = 0
            for qid, ent in sorted(entities.items()):
                if qid in seen_qids:
                    continue
                # Exigir pelo menos descrição ou 1 atributo informativo além do rótulo
                has_info = bool(
                    ent["description"]
                    or ent["admins"]
                    or ent["heritages"]
                    or ent["authors"]
                    or ent["directors"]
                    or ent["notables"]
                    or ent["population"]
                    or ent["birth_year"]
                    or ent["inception_year"]
                    or ent["pub_year"]
                )
                if not has_info:
                    continue
                text, facts = render_entity_card(ent, cat_label)
                rec = make_record(
                    pillar="portugal_knowledge",
                    role="facts",
                    domain=domain,
                    title=ent["label"],
                    text=text,
                    facts=facts,
                    source=SOURCE_ID,
                    license_id="cc0-1.0",
                    tier="A",
                    url=ent["url"],
                    id_seed=f"{qid}:{domain}",
                )
                # Filtrar entidades com marcas pt-BR evidentes nas descrições da comunidade
                if rec.quality["pt_br_core"] or rec.quality["pre_ao90_hits"] > 0:
                    continue
                seen_qids.add(qid)
                all_records.append(rec.to_dict())
                added += 1
            print(f"   linhas SPARQL={len(rows)} | entidades={len(entities)} | aceites limpas={added}")
            time.sleep(args.delay)

    deduped, dropped = deduplicate_records(all_records)
    n_written = write_jsonl(args.out, deduped)
    summary = summarize_records(deduped)
    print("\n=== RESUMO WIKIDATA PORTUGAL (CC0-1.0) ===")
    print(f"Ficheiro: {args.out}")
    print(f"Registos escritos: {n_written} (duplicados removidos: {dropped})")
    print(f"Total palavras: {summary['total_words']:,} | pt-BR core: {summary['pt_br_core_pct']}% | pré-AO90: {summary['pre_ao90_per_1k_words']}/1k")
    print("Por domínio:", summary["by_domain"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
