#!/usr/bin/env python3
"""Recolhedor complementar de fontes oficiais abertas `CC BY 4.0` (Fase 4 — `CAMÕES-35B`).

Recolhe duas fontes limpas de elevado valor prático e cultural para Portugal:
1. **Your Europe (`europa.eu/youreurope/citizens` & `business`, `CC BY 4.0` / Decisão 2011/833/UE,
   Tier `A`)**: guias oficiais em português europeu contemporâneo e linguagem clara sobre direitos
   dos cidadãos e empresas na UE (viagens, passageiros aéreos/ferroviários, compras e garantias,
   saúde/CESD, contas bancárias, trabalho, reformas, residência, veículos, IVA e PME).
   Filtrado estritamente por `0` pt-BR e `0` pré-AO90.
2. **dados.gov.pt — datasets culturais e cívicos adicionais (`cc-by-4.0`, Tier `A`)**:
   - Aldeias Históricas de Portugal (`aldeias-historicas`)
   - Aldeias do Xisto (`aldeias-de-xisto`)
   - Equipamentos Culturais de Cascais (`geocascais-equipamentocultural`)
   - Festivais de Música em Portugal (`Arquivo.pt` / `dados.gov.pt`)
   - Festivais de Cinema em Portugal (`Arquivo.pt` / `dados.gov.pt`)
   - Serviços e Aplicações da Administração Pública / ePortugal (`Arquivo.pt` / `dados.gov.pt`)

Uso:
    python3 scripts/collect_phase4_youreurope_and_dadosgov.py
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urldefrag

import httpx
from bs4 import BeautifulSoup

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

USER_AGENT = "ProjetoCamoes/1.0 (+https://github.com/projeto-camoes; open-source pt-PT research)"

YOUR_EUROPE_INDEX_URLS: list[tuple[str, str]] = [
    ("https://europa.eu/youreurope/citizens/index_pt.htm", "citizens"),
    ("https://europa.eu/youreurope/business/index_pt.htm", "business"),
]

# Boilerplate de navegação/rodapé do portal Your Europe a ignorar
BOILERPLATE_RE = re.compile(
    r"^(?:esta página foi útil|ajude-nos a melhorar|precisa de aconselhamento|ir para o conteúdo|"
    r"última verificação|sobre a sua europa|partilhar esta página|imprimir esta página|"
    r"voltar ao topo|saiba mais|contacte os serviços|ligação externa|abrir ligação|"
    r"informação disponível nas seguintes línguas|línguas disponíveis|escolha o país)",
    re.IGNORECASE,
)

EXTRA_DADOS_GOV: list[dict[str, str]] = [
    {
        "slug": "aldeias-historicas",
        "kind": "aldeias",
        "domain": "turismo_regioes",
        "label": "Aldeia Histórica de Portugal",
        "pillar": "portugal_culture_heritage",
    },
    {
        "slug": "aldeias-de-xisto",
        "kind": "aldeias",
        "domain": "turismo_regioes",
        "label": "Aldeia do Xisto",
        "pillar": "portugal_culture_heritage",
    },
    {
        "slug": "geocascais-equipamentocultural",
        "kind": "cascais",
        "domain": "museus_teatros_cultura",
        "label": "Equipamento Cultural de Cascais",
        "pillar": "portugal_culture_heritage",
    },
    {
        "slug": "festivais-de-musica-em-portugal-websites-e-historico-de-versoes-no-arquivo-pt",
        "kind": "arquivo_pt",
        "domain": "cultura_artes_musica_cinema",
        "label": "Festival de Música em Portugal",
        "pillar": "portugal_culture_heritage",
    },
    {
        "slug": "cinema-em-portugal-websites-e-historico-no-arquivo-pt",
        "kind": "arquivo_pt",
        "domain": "cultura_artes_musica_cinema",
        "label": "Festival de Cinema em Portugal",
        "pillar": "portugal_culture_heritage",
    },
    {
        "slug": "servicos-e-aplicacoes-da-administracao-publica-websites-e-historico-no-arquivo-pt",
        "kind": "arquivo_pt",
        "domain": "servicos_publicos_pt",
        "label": "Serviço Público Digital de Portugal",
        "pillar": "portugal_institutions_law",
    },
]


def _discover_your_europe_urls(client: httpx.Client) -> list[tuple[str, str]]:
    """Descobre páginas `_pt.htm` únicas sob `citizens/` e `business/`."""
    seen: set[str] = set()
    urls: list[tuple[str, str]] = []
    for index_url, section in YOUR_EUROPE_INDEX_URLS:
        resp = client.get(index_url)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for a in soup.find_all("a", href=True):
            href = urldefrag(urljoin(index_url, a["href"]))[0]
            if f"/youreurope/{section}/" not in href or not href.endswith("_pt.htm"):
                continue
            # Ignorar a raiz, páginas de contacto/ajuda/mapa do site ou FAQs vazias
            if any(
                skip in href
                for skip in (
                    f"/youreurope/{section}/index_pt.htm",
                    "/help-advice/",
                    "/sitemap/",
                    "/contact/",
                    "/national-contact-points/",
                    "/feedback/",
                )
            ):
                continue
            if href not in seen:
                seen.add(href)
                urls.append((href, section))
    return urls


def _extract_your_europe_sections(html: str, url: str) -> list[tuple[str, str]]:
    """Extrai secções textuais limpas (título, texto) de uma página Your Europe."""
    soup = BeautifulSoup(html, "html.parser")
    # Remover elementos de navegação, rodapé, scripts, botões e caixas de feedback
    for tag in soup.find_all(
        ["script", "style", "nav", "header", "footer", "aside", "form", "button", "noscript", "svg"]
    ):
        tag.decompose()
    for sel in (
        ".ecl-breadcrumb",
        ".ecl-site-header",
        ".ecl-site-footer",
        ".ecl-social-media-share",
        ".ecl-page-header__meta",
        ".ye-feedback",
        ".feedback",
        "#cookie-consent-banner",
    ):
        for el in soup.select(sel):
            el.decompose()

    main = soup.find("main") or soup.find("article") or soup.body
    if main is None:
        return []

    h1_el = main.find("h1") or soup.find("h1")
    page_title = clean_text(h1_el.get_text(" ", strip=True)) if h1_el else ""
    if not page_title or len(page_title) < 4:
        return []

    # Percorrer headings e blocos de texto ordenados
    sections: list[tuple[str, list[str]]] = []
    current_heading = page_title
    current_blocks: list[str] = []

    for el in main.find_all(["h2", "h3", "p", "li"]):
        # Evitar duplicar <p> que já está dentro de <li>
        if el.name == "p" and el.find_parent("li") is not None:
            continue
        txt = clean_text(re.sub(r"\s+", " ", el.get_text(" ", strip=True)))
        if not txt or len(txt) < 12:
            continue
        if BOILERPLATE_RE.match(txt):
            continue
        if el.name in ("h2", "h3"):
            if current_blocks:
                sections.append((current_heading, current_blocks))
            current_heading = f"{page_title} — {txt}" if txt != page_title else page_title
            current_blocks = []
        else:
            if len(txt) < 25 and el.name == "li":
                continue
            prefix = "- " if el.name == "li" else ""
            current_blocks.append(f"{prefix}{txt}")

    if current_blocks:
        sections.append((current_heading, current_blocks))

    # Empacotar secções em blocos de 80..650 palavras
    out: list[tuple[str, str]] = []
    buf_title = page_title
    buf_parts: list[str] = []
    buf_words = 0

    for sec_title, blocks in sections:
        sec_text = "\n".join(blocks)
        w = len(sec_text.split())
        if w < 18:
            continue
        if buf_parts and buf_words + w > 550:
            if buf_words >= 65:
                out.append((buf_title, f"{buf_title}\n\n" + "\n\n".join(buf_parts)))
            buf_title = sec_title
            buf_parts = [sec_text]
            buf_words = w
        else:
            if not buf_parts:
                buf_title = sec_title
            header_prefix = "" if sec_title == buf_title else f"{sec_title.split(' — ')[-1]}:\n"
            buf_parts.append(header_prefix + sec_text)
            buf_words += w

    if buf_parts and buf_words >= 65:
        out.append((buf_title, f"{buf_title}\n\n" + "\n\n".join(buf_parts)))

    return out


def collect_your_europe(max_pages: int = 380, max_workers: int = 6) -> list[dict[str, Any]]:
    """Recolhe guias práticos oficiais Your Europe em pt-PT (`CC BY 4.0`)."""
    print("\n=== 1) Your Europe — Cidadãos e Empresas UE em pt-PT (CC BY 4.0) ===")
    with httpx.Client(timeout=25.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        discovered = _discover_your_europe_urls(client)
    print(f"  Páginas pt-PT descobertas: {len(discovered)} (limite={max_pages})")
    targets = discovered[:max_pages]

    def _fetch_one(item: tuple[str, str]) -> tuple[str, str, list[tuple[str, str]]]:
        url, section = item
        try:
            with httpx.Client(
                timeout=20.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}
            ) as c:
                r = c.get(url)
                if r.status_code != 200:
                    return url, section, []
                return url, section, _extract_your_europe_sections(r.text, url)
        except Exception:
            return url, section, []

    records: list[dict[str, Any]] = []
    pages_ok = 0
    rejected_br = 0
    rejected_ao90 = 0

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_fetch_one, item) for item in targets]
        for idx, fut in enumerate(as_completed(futures), start=1):
            url, section, secs = fut.result()
            if secs:
                pages_ok += 1
            # Extrair categoria da URL
            parts = [p for p in url.split(f"/{section}/")[-1].split("/") if p and not p.endswith(".htm")]
            topic = parts[0] if parts else section
            pillar = (
                "ptpt_web_grounding"
                if section == "citizens"
                else "portugal_institutions_law"
            )
            for s_idx, (title, body) in enumerate(secs):
                wc = len(body.split())
                if wc < 50 or wc > 900:
                    continue
                if not looks_portuguese(body):
                    continue
                rec = make_record(
                    pillar=pillar,
                    role="grounding",
                    domain=f"youreurope_{section}_{topic}",
                    text=body,
                    source="external/eu-your-europe-pt",
                    license_id="cc-by-4.0",
                    tier="A",
                    title=title,
                    url=url,
                    facts={
                        "section": section,
                        "topic": topic,
                        "chunk_index": s_idx,
                    },
                    id_seed=f"{url}#{s_idx}",
                )
                if rec.quality["pt_br_hits"] > 0:
                    rejected_br += 1
                    continue
                if rec.quality["pre_ao90_hits"] > 0:
                    rejected_ao90 += 1
                    continue
                records.append(rec.to_dict())
            if idx % 60 == 0 or idx == len(targets):
                print(
                    f"  Progresso Your Europe: {idx}/{len(targets)} páginas "
                    f"(válidas={pages_ok}, blocos limpos={len(records)}, "
                    f"rej_br={rejected_br}, rej_ao90={rejected_ao90})"
                )

    print(
        f"  Your Europe concluído: {len(records)} secções limpas de {pages_ok} páginas "
        f"(0 pt-BR, 0 pré-AO90)"
    )
    return records


def _row_get(row: dict[str, str], *prefixes: str) -> str:
    for k, v in row.items():
        if not v:
            continue
        kl = (k or "").strip().lower()
        for p in prefixes:
            if kl == p.lower() or kl.startswith(p.lower()):
                val = clean_text(v)
                if val and val.lower() not in ("null", "none", "nan", "n/a", "-", "0"):
                    return val
    return ""


def _build_dados_gov_card(row: dict[str, str], spec: dict[str, str]) -> tuple[str, str] | None:
    kind = spec["kind"]
    label = spec["label"]
    if kind == "aldeias":
        name = _row_get(row, "Denominacao")
        if not name:
            return None
        freg = _row_get(row, "Freguesia")
        conc = _row_get(row, "Concelho")
        dist = _row_get(row, "Distrito")
        nuts3 = _row_get(row, "NUTSIII")
        nuts2 = _row_get(row, "NUTSII")
        rede = _row_get(row, "RedeAldeias") or label
        ent = _row_get(row, "EntidadeGestora")
        ert = _row_get(row, "ERT")
        parts = [f"{name} integra a rede {rede} em Portugal."]
        loc_bits = [b for b in [f"freguesia de {freg}" if freg else "", f"concelho de {conc}" if conc else "", f"distrito de {dist}" if dist else ""] if b]
        if loc_bits:
            parts.append("Situa-se na " + ", ".join(loc_bits) + ".")
        reg_bits = [b for b in [nuts3, nuts2, ert] if b]
        if reg_bits:
            parts.append("Enquadramento regional: " + "; ".join(reg_bits) + ".")
        if ent:
            parts.append(f"Entidade gestora: {ent}.")
        return name, " ".join(parts)

    if kind == "cascais":
        name = _row_get(row, "nome")
        if not name:
            return None
        tipo = _row_get(row, "tipo")
        freg = _row_get(row, "freguesia")
        local = _row_get(row, "local")
        rua = _row_get(row, "rua")
        horario = _row_get(row, "horario_funcionamento")
        parts = [f"{name} é um equipamento cultural no concelho de Cascais."]
        if tipo:
            parts.append(f"Tipologia: {tipo}.")
        loc_bits = [b for b in [f"freguesia de {freg}" if freg else "", local, rua] if b]
        if loc_bits:
            parts.append("Localização: " + ", ".join(loc_bits) + ".")
        if horario:
            parts.append(f"Horário de referência: {horario}.")
        return name, " ".join(parts)

    if kind == "arquivo_pt":
        name = _row_get(row, "Nome, entidade")
        if not name or len(name) < 3:
            return None
        tema = _row_get(row, "Tema (Subject)")
        sigla = _row_get(row, "Sigla (Title 2)")
        if sigla.startswith("http"):
            sigla = ""
        inicio = _row_get(row, "Data, início")
        fim = _row_get(row, "Data, fim")
        loc = _row_get(row, "Localidade (Spatial Coverage 1)")
        conc = _row_get(row, "Concelho Localidade")
        dist = _row_get(row, "Distrito (Spatial Coverage 3)")
        desc1 = _row_get(row, "Elemento de descrição (Description 1")
        desc2 = _row_get(row, "Elemento de descrição (Description 2")
        desc3 = _row_get(row, "Elemento de descrição (Description 3")
        parts = [f"{name}" + (f" ({sigla})" if sigla else "") + f" — {label}."]
        if tema:
            parts.append(f"Área temática: {tema}.")
        loc_bits = [b for b in [loc, conc if conc != loc else "", dist if dist not in (loc, conc) else ""] if b]
        if loc_bits:
            parts.append("Localização em Portugal: " + ", ".join(loc_bits) + ".")
        if inicio or fim:
            if inicio and fim and inicio != fim:
                parts.append(f"Período registado: {inicio} a {fim}.")
            else:
                parts.append(f"Ano/data de referência: {inicio or fim}.")
        descs = [d for d in (desc1, desc2, desc3) if d and not d.startswith("http")]
        # Regra 3: descartar fichas-stub sem localização, período nem descrição substantiva
        if not (loc_bits or descs or inicio or fim):
            return None
        if descs:
            parts.append("Descrição: " + " | ".join(descs) + ".")
        return name, " ".join(parts)

    return None


def collect_extra_dados_gov() -> list[dict[str, Any]]:
    """Recolhe os 6 datasets culturais e cívicos adicionais `CC-BY` de `dados.gov.pt`."""
    print("\n=== 2) dados.gov.pt — Aldeias, Equipamentos Culturais, Festivais & ePortugal (CC-BY) ===")
    records: list[dict[str, Any]] = []
    with httpx.Client(timeout=25.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        for spec in EXTRA_DADOS_GOV:
            slug = spec["slug"]
            try:
                meta = client.get(f"https://dados.gov.pt/api/1/datasets/{slug}/").json()
            except Exception as e:
                print(f"  [AVISO] Falha API {slug}: {e}")
                continue
            raw_lic = (meta.get("license") or "").lower()
            if raw_lic not in ("cc-by", "cc-by-4.0", "cc-zero", "cc0", "cc0-1.0"):
                print(f"  [BLOQUEADO] {slug}: licença {raw_lic!r} não permissiva")
                continue
            lic_id = "cc0-1.0" if "zero" in raw_lic or "cc0" in raw_lic else "cc-by-4.0"
            csv_res = [r for r in meta.get("resources", []) if (r.get("format") or "").lower() == "csv"]
            if not csv_res:
                print(f"  [AVISO] {slug}: sem recurso CSV")
                continue
            try:
                resp = client.get(csv_res[0]["url"])
                resp.raise_for_status()
            except Exception as e:
                print(f"  [AVISO] Falha CSV {slug}: {e}")
                continue
            text = resp.content.decode("utf-8-sig", errors="replace")
            first = text.splitlines()[0] if text.splitlines() else ""
            delim = ";" if first.count(";") > first.count(",") else ","
            rows = list(csv.DictReader(io.StringIO(text), delimiter=delim))
            kept = 0
            for idx, row in enumerate(rows):
                card = _build_dados_gov_card(row, spec)
                if card is None:
                    continue
                name, body = card
                wc = len(body.split())
                if wc < 8 or wc > 350:
                    continue
                rec = make_record(
                    pillar=spec["pillar"],
                    role="facts",
                    domain=spec["domain"],
                    text=body,
                    source="external/dados-gov-pt-cultura-patrimonio",
                    license_id=lic_id,
                    tier="A",
                    title=name,
                    url=f"https://dados.gov.pt/pt/datasets/{slug}/",
                    facts={"dados_gov_slug": slug, "row_index": idx},
                    id_seed=f"{slug}#{idx}#{name}",
                )
                if rec.quality["pt_br_hits"] > 0:
                    continue
                records.append(rec.to_dict())
                kept += 1
            print(f"  {slug}: {kept} fichas limpas (de {len(rows)} linhas, {lic_id})")
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description="Recolhe Your Europe (pt-PT CC BY 4.0) e datasets extra dados.gov.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "data/phase4/raw/youreurope_and_dadosgov_extra.jsonl")
    ap.add_argument("--max-pages", type=int, default=380)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    all_recs: list[dict[str, Any]] = []
    all_recs.extend(collect_your_europe(max_pages=args.max_pages, max_workers=args.workers))
    all_recs.extend(collect_extra_dados_gov())

    deduped, dups = deduplicate_records(all_recs)
    write_jsonl(args.out, deduped)
    summary = summarize_records(deduped)
    summary["duplicates_removed"] = dups
    summary["elapsed_seconds"] = round(time.time() - t0, 1)

    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== RESUMO YOUR EUROPE + DADOS.GOV.PT EXTRA ===")
    print(f"Total único: {len(deduped):,} registos ({dups:,} duplicados removidos)")
    print(f"Total palavras: {summary['total_words']:,} (média {summary['mean_words_per_record']} pal/reg)")
    print(f"pt-BR rate (all): {summary['pt_br_all_pct']}% | pré-AO90/1k: {summary['pre_ao90_per_1k_words']}")
    print(f"Por fonte: {summary['by_source']}")
    print(f"Por pilar: {summary['by_pillar']}")
    print(f"Guardado em: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
