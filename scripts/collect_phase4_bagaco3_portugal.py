#!/usr/bin/env python3
"""Mineiro temático de Portugal e Quotidiano sobre `duarteocarmo/bagaco3-shuffle` (Fase 4).

Percorre dezenas de shards baralhados do `Bagaço3-shuffle` (`34,6M` docs pt-PT) com bloqueio
legal estrito linha a linha (`license == 'odc-by-1.0'` e `source != 'finewiki'`, 0% `CC-BY-SA`),
filtros anti-boilerplate/anti-anúncio, `ptpt_score >= 0.92`, `0` marcas pt-BR e `0` hits pré-AO90,
classificando e estratificando os melhores documentos em **8 domínios de alto valor para Portugal**:

1. `pt_servicos_financas_pratico` (IRS, Finanças, SNS, Segurança Social, trabalho, arrendamento, consumo)
2. `pt_gastronomia_receitas_vinhos` (culinária portuguesa, receitas em pt-PT, vinhos DOC, queijos DOP)
3. `pt_regioes_viagens_patrimonio` (Lisboa, Porto, Minho, Douro, Beiras, Alentejo, Algarve, Açores, Madeira)
4. `pt_historia_narrativa_biografias` (história de Portugal, figuras, épocas, acontecimentos)
5. `pt_cultura_artes_musica_cinema` (Fado, literatura, cinema, teatro, arquitetura, museus, azulejos)
6. `pt_quotidiano_casa_familia_saude` (casa, bricolage, poupança, família, escola, saúde em pt-PT natural)
7. `pt_ciencia_tecnologia_economia` (ciência, tecnologia, energia, ambiente, economia portuguesa)
8. `pt_lingua_escrita_comunicacao` (língua portuguesa, escrita, leitura, livros, comunicação)

Uso:
    python3 scripts/collect_phase4_bagaco3_portugal.py --max-shards 30 --per-domain 3500
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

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

# Sinais de boilerplate web / comércio eletrónico / navegação a rejeitar
_BOILERPLATE_RE = re.compile(
    r"(?:política de cookies|aceitar todos os cookies|subscreva a nossa newsletter|"
    r"adicionar ao carrinho|portes grátis|iva incluído|comprar agora|iniciar sessão|"
    r"esqueceu-se da palavra-passe|todos os direitos reservados|partilhar no facebook|"
    r"publicidade\s*\n|ler mais\s*\.\.\.|comentários fechados)",
    re.I,
)

# Classificador temático de alta precisão (exige >= 2 sinais distintos do domínio)
DOMAIN_PATTERNS: dict[str, tuple[re.Pattern[str], int]] = {
    "pt_servicos_financas_pratico": (
        re.compile(
            r"\b(?:portal das finanças|autoridade tributária|e-fatura|segurança social|sns\s*24|"
            r"cartão de cidadão|chave móvel digital|código do trabalho|recibos verdes|certificados de aforro|"
            r"subsídio de desemprego|licença parental|arrendamento urbano|condomínio|livro de reclamações|"
            r"banco de portugal|imt\b|inspeção periódica|via verde|iuc\b|imi\b|irs\b|deco\b|erse\b|anacom\b|"
            r"tarifa social|pensão de velhice|salário mínimo nacional|isenção de iva|junta de freguesia)\b",
            re.I,
        ),
        2,
    ),
    "pt_gastronomia_receitas_vinhos": (
        re.compile(
            r"\b(?:bacalhau|azeite virgem|alho-francês|caldo verde|cozido à portuguesa|francesinha|"
            r"cataplana|açorda|migas|pastel de nata|pastéis de nata|ovos moles|pão de ló|doçaria conventual|"
            r"queijo da serra|vinho do porto|vinho verde|castas portuguesas|touriga nacional|alvarinho|"
            r"refogado|lume brando|forno pré-aquecido|frigideira|tacho|cozer|estufar|grelhar|temperar com sal|"
            r"coentros|orégãos|salsa picada|broa de milho|enchidos|alheira|chouriço|farinha de trigo)\b",
            re.I,
        ),
        3,
    ),
    "pt_regioes_viagens_patrimonio": (
        re.compile(
            r"\b(?:lisboa|porto|coimbra|braga|guimarães|évora|faro|aveiro|viseu|viana do castelo|"
            r"bragança|miranda do douro|sintra|óbidos|tomar|alcobaça|batalha|mafra|setúbal|arrábida|"
            r"alentejo|algarve|minho|trás-os-montes|douro|serra da estrela|açores|são miguel|terceira|"
            r"ilha do pico|madeira|funchal|porto santo|gerês|peneda-gerês|costa vicentina|ria formosa|"
            r"aldeias históricas|aldeias do xisto|património mundial|miradouro|trilho|roteiro|castelo de)\b",
            re.I,
        ),
        3,
    ),
    "pt_historia_narrativa_biografias": (
        re.compile(
            r"\b(?:história de portugal|d\.\s*afonso henriques|aljubarrota|descobrimentos|"
            r"tratado de tordesilhas|vasco da gama|pedro álvares cabral|restauração da independência|"
            r"terramoto de 1755|marquês de pombal|invasões francesas|revolução liberal|implantação da república|"
            r"estado novo|25 de abril|revolução dos cravos|salgueiro maia|aristides de sousa mendes|"
            r"dinastia de avis|dinastia de bragança|século xvi|século xviii|século xix|monarquia portuguesa)\b",
            re.I,
        ),
        2,
    ),
    "pt_cultura_artes_musica_cinema": (
        re.compile(
            r"\b(?:fado|guitarra portuguesa|amália rodrigues|carlos paredes|cante alentejano|"
            r"zeca afonso|sérgio godinho|luís de camões|os lusíadas|fernando pessoa|eça de queirós|"
            r"josé saramago|sophia de mello breyner|florbela espanca|camilo castelo branco|agustina bessa-luís|"
            r"antónio lobo antunes|lídia jorge|miguel torga|gil vicente|manoel de oliveira|paula rego|"
            r"siza vieira|souto de moura|bordalo pinheiro|azulejaria|estilo manuelino|gulbenkian|serralves)\b",
            re.I,
        ),
        2,
    ),
    "pt_quotidiano_casa_familia_saude": (
        re.compile(
            r"\b(?:frigorífico|máquina de lavar|pequeno-almoço|casa de banho|telemóvel|autocarro|"
            r"comboio|passe mensal|fatura da eletricidade|isolamento térmico|humidade nas paredes|"
            r"poupança familiar|orçamento mensal|médico de família|centro de saúde|farmácia|"
            r"higiene do sono|alimentação saudável|reciclagem|ecoponto|horta urbana|jardim|bricolage|"
            r"escola pública|ensino secundário|universidade portuguesa|crianças|animais de estimação)\b",
            re.I,
        ),
        3,
    ),
    "pt_ciencia_tecnologia_economia": (
        re.compile(
            r"\b(?:investigação científica|universidade de lisboa|universidade do porto|universidade de coimbra|"
            r"universidade do minho|técnico lisboa|fct\b|energias renováveis|energia eólica|fotovoltaico|"
            r"economia azul|cortiça|montado|floresta autóctone|biodiversidade|inteligência artificial|"
            r"cibersegurança|transição digital|exportações portuguesas|inovação tecnológica|startups em portugal|"
            r"alterações climáticas|sustentabilidade|oceanografia|biotecnologia)\b",
            re.I,
        ),
        3,
    ),
    "pt_lingua_escrita_comunicacao": (
        re.compile(
            r"\b(?:língua portuguesa|português europeu|acordo ortográfico|gramática portuguesa|"
            r"ortografia|pronome clítico|conjuntivo|infinitivo pessoal|etimologia|dicionário|"
            r"expressão idiomática|provérbio português|mirandês|galego-português|literatura infantil|"
            r"plano nacional de leitura|biblioteca municipal|redação formal|pontuação|vírgula|crase)\b",
            re.I,
        ),
        2,
    ),
}


def classify_portugal_domain(text: str, category: str) -> str | None:
    """Devolve o domínio português mais forte (se atingir o limiar de sinais distintos)."""
    best_dom: str | None = None
    best_score = 0
    for dom, (pat, min_distinct) in DOMAIN_PATTERNS.items():
        hits = {m.group(0).lower() for m in pat.finditer(text)}
        if len(hits) >= min_distinct and len(hits) > best_score:
            best_score = len(hits)
            best_dom = dom
    return best_dom


def is_clean_prose(text: str) -> bool:
    """Garante prosa limpa e legível (sem menus, boilerplate de cookies, listas de URLs ou ruído)."""
    if _BOILERPLATE_RE.search(text):
        return False
    if text.count("http://") + text.count("https://") > 2:
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    # Rejeitar páginas constituídas maioritariamente por linhas curtas tipo menu/tabela
    short_lines = sum(1 for ln in lines if len(ln.split()) < 6)
    if len(lines) >= 6 and (short_lines / len(lines)) > 0.55:
        return False
    # Exigir pontuação de frase normal e proporção saudável de letras
    if text.count(".") + text.count("?") + text.count("!") < 3:
        return False
    alpha_ratio = sum(c.isalpha() or c.isspace() for c in text) / max(1, len(text))
    if alpha_ratio < 0.84:
        return False
    # Rejeitar GRITOS EM MAIÚSCULAS
    letters = [c for c in text if c.isalpha()]
    if letters and (sum(c.isupper() for c in letters) / len(letters)) > 0.22:
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "data/phase4/raw/bagaco3_portugal_deep.jsonl"))
    parser.add_argument("--cache-dir", default=str(ROOT / "data/phase4/cache/hf"))
    parser.add_argument("--start-shard", type=int, default=5, help="Primeiro shard train (0–4 já foram lidos no passe geral).")
    parser.add_argument("--max-shards", type=int, default=26, help="Número máximo de shards train a analisar.")
    parser.add_argument("--per-domain", type=int, default=3500, help="Teto de documentos limpos por domínio.")
    parser.add_argument("--max-total", type=int, default=24000, help="Teto global de documentos limpos.")
    parser.add_argument("--skip-domains", nargs="*", default=[], help="Domínios já saturados a ignorar.")
    args = parser.parse_args()
    skip_domains = set(args.skip_domains)

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    files = sorted(api.list_repo_files(repo_id="duarteocarmo/bagaco3-shuffle", repo_type="dataset"))
    train_shards = [f for f in files if f.startswith("train/") and f.endswith(".parquet")]
    selected = train_shards[args.start_shard : args.start_shard + args.max_shards]
    print(f"A minerar {len(selected)} shards do Bagaço3-shuffle (train[{args.start_shard}:{args.start_shard + len(selected)}])...")

    records: list[dict[str, Any]] = []
    dom_counts: Counter[str] = Counter()
    skipped_license = 0
    scanned_rows = 0

    for s_idx, shard in enumerate(selected, start=1):
        if len(records) >= args.max_total or all(dom_counts[d] >= args.per_domain for d in DOMAIN_PATTERNS):
            break
        p = Path(
            hf_hub_download(
                repo_id="duarteocarmo/bagaco3-shuffle",
                filename=shard,
                repo_type="dataset",
                cache_dir=str(cache_dir),
            )
        )
        pf = pq.ParquetFile(p)
        cols = ["text", "source", "license", "ptpt_score", "educational_score", "category", "url", "date"]
        shard_added = 0
        for batch in pf.iter_batches(batch_size=4096, columns=cols):
            if len(records) >= args.max_total:
                break
            for r_idx, row in enumerate(batch.to_pylist()):
                scanned_rows += 1
                src = str(row.get("source") or "").lower()
                lic = str(row.get("license") or "").lower()
                if src == "finewiki" or "sa" in lic or lic != "odc-by-1.0":
                    skipped_license += 1
                    continue
                edu = int(row.get("educational_score") or 0)
                pt_score = float(row.get("ptpt_score") or 0.0)
                if edu < 2 or pt_score < 0.92:
                    continue
                raw_txt = row.get("text") or ""
                # Pré-filtro rápido por comprimento em caracteres antes de limpar/regex
                if len(raw_txt) < 480 or len(raw_txt) > 9500:
                    continue
                dom = classify_portugal_domain(raw_txt, str(row.get("category") or ""))
                if not dom or dom in skip_domains or dom_counts[dom] >= args.per_domain:
                    continue
                txt = clean_text(raw_txt)
                wc = len(txt.split())
                if wc < 85 or wc > 1300:
                    continue
                if not is_clean_prose(txt) or not looks_portuguese(txt, min_words=25):
                    continue
                rec = make_record(
                    pillar="ptpt_web_grounding",
                    role="grounding",
                    domain=dom,
                    title=f"Portugal / Quotidiano pt-PT ({dom}, edu={edu})",
                    text=txt,
                    facts={
                        "bagaco_source": src,
                        "category": clean_text(str(row.get("category") or "")),
                        "educational_score": edu,
                        "ptpt_score": round(pt_score, 4),
                        "date": str(row.get("date") or "")[:10],
                    },
                    source="duarteocarmo/bagaco3-shuffle",
                    license_id="odc-by",
                    tier="B",
                    url=str(row.get("url") or ""),
                    id_seed=f"bagaco3_pt:{shard}:{scanned_rows}",
                )
                if not rec.quality["is_clean_ptpt"] or not rec.quality["is_clean_ao90"]:
                    continue
                records.append(rec.to_dict())
                dom_counts[dom] += 1
                shard_added += 1
                if len(records) >= args.max_total:
                    break
        # Remover shard da cache após processar para poupar espaço em disco
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
        print(
            f"  [{s_idx:2d}/{len(selected)}] {shard} -> +{shard_added:4d} (total={len(records):5d}, lidos={scanned_rows:,}, "
            f"finewiki/non-odc blq={skipped_license:,}) | {dict(dom_counts.most_common(4))}"
        )

    deduped, dropped = deduplicate_records(records)
    n_written = write_jsonl(args.out, deduped)
    summary = summarize_records(deduped)
    print("\n=== RESUMO MINEIRO PORTUGAL & QUOTIDIANO (BAGAÇO3-SHUFFLE) ===")
    print(f"Ficheiro: {args.out}")
    print(f"Registos escritos: {n_written:,} (duplicados removidos: {dropped:,})")
    print(f"Total palavras: {summary['total_words']:,} | pt-BR core: {summary['pt_br_core_pct']}% | pré-AO90: {summary['pre_ao90_per_1k_words']}/1k")
    print("Por domínio:", summary["by_domain"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
