#!/usr/bin/env python3
"""Consolida, valida, deduplica e descontamina todo o corpus da Fase 4 (`CAMÕES-35B`).

Lê todos os ficheiros recolhidos em `data/phase4/raw/*.jsonl` + o banco de sementes culturais
curadas (`data/seeds/phase4_portugal_culture_seeds.jsonl`), valida 100% dos registos contra o
registo de fontes (`configs/data/phase4_35b_sources.yaml`), deduplica globalmente, executa
descontaminação de *13-grams* contra TODOS os benchmarks do placar 9B + 35B (incluindo
descontaminação por entidade para `SAUDADE-SFT` contra `saudade-pt`) e grava:

- `data/phase4/curated/<pillar>.jsonl` (um ficheiro limpo por pilar)
- `data/phase4/manifest.json` (inventário auditável completo)

Uso:
    python3 scripts/build_phase4_master_corpus.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camoes.data.decontamination import find_contaminated_examples, normalize_for_ngrams  # noqa: E402
from camoes.data.phase4_collector import (  # noqa: E402
    PILLARS,
    clean_text,
    deduplicate_records,
    make_record,
    read_jsonl,
    summarize_records,
    write_jsonl,
)
from camoes.data.source_registry import load_source_registry  # noqa: E402

EVAL_HF_DATASETS: list[str] = [
    "amalia-llm/pt_text_completion",
    "amalia-llm/alba_mcq",
    "amalia-llm/cultura-viva-pt-mcq",
    "amalia-llm/pt_exams",
    "amalia-llm/P3B3",
    "amalia-llm/math-500-ptpt",
    "amalia-llm/xstest_ptpt",
    "amalia-llm/saudade-pt",
    "amalia-llm/IFEval-mt-pt",
    "amalia-llm/sst_pt-pt",
    "amalia-llm/CARAVELA",
    "JigSawPT/ptpt-failure-set-gate",
    "duarteocarmo/portugal-basic-qa-ptcore",
    "ai-lugon/exames-nacionais-ptpt",
    "jgalego/bfcl-pt-pt",
    "NOVA-vision-language/calame-pt",
    "duarteocarmo/ptcore-eval",
    "amalia-llm/hendrycks-math-ptpt",
    "amalia-llm/aime-2024-ptpt",
    "amalia-llm/aime-1983-2024-ptpt",
    "amalia-llm/SCIERC-PT",
]


def _extract_strings_from_obj(obj: Any, out: list[str], depth: int = 0) -> None:
    if depth > 4 or obj is None:
        return
    if isinstance(obj, str):
        s = obj.strip()
        if len(s) >= 20:
            out.append(s)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("id", "url", "image", "image_path", "license", "source"):
                continue
            _extract_strings_from_obj(v, out, depth + 1)
    elif isinstance(obj, list):
        for item in obj[:20]:
            _extract_strings_from_obj(item, out, depth + 1)


def load_eval_benchmark_texts(cache_dir: Path) -> tuple[list[str], set[str], dict[str, int]]:
    """Carrega textos de todos os benchmarks locais e do HF Hub para descontaminação 13-gram.

    Devolve `(benchmark_texts, saudade_entities_norm, per_benchmark_counts)`.
    """
    bench_texts: list[str] = []
    saudade_entities: set[str] = set()
    counts: dict[str, int] = {}

    # 1. Benchmarks locais
    for local_path in sorted((ROOT / "data/benchmarks").rglob("*.jsonl")):
        local_strs: list[str] = []
        for row in read_jsonl(local_path):
            _extract_strings_from_obj(row, local_strs)
        bench_texts.extend(local_strs)
        counts[str(local_path.relative_to(ROOT))] = len(local_strs)

    # 2. Benchmarks do HF Hub (parquet/jsonl direto, verificando refs/convert/parquet primeiro)
    api = HfApi()
    for repo_id in EVAL_HF_DATASETS:
        try:
            rev = "main"
            data_files: list[str] = []
            for cand_rev in ("refs/convert/parquet", "main"):
                try:
                    files = sorted(api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=cand_rev))
                    pqs = [f for f in files if f.endswith(".parquet")]
                    if pqs:
                        data_files = pqs
                        rev = cand_rev
                        break
                    if cand_rev == "main":
                        data_files = [
                            f
                            for f in files
                            if f.endswith((".jsonl", ".json"))
                            and not f.lower().endswith(("readme.md", "dataset_infos.json"))
                        ]
                except Exception:  # noqa: BLE001
                    continue
            repo_strs: list[str] = []
            for df in data_files[:12]:
                p = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=df,
                        repo_type="dataset",
                        revision=rev,
                        cache_dir=str(cache_dir),
                    )
                )
                if df.endswith(".parquet"):
                    pf = pq.ParquetFile(p)
                    # Ignorar colunas binárias pesadas (imagens do CARAVELA) — só colunas textuais
                    text_cols = [
                        f.name
                        for f in pf.schema_arrow
                        if not any(tag in str(f.type).lower() for tag in ("binary", "struct<bytes"))
                        and f.name.lower() not in ("image", "images", "img")
                    ]
                    for batch in pf.iter_batches(batch_size=2048, columns=text_cols or None):
                        for row in batch.to_pylist():
                            _extract_strings_from_obj(row, repo_strs)
                            if repo_id == "amalia-llm/saudade-pt":
                                for ek in ("entity", "subject", "title", "topic", "target"):
                                    ev = row.get(ek)
                                    if isinstance(ev, str) and len(ev.strip()) >= 4:
                                        norm_e = " ".join(normalize_for_ngrams(ev))
                                        if len(norm_e) >= 4:
                                            saudade_entities.add(norm_e)
                elif df.endswith(".jsonl"):
                    for row in read_jsonl(p):
                        _extract_strings_from_obj(row, repo_strs)
                elif df.endswith(".json"):
                    try:
                        payload = json.loads(p.read_text(encoding="utf-8"))
                        _extract_strings_from_obj(payload, repo_strs)
                    except json.JSONDecodeError:
                        pass
            bench_texts.extend(repo_strs)
            counts[repo_id] = len(repo_strs)
            print(f"  [EVAL] {repo_id:40s} -> {len(repo_strs):6d} textos indexados")
        except Exception as exc:  # noqa: BLE001
            print(f"  [WARN] Falha ao indexar benchmark {repo_id}: {exc}")

    return bench_texts, saudade_entities, counts


CURATED_SEED_SPECS: list[tuple[str, str, str, str]] = [
    ("data/seeds/phase4_portugal_culture_seeds.jsonl", "portugal_everyday_seeds", "dpo_seed", "camoes/phase4_portugal_culture_seeds"),
    ("data/seeds/phase4_everyday_conversational_seeds.jsonl", "portugal_everyday_seeds", "dpo_seed", "camoes/phase4_everyday_conversational_seeds"),
    ("data/seeds/everyday_pt_v14_seeds.jsonl", "portugal_everyday_seeds", "dpo_seed", "camoes/everyday_pt_v14_seeds"),
    ("data/seeds/everyday_pt_v12_seeds.jsonl", "portugal_everyday_seeds", "dpo_seed", "camoes/everyday_pt_v12_seeds"),
    ("data/seeds/everyday_pt_v11_seeds.jsonl", "portugal_everyday_seeds", "dpo_seed", "camoes/everyday_pt_v11_seeds"),
    ("data/seeds/everyday_pt_v10_seeds.jsonl", "portugal_everyday_seeds", "dpo_seed", "camoes/everyday_pt_v10_seeds"),
    ("data/seeds/phase4_safety_ptpt_seeds.jsonl", "safety_ptpt_seeds", "prompts", "camoes/phase4_safety_ptpt_seeds"),
]


def load_all_curated_seeds(root: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Converte todos os bancos de sementes curadas (cultura, quotidiano e segurança) para registos canónicos."""
    out: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for rel_path, pillar, role, src_id in CURATED_SEED_SPECS:
        p = root / rel_path
        if not p.exists():
            continue
        added = 0
        for row in read_jsonl(p):
            turns = row.get("turns") or []
            if not turns:
                continue
            domain = clean_text(row.get("domain") or row.get("category") or "portugal_quotidiano")
            txt = "\n".join(turns)
            facts: dict[str, Any] = {"seed_id": row.get("id", ""), "n_turns": len(turns)}
            if row.get("region"):
                facts["region"] = clean_text(row["region"])
            if row.get("expected"):
                facts["expected_behavior"] = clean_text(row["expected"])
            rec = make_record(
                pillar=pillar,
                role=role,
                domain=domain,
                title=turns[0][:100],
                text=txt,
                prompt=turns[0],
                turns=[{"role": "user", "content": clean_text(t)} for t in turns],
                facts=facts,
                source=src_id,
                license_id="apache-2.0",
                tier="A",
                id_seed=f"seed:{src_id}:{row.get('id', '')}:{turns[0][:60]}",
            )
            out.append(rec.to_dict())
            added += 1
        counts[p.name] = added
    return out, counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=str(ROOT / "data/phase4/raw"))
    parser.add_argument("--curated-dir", default=str(ROOT / "data/phase4/curated"))
    parser.add_argument("--manifest", default=str(ROOT / "data/phase4/manifest.json"))
    parser.add_argument("--registry", default=str(ROOT / "configs/data/phase4_35b_sources.yaml"))
    parser.add_argument("--seeds", default=str(ROOT / "data/seeds/phase4_portugal_culture_seeds.jsonl"))
    parser.add_argument("--eval-cache", default=str(ROOT / "data/phase4/cache/eval_decontam"))
    args = parser.parse_args()

    registry = load_source_registry(args.registry)
    allowed_sources = {s.id: s for s in registry.sources if s.tier in {"A", "B"}}

    # 1. Carregar todos os ficheiros brutos + banco de sementes
    raw_dir = Path(args.raw_dir)
    all_rows: list[dict[str, Any]] = []
    raw_file_counts: dict[str, int] = {}
    for jf in sorted(raw_dir.glob("*.jsonl")):
        rows = read_jsonl(jf)
        raw_file_counts[jf.name] = len(rows)
        all_rows.extend(rows)
        print(f"Carregado {jf.name}: {len(rows):,} registos")

    seed_rows, seed_counts = load_all_curated_seeds(ROOT)
    for sname, scnt in seed_counts.items():
        raw_file_counts[sname] = scnt
        print(f"Carregado banco de sementes {sname}: {scnt:,} sementes")
    all_rows.extend(seed_rows)

    # 2. Auditoria de proveniência contra o registo oficial
    verified: list[dict[str, Any]] = []
    rejected_policy = 0
    for r in all_rows:
        src = r.get("source", "")
        if not src.startswith("camoes/"):
            if src not in allowed_sources:
                rejected_policy += 1
                continue
        if r.get("tier") not in {"A", "B"}:
            rejected_policy += 1
            continue
        verified.append(r)

    # 3. Deduplicação global
    deduped, dedup_dropped = deduplicate_records(verified)
    print(f"\nDeduplicação global: {len(verified):,} -> {len(deduped):,} (removidos {dedup_dropped:,}; bloqueados política={rejected_policy})")

    # 4. Descontaminação 13-grams contra TODOS os benchmarks + filtro por entidade SAUDADE-PT
    print("\nA carregar benchmarks de avaliação para descontaminação de 13-grams...")
    eval_cache = Path(args.eval_cache)
    eval_cache.mkdir(parents=True, exist_ok=True)
    bench_texts, saudade_entities, bench_counts = load_eval_benchmark_texts(eval_cache)
    print(f"Total textos de benchmark indexados: {len(bench_texts):,} | Entidades saudade-pt: {len(saudade_entities):,}")

    cand_texts = [r.get("text", "") for r in deduped]
    report = find_contaminated_examples(bench_texts, cand_texts, n=13)
    contam_idx = set(report.contaminated_indices)

    # Filtro adicional por entidade para SAUDADE-SFT contra saudade-pt (se existir sobreposição exata de entidade)
    saudade_entity_dropped = 0
    entity_patterns = None
    if saudade_entities:
        # Só entidades específicas (>= 2 palavras ou >= 8 caracteres) para evitar falsos positivos
        sig_entities = sorted({e for e in saudade_entities if len(e) >= 8 and (" " in e or len(e) >= 12)})
        if sig_entities:
            entity_patterns = set(sig_entities)

    clean_records: list[dict[str, Any]] = []
    contam_by_source: Counter[str] = Counter()
    for idx, rec in enumerate(deduped):
        if idx in contam_idx:
            contam_by_source[rec.get("source", "?")] += 1
            continue
        if entity_patterns and rec.get("source") == "amalia-llm/SAUDADE-SFT":
            norm_txt = " ".join(normalize_for_ngrams(rec.get("prompt") or rec.get("text", "")))
            if any(ent in norm_txt for ent in entity_patterns):
                saudade_entity_dropped += 1
                contam_by_source["amalia-llm/SAUDADE-SFT (entity)"] += 1
                continue
        clean_records.append(rec)

    print(
        f"Descontaminação concluída: {len(contam_idx):,} removidos por 13-gram + "
        f"{saudade_entity_dropped:,} removidos por entidade saudade-pt -> {len(clean_records):,} registos finais limpos!"
    )

    # 5. Gravar por pilar em data/phase4/curated/<pillar>.jsonl
    curated_dir = Path(args.curated_dir)
    curated_dir.mkdir(parents=True, exist_ok=True)
    by_pillar: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in clean_records:
        by_pillar[r["pillar"]].append(r)

    pillar_files: dict[str, dict[str, Any]] = {}
    for pillar in PILLARS:
        rows_p = by_pillar.get(pillar, [])
        out_p = curated_dir / f"{pillar}.jsonl"
        write_jsonl(out_p, rows_p)
        p_sum = summarize_records(rows_p)
        pillar_files[pillar] = {
            "path": str(out_p.relative_to(ROOT)),
            "description": PILLARS[pillar],
            "records": p_sum["total_records"],
            "words": p_sum["total_words"],
            "pt_br_core_pct": p_sum["pt_br_core_pct"],
            "pre_ao90_per_1k_words": p_sum["pre_ao90_per_1k_words"],
            "sources": p_sum["by_source"],
        }

    master_summary = summarize_records(clean_records)
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target_model": registry.target_model,
        "registry_version": registry.version,
        "raw_inputs": raw_file_counts,
        "deduplication": {
            "before": len(verified),
            "after": len(deduped),
            "dropped": dedup_dropped,
            "rejected_policy": rejected_policy,
        },
        "decontamination": {
            "ngram_n": 13,
            "benchmarks_indexed": bench_counts,
            "total_benchmark_texts": len(bench_texts),
            "saudade_entities_indexed": len(saudade_entities),
            "dropped_13gram": len(contam_idx),
            "dropped_saudade_entity": saudade_entity_dropped,
            "dropped_by_source": dict(contam_by_source.most_common()),
        },
        "summary": master_summary,
        "pillars": pillar_files,
    }

    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== MANIFESTO FINAL FASE 4 ===")
    print(f"Total registos limpos & descontaminados: {master_summary['total_records']:,}")
    print(f"Total palavras: {master_summary['total_words']:,} (média {master_summary['mean_words_per_record']} pal./registo)")
    print(f"pt-BR core (não-metalinguístico): {master_summary['pt_br_core_pct']}% | pt-BR all: {master_summary['pt_br_all_pct']}%")
    print(f"pré-AO90 (não-metalinguístico): {master_summary['pre_ao90_per_1k_words']}/1k palavras")
    print(f"Manifesto gravado em: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
