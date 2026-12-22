#!/usr/bin/env python3
"""Gera e sela por SHA-256 os conjuntos estratificados `cultura_viva_10d` (500) e `pt_exams_6s` (300).

Mantém intocados `cultura_viva` (primeiros 240 = só `audiovisual`) e `pt_exams` (primeiros 240 =
só `Portuguese`) para preservação integral das comparações pareadas da Regra 2, acrescentando:
- `cultura_viva_10d`: 50 perguntas por domínio × 10 domínios = 500 itens (semente fixa `20261222`).
- `pt_exams_6s`: 50 perguntas por disciplina × 6 disciplinas = 300 itens (semente fixa `20261222`).

Os itens ficam ordenados em *round-robin* estratificado (1 por tema/disciplina em cada ciclo),
garantindo cobertura de todos os estratos mesmo em *smoke tests* curtos (`--limit 10`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camoes.data.loaders import (  # noqa: E402
    load_cultura_viva,
    load_pt_exams,
    pt_exam_canonical_id,
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stratified_sample_round_robin(
    items: list[dict[str, Any]],
    *,
    stratum_key: str,
    per_stratum: int,
    seed: int,
    id_fn: Any,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    by_stratum: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for src_idx, item in enumerate(items):
        stratum = str(item.get(stratum_key, "")).strip()
        if not stratum:
            raise ValueError(f"Item {src_idx} sem campo {stratum_key!r}")
        by_stratum[stratum].append((src_idx, item))

    strata = sorted(by_stratum.keys())
    rng = random.Random(seed)
    sampled_by_stratum: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for st in strata:
        pool = list(by_stratum[st])
        if len(pool) < per_stratum:
            raise ValueError(
                f"Estrato {st!r} só tem {len(pool)} itens (< {per_stratum} pedidos)."
            )
        rng.shuffle(pool)
        sampled_by_stratum[st] = pool[:per_stratum]

    ordered: list[dict[str, Any]] = []
    for k in range(per_stratum):
        for st in strata:
            src_idx, item = sampled_by_stratum[st][k]
            ordered.append(
                {
                    "id": id_fn(item),
                    stratum_key: st,
                    "source_index": src_idx,
                    "question_sha256_8": _sha256_text(str(item.get("question", "")))[:8],
                }
            )
    counts = dict(Counter(r[stratum_key] for r in ordered))
    return ordered, counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data/benchmarks/stratified_mcq",
    )
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--per-stratum", type=int, default=50)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cultura Viva 10 domínios (50 × 10 = 500)
    cv_all = load_cultura_viva(limit=None)
    cv_meta, cv_counts = _stratified_sample_round_robin(
        cv_all,
        stratum_key="domain",
        per_stratum=args.per_stratum,
        seed=args.seed,
        id_fn=lambda item: str(item["id"]),
    )
    cv_ids = [r["id"] for r in cv_meta]
    assert len(cv_ids) == len(set(cv_ids)) == 10 * args.per_stratum

    cv_payload = {
        "benchmark": "cultura_viva_10d",
        "source_dataset": "amalia-llm/cultura-viva-pt-mcq",
        "source_file": "ptculcov_new_mcq.jsonl",
        "source_total_items": len(cv_all),
        "seed": args.seed,
        "per_stratum": args.per_stratum,
        "num_strata": len(cv_counts),
        "total_items": len(cv_ids),
        "ordering": "round_robin_by_sorted_domain",
        "strata_counts": dict(sorted(cv_counts.items())),
        "full_dataset_strata_counts": dict(sorted(Counter(str(x["domain"]) for x in cv_all).items())),
        "ids": cv_ids,
        "items_meta": cv_meta,
    }
    cv_path = args.out_dir / "cultura_viva_10d_ids.json"
    cv_path.write_text(json.dumps(cv_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2. PT-Exams 6 disciplinas (50 × 6 = 300)
    pe_all = load_pt_exams(limit=None)
    pe_meta, pe_counts = _stratified_sample_round_robin(
        pe_all,
        stratum_key="subject",
        per_stratum=args.per_stratum,
        seed=args.seed,
        id_fn=pt_exam_canonical_id,
    )
    pe_ids = [r["id"] for r in pe_meta]
    assert len(pe_ids) == len(set(pe_ids)) == 6 * args.per_stratum

    pe_payload = {
        "benchmark": "pt_exams_6s",
        "source_dataset": "amalia-llm/pt_exams",
        "source_file": "all.json",
        "source_total_items": len(pe_all),
        "seed": args.seed,
        "per_stratum": args.per_stratum,
        "num_strata": len(pe_counts),
        "total_items": len(pe_ids),
        "ordering": "round_robin_by_sorted_subject",
        "strata_counts": dict(sorted(pe_counts.items())),
        "full_dataset_strata_counts": dict(sorted(Counter(str(x["subject"]) for x in pe_all).items())),
        "ids": pe_ids,
        "items_meta": pe_meta,
    }
    pe_path = args.out_dir / "pt_exams_6s_ids.json"
    pe_path.write_text(json.dumps(pe_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 3. Selar SHA256SUMS
    sha_lines = [
        f"{_sha256_file(cv_path)}  {cv_path.name}",
        f"{_sha256_file(pe_path)}  {pe_path.name}",
    ]
    (args.out_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "cultura_viva_10d": {
                    "total_items": len(cv_ids),
                    "source_total": len(cv_all),
                    "strata_counts": cv_payload["strata_counts"],
                    "sha256": _sha256_file(cv_path),
                },
                "pt_exams_6s": {
                    "total_items": len(pe_ids),
                    "source_total": len(pe_all),
                    "strata_counts": pe_payload["strata_counts"],
                    "sha256": _sha256_file(pe_path),
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
