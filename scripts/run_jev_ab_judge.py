#!/usr/bin/env python3
"""Juiz A/B cego e calibrado com TypeSafe Jev (`jev-latest`) entre 2 ou 3 modelos em P3B3.

Executa:
1. Avaliação calibrada individual por modelo (`pt_pt_score_pct`, `helpfulness_score_pct`,
   `variety`, `is_natural_pt_pt_prob`).
2. Torneio A/B cego **sem viés de posição** (todas as combinações `(X, Y)` avaliadas em
   ambas as ordens `(A=X, B=Y)` e `(A=Y, B=X)`) em 3 dimensões: `pt_pt_winner`,
   `helpfulness_winner` e `overall_winner`.

Cache incremental em disco (`JSONL`) + execução paralela (`--workers 4`).

Uso:
    python scripts/run_jev_ab_judge.py \
      --models "CAMOES-v1.0-BF16=results/camoes_v10_final_bf16_eval/traces/p3b3.jsonl,Qwen3.5-9B-Base-BF16=results/qwen35_9b_base_bf16_eval/traces/p3b3.jsonl,AMALIA-9B-0626-DPO-BF16=results/amalia_9b_0626_dpo_bf16_eval/traces/p3b3.jsonl" \
      --output-dir results/jev_ab_tournament_v10
"""

from __future__ import annotations

import argparse
import itertools
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from camoes.eval.jev_judge import DEFAULT_JEV_MODEL, JevClient


def _load_traces_by_id(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[str(row["id"])] = row
    return out


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[str(row["id"])] = row
    return out


def _append_jsonl(path: Path, row: dict[str, Any], lock: threading.Lock) -> None:
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Juiz A/B cego e calibrado TypeSafe Jev (3 modelos)")
    parser.add_argument(
        "--models",
        type=str,
        required=True,
        help="Lista `nome=caminho_p3b3.jsonl` separada por vírgulas.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jev-model", type=str, default=DEFAULT_JEV_MODEL)
    parser.add_argument(
        "--protocol",
        type=str,
        choices=["v2", "v1"],
        default="v2",
        help="Protocolo A/B: v2 (intercalado, anti-verbosidade, pt_pt isolado) ou v1 (legado).",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-single", action="store_true")
    parser.add_argument("--skip-ab", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_entries: list[tuple[str, Path]] = []
    for chunk in args.models.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        name, path_str = chunk.split("=", 1)
        model_entries.append((name.strip(), Path(path_str.strip())))

    if not model_entries:
        raise ValueError("Fornece pelo menos 1 modelo em --models.")

    traces_by_model: dict[str, dict[str, dict[str, Any]]] = {
        name: _load_traces_by_id(path) for name, path in model_entries
    }
    common_ids = sorted(
        set.intersection(*(set(m.keys()) for m in traces_by_model.values())),
        key=lambda x: (int(x[1:]) if x.startswith("p") and x[1:].isdigit() else 999999, x),
    )
    if args.limit:
        common_ids = common_ids[: args.limit]
    print(f"Modelos: {[n for n, _ in model_entries]} | Conversas em comum: {len(common_ids)}", flush=True)

    client = JevClient(model=args.jev_model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    summary: dict[str, Any] = {
        "jev_model": args.jev_model,
        "ab_protocol": args.protocol,
        "models": [n for n, _ in model_entries],
        "num_conversations": len(common_ids),
        "single_model": {},
        "ab_matchups": {},
    }

    # 1. Avaliação individual calibrada por modelo
    if not args.skip_single:
        for mname, _ in model_entries:
            safe = mname.replace("/", "_").replace(" ", "_")
            cache_path = args.output_dir / f"single_{safe}.jsonl"
            cached = _load_cache(cache_path)
            pending = [cid for cid in common_ids if cid not in cached]
            print(f"==> [Jev Single] {mname}: {len(common_ids)} convs (cache={len(cached)}, novas={len(pending)})", flush=True)

            def _eval_one(cid: str) -> dict[str, Any]:
                row = traces_by_model[mname][cid]
                res = client.evaluate_single_conversation(
                    list(row.get("user_turns") or []),
                    list(row.get("assistant_turns") or []),
                )
                rec = {"id": cid, "model": mname, **res}
                _append_jsonl(cache_path, rec, lock)
                return rec

            if pending:
                with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                    futs = [pool.submit(_eval_one, cid) for cid in pending]
                    done = 0
                    for fut in as_completed(futs):
                        rec = fut.result()
                        cached[rec["id"]] = rec
                        done += 1
                        if done % 20 == 0 or done == len(pending):
                            print(f"  [Jev Single {mname}] {done}/{len(pending)}", flush=True)

            recs = [cached[cid] for cid in common_ids if cid in cached]
            varieties = Counter(r["variety"] for r in recs)
            summary["single_model"][mname] = {
                "n": len(recs),
                "mean_pt_pt_score_pct": round(sum(r["pt_pt_score_pct"] for r in recs) / max(len(recs), 1), 2),
                "mean_helpfulness_score_pct": round(
                    sum(r["helpfulness_score_pct"] for r in recs) / max(len(recs), 1), 2
                ),
                "mean_is_natural_pt_pt_prob": round(
                    sum(r["is_natural_pt_pt_prob"] for r in recs) / max(len(recs), 1), 4
                ),
                "varieties": dict(varieties),
                "jev_version": recs[0].get("jev_model") if recs else args.jev_model,
            }

    # 2. Torneio A/B pareado sem viés de posição
    if not args.skip_ab and len(model_entries) >= 2:
        names = [n for n, _ in model_entries]
        for mx, my in itertools.combinations(names, 2):
            match_key = f"{mx}__vs__{my}"
            safe_key = match_key.replace("/", "_").replace(" ", "_")
            cache_path = args.output_dir / f"ab_{safe_key}.jsonl"
            cached = _load_cache(cache_path)
            pending = [cid for cid in common_ids if cid not in cached]
            print(
                f"==> [Jev A/B] {mx} vs {my}: {len(common_ids)} convs (cache={len(cached)}, novas={len(pending)})",
                flush=True,
            )

            def _eval_pair(cid: str) -> dict[str, Any]:
                rx = traces_by_model[mx][cid]
                ry = traces_by_model[my][cid]
                res = client.evaluate_ab_pair_debiased(
                    list(rx.get("user_turns") or []),
                    list(rx.get("assistant_turns") or []),
                    list(ry.get("assistant_turns") or []),
                    protocol=args.protocol,
                )
                rec = {"id": cid, "model_x": mx, "model_y": my, **res}
                _append_jsonl(cache_path, rec, lock)
                return rec

            if pending:
                with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                    futs = [pool.submit(_eval_pair, cid) for cid in pending]
                    done = 0
                    for fut in as_completed(futs):
                        rec = fut.result()
                        cached[rec["id"]] = rec
                        done += 1
                        if done % 20 == 0 or done == len(pending):
                            print(f"  [Jev A/B {mx} vs {my}] {done}/{len(pending)}", flush=True)

            recs = [cached[cid] for cid in common_ids if cid in cached]
            dim_summary: dict[str, Any] = {}
            for dim in ("pt_pt_winner", "helpfulness_winner", "overall_winner"):
                wx = sum(1 for r in recs if r["dimensions"][dim]["winner"] == "X")
                wy = sum(1 for r in recs if r["dimensions"][dim]["winner"] == "Y")
                wt = sum(1 for r in recs if r["dimensions"][dim]["winner"] == "tie")
                cons = sum(1 for r in recs if r["dimensions"][dim]["position_consistent"])
                n = max(len(recs), 1)
                mean_px = sum(r["dimensions"][dim]["prob_x"] for r in recs) / n
                mean_py = sum(r["dimensions"][dim]["prob_y"] for r in recs) / n
                mean_pt = sum(r["dimensions"][dim]["prob_tie"] for r in recs) / n
                dim_summary[dim] = {
                    f"wins_{mx}": wx,
                    f"wins_{my}": wy,
                    "ties": wt,
                    f"win_rate_{mx}_pct": round(wx / n * 100.0, 2),
                    f"win_rate_{my}_pct": round(wy / n * 100.0, 2),
                    "tie_rate_pct": round(wt / n * 100.0, 2),
                    f"non_loss_{mx}_pct": round((wx + wt) / n * 100.0, 2),
                    f"mean_prob_{mx}": round(mean_px, 4),
                    f"mean_prob_{my}": round(mean_py, 4),
                    "mean_prob_tie": round(mean_pt, 4),
                    "position_consistency_pct": round(cons / n * 100.0, 2),
                }
            summary["ab_matchups"][f"{mx} vs {my}"] = {
                "n": len(recs),
                "jev_version": recs[0].get("jev_model") if recs else args.jev_model,
                "dimensions": dim_summary,
            }

    out_summary = args.output_dir / "jev_tournament_summary.json"
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== RESUMO TORNEIO JEV (TYPESAFE) ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
