#!/usr/bin/env python3
"""Testes baratos da Sessão A do Ciclo 2 (`docs/PHASE5_V01_BLIND_AUDIT.md` §9–10).

Suporta duas tarefas independentes e 100% resumíveis sobre um servidor vLLM local:
1. `--task critic_120` (Proposta 1):
   Executa o crítico LLM (`Muse Base`, `reasoning_effort=high`) sobre as 120 conversas
   (324 turnos) do pacote cego v0.1 (`results/blind_ab_review_muse_v01/blind_ab_pairs.json`),
   **sem ver quaisquer anotações do Opus**. Guarda `issues`, `rewritten`, `changed_words` e
   o relatório de validação de edição mínima para confrontar com as 113 falhas anotadas.
2. `--task second_pass_5a` (Proposta 3):
   Executa uma segunda passagem de revisão sobre as respostas da Exp 5A ao P3B3
   (`results/camoes_muse_30b_v01_exp5a/traces_p3b3.jsonl`), devolvendo o trace revisto no
   mesmo formato do P3B3 (com detetor `core`, `held_out` e `pre_ao90`) + relatório de edições.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from camoes.data.minimal_edit_dpo import (  # noqa: E402
    build_direct_rewrite_critic_messages,
    build_llm_critic_messages,
    changed_words,
    parse_llm_critic_response,
    validate_critic_minimal_edit,
)
from camoes.detector import analyze_conversation, analyze_conversation_pre_ao90  # noqa: E402
from camoes.eval.stats import is_degenerate_loop, is_truncated_turn  # noqa: E402
from generate_muse_data import MuseVLLMGenerator  # noqa: E402
from muse_utils import MUSE_MODEL_ID  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run_critic_on_turn(
    gen: MuseVLLMGenerator,
    *,
    user_turns_so_far: list[str],
    original: str,
    effort: str,
    temperature: float,
    mode: str = "direct_rewrite",
) -> dict[str, Any]:
    prompt_txt = "\n".join(user_turns_so_far)
    if mode == "direct_rewrite":
        msgs = build_direct_rewrite_critic_messages(user_turns_so_far, original)
        max_toks = min(4096, max(2200, int(len(original) * 0.85) + 1200))
        res = gen.complete(
            msgs,
            reasoning_effort=effort,
            temperature=temperature,
            max_tokens=max_toks,
        )
        raw_out = (res.get("content") or "").strip()
        if not raw_out or res["finish_reason"] == "length":
            return {
                "finish_reason": res["finish_reason"],
                "reasoning_len": len(res.get("reasoning_content") or ""),
                "raw_len": len(raw_out),
                "parse_ok": False,
                "status": "length_cut" if res["finish_reason"] == "length" else "empty",
                "issues": [],
                "rewritten": None,
                "validated_accepted": False,
                "validation_reasons": ["empty_or_length"],
                "changed_words": [],
            }
        chosen, rep = validate_critic_minimal_edit(
            original,
            raw_out,
            prompt_text=prompt_txt,
            min_similarity=0.84,
            max_length_delta=0.10,
            rule_scope="core",
        )
        if chosen == original:
            return {
                "finish_reason": res["finish_reason"],
                "reasoning_len": len(res.get("reasoning_content") or ""),
                "raw_len": len(raw_out),
                "parse_ok": True,
                "status": "clean",
                "issues": [],
                "rewritten": chosen,
                "validated_accepted": False,
                "validation_reasons": [],
                "changed_words": [],
            }
        c_words = changed_words(original, chosen)
        return {
            "finish_reason": res["finish_reason"],
            "reasoning_len": len(res.get("reasoning_content") or ""),
            "raw_len": len(raw_out),
            "parse_ok": True,
            "status": "edited",
            "issues": [{"original": a, "fix": b, "category": "direct_rewrite"} for a, b in c_words],
            "rewritten": chosen,
            "validated_accepted": bool(rep.accepted and not is_truncated_turn(chosen) and not is_degenerate_loop(chosen)),
            "validation_reasons": list(rep.reasons),
            "minimal_edit_report": rep.to_dict(),
            "changed_words": c_words,
        }

    msgs = build_llm_critic_messages(user_turns_so_far, original)
    max_toks = min(4096, max(2400, int(len(original) * 0.65) + 1800))
    res = gen.complete(
        msgs,
        reasoning_effort=effort,
        temperature=temperature,
        max_tokens=max_toks,
    )
    parsed = parse_llm_critic_response(res["content"])

    out: dict[str, Any] = {
        "finish_reason": res["finish_reason"],
        "reasoning_len": len(res.get("reasoning_content") or ""),
        "raw_len": len(res.get("content") or ""),
        "parse_ok": parsed is not None,
        "status": parsed["status"] if parsed else "parse_error",
        "issues": parsed["issues"] if parsed else [],
        "rewritten": None,
        "validated_accepted": False,
        "validation_reasons": [],
        "changed_words": [],
    }
    if parsed and parsed["status"] == "edited" and parsed.get("rewritten"):
        chosen, rep = validate_critic_minimal_edit(
            original,
            parsed["rewritten"],
            prompt_text=prompt_txt,
            min_similarity=0.84,
            max_length_delta=0.10,
            rule_scope="core",
        )
        out["rewritten"] = chosen
        out["validated_accepted"] = bool(rep.accepted and not is_truncated_turn(chosen) and not is_degenerate_loop(chosen))
        out["validation_reasons"] = list(rep.reasons)
        out["minimal_edit_report"] = rep.to_dict()
        out["changed_words"] = changed_words(original, chosen)
    return out


def run_critic_120(
    gen: MuseVLLMGenerator,
    *,
    blind_pairs_path: Path,
    out_path: Path,
    effort: str,
    temperature: float,
    concurrency: int,
    mode: str = "direct_rewrite",
    limit: int | None = None,
) -> dict[str, Any]:
    pairs = json.loads(blind_pairs_path.read_text(encoding="utf-8"))
    tasks: list[dict[str, Any]] = []
    for p in pairs:
        u_turns = list(p["user_turns"])
        for side, key in (("A", "turns_a"), ("B", "turns_b")):
            a_turns = list(p[key])
            for t_idx, orig in enumerate(a_turns):
                tasks.append(
                    {
                        "unit_id": f"{p['pair_id']}_{side}_T{t_idx + 1}",
                        "pair_id": p["pair_id"],
                        "side": side,
                        "turn_index": t_idx + 1,
                        "user_turns_so_far": u_turns[: t_idx + 1],
                        "original": orig,
                    }
                )
    if limit is not None:
        tasks = tasks[:limit]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = {r["unit_id"] for r in _load_jsonl(out_path)}
    pending = [t for t in tasks if t["unit_id"] not in done_ids]
    print(f"\n=== [Proposta 1 ({mode}, effort={effort}): Crítico LLM] total_turnos={len(tasks)}, feitos={len(done_ids)}, pendentes={len(pending)}, c={concurrency} ===", flush=True)

    lock = threading.Lock()
    stats: Counter[str] = Counter()
    t0 = time.perf_counter()
    done = 0

    def _worker(task: dict[str, Any]) -> dict[str, Any]:
        res = _run_critic_on_turn(
            gen,
            user_turns_so_far=task["user_turns_so_far"],
            original=task["original"],
            effort=effort,
            temperature=temperature,
            mode=mode,
        )
        return {
            "unit_id": task["unit_id"],
            "pair_id": task["pair_id"],
            "side": task["side"],
            "turn_index": task["turn_index"],
            "original": task["original"],
            **res,
        }

    with out_path.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            futs = [ex.submit(_worker, t) for t in pending]
            for fut in as_completed(futs):
                rec = fut.result()
                with lock:
                    done += 1
                    stats[rec["status"]] += 1
                    if rec["validated_accepted"]:
                        stats["validated_accepted"] += 1
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    if done % 30 == 0 or done == len(pending):
                        el = max(0.01, time.perf_counter() - t0)
                        print(f"  [critic_120] {done}/{len(pending)} ({done/el:.2f} t/s, {el:.1f}s) {dict(stats)}", flush=True)

    all_rows = _load_jsonl(out_path)
    summary = {
        "task": "critic_120",
        "total_turns": len(all_rows),
        "status_counts": dict(Counter(r["status"] for r in all_rows)),
        "validated_accepted": sum(1 for r in all_rows if r.get("validated_accepted")),
        "total_issues_flagged": sum(len(r.get("issues") or []) for r in all_rows),
        "issue_categories": dict(
            Counter(
                str(i.get("category") or "other").lower()
                for r in all_rows
                for i in (r.get("issues") or [])
                if isinstance(i, dict)
            )
        ),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_path.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def run_second_pass_5a(
    gen: MuseVLLMGenerator,
    *,
    traces_path: Path,
    out_dir: Path,
    effort: str,
    temperature: float,
    concurrency: int,
    mode: str = "direct_rewrite",
) -> dict[str, Any]:
    convs = _load_jsonl(traces_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    turns_out = out_dir / "second_pass_5a_turns.jsonl"
    done_ids = {r["unit_id"] for r in _load_jsonl(turns_out)}

    tasks: list[dict[str, Any]] = []
    for c in convs:
        u_turns = list(c["user_turns"])
        a_turns = list(c["assistant_turns"])
        for t_idx, orig in enumerate(a_turns):
            tasks.append(
                {
                    "unit_id": f"{c['id']}_T{t_idx + 1}",
                    "conv_id": c["id"],
                    "turn_index": t_idx + 1,
                    "user_turns_so_far": u_turns[: t_idx + 1],
                    "original": orig,
                }
            )
    pending = [t for t in tasks if t["unit_id"] not in done_ids]
    print(f"\n=== [Proposta 3 ({mode}, effort={effort}): 2.ª passagem 5A no P3B3] total_turnos={len(tasks)}, feitos={len(done_ids)}, pendentes={len(pending)}, c={concurrency} ===", flush=True)

    lock = threading.Lock()
    stats: Counter[str] = Counter()
    t0 = time.perf_counter()
    done = 0

    def _worker(task: dict[str, Any]) -> dict[str, Any]:
        res = _run_critic_on_turn(
            gen,
            user_turns_so_far=task["user_turns_so_far"],
            original=task["original"],
            effort=effort,
            temperature=temperature,
            mode=mode,
        )
        # Na segunda passagem de inferência, aplica-se a reescrita se validada (caso contrário mantém original)
        final_text = res["rewritten"] if (res["validated_accepted"] and res["rewritten"]) else task["original"]
        return {
            "unit_id": task["unit_id"],
            "conv_id": task["conv_id"],
            "turn_index": task["turn_index"],
            "original": task["original"],
            "final_text": final_text,
            "applied": bool(res["validated_accepted"] and res["rewritten"] and final_text != task["original"]),
            **res,
        }

    with turns_out.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            futs = [ex.submit(_worker, t) for t in pending]
            for fut in as_completed(futs):
                rec = fut.result()
                with lock:
                    done += 1
                    stats["applied" if rec["applied"] else rec["status"]] += 1
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    if done % 30 == 0 or done == len(pending):
                        el = max(0.01, time.perf_counter() - t0)
                        print(f"  [second_pass_5a] {done}/{len(pending)} ({done/el:.2f} t/s, {el:.1f}s) {dict(stats)}", flush=True)

    by_unit = {r["unit_id"]: r for r in _load_jsonl(turns_out)}
    rebuilt_convs: list[dict[str, Any]] = []
    for c in convs:
        new_turns = [
            by_unit[f"{c['id']}_T{i + 1}"]["final_text"]
            for i in range(len(c["assistant_turns"]))
        ]
        drift = analyze_conversation(new_turns, rule_scope="core")
        ho_drift = analyze_conversation(new_turns, rule_scope="held_out")
        pre_ao90 = analyze_conversation_pre_ao90(new_turns)
        rebuilt_convs.append(
            {
                "id": c["id"],
                "user_turns": c["user_turns"],
                "assistant_turns": new_turns,
                "detector_drift": drift.to_dict(),
                "detector_held_out": ho_drift.to_dict(),
                "detector_pre_ao90": pre_ao90.to_dict(),
                "has_degenerate_loop": any(is_degenerate_loop(t) for t in new_turns),
            }
        )

    traces_out = out_dir / "traces_p3b3_second_pass.jsonl"
    with traces_out.open("w", encoding="utf-8") as fh:
        for row in rebuilt_convs:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    n = max(1, len(rebuilt_convs))
    summary = {
        "task": "second_pass_5a",
        "conversations": len(rebuilt_convs),
        "total_turns": len(tasks),
        "turns_edited_applied": sum(1 for r in by_unit.values() if r.get("applied")),
        "pt_pt_core_fidelity_pct": round(
            sum((1.0 - r["detector_drift"]["mean_pt_br_score"]) * 100.0 for r in rebuilt_convs) / n, 2
        ),
        "pt_pt_held_out_fidelity_pct": round(
            sum((1.0 - r["detector_held_out"]["mean_pt_br_score"]) * 100.0 for r in rebuilt_convs) / n, 2
        ),
        "core_hit_count": sum(
            sum(t["hit_count"] for t in r["detector_drift"]["turn_results"]) for r in rebuilt_convs
        ),
        "held_out_hit_count": sum(
            sum(t["hit_count"] for t in r["detector_held_out"]["turn_results"]) for r in rebuilt_convs
        ),
        "pre_ao90_hit_count": sum(r["detector_pre_ao90"]["total_hits"] for r in rebuilt_convs),
        "degenerate_loops": sum(1 for r in rebuilt_convs if r["has_degenerate_loop"]),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "second_pass_5a_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["critic_120", "second_pass_5a"], required=True)
    ap.add_argument("--mode", choices=["direct_rewrite", "json_critic"], default="direct_rewrite")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=MUSE_MODEL_ID)
    ap.add_argument("--effort", choices=["low", "medium", "high"], default="low")
    ap.add_argument("--temperature", type=float, default=0.10)
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-name", default="proposta1_critic_120_v2_direct.jsonl")
    ap.add_argument(
        "--blind-pairs",
        type=Path,
        default=ROOT / "results/blind_ab_review_muse_v01/blind_ab_pairs.json",
    )
    ap.add_argument(
        "--p3b3-traces",
        type=Path,
        default=ROOT / "results/camoes_muse_30b_v01_exp5a/traces_p3b3.jsonl",
    )
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/phase5_session_a")
    args = ap.parse_args()

    gen = MuseVLLMGenerator(base_url=args.base_url, model=args.model)
    if args.task == "critic_120":
        run_critic_120(
            gen,
            blind_pairs_path=args.blind_pairs,
            out_path=args.out_dir / args.out_name,
            effort=args.effort,
            temperature=args.temperature,
            concurrency=args.concurrency,
            mode=args.mode,
            limit=args.limit,
        )
    else:
        run_second_pass_5a(
            gen,
            traces_path=args.p3b3_traces,
            out_dir=args.out_dir,
            effort=args.effort,
            temperature=args.temperature,
            concurrency=args.concurrency,
            mode=args.mode,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
