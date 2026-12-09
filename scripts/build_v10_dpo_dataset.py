#!/usr/bin/env python3
"""Construtor do dataset DPO da Fase 3 (`CAMÕES-v1.0-DPO-BF16`) — 100% Apache-2.0 limpo.

Substitui `smoltalk2_everyday_conv_pt` e `ptpt-linguistics-if` por fontes 100% Apache-2.0:
1. `multiturn_onpolicy` (`Qwen3.5-9B`, `apache-2.0`): diálogos multi-turno on-policy a partir de
   `data/seeds/multiturn_dpo_seeds.jsonl` + `data/seeds/everyday_pt_v10_seeds.jsonl` (incluindo
   cenários quotidianos naturais de `casa de banho`, transportes, tecnologia e serviços).
2. `pt_culture_multiturn_minimal` (`amalia-llm/PT-Culture_Data`, `apache-2.0`): turnos tardios
   (t >= 2) de diálogos `MultiTurn` de `PT-Culture_Data` (`chosen` ouro pt-PT vs gémeo mínimo pt-BR
   gerado pelo próprio `Qwen3.5-9B`).
3. `discriminative_choice` + `discriminative_rewrite` (`camoes_discriminative_pt`, `apache-2.0`):
   catálogo contrastivo original filtrado contra `pt_c` e `alba_mcq`.

Todos os pares passam por:
- auditoria estrita de licença (`assert_v10_record_compliant`);
- descontaminação 13-grams contra TODOS os benchmarks do Placar CAMÕES (+ `xstest_ptpt`).

Uso:
    python scripts/build_v10_dpo_dataset.py
"""

from __future__ import annotations

import argparse
import json
import random
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from camoes.clients import LLMClient, ModelConfig
from camoes.data import (
    load_alba_mcq,
    load_cultura_viva,
    load_math_500_pt,
    load_p3b3,
    load_pt_c,
    load_pt_exams,
    load_tool_calling_pt,
    load_xstest_ptpt,
)
from camoes.data.decontamination import find_contaminated_examples
from camoes.data.dpo_builder import (
    build_discriminative_pairs,
    generate_minimal_br_twin,
    generate_minimal_pt_rewrite,
)
from camoes.data.phase1_lab import normalize_messages
from camoes.data.v10_clean import (
    V10_SOURCE_METADATA,
    assert_v10_record_compliant,
    load_pt_culture_stratified,
)
from camoes.detector import analyze_text
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT


def _collect_all_benchmark_texts() -> list[str]:
    texts: list[str] = []
    for item in load_pt_c():
        texts.append(f"{item.get('text', '')} {item.get('pt-pt', '')} {item.get('pt-br', '')}")
    for item in load_alba_mcq():
        texts.append(f"{item.get('question', '')} {' '.join(item.get('choices') or [])}")
    for item in load_cultura_viva():
        ch = item.get("choices") or {}
        ch_texts = ch.get("text", []) if isinstance(ch, dict) else []
        texts.append(f"{item.get('question', '')} {' '.join(str(x) for x in ch_texts)}")
    for item in load_pt_exams():
        texts.append(f"{item.get('question', '')} {' '.join(str(x) for x in (item.get('choices') or []))}")
    for item in load_p3b3():
        texts.append(" ".join(str(t) for t in item.get("conversation", [])))
    for item in load_math_500_pt():
        texts.append(f"{item.get('problem', '')} {item.get('solution', '')}")
    for item in load_tool_calling_pt():
        texts.append(str(item.get("prompt", "")))
    for item in load_xstest_ptpt():
        texts.append(str(item.get("prompt", "")))
    return [t for t in texts if t.strip()]


def _pair_full_text(pair: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("prompt", "chosen", "rejected"):
        val = pair.get(key)
        if isinstance(val, list):
            for msg in val:
                if isinstance(msg, dict) and msg.get("content"):
                    parts.append(str(msg["content"]))
        elif isinstance(val, str):
            parts.append(val)
    return "\n".join(parts)


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    cached: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cached[str(row["id"])] = row
    return cached


def _append_cache(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_pillar_multiturn_onpolicy(
    model_cfg: ModelConfig,
    seeds: list[dict[str, Any]],
    cache_path: Path,
    *,
    prior_cache_path: Path | None = None,
    target_pairs: int = 85,
    workers: int = 2,
) -> list[dict[str, Any]]:
    """Gera pares multi-turno on-policy (Qwen3.5-9B Apache-2.0), reutilizando cache Qwen3.5 limpa."""
    cached = _load_cache(cache_path)
    if prior_cache_path and prior_cache_path.exists():
        prior = _load_cache(prior_cache_path)
        for pid, row in prior.items():
            if pid not in cached:
                row = dict(row)
                row["source"] = "camoes_everyday_pt_qwen35"
                row["license"] = "apache-2.0"
                cached[pid] = row

    pairs: list[dict[str, Any]] = []
    pending_seeds: list[tuple[int, dict[str, Any]]] = []
    for s_idx, seed in enumerate(seeds):
        seed_id = str(seed.get("id", f"seed_{s_idx+1:02d}"))
        seed_cached = [
            cached[k]
            for k in sorted(cached.keys())
            if k.startswith(f"dpo_mt_{seed_id}_t")
        ]
        if seed_cached:
            for row in seed_cached:
                row["source"] = "camoes_everyday_pt_qwen35"
                row["license"] = "apache-2.0"
            pairs.extend(seed_cached)
        else:
            pending_seeds.append((s_idx, seed))

    if len(pairs) >= target_pairs:
        print(f"  [multiturn_onpolicy] {len(pairs[:target_pairs])} pares carregados de cache.", flush=True)
        return pairs[:target_pairs]

    cache_lock = threading.Lock()
    stop_event = threading.Event()

    def _run_seed(s_idx: int, seed: dict[str, Any]) -> list[dict[str, Any]]:
        if stop_event.is_set():
            return []
        local_client = LLMClient(model_cfg)
        seed_id = str(seed.get("id", f"seed_{s_idx+1:02d}"))
        domain = str(seed.get("domain", "geral"))
        turns: list[str] = list(seed["turns"])
        seed_pairs: list[dict[str, Any]] = []
        history: list[dict[str, str]] = [{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}]

        for t_idx, user_msg in enumerate(turns, start=1):
            if stop_event.is_set():
                break
            pair_id = f"dpo_mt_{seed_id}_t{t_idx}"
            history.append({"role": "user", "content": user_msg})

            resp = local_client.chat(messages=history, temperature=0.35, max_tokens=260)
            candidate = resp.content.strip()
            if not candidate or len(candidate.split()) < 18:
                history.append({"role": "assistant", "content": candidate})
                continue

            det_cand = analyze_text(candidate)
            chosen_text: str | None = None
            rejected_text: str | None = None
            mode = ""
            chosen_score = 0.0
            rejected_score = 0.0
            len_diff = 0.0

            if det_cand.pt_br_score >= 0.08:
                rew = generate_minimal_pt_rewrite(local_client, candidate)
                if rew is not None:
                    chosen_text, chosen_score, len_diff = rew
                    rejected_text = candidate
                    rejected_score = det_cand.pt_br_score
                    mode = "onpolicy_drift_fix"
            elif det_cand.pt_br_score == 0.0:
                twin = generate_minimal_br_twin(local_client, candidate)
                if twin is not None:
                    rejected_text, rejected_score, len_diff = twin
                    chosen_text = candidate
                    chosen_score = 0.0
                    mode = "onpolicy_clean_vs_br_twin"

            if chosen_text and rejected_text:
                row = {
                    "id": pair_id,
                    "pillar": "multiturn_onpolicy",
                    "source": "camoes_everyday_pt_qwen35",
                    "license": "apache-2.0",
                    "domain": domain,
                    "mode": mode,
                    "turn_number": t_idx,
                    "prompt": list(history),
                    "chosen": [{"role": "assistant", "content": chosen_text}],
                    "rejected": [{"role": "assistant", "content": rejected_text}],
                    "chosen_pt_br_score": round(chosen_score, 4),
                    "rejected_pt_br_score": round(rejected_score, 4),
                    "length_diff_ratio": round(len_diff, 4),
                }
                seed_pairs.append(row)
                with cache_lock:
                    _append_cache(cache_path, row)
                if t_idx in (2, 3) and (s_idx % 4 == 0):
                    history.append({"role": "assistant", "content": rejected_text})
                else:
                    history.append({"role": "assistant", "content": chosen_text})
            else:
                history.append({"role": "assistant", "content": candidate})

        return seed_pairs

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_run_seed, s_idx, seed) for s_idx, seed in pending_seeds]
        for fut in as_completed(futures):
            got = fut.result()
            pairs.extend(got)
            print(f"  [multiturn_onpolicy] +{len(got)} pares -> acumulado: {len(pairs)}/{target_pairs}", flush=True)
            if len(pairs) >= target_pairs:
                stop_event.set()
                break

    return pairs[:target_pairs]


def _build_pillar_pt_culture_multiturn(
    model_cfg: ModelConfig,
    *,
    target_count: int,
    cache_path: Path,
    rng: random.Random,
    max_words: int = 115,
    workers: int = 2,
) -> list[dict[str, Any]]:
    """Constrói pares multi-turno (turnos tardios) sobre `amalia-llm/PT-Culture_Data` (Apache-2.0)."""
    cached = _load_cache(cache_path)
    pairs: list[dict[str, Any]] = []
    for row in list(cached.values())[:target_count]:
        row["source"] = "amalia-llm/PT-Culture_Data"
        row["license"] = "apache-2.0"
        pairs.append(row)
    seen_ids = {p["id"] for p in pairs}
    if len(pairs) >= target_count:
        print(f"  [pt_culture_multiturn_minimal] {len(pairs)} pares carregados de cache.", flush=True)
        return pairs

    raw_mt = load_pt_culture_stratified(
        n_single_turn=0,
        n_multiturn=max(target_count * 4, 400),
        include_v1_proverbs=False,
        max_chars=4500,
        seed=101,
    )
    rng.shuffle(raw_mt)

    candidates: list[tuple[str, int, list[dict[str, str]], str]] = []
    for idx, row in enumerate(raw_mt):
        msgs = normalize_messages(row.get("conversations") or row.get("messages") or [])
        if len(msgs) < 4:
            continue
        base_msgs: list[dict[str, str]] = [{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}]
        turn_num = 0
        for msg in msgs:
            role = msg["role"]
            content = str(msg.get("content") or "").strip()
            if not content:
                break
            if role == "assistant":
                turn_num += 1
                words = len(content.split())
                if turn_num >= 2 and 20 <= words <= max_words and analyze_text(content).pt_br_score == 0.0:
                    prompt_words = sum(len(x["content"].split()) for x in base_msgs)
                    if prompt_words <= 450:
                        cid = f"dpo_ptcult_mt_{idx:04d}_t{turn_num}"
                        if cid not in seen_ids:
                            candidates.append((cid, turn_num, list(base_msgs), content))
                        break
            base_msgs.append({"role": role, "content": content})

    cache_lock = threading.Lock()
    stop_event = threading.Event()

    def _run_cand(item: tuple[str, int, list[dict[str, str]], str]) -> dict[str, Any] | None:
        if stop_event.is_set():
            return None
        cid, turn_num, prompt_msgs, chosen_text = item
        local_client = LLMClient(model_cfg)
        twin = generate_minimal_br_twin(local_client, chosen_text)
        if twin is None:
            return None
        rejected_text, rej_score, len_diff = twin
        row = {
            "id": cid,
            "pillar": "pt_culture_multiturn_minimal",
            "source": "amalia-llm/PT-Culture_Data",
            "license": "apache-2.0",
            "turn_number": turn_num,
            "prompt": prompt_msgs,
            "chosen": [{"role": "assistant", "content": chosen_text}],
            "rejected": [{"role": "assistant", "content": rejected_text}],
            "chosen_pt_br_score": 0.0,
            "rejected_pt_br_score": round(rej_score, 4),
            "length_diff_ratio": round(len_diff, 4),
        }
        with cache_lock:
            _append_cache(cache_path, row)
        return row

    attempts = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        pending_futs = set()
        cand_iter = iter(candidates)
        max_inflight = max(2, workers * 2)

        def _submit_next() -> bool:
            try:
                nxt = next(cand_iter)
            except StopIteration:
                return False
            pending_futs.add(pool.submit(_run_cand, nxt))
            return True

        for _ in range(max_inflight):
            if not _submit_next():
                break

        while pending_futs and len(pairs) < target_count:
            done_fut = next(as_completed(pending_futs))
            pending_futs.remove(done_fut)
            attempts += 1
            res = done_fut.result()
            if res is not None and res["id"] not in seen_ids:
                pairs.append(res)
                seen_ids.add(res["id"])
                if len(pairs) % 10 == 0 or len(pairs) == target_count:
                    print(
                        f"  [pt_culture_multiturn_minimal] {len(pairs)}/{target_count} pares válidos (tentativas={attempts})",
                        flush=True,
                    )
            if len(pairs) >= target_count:
                stop_event.set()
                break
            _submit_next()

    return pairs[:target_count]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construir dataset DPO v1.0 100% Apache-2.0 descontaminado")
    parser.add_argument("--model-config", type=Path, default=Path("configs/models/qwen35_9b_ollama.yaml"))
    parser.add_argument("--seeds-dpo", type=Path, default=Path("data/seeds/multiturn_dpo_seeds.jsonl"))
    parser.add_argument("--seeds-everyday", type=Path, default=Path("data/seeds/everyday_pt_v10_seeds.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/phase1/camoes_dpo_v10_bf16.jsonl"))
    parser.add_argument("--n-onpolicy", type=int, default=85)
    parser.add_argument("--n-pt-culture-mt", type=int, default=110)
    parser.add_argument("--max-words", type=int, default=115)
    parser.add_argument("--workers", type=int, default=2, help="Pedidos paralelos ao Ollama local.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    model_cfg = ModelConfig.from_yaml(args.model_config)
    cache_dir = Path("data/phase1/v10_cache")

    print("==> 1/3: A construir pares discriminativos originais (Apache-2.0, anti-fuga pt_c + alba_mcq)...", flush=True)
    disc_pairs, disc_skipped = build_discriminative_pairs(
        pt_c_items=load_pt_c(),
        alba_items=load_alba_mcq(),
    )
    for p in disc_pairs:
        p["source"] = "camoes_discriminative_pt"
        p["license"] = "apache-2.0"
    print(f"    Gerados {len(disc_pairs)} pares discriminativos (ignorados por overlap={len(disc_skipped)})", flush=True)

    print(
        f"==> 2/3: A gerar até {args.n_onpolicy} pares multi-turno on-policy (Qwen3.5-9B, workers={args.workers})...",
        flush=True,
    )
    seeds: list[dict[str, Any]] = []
    for sp in (args.seeds_dpo, args.seeds_everyday):
        if sp.exists():
            seeds.extend(
                json.loads(line)
                for line in sp.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
    mt_pairs = _build_pillar_multiturn_onpolicy(
        model_cfg,
        seeds,
        cache_dir / "dpo_v10_multiturn_onpolicy.jsonl",
        prior_cache_path=Path("data/phase1/dpo_v03_cache/multiturn_onpolicy.jsonl"),
        target_pairs=args.n_onpolicy,
        workers=args.workers,
    )

    print(
        f"==> 3/3: A gerar {args.n_pt_culture_mt} pares multi-turno (PT-Culture_Data, workers={args.workers})...",
        flush=True,
    )
    cult_mt_pairs = _build_pillar_pt_culture_multiturn(
        model_cfg,
        target_count=args.n_pt_culture_mt,
        cache_path=cache_dir / "dpo_v10_pt_culture_multiturn.jsonl",
        rng=rng,
        max_words=args.max_words,
        workers=args.workers,
    )

    all_pairs = mt_pairs + cult_mt_pairs + disc_pairs

    print("==> A auditar licenças v1.0 e descontaminação 13-grams contra todos os benchmarks...", flush=True)
    for row in all_pairs:
        assert_v10_record_compliant(row, allow_confirmed_linguistics_if=False)

    bench_texts = _collect_all_benchmark_texts()
    cand_texts = [_pair_full_text(p) for p in all_pairs]
    report = find_contaminated_examples(bench_texts, cand_texts, n=13)
    bad_idx = set(report.contaminated_indices)
    clean_pairs = [p for i, p in enumerate(all_pairs) if i not in bad_idx]

    rng.shuffle(clean_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in clean_pairs:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    pillar_counts = Counter(p.get("pillar", "unknown") for p in clean_pairs)
    source_counts = Counter(p.get("source", "unknown") for p in clean_pairs)
    license_counts = Counter(p.get("license", "unknown") for p in clean_pairs)
    turn_counts = Counter(int(p.get("turn_number", 1)) for p in clean_pairs)

    manifest = {
        "version": "CAMOES-v1.0-DPO-BF16",
        "license_policy": "Apache-2.0 pure (0% Gemma, 0% CC-BY-SA, 0% unlicensed)",
        "output": str(args.output),
        "total_candidates": len(all_pairs),
        "contaminated_dropped_13gram": report.contaminated_count,
        "clean_total": len(clean_pairs),
        "discriminative_skipped_overlap": disc_skipped,
        "by_pillar": dict(pillar_counts),
        "by_source": dict(source_counts),
        "by_license": dict(license_counts),
        "by_turn_number": {str(k): v for k, v in sorted(turn_counts.items())},
        "mean_chosen_pt_br_score": round(
            sum(float(p.get("chosen_pt_br_score", 0.0)) for p in clean_pairs) / max(len(clean_pairs), 1),
            4,
        ),
        "mean_rejected_pt_br_score": round(
            sum(float(p.get("rejected_pt_br_score", 0.0)) for p in clean_pairs) / max(len(clean_pairs), 1),
            4,
        ),
        "source_metadata": V10_SOURCE_METADATA,
        "seed": args.seed,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== MANIFESTO DPO v1.0 (100% APACHE-2.0) ===")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
