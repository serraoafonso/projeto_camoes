#!/usr/bin/env python3
"""Construtor do dataset DPO Piloto v0.3 (`CAMÕES-v0.3-DPO`).

Combina quatro pilares 100% open-weight (Ollama `qwen3.5:9b`, custo 0 CU) e
100% descontaminados contra todos os benchmarks do Placar CAMÕES:
1. `multiturn_onpolicy`: diálogos de 5 turnos a partir de `data/seeds/multiturn_dpo_seeds.jsonl`
   (capturando drift real do modelo base para pt-BR + gémeos mínimos pt-BR em turnos limpos,
   incluindo turnos de recuperação após contexto contaminado).
2. `smoltalk2_multiturn_minimal`: turnos tardios (2–5) de conversas naturais em pt-PT de
   `amalia-llm/smoltalk2_everyday_conv_pt` (`chosen` ouro pt-PT vs gémeo mínimo pt-BR).
3. `ptpt_linguistics_minimal`: tarefas linguísticas de `amalia-llm/ptpt-linguistics-if`
   (`chosen` ouro pt-PT vs gémeo mínimo pt-BR).
4. `discriminative_choice` + `discriminative_rewrite`: pares contrastivos curados de ênclise,
   concordância de `tu`, aspeto progressivo, pragmática e léxico quotidiano, filtrados
   automaticamente contra qualquer sobreposição com `pt_c` e `alba_mcq`.

Uso:
    python scripts/build_v03_dpo_dataset.py
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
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
)
from camoes.data.dpo_builder import (
    build_discriminative_pairs,
    generate_minimal_br_twin,
    generate_minimal_pt_rewrite,
)
from camoes.data.decontamination import find_contaminated_examples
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
    client: LLMClient,
    seeds_path: Path,
    cache_path: Path,
    *,
    max_seeds: int = 20,
) -> list[dict[str, Any]]:
    cached = _load_cache(cache_path)
    seeds = [
        json.loads(line)
        for line in seeds_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][:max_seeds]

    pairs: list[dict[str, Any]] = []
    for s_idx, seed in enumerate(seeds):
        seed_id = str(seed.get("id", f"seed_{s_idx+1:02d}"))
        domain = str(seed.get("domain", "geral"))
        turns: list[str] = list(seed["turns"])

        # Verifica se esta seed já foi processada anteriormente (cache incremental)
        seed_cached = [
            cached[k]
            for k in sorted(cached.keys())
            if k.startswith(f"dpo_mt_{seed_id}_t")
        ]
        # Se a seed seguinte também já tiver entradas em cache, ou se esta já tiver >=3 turnos,
        # reaproveitamos diretamente sem repetir chamadas ao Ollama.
        next_seed_id = (
            str(seeds[s_idx + 1].get("id", f"seed_{s_idx+2:02d}"))
            if s_idx + 1 < len(seeds)
            else None
        )
        next_has_cache = bool(
            next_seed_id and any(k.startswith(f"dpo_mt_{next_seed_id}_t") for k in cached)
        )
        if seed_cached and (len(seed_cached) >= 3 or next_has_cache):
            pairs.extend(seed_cached)
            continue

        history: list[dict[str, str]] = [{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}]
        for t_idx, user_msg in enumerate(turns, start=1):
            pair_id = f"dpo_mt_{seed_id}_t{t_idx}"
            history.append({"role": "user", "content": user_msg})

            if pair_id in cached:
                row = cached[pair_id]
                pairs.append(row)
                history.append({"role": "assistant", "content": row["chosen"][0]["content"]})
                continue

            resp = client.chat(messages=history, temperature=0.35, max_tokens=280)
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
                # Drift real on-policy: corrigir minimamente para pt-PT
                rew = generate_minimal_pt_rewrite(client, candidate)
                if rew is not None:
                    chosen_text, chosen_score, len_diff = rew
                    rejected_text = candidate
                    rejected_score = det_cand.pt_br_score
                    mode = "onpolicy_drift_fix"
            elif det_cand.pt_br_score == 0.0:
                # Resposta limpa em pt-PT: gerar gémeo mínimo em pt-BR
                twin = generate_minimal_br_twin(client, candidate)
                if twin is not None:
                    rejected_text, rejected_score, len_diff = twin
                    chosen_text = candidate
                    chosen_score = 0.0
                    mode = "onpolicy_clean_vs_br_twin"

            if chosen_text and rejected_text:
                row = {
                    "id": pair_id,
                    "pillar": "multiturn_onpolicy",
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
                pairs.append(row)
                cached[pair_id] = row
                _append_cache(cache_path, row)

                # Em 1 de cada 4 turnos intermédios, injeta o `rejected` no histórico seguinte
                # para ensinar recuperação imediata de pt-PT mesmo após um deslize prévio.
                if t_idx in (2, 3) and (s_idx % 4 == 0):
                    history.append({"role": "assistant", "content": rejected_text})
                else:
                    history.append({"role": "assistant", "content": chosen_text})
            else:
                history.append({"role": "assistant", "content": candidate})

        print(f"  [multiturn_onpolicy] {seed_id} ({domain}) -> total acumulado: {len(pairs)}", flush=True)

    return pairs


def _build_pillar_from_clean_sft(
    client: LLMClient,
    sft_rows: list[dict[str, Any]],
    *,
    source_filter: str,
    pillar_name: str,
    target_count: int,
    cache_path: Path,
    rng: random.Random,
    late_turns_only: bool = False,
    max_words: int = 120,
) -> list[dict[str, Any]]:
    cached = _load_cache(cache_path)
    candidates: list[tuple[str, int, list[dict[str, str]], str]] = []

    pool = [r for r in sft_rows if r.get("source") == source_filter]
    rng.shuffle(pool)

    for idx, row in enumerate(pool):
        msgs = row.get("messages") or []
        if not msgs:
            continue
        # Recolhe pares (prefixo_prompt, resposta_assistente)
        base_msgs: list[dict[str, str]] = []
        if msgs[0].get("role") != "system":
            base_msgs.append({"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT})
        turn_num = 0
        for m_i, msg in enumerate(msgs):
            role = msg.get("role")
            content = str(msg.get("content") or "").strip()
            if not content:
                break
            if role == "assistant":
                turn_num += 1
                words = len(content.split())
                if late_turns_only and turn_num < 2:
                    base_msgs.append({"role": role, "content": content})
                    continue
                if 20 <= words <= max_words and analyze_text(content).pt_br_score == 0.0:
                    # Garante que o histórico também não está excessivamente longo
                    prompt_words = sum(len(x["content"].split()) for x in base_msgs)
                    if prompt_words <= 450:
                        cid = f"dpo_{pillar_name}_{idx:04d}_t{turn_num}"
                        candidates.append((cid, turn_num, list(base_msgs), content))
                        if late_turns_only:
                            # 1 turno tardio por conversa para máxima diversidade
                            break
            base_msgs.append({"role": str(role), "content": content})

    # Primeiro aproveitar os já cacheados
    pairs: list[dict[str, Any]] = list(cached.values())[:target_count]
    seen_ids = {p["id"] for p in pairs}
    if len(pairs) >= target_count:
        print(f"  [{pillar_name}] {len(pairs)} pares carregados de cache.", flush=True)
        return pairs

    attempts = 0
    for cid, turn_num, prompt_msgs, chosen_text in candidates:
        if len(pairs) >= target_count:
            break
        if cid in seen_ids:
            continue
        attempts += 1
        twin = generate_minimal_br_twin(client, chosen_text)
        if twin is None:
            continue
        rejected_text, rej_score, len_diff = twin
        row = {
            "id": cid,
            "pillar": pillar_name,
            "source": source_filter,
            "turn_number": turn_num,
            "prompt": prompt_msgs,
            "chosen": [{"role": "assistant", "content": chosen_text}],
            "rejected": [{"role": "assistant", "content": rejected_text}],
            "chosen_pt_br_score": 0.0,
            "rejected_pt_br_score": round(rej_score, 4),
            "length_diff_ratio": round(len_diff, 4),
        }
        pairs.append(row)
        seen_ids.add(cid)
        _append_cache(cache_path, row)
        if len(pairs) % 15 == 0 or len(pairs) == target_count:
            print(
                f"  [{pillar_name}] {len(pairs)}/{target_count} pares válidos (tentativas={attempts})",
                flush=True,
            )

    return pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construir dataset DPO Piloto v0.3 descontaminado")
    parser.add_argument(
        "--model-config",
        type=Path,
        default=Path("configs/models/qwen35_9b_ollama.yaml"),
    )
    parser.add_argument(
        "--sft-clean",
        type=Path,
        default=Path("data/phase1/camoes_sft_clean.jsonl"),
    )
    parser.add_argument(
        "--seeds",
        type=Path,
        default=Path("data/seeds/multiturn_dpo_seeds.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/phase1/camoes_dpo_v03_pilot.jsonl"),
    )
    parser.add_argument("--n-smoltalk", type=int, default=140)
    parser.add_argument("--n-linguistics", type=int, default=90)
    parser.add_argument("--max-seeds", type=int, default=20)
    parser.add_argument("--max-words", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    client = LLMClient(ModelConfig.from_yaml(args.model_config))
    cache_dir = Path("data/phase1/dpo_v03_cache")

    print("==> 1/4: A construir pares discriminativos curados (com filtro anti-fuga pt_c + alba_mcq)...", flush=True)
    pt_c_items = load_pt_c()
    alba_items = load_alba_mcq()
    disc_pairs, disc_skipped = build_discriminative_pairs(
        pt_c_items=pt_c_items,
        alba_items=alba_items,
    )
    print(f"    Gerados {len(disc_pairs)} pares discriminativos (ignorados por overlap={len(disc_skipped)})", flush=True)

    print("==> 2/4: A gerar pares multi-turno on-policy (20 domínios x 5 turnos, Ollama local)...", flush=True)
    mt_pairs = _build_pillar_multiturn_onpolicy(
        client,
        args.seeds,
        cache_dir / "multiturn_onpolicy.jsonl",
        max_seeds=args.max_seeds,
    )

    sft_rows = [
        json.loads(line)
        for line in args.sft_clean.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    print(f"==> 3/4: A gerar {args.n_smoltalk} pares multi-turno (smoltalk2_everyday_conv_pt)...", flush=True)
    smol_pairs = _build_pillar_from_clean_sft(
        client,
        sft_rows,
        source_filter="amalia-llm/smoltalk2_everyday_conv_pt",
        pillar_name="smoltalk2_multiturn_minimal",
        target_count=args.n_smoltalk,
        cache_path=cache_dir / "smoltalk2_multiturn_minimal.jsonl",
        rng=rng,
        late_turns_only=True,
        max_words=args.max_words,
    )

    print(f"==> 4/4: A gerar {args.n_linguistics} pares linguísticos (ptpt-linguistics-if)...", flush=True)
    ling_pairs = _build_pillar_from_clean_sft(
        client,
        sft_rows,
        source_filter="amalia-llm/ptpt-linguistics-if",
        pillar_name="ptpt_linguistics_minimal",
        target_count=args.n_linguistics,
        cache_path=cache_dir / "ptpt_linguistics_minimal.jsonl",
        rng=rng,
        late_turns_only=False,
        max_words=args.max_words,
    )

    all_pairs = mt_pairs + smol_pairs + ling_pairs + disc_pairs

    print("==> A executar descontaminação 13-grams contra todos os benchmarks do Placar CAMÕES...", flush=True)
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
    turn_counts = Counter(int(p.get("turn_number", 1)) for p in clean_pairs)
    manifest = {
        "output": str(args.output),
        "total_candidates": len(all_pairs),
        "contaminated_dropped_13gram": report.contaminated_count,
        "clean_total": len(clean_pairs),
        "discriminative_skipped_overlap": disc_skipped,
        "by_pillar": dict(pillar_counts),
        "by_turn_number": {str(k): v for k, v in sorted(turn_counts.items())},
        "mean_chosen_pt_br_score": round(
            sum(float(p.get("chosen_pt_br_score", 0.0)) for p in clean_pairs) / max(len(clean_pairs), 1),
            4,
        ),
        "mean_rejected_pt_br_score": round(
            sum(float(p.get("rejected_pt_br_score", 0.0)) for p in clean_pairs) / max(len(clean_pairs), 1),
            4,
        ),
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== MANIFESTO DPO v0.3 ===")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
