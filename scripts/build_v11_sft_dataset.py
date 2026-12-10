#!/usr/bin/env python3
"""Construtor do dataset SFT cirúrgico `CAMÕES-v1.1-SFT-BF16` — 100% Apache-2.0 / permissivo.

Melhorias cirúrgicas sobre a `v1.0` (sem alterar nenhum script antigo):
1. Comprimento e detalhe natural (~850–1100 chars sem truncar):
   - Em `amalia-llm/PT-Culture_Data`, exclui `QA_Short` (89 chars) e `Verification` (171 chars),
     privilegiando `QA_Long` (887 chars), `Cultural_Context` (699 chars), `Comparison` (708 chars)
     e `MultiTurn` desenvolvidos (`min_multiturn_avg_chars=360`).
   - Expande `camoes_everyday_pt_qwen35` para 70 sementes (`everyday_pt_v10_seeds.jsonl` +
     `everyday_pt_v11_seeds.jsonl`) com `max_tokens=360` e retentativa de reescrita limpa.
2. Eliminação do léxico pt-BR residual detetado em `P3B3`:
   - 30 novas sementes quotidianas `ev11_*` cobrindo organicamente gelado, peões/passadeira,
     casa de banho, camião, aplicação, empregado de mesa, pequeno-almoço, auscultadores,
     administrador do condomínio, portes de envio, caixote do lixo e ananás.
3. Melhoria de `pt_c` sem `ptpt-linguistics-if` e sem fuga de dados:
   - Catálogo contrastivo original (`Apache-2.0`) expandido com filtro estrito anti-overlap
     contra `pt_c` e `alba_mcq`, incluindo `discriminative_cloze`, `discriminative_choice` e
     `discriminative_rewrite`.
4. Proteção rigorosa da Regra 2:
   - `self_replay_qwen35` (241 exemplos, 227 tool-calling >= 10% do total) + `OpenR1-Math` (250)
     + `Nemotron-SWE-v2` permissivo (200).

Uso:
    python scripts/build_v11_sft_dataset.py --workers 2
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
from camoes.data.dpo_builder import (
    build_discriminative_pairs,
    generate_minimal_pt_rewrite,
)
from camoes.data.loaders import load_alba_mcq, load_pt_c, load_xstest_ptpt
from camoes.data.phase1_lab import (
    build_benchmark_ngram_index,
    extract_ngrams,
    filter_sft_records,
)
from camoes.data.v10_clean import (
    V10_SOURCE_METADATA,
    assert_v10_record_compliant,
    load_nemotron_swe_permissive,
    load_openr1_math_apache2,
    load_pt_culture_stratified,
)
from camoes.detector import analyze_text
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT

EVERYDAY_RICH_SYSTEM_PROMPT = (
    DEFAULT_PT_PT_SYSTEM_PROMPT
    + " Dá respostas completas, claras, bem estruturadas e úteis, mantendo um tom natural de Portugal."
)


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


def _append_cache(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _generate_everyday_multiturn_qwen35(
    model_cfg: ModelConfig,
    seed_paths: list[Path],
    cache_path: Path,
    *,
    prior_cache_path: Path | None = None,
    max_tokens: int = 360,
    workers: int = 2,
    cache_only: bool = False,
) -> list[dict[str, Any]]:
    """Gera diálogos quotidianos multi-turno ricos e 100% pt-PT com `Qwen3.5-9B` (Apache-2.0)."""
    cached = _load_cache(cache_path)
    if prior_cache_path and prior_cache_path.exists():
        for sid, row in _load_cache(prior_cache_path).items():
            if sid not in cached:
                row = dict(row)
                row["license"] = "apache-2.0"
                cached[sid] = row

    seeds: list[dict[str, Any]] = []
    seen_sids: set[str] = set()
    for sp in seed_paths:
        if not sp.exists():
            continue
        for line in sp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            s = json.loads(line)
            sid = str(s["id"])
            if sid not in seen_sids:
                seeds.append(s)
                seen_sids.add(sid)

    dialogues: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for s in seeds:
        sid = str(s["id"])
        if sid in cached:
            dialogues.append(cached[sid])
        else:
            pending.append(s)

    print(
        f"  [everyday_pt_qwen35] {len(dialogues)} diálogos de cache, {len(pending)} por gerar (total sementes={len(seeds)}).",
        flush=True,
    )
    if cache_only or not pending:
        return dialogues

    cache_lock = threading.Lock()

    def _run_seed(seed: dict[str, Any]) -> dict[str, Any] | None:
        client = LLMClient(model_cfg)
        sid = str(seed["id"])
        domain = str(seed.get("domain", "quotidiano"))
        turns: list[str] = list(seed["turns"])
        # Para treino, gravamos com DEFAULT_PT_PT_SYSTEM_PROMPT canónico, mas geramos com incentivo de detalhe
        gen_messages: list[dict[str, str]] = [{"role": "system", "content": EVERYDAY_RICH_SYSTEM_PROMPT}]
        saved_messages: list[dict[str, str]] = [{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}]

        for user_msg in turns:
            gen_messages.append({"role": "user", "content": user_msg})
            saved_messages.append({"role": "user", "content": user_msg})

            reply = ""
            ok = False
            for attempt in range(2):
                temp = 0.35 if attempt == 0 else 0.15
                resp = client.chat(messages=gen_messages, temperature=temp, max_tokens=max_tokens)
                cand = resp.content.strip()
                if not cand or len(cand.split()) < 25:
                    continue
                det = analyze_text(cand)
                if det.pt_br_score == 0.0:
                    reply = cand
                    ok = True
                    break
                rew = generate_minimal_pt_rewrite(client, cand, max_length_ratio_diff=0.40)
                if rew is not None and analyze_text(rew[0]).pt_br_score == 0.0:
                    reply = rew[0]
                    ok = True
                    break
            if not ok:
                return None

            gen_messages.append({"role": "assistant", "content": reply})
            saved_messages.append({"role": "assistant", "content": reply})

        if len(saved_messages) < 5:
            return None

        row = {
            "id": sid,
            "messages": saved_messages,
            "source": f"camoes_everyday_pt_qwen35:{domain}",
            "license": "apache-2.0",
        }
        with cache_lock:
            _append_cache(cache_path, row)
        return row

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_run_seed, s): s["id"] for s in pending}
        done = 0
        for fut in as_completed(futs):
            sid = futs[fut]
            done += 1
            res = fut.result()
            if res is not None:
                dialogues.append(res)
                print(
                    f"  [everyday_pt_qwen35] +{sid} limpo ({done}/{len(pending)} proc | total={len(dialogues)})",
                    flush=True,
                )
            else:
                print(
                    f"  [everyday_pt_qwen35] {sid} ignorado após 2 tentativas ({done}/{len(pending)})",
                    flush=True,
                )

    return dialogues


def _build_contrastive_sft_examples(
    *,
    max_choice: int = 50,
    max_rewrite: int = 50,
    max_cloze: int = 135,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Converte o catálogo contrastivo expandido (`Apache-2.0`) em exemplos SFT balanceados."""
    rng = random.Random(seed)
    disc_pairs, skipped = build_discriminative_pairs(
        pt_c_items=load_pt_c(),
        alba_items=load_alba_mcq(),
        include_cloze=True,
    )
    by_pillar: dict[str, list[dict[str, Any]]] = {
        "discriminative_cloze": [],
        "discriminative_choice": [],
        "discriminative_rewrite": [],
    }
    for p in disc_pairs:
        pil = str(p.get("pillar", ""))
        if pil in by_pillar:
            by_pillar[pil].append(p)

    for pil in by_pillar:
        rng.shuffle(by_pillar[pil])

    selected = (
        by_pillar["discriminative_cloze"][:max_cloze]
        + by_pillar["discriminative_choice"][:max_choice]
        + by_pillar["discriminative_rewrite"][:max_rewrite]
    )

    rows: list[dict[str, Any]] = []
    for p in selected:
        msgs = list(p["prompt"]) + list(p["chosen"])
        rows.append(
            {
                "messages": msgs,
                "source": f"camoes_discriminative_pt:{p.get('pillar')}:{p.get('category', 'geral')}",
                "license": "apache-2.0",
            }
        )
    return rows, skipped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construir dataset SFT v1.1 100% Apache-2.0 / permissivo")
    parser.add_argument("--model-config", type=Path, default=Path("configs/models/qwen35_9b_ollama.yaml"))
    parser.add_argument("--seeds-v10", type=Path, default=Path("data/seeds/everyday_pt_v10_seeds.jsonl"))
    parser.add_argument("--seeds-v11", type=Path, default=Path("data/seeds/everyday_pt_v11_seeds.jsonl"))
    parser.add_argument("--self-replay", type=Path, default=Path("data/phase1/self_replay_qwen35.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/phase1/camoes_sft_v11_bf16.jsonl"))
    parser.add_argument("--n-culture-single", type=int, default=780)
    parser.add_argument("--n-culture-multiturn", type=int, default=450)
    parser.add_argument("--n-culture-proverbs", type=int, default=50)
    parser.add_argument("--min-culture-single-chars", type=int, default=450)
    parser.add_argument("--min-culture-mt-chars", type=int, default=360)
    parser.add_argument("--n-math", type=int, default=250)
    parser.add_argument("--n-swe", type=int, default=200)
    parser.add_argument("--max-chars", type=int, default=5800)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cache-only-everyday", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)

    print("==> 1/6: A construir índice de descontaminação (13-grams de todos os benchmarks + XSTest)...", flush=True)
    bench_ngrams = build_benchmark_ngram_index(n=13)
    for item in load_xstest_ptpt():
        bench_ngrams.update(extract_ngrams(str(item.get("prompt") or ""), n=13))
    print(f"    Índice protegido com {len(bench_ngrams):,} 13-grams únicos.", flush=True)

    all_clean: list[dict[str, Any]] = []
    stats_report: list[dict[str, Any]] = []

    print(
        "==> 2/6: A carregar amalia-llm/PT-Culture_Data (Apache-2.0, priorizando QA_Long/Cultural_Context/Comparison/MultiTurn ricos)...",
        flush=True,
    )
    raw_culture = load_pt_culture_stratified(
        n_single_turn=args.n_culture_single + 120,
        n_multiturn=args.n_culture_multiturn + 100,
        include_v1_proverbs=True,
        n_proverbs=args.n_culture_proverbs + 15,
        max_chars=args.max_chars,
        seed=args.seed,
        exclude_task_types=("QA_Short", "Verification"),
        preferred_task_types=("QA_Long", "Cultural_Context", "Comparison"),
        min_assistant_chars=args.min_culture_single_chars,
        min_multiturn_avg_chars=args.min_culture_mt_chars,
    )
    clean_culture, st_culture = filter_sft_records(
        raw_culture,
        source_name="amalia-llm/PT-Culture_Data",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=0.05,
        max_keep=args.n_culture_single + args.n_culture_multiturn,
    )
    all_clean.extend(clean_culture)
    stats_report.append(st_culture.to_dict())
    cult_asst_lens = [
        len(str(m.get("content") or ""))
        for r in clean_culture
        for m in r.get("messages", [])
        if m.get("role") == "assistant" and m.get("content")
    ]
    print(
        f"    PT-Culture_Data mantidos: {len(clean_culture)} | avg_assistant_chars={sum(cult_asst_lens)/max(len(cult_asst_lens),1):.1f}",
        flush=True,
    )

    print("==> 3/6: A gerar/carregar conversas quotidianas ricas pt-PT (Qwen3.5-9B local, Apache-2.0)...", flush=True)
    model_cfg = ModelConfig.from_yaml(args.model_config)
    cache_dir = Path("data/phase1/v11_cache")
    raw_everyday = _generate_everyday_multiturn_qwen35(
        model_cfg,
        [args.seeds_v11, args.seeds_v10],
        cache_dir / "everyday_pt_v11_qwen35.jsonl",
        prior_cache_path=Path("data/phase1/v10_cache/everyday_pt_qwen35.jsonl"),
        max_tokens=360,
        workers=args.workers,
        cache_only=bool(args.cache_only_everyday),
    )
    clean_everyday, st_everyday = filter_sft_records(
        raw_everyday,
        source_name="camoes_everyday_pt_qwen35",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=0.0,
    )
    all_clean.extend(clean_everyday)
    stats_report.append(st_everyday.to_dict())

    raw_contrastive, disc_skipped = _build_contrastive_sft_examples(seed=args.seed)
    clean_contrastive, st_contrastive = filter_sft_records(
        raw_contrastive,
        source_name="camoes_discriminative_pt",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=0.0,
    )
    all_clean.extend(clean_contrastive)
    stats_report.append(st_contrastive.to_dict())
    print(
        f"    Everyday Qwen3.5 mantidos: {len(clean_everyday)} | Contrastivos originais: {len(clean_contrastive)} (skipped overlap={len(disc_skipped)})",
        flush=True,
    )

    print("==> 4/6: A carregar Self-Replay do Qwen3.5-9B (tool-calling + código + <think>, Apache-2.0)...", flush=True)
    if not args.self_replay.exists():
        raise FileNotFoundError(f"Self-replay não encontrado: {args.self_replay}")
    raw_sr = [
        json.loads(line)
        for line in args.self_replay.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for r in raw_sr:
        r["license"] = "apache-2.0"
    clean_sr, st_sr = filter_sft_records(
        raw_sr,
        source_name="camoes_self_replay_qwen35",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=0.05,
    )
    all_clean.extend(clean_sr)
    stats_report.append(st_sr.to_dict())
    print(f"    Self-replay mantidos: {len(clean_sr)}", flush=True)

    print("==> 5/6: A carregar Replay técnico limpo (OpenR1-Math Apache-2.0 + Nemotron-SWE-v2 permissivo)...", flush=True)
    raw_math = load_openr1_math_apache2(max_rows=args.n_math + 30, max_chars=args.max_chars)
    clean_math, st_math = filter_sft_records(
        raw_math,
        source_name="open-r1/OpenR1-Math-220k",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=1.0,
        max_keep=args.n_math,
    )
    all_clean.extend(clean_math)
    stats_report.append(st_math.to_dict())

    raw_swe = load_nemotron_swe_permissive(max_rows=args.n_swe + 30, max_chars=args.max_chars)
    clean_swe, st_swe = filter_sft_records(
        raw_swe,
        source_name="nvidia/Nemotron-SFT-SWE-v2",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=1.0,
        max_keep=args.n_swe,
    )
    all_clean.extend(clean_swe)
    stats_report.append(st_swe.to_dict())
    print(f"    OpenR1-Math mantidos: {len(clean_math)} | Nemotron-SWE-v2 mantidos: {len(clean_swe)}", flush=True)

    print("==> 6/6: Auditoria estrita de licenças v1.1, proteção >=10% tool-calling e gravação...", flush=True)
    for row in all_clean:
        assert_v10_record_compliant(row, allow_confirmed_linguistics_if=False)

    tool_examples = sum(1 for r in all_clean if r.get("tools"))
    tool_pct = tool_examples / max(len(all_clean), 1) * 100.0
    if tool_pct < 10.0:
        raise RuntimeError(
            f"Proporção de tool-calling ({tool_pct:.2f}%) abaixo do mínimo inviolável de 10.0% "
            f"({tool_examples}/{len(all_clean)}). Reduz o número de exemplos ou aumenta self-replay."
        )

    rng.shuffle(all_clean)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in all_clean:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_source = Counter(str(r.get("source")) for r in all_clean)
    by_license = Counter(str(r.get("license")) for r in all_clean)
    tool_call_turns = sum(
        1 for r in all_clean if any(m.get("tool_calls") for m in r.get("messages", []))
    )
    multiturn_examples = sum(
        1 for r in all_clean if sum(1 for m in r.get("messages", []) if m.get("role") == "assistant") >= 2
    )
    think_examples = sum(
        1
        for r in all_clean
        if any("<think>" in str(m.get("content", "")) and "</think>" in str(m.get("content", "")) for m in r.get("messages", []))
    )
    pt_asst_lens = [
        len(str(m.get("content") or ""))
        for r in all_clean
        if r.get("source") in {"amalia-llm/PT-Culture_Data", "camoes_everyday_pt_qwen35"}
        for m in r.get("messages", [])
        if m.get("role") == "assistant" and m.get("content")
    ]

    manifest = {
        "version": "CAMOES-v1.1-SFT-BF16",
        "license_policy": "Apache-2.0 / permissive-only (0% Gemma, 0% CC-BY-SA, 0% unlicensed)",
        "output": str(args.output),
        "total_examples": len(all_clean),
        "by_source": dict(by_source),
        "by_license": dict(by_license),
        "tool_examples_with_schema": tool_examples,
        "tool_examples_pct": round(tool_pct, 2),
        "tool_examples_with_tool_call": tool_call_turns,
        "multiturn_examples": multiturn_examples,
        "closed_think_examples": think_examples,
        "pt_conversational_avg_chars": round(sum(pt_asst_lens) / max(len(pt_asst_lens), 1), 1),
        "discriminative_skipped_overlap": disc_skipped,
        "benchmark_13grams_protected": len(bench_ngrams),
        "filter_stats": stats_report,
        "source_metadata": V10_SOURCE_METADATA,
        "seed": args.seed,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== MANIFESTO SFT v1.1 (100% APACHE-2.0 / PERMISSIVO) ===")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
