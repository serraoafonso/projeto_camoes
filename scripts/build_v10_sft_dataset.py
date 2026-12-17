#!/usr/bin/env python3
"""Construtor do dataset SFT da Fase 3 (`CAMÕES-v1.0-SFT-BF16`) — 100% Apache-2.0 / permissivo.

Substitui integralmente as fontes com zonas cinzentas dos pilotos antigos (sem alterar os
scripts piloto originais):
1. Matemática (replay): `open-r1/OpenR1-Math-220k` (`apache-2.0`, traços DeepSeek-R1 verificados)
   em vez de `amalia-Nemotron-SFT-Math-v3` (`cc-by-sa-4.0`).
2. Código / SWE (replay): `nvidia/Nemotron-SFT-SWE-v2` (upstream NVIDIA, filtrado linha a linha
   por licenças permissivas: `apache-2.0`, `mit`, `bsd-*`, `cc-by-4.0`).
3. Cultura + Multi-turno pt-PT: `amalia-llm/PT-Culture_Data` (`apache-2.0`, estratificado pelos
   10 domínios culturais de v1 + v2 e diálogos `MultiTurn`).
4. Conversas quotidianas e pragmática pt-PT: geradas localmente pelo próprio `Qwen/Qwen3.5-9B`
   (`apache-2.0`, custo 0 CU) + tarefas contrastivas originais do projeto (`apache-2.0`), em vez
   de `smoltalk2_everyday_conv_pt` (gerado com Gemma 3).
5. Self-replay (`tool-calling`, código e `<think>`): `data/phase1/self_replay_qwen35.jsonl`
   (`apache-2.0`, garantindo >= 10% do lote em tool-calling para proteger 20/20).
6. `amalia-llm/ptpt-linguistics-if`: EXCLUÍDO por omissão (a `v1.0` publicada foi treinada sem ele).
   A licença `Apache-2.0` foi confirmada pela equipa AMALIA em 2026-12-14, por isso o opt-in
   `--include-linguistics-if` é agora legalmente limpo; mantém-se desligado por omissão para
   reproduzir exatamente a `v1.0`.

Uso:
    python scripts/build_v10_sft_dataset.py
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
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
    load_amalia_pt_linguistics_if,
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
    client: LLMClient,
    seeds_path: Path,
    cache_path: Path,
    *,
    max_seeds: int = 40,
) -> list[dict[str, Any]]:
    """Gera diálogos quotidianos multi-turno 100% pt-PT com o próprio `Qwen3.5-9B` (Apache-2.0)."""
    cached = _load_cache(cache_path)
    seeds = [
        json.loads(line)
        for line in seeds_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][:max_seeds]

    dialogues: list[dict[str, Any]] = []
    for idx, seed in enumerate(seeds, start=1):
        sid = str(seed.get("id", f"ev_{idx:02d}"))
        domain = str(seed.get("domain", "quotidiano"))
        if sid in cached:
            dialogues.append(cached[sid])
            continue

        turns: list[str] = list(seed["turns"])
        messages: list[dict[str, str]] = [{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}]
        clean_ok = True

        for user_msg in turns:
            messages.append({"role": "user", "content": user_msg})
            resp = client.chat(messages=messages, temperature=0.35, max_tokens=280)
            reply = resp.content.strip()
            if not reply or len(reply.split()) < 15:
                clean_ok = False
                break

            det = analyze_text(reply)
            if det.pt_br_score > 0.0:
                rew = generate_minimal_pt_rewrite(client, reply, max_length_ratio_diff=0.35)
                if rew is None:
                    clean_ok = False
                    break
                reply = rew[0]

            messages.append({"role": "assistant", "content": reply})

        if clean_ok and len(messages) >= 5:
            row = {
                "id": sid,
                "messages": messages,
                "source": f"camoes_everyday_pt_qwen35:{domain}",
                "license": "apache-2.0",
            }
            dialogues.append(row)
            cached[sid] = row
            _append_cache(cache_path, row)
            print(
                f"  [everyday_pt_qwen35] {len(dialogues)}/{len(seeds)} diálogos limpos ({sid} / {domain})",
                flush=True,
            )
        else:
            print(f"  [everyday_pt_qwen35] {sid} ignorado (não atingiu pt_br_score=0.0)", flush=True)

    return dialogues


def _build_contrastive_sft_examples() -> tuple[list[dict[str, Any]], list[str]]:
    """Converte o catálogo contrastivo original (`Apache-2.0`) em exemplos SFT limpos (0 overlap)."""
    disc_pairs, skipped = build_discriminative_pairs(
        pt_c_items=load_pt_c(),
        alba_items=load_alba_mcq(),
    )
    rows: list[dict[str, Any]] = []
    for p in disc_pairs:
        if p.get("pillar") != "discriminative_rewrite":
            continue
        msgs = list(p["prompt"]) + list(p["chosen"])
        rows.append(
            {
                "messages": msgs,
                "source": f"camoes_discriminative_pt:{p.get('category', 'geral')}",
                "license": "apache-2.0",
            }
        )
    return rows, skipped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construir dataset SFT v1.0 100% Apache-2.0 / permissivo")
    parser.add_argument("--model-config", type=Path, default=Path("configs/models/qwen35_9b_ollama.yaml"))
    parser.add_argument("--seeds", type=Path, default=Path("data/seeds/everyday_pt_v10_seeds.jsonl"))
    parser.add_argument("--self-replay", type=Path, default=Path("data/phase1/self_replay_qwen35.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/phase1/camoes_sft_v10_bf16.jsonl"))
    parser.add_argument("--n-culture-single", type=int, default=850)
    parser.add_argument("--n-culture-multiturn", type=int, default=500)
    parser.add_argument("--n-culture-proverbs", type=int, default=120)
    parser.add_argument("--n-everyday-seeds", type=int, default=40)
    parser.add_argument("--n-math", type=int, default=250)
    parser.add_argument("--n-swe", type=int, default=200)
    parser.add_argument("--max-chars", type=int, default=5800)
    parser.add_argument(
        "--include-linguistics-if",
        action="store_true",
        help="Opt-in (licença Apache-2.0 confirmada pela equipa AMALIA em 2026-12-14; desligado para reproduzir a v1.0).",
    )
    parser.add_argument("--linguistics-confirmed-license", type=str, default="apache-2.0")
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

    print("==> 2/6: A carregar amalia-llm/PT-Culture_Data (Apache-2.0, estratificado v1+v2 + MultiTurn)...", flush=True)
    raw_culture = load_pt_culture_stratified(
        n_single_turn=args.n_culture_single + 150,
        n_multiturn=args.n_culture_multiturn + 100,
        include_v1_proverbs=True,
        n_proverbs=args.n_culture_proverbs + 30,
        max_chars=args.max_chars,
        seed=args.seed,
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
    print(f"    PT-Culture_Data mantidos: {len(clean_culture)}", flush=True)

    print("==> 3/6: A gerar/carregar conversas quotidianas pt-PT (Qwen3.5-9B local, Apache-2.0)...", flush=True)
    client = LLMClient(ModelConfig.from_yaml(args.model_config))
    cache_dir = Path("data/phase1/v10_cache")
    raw_everyday = _generate_everyday_multiturn_qwen35(
        client,
        args.seeds,
        cache_dir / "everyday_pt_qwen35.jsonl",
        max_seeds=args.n_everyday_seeds,
    )
    clean_everyday, st_everyday = filter_sft_records(
        raw_everyday,
        source_name="camoes_everyday_pt_qwen35",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=0.0,
    )
    all_clean.extend(clean_everyday)
    stats_report.append(st_everyday.to_dict())

    raw_contrastive, disc_skipped = _build_contrastive_sft_examples()
    clean_contrastive, st_contrastive = filter_sft_records(
        raw_contrastive,
        source_name="camoes_discriminative_pt",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=0.0,
    )
    all_clean.extend(clean_contrastive)
    stats_report.append(st_contrastive.to_dict())
    print(
        f"    Everyday Qwen3.5 mantidos: {len(clean_everyday)} | Contrastivos originais: {len(clean_contrastive)}",
        flush=True,
    )

    if args.include_linguistics_if:
        print("==> [OPT-IN] A incluir amalia-llm/ptpt-linguistics-if com licença confirmada...", flush=True)
        raw_ling = load_amalia_pt_linguistics_if()
        for r in raw_ling:
            r["license"] = args.linguistics_confirmed_license
        clean_ling, st_ling = filter_sft_records(
            raw_ling,
            source_name="amalia-llm/ptpt-linguistics-if",
            bench_ngrams=bench_ngrams,
            max_pt_br_score=0.05,
        )
        all_clean.extend(clean_ling)
        stats_report.append(st_ling.to_dict())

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

    print("==> 6/6: Auditoria estrita de licenças v1.0 e gravação...", flush=True)
    for row in all_clean:
        assert_v10_record_compliant(
            row,
            allow_confirmed_linguistics_if=bool(args.include_linguistics_if),
        )

    rng.shuffle(all_clean)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in all_clean:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_source = Counter(str(r.get("source")) for r in all_clean)
    by_license = Counter(str(r.get("license")) for r in all_clean)
    tool_examples = sum(1 for r in all_clean if r.get("tools"))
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

    manifest = {
        "version": "CAMOES-v1.0-SFT-BF16",
        "license_policy": "Apache-2.0 / permissive-only (0% Gemma, 0% CC-BY-SA, 0% unlicensed)",
        "include_linguistics_if": bool(args.include_linguistics_if),
        "output": str(args.output),
        "total_examples": len(all_clean),
        "by_source": dict(by_source),
        "by_license": dict(by_license),
        "tool_examples_with_schema": tool_examples,
        "tool_examples_pct": round(tool_examples / max(len(all_clean), 1) * 100.0, 2),
        "tool_examples_with_tool_call": tool_call_turns,
        "multiturn_examples": multiturn_examples,
        "closed_think_examples": think_examples,
        "discriminative_skipped_overlap": disc_skipped,
        "benchmark_13grams_protected": len(bench_ngrams),
        "filter_stats": stats_report,
        "source_metadata": V10_SOURCE_METADATA,
        "seed": args.seed,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== MANIFESTO SFT v1.0 (100% APACHE-2.0 / PERMISSIVO) ===")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
