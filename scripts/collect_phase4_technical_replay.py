#!/usr/bin/env python3
"""Recolhedor de pools técnicos e de *instruction-following* verificável (Fase 4 — Regra 2).

Prepara os blocos E (*instruction following* multi-turno, 10%) e F (*self-replay* técnico, 30%)
da mistura `v0` do `CAMÕES-35B` (`Qwen/Qwen4-35B-A3B`) a partir de fontes auditadas Tier A/B em
`configs/data/phase4_35b_sources.yaml`:

1. `nvidia/Nemotron-RL-Instruction-Following-MultiTurnChat-v1` (`cc-by-4.0`, Tier `A`) —
   ambientes multi-turno verificáveis de cumprimento de instruções (para adaptar a pt-PT).
2. `nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1` (`cc-by-4.0`, Tier `A`) —
   cenários verificáveis de *tool-calling* / agentes (protege `tool_calling_pt = 20/20` e `bfcl-pt-pt`).
3. `open-r1/OpenR1-Math-220k` (`apache-2.0`, Tier `A`) — problemas matemáticos com solução
   verificada (apenas enunciados + resposta verificada para regeneração *on-policy* com
   `reasoning_effort=high` no Qwen4).
4. `nvidia/Nemotron-SFT-SWE-v3` (filtrado linha a linha estritamente por licenças permissivas
   `apache-2.0`/`mit`/`bsd`/`cc-by-4.0`, Tier `B`) — tarefas reais de engenharia de software.

Uso:
    python3 scripts/collect_phase4_technical_replay.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camoes.data.phase4_collector import (  # noqa: E402
    clean_text,
    deduplicate_records,
    make_record,
    write_jsonl,
)
from camoes.data.source_registry import classify_license  # noqa: E402


def _list_data_files(api: HfApi, repo_id: str) -> tuple[list[str], str]:
    for rev in ("refs/convert/parquet", "main"):
        try:
            files = sorted(api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=rev))
            pqs = [f for f in files if f.endswith(".parquet")]
            if pqs:
                return pqs, rev
            if rev == "main":
                jls = [f for f in files if f.endswith(".jsonl") and not f.lower().endswith("readme.md")]
                if jls:
                    return jls, rev
        except Exception:  # noqa: BLE001
            continue
    return [], "main"


def _iter_file(path: Path):
    if path.suffix == ".parquet":
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2048):
            yield from batch.to_pylist()
    elif path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue


def _extract_prompt_text(row: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    for key in ("responses_create_params", "input", "messages", "conversations", "prompt"):
        val = row.get(key)
        if isinstance(val, str) and len(val.strip()) >= 15:
            return clean_text(val), [{"role": "user", "content": clean_text(val)}]
        if isinstance(val, dict) and isinstance(val.get("input"), list):
            val = val["input"]
        if isinstance(val, list):
            turns: list[dict[str, str]] = []
            for item in val:
                if isinstance(item, str):
                    try:
                        item = json.loads(item)
                    except json.JSONDecodeError:
                        continue
                if isinstance(item, dict):
                    role = str(item.get("role") or item.get("from") or "user").lower()
                    content = item.get("content") or item.get("value") or ""
                    if isinstance(content, list):
                        content = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
                    content = clean_text(content)
                    if content and role in ("user", "human", "system"):
                        turns.append({"role": role, "content": content})
            user_txts = [t["content"] for t in turns if t["role"] in ("user", "human")]
            if user_txts:
                return "\n\n".join(user_txts[:4]), turns[:6]
    # Fallback: primeiro campo textual suficientemente longo
    for k in ("problem", "question", "instruction", "query", "task"):
        v = row.get(k)
        if isinstance(v, str) and len(v.strip()) >= 15:
            return clean_text(v), [{"role": "user", "content": clean_text(v)}]
    return "", []


def collect_nemotron_rl(
    api: HfApi,
    cache_dir: Path,
    repo_id: str,
    domain: str,
    cap: int,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    files, rev = _list_data_files(api, repo_id)
    if not files:
        print(f"  [SKIP] {repo_id}: sem ficheiros parquet/jsonl")
        return out
    rng = random.Random(f"20261217:{repo_id}")
    for fn in files[:4]:
        if len(out) >= cap:
            break
        p = Path(hf_hub_download(repo_id=repo_id, filename=fn, repo_type="dataset", revision=rev, cache_dir=str(cache_dir)))
        rows = list(_iter_file(p))
        rng.shuffle(rows)
        for idx, row in enumerate(rows):
            if len(out) >= cap:
                break
            prompt_txt, turns = _extract_prompt_text(row)
            if not prompt_txt or len(prompt_txt) > 5000:
                continue
            tools = row.get("tools") or (row.get("responses_create_params") or {}).get("tools") if isinstance(row.get("responses_create_params"), dict) else row.get("tools")
            facts: dict[str, Any] = {"variety_source": "en", "adapt_to_ptpt": True}
            if tools:
                facts["has_tools"] = True
                facts["n_tools"] = len(tools) if isinstance(tools, list) else 1
            for meta_k in ("constraints", "instruction_id_list", "kwargs", "ground_truth", "category", "task_name"):
                if row.get(meta_k) is not None:
                    val_s = json.dumps(row[meta_k], ensure_ascii=False) if not isinstance(row[meta_k], str) else row[meta_k]
                    if len(val_s) <= 1200:
                        facts[meta_k] = row[meta_k]
            rec = make_record(
                pillar="technical_replay_prompts",
                role="replay",
                domain=domain,
                title=f"{domain}: {prompt_txt[:85]}",
                text=prompt_txt,
                prompt=turns[0]["content"] if turns else prompt_txt,
                turns=turns,
                facts=facts,
                source=repo_id,
                license_id="cc-by-4.0",
                tier="A",
                url=f"https://huggingface.co/datasets/{repo_id}",
                meta_linguistic=True,  # Prompts técnicos em EN para adaptação/replay (não contar na taxa pt-BR)
                id_seed=f"nemorl:{repo_id}:{fn}:{idx}",
            )
            out.append(rec.to_dict())
    print(f"  [OK] {repo_id}: {len(out):,} cenários recolhidos")
    return out


def collect_openr1_math(api: HfApi, cache_dir: Path, cap: int = 4000) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    repo_id = "open-r1/OpenR1-Math-220k"
    files, rev = _list_data_files(api, repo_id)
    pqs = [f for f in files if "default" in f] or files
    rng = random.Random("20261217:openr1")
    for fn in pqs[:2]:
        if len(out) >= cap:
            break
        p = Path(hf_hub_download(repo_id=repo_id, filename=fn, repo_type="dataset", revision=rev, cache_dir=str(cache_dir)))
        rows = list(_iter_file(p))
        rng.shuffle(rows)
        for idx, row in enumerate(rows):
            if len(out) >= cap:
                break
            prob = clean_text(row.get("problem") or "")
            ans = clean_text(row.get("answer") or "")
            if len(prob) < 25 or len(prob) > 2500 or not ans:
                continue
            corr = row.get("correctness_math_verify")
            if isinstance(corr, list) and not any(corr):
                continue
            rec = make_record(
                pillar="technical_replay_prompts",
                role="replay",
                domain="replay_matematica_openr1",
                title=f"Matemática OpenR1: {prob[:80]}",
                text=prob,
                prompt=prob,
                response=ans,
                facts={"verified_answer": ans, "problem_type": str(row.get("problem_type") or ""), "reasoning_effort": "high"},
                source=repo_id,
                license_id="apache-2.0",
                tier="A",
                url=f"https://huggingface.co/datasets/{repo_id}",
                meta_linguistic=True,
                id_seed=f"openr1:{fn}:{idx}",
            )
            out.append(rec.to_dict())
    print(f"  [OK] {repo_id}: {len(out):,} problemas matemáticos verificados (Apache-2.0)")
    return out


def collect_nemotron_swe(api: HfApi, cache_dir: Path, cap: int = 2500) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    repo_id = "nvidia/Nemotron-SFT-SWE-v3"
    files, rev = _list_data_files(api, repo_id)
    if not files:
        print(f"  [SKIP] {repo_id}: sem ficheiros parquet/jsonl")
        return out
    blocked_lic = 0
    for fn in files[:2]:
        if len(out) >= cap:
            break
        p = Path(hf_hub_download(repo_id=repo_id, filename=fn, repo_type="dataset", revision=rev, cache_dir=str(cache_dir)))
        for idx, row in enumerate(_iter_file(p)):
            if len(out) >= cap:
                break
            row_lic = str(row.get("license") or "").strip().lower()
            if classify_license(row_lic) != "allowed":
                blocked_lic += 1
                continue
            prompt_txt, turns = _extract_prompt_text(row)
            if not prompt_txt or len(prompt_txt) < 40 or len(prompt_txt) > 5000:
                continue
            rec = make_record(
                pillar="technical_replay_prompts",
                role="replay",
                domain="replay_codigo_swe",
                title=f"SWE / Código ({row_lic}): {prompt_txt[:75]}",
                text=prompt_txt,
                prompt=turns[0]["content"] if turns else prompt_txt,
                turns=turns,
                facts={"row_license": row_lic, "reasoning_effort": "high"},
                source=repo_id,
                license_id=row_lic,
                tier="B",
                url=f"https://huggingface.co/datasets/{repo_id}",
                meta_linguistic=True,
                id_seed=f"swev3:{fn}:{idx}",
            )
            out.append(rec.to_dict())
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
    print(f"  [OK] {repo_id}: {len(out):,} tarefas SWE permissivas (bloqueadas por licença={blocked_lic:,})")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "data/phase4/raw/technical_replay_prompts.jsonl"))
    parser.add_argument("--cache-dir", default=str(ROOT / "data/phase4/cache/hf_tech"))
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    print("=== RECOLHA DE POOLS TÉCNICOS & INSTRUCTION-FOLLOWING (FASE 4 — REGRA 2) ===")
    all_records: list[dict[str, Any]] = []
    all_records.extend(
        collect_nemotron_rl(
            api,
            cache_dir,
            "nvidia/Nemotron-RL-Instruction-Following-MultiTurnChat-v1",
            "replay_if_multiturn",
            cap=3000,
        )
    )
    all_records.extend(
        collect_nemotron_rl(
            api,
            cache_dir,
            "nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1",
            "replay_tool_calling_agentic",
            cap=3500,
        )
    )
    all_records.extend(collect_openr1_math(api, cache_dir, cap=4000))
    all_records.extend(collect_nemotron_swe(api, cache_dir, cap=2500))

    deduped, dropped = deduplicate_records(all_records)
    n_written = write_jsonl(args.out, deduped)
    print(f"\n=== RESUMO REPLAY TÉCNICO & IF ===")
    print(f"Ficheiro: {args.out} | Registos escritos: {n_written:,} (duplicados removidos: {dropped:,})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
