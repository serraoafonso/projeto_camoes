"""Orquestrador de avaliações, persistência reprodutível e comparação lado-a-lado."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from camoes import __version__
from camoes.clients import LLMClient, ModelConfig
from camoes.detector import DETECTOR_VERSION
from camoes.eval.benchmarks import BENCHMARK_REGISTRY, BenchmarkResult
from camoes.eval.stats import compare_binary_traces, wilson_ci_95


def _git_commit_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:  # noqa: BLE001
        return "uncommitted"


def _render_markdown_report(scoreboard: dict[str, Any]) -> str:
    meta = scoreboard["metadata"]
    lines = [
        f"# Placar CAMÕES — {meta['model_name']}",
        "",
        f"- **Data (UTC):** {meta['timestamp_utc']}",
        f"- **Modelo:** `{meta['model_id']}` (`{meta['base_url']}`)",
        f"- **Versão CAMÕES / Detetor:** `{meta['camoes_version']}` / `{meta['detector_version']}`",
        f"- **Git commit:** `{meta['git_commit']}`",
        f"- **Limite por benchmark:** `{meta['limit'] or 'completo'}`",
        "",
        "## Resumo",
        "",
        "| Benchmark | Estado | Métrica Principal | Pontuação | Itens |",
        "| :--- | :--- | :--- | ---: | ---: |",
    ]
    for name, res in scoreboard["benchmarks"].items():
        score_str = f"{res['primary_score']:.2f}" if res["primary_score"] is not None else "—"
        lines.append(
            f"| `{name}` | {res['status']} | `{res['primary_metric']}` | **{score_str}** | {res['num_items']} |"
        )

    lines.extend(["", "## Detalhes", ""])
    for name, res in scoreboard["benchmarks"].items():
        lines.append(f"### `{name}`")
        if res.get("note"):
            lines.append(f"> {res['note']}")
        if res.get("metrics"):
            lines.append("```json")
            lines.append(json.dumps(res["metrics"], ensure_ascii=False, indent=2))
            lines.append("```")
        lines.append("")

    return "\n".join(lines)


def run_evaluation(
    model_config: ModelConfig,
    benchmarks: list[str],
    *,
    output_root: Path = Path("results"),
    limit: int | None = None,
    judge_configs: list[ModelConfig] | None = None,
    run_tag: str | None = None,
) -> Path:
    """Executa os benchmarks selecionados e grava `scoreboard.json`, `report.md` e traces."""
    unknown = [b for b in benchmarks if b not in BENCHMARK_REGISTRY]
    if unknown:
        raise ValueError(
            f"Benchmarks desconhecidos: {unknown}. Disponíveis: {list(BENCHMARK_REGISTRY)}"
        )

    client = LLMClient(model_config)
    judges = [LLMClient(jc) for jc in (judge_configs or [])]

    now = datetime.now(timezone.utc)
    safe_model = model_config.name.lower().replace(" ", "_").replace("/", "_")
    suffix = f"_{run_tag}" if run_tag else ""
    run_dir = output_root / f"{now.strftime('%Y%m%d_%H%M%S')}_{safe_model}{suffix}"
    traces_dir = run_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    scoreboard: dict[str, Any] = {
        "metadata": {
            "timestamp_utc": now.isoformat(),
            "model_name": model_config.name,
            "model_id": model_config.model,
            "base_url": model_config.resolve_base_url(),
            "temperature": model_config.temperature,
            "max_tokens": model_config.max_tokens,
            "extra_body": model_config.extra_body,
            "system_prompt": model_config.system_prompt,
            "limit": limit,
            "judges": [jc.model for jc in (judge_configs or [])],
            "camoes_version": __version__,
            "detector_version": DETECTOR_VERSION,
            "git_commit": _git_commit_short(),
        },
        "benchmarks": {},
    }

    results: dict[str, BenchmarkResult] = {}
    for bench_name in benchmarks:
        fn = BENCHMARK_REGISTRY[bench_name]
        res = fn(client, limit=limit, judges=judges)
        results[bench_name] = res

        trace_path = traces_dir / f"{bench_name}.jsonl"
        with trace_path.open("w", encoding="utf-8") as fh:
            for item in res.traces:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

        # Gravação incremental após cada benchmark para resiliência contra interrupções
        scoreboard["benchmarks"][bench_name] = res.summary_dict()
        (run_dir / "scoreboard.json").write_text(
            json.dumps(scoreboard, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (run_dir / "report.md").write_text(_render_markdown_report(scoreboard), encoding="utf-8")

    return run_dir


def _model_display_name(sb: dict[str, Any], fallback: str) -> str:
    meta = sb.get("metadata") or {}
    return str(meta.get("model_name") or sb.get("label") or fallback)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compare_scoreboards(paths: list[Path], *, show_ci: bool = True) -> str:
    """Gera tabela Markdown lado-a-lado (com IC Wilson 95% e McNemar emparelhado quando disponível)."""
    loaded: list[tuple[Path, dict[str, Any]]] = []
    for p in paths:
        run_dir = p if p.is_dir() else p.parent
        sb_path = p / "scoreboard.json" if p.is_dir() else p
        loaded.append((run_dir, json.loads(sb_path.read_text(encoding="utf-8"))))

    all_benchmarks: list[str] = []
    for _, sb in loaded:
        for b in sb["benchmarks"]:
            if b not in all_benchmarks:
                all_benchmarks.append(b)

    headers = ["Benchmark"] + [_model_display_name(sb, d.name) for d, sb in loaded]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| :--- | " + " | ".join(["---:"] * len(loaded)) + " |",
    ]
    for b in all_benchmarks:
        row = [f"`{b}`"]
        for _, sb in loaded:
            entry = sb["benchmarks"].get(b)
            if not entry or entry.get("primary_score") is None:
                row.append("—")
            else:
                score = float(entry["primary_score"])
                cell = f"{score:.2f}"
                if show_ci:
                    n = int(entry.get("num_items") or 0)
                    metrics = entry.get("metrics") or {}
                    succ = metrics.get("correct")
                    if succ is None:
                        succ = metrics.get("passed")
                    if succ is not None and n > 0:
                        lo, hi = wilson_ci_95(int(succ), n)
                        cell = f"{score:.2f} [{lo:.1f}, {hi:.1f}]"
                row.append(cell)
        lines.append("| " + " | ".join(row) + " |")

    # Se forem comparadas exatamente 2 execuções com traces, acrescentar McNemar emparelhado
    if len(loaded) == 2:
        (dir_a, sb_a), (dir_b, sb_b) = loaded
        name_a = _model_display_name(sb_a, dir_a.name)
        name_b = _model_display_name(sb_b, dir_b.name)
        paired_rows: list[str] = []
        for b in all_benchmarks:
            ta = _load_jsonl(dir_a / "traces" / f"{b}.jsonl")
            tb = _load_jsonl(dir_b / "traces" / f"{b}.jsonl")
            if not ta or not tb:
                continue
            stat = compare_binary_traces(ta, tb)
            if stat is None:
                continue
            sig = "sim (p<0,05)" if stat["mcnemar_p"] < 0.05 else "não"
            paired_rows.append(
                f"| `{b}` | {stat['n_paired']} | {stat['delta_b_minus_a_pp']:+.2f} pp | "
                f"{stat['only_a']} / {stat['only_b']} | {stat['mcnemar_p']:.4f} | {sig} |"
            )
        if paired_rows:
            lines.extend(
                [
                    "",
                    f"### Significância Emparelhada (McNemar Exato: `{name_b}` vs `{name_a}`)",
                    "",
                    "| Benchmark | n emparelhado | Δ (B − A) | Só A / Só B | p-value | Significativo? |",
                    "| :--- | ---: | ---: | :---: | ---: | :---: |",
                    *paired_rows,
                ]
            )
    return "\n".join(lines)
