#!/usr/bin/env python3
"""Auditoria de fontes de dados candidatas para o `CAMÕES-35B` (`Qwen/Qwen4-35B-A3B`).

Para cada fonte do registo (`configs/data/phase4_35b_sources.yaml`):
1. Lê os metadados atuais do Hugging Face Hub (licença, acesso condicionado, última modificação)
   e compara-os com o registo — assinala `license_now_available` quando uma fonte pendente
   (ex.: `amalia-llm/EGSciQA-ptPT-V1`) ganha licença, ou `license_changed` se algo mudar.
   (`amalia-llm/ptpt-linguistics-if` saiu de pendente em 2026-12-14: Apache-2.0 confirmada.)
2. (Opcional, `--probe-rows N`) Descarrega N linhas de amostra via `datasets-server` e corre a
   sonda determinística de qualidade (`camoes.data.source_registry.probe_rows`): taxa de pt-BR,
   grafia pré-AO90 por 1000 palavras, respostas telegráficas e perguntas repetidas.

Saídas: `results/data_audit/<timestamp>/source_audit.json` + `source_audit.md`.
Código de saída 3 quando há alterações acionáveis (útil para agendamento diário).

Exemplos:
    python scripts/audit_data_sources.py
    python scripts/audit_data_sources.py --probe-rows 200
    python scripts/audit_data_sources.py --only amalia-llm/EGSciQA-ptPT-V1 --watch
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camoes.data.source_registry import (  # noqa: E402
    TIERS,
    DataSource,
    evaluate_hub_metadata,
    load_source_registry,
    probe_rows,
    probe_verdict,
)

HUB_API = "https://huggingface.co/api"
DATASETS_SERVER = "https://datasets-server.huggingface.co"
PAGE_DELAY_S = 1.0  # pausa entre páginas para respeitar o rate limit público
ACTIONABLE = {
    "license_now_available",
    "license_now_declared",
    "license_changed",
    "license_removed",
    "policy_violation",
    "unreachable",
}


def fetch_hub_info(client: httpx.Client, source: DataSource) -> dict[str, Any] | None:
    kind = "models" if source.kind == "hf_model" else "datasets"
    try:
        resp = client.get(f"{HUB_API}/{kind}/{source.id}")
        if resp.status_code != 200:
            return None
        return resp.json()
    except httpx.HTTPError:
        return None


def _get_page(
    client: httpx.Client, source: DataSource, offset: int, length: int
) -> tuple[list[dict[str, Any]], int]:
    assert source.probe is not None
    spec = source.probe
    endpoint = "filter" if spec.where else "rows"
    params: dict[str, Any] = {
        "dataset": source.id,
        "config": spec.config,
        "split": spec.split,
        "offset": offset,
        "length": length,
    }
    if spec.where:
        params["where"] = spec.where
    resp = None
    for attempt in range(6):
        resp = client.get(f"{DATASETS_SERVER}/{endpoint}", params=params)
        if resp.status_code == 200:
            break
        if resp.status_code not in (429, 500, 502, 503, 504):
            break  # 501/4xx (ex.: dataset sem pré-visualização) — não vale a pena insistir
        # Rate limit do datasets-server: recuo exponencial com teto (sem contornar o limite).
        time.sleep(min(60, 5 * 2**attempt))
    if resp is None or resp.status_code != 200:
        code = resp.status_code if resp is not None else "?"
        text = resp.text[:200] if resp is not None else ""
        raise RuntimeError(f"datasets-server {code}: {text}")
    time.sleep(PAGE_DELAY_S)
    payload = resp.json()
    return [item["row"] for item in payload.get("rows", [])], int(payload.get("num_rows_total") or 0)


def fetch_sample_rows(
    client: httpx.Client,
    source: DataSource,
    n_rows: int,
    *,
    pages: int = 10,
    seed: int = 20261212,
) -> list[dict[str, Any]]:
    """Obtém ~`n_rows` linhas espalhadas por todo o split (amostragem estratificada por posição).

    As primeiras linhas de um dataset são quase sempre enviesadas (p. ex. no Bagaço2 são todas
    dos dumps Common Crawl de 2013–2014, anteriores à adoção generalizada do AO90). Por isso,
    lê-se a primeira página só para saber `num_rows_total` e depois `pages` páginas em offsets
    pseudoaleatórios (semente fixa → reprodutível), uma por cada fatia igual do split.
    """
    page_len = max(1, min(100, -(-n_rows // pages)))
    first, total = _get_page(client, source, 0, page_len)
    if total <= n_rows or total == 0:
        rows = list(first)
        offset = len(first)
        while len(rows) < min(n_rows, total or n_rows):
            page, _ = _get_page(client, source, offset, min(100, n_rows - len(rows)))
            if not page:
                break
            rows.extend(page)
            offset += len(page)
        return rows[:n_rows]

    rng = random.Random(f"{seed}:{source.id}:{source.probe.config if source.probe else ''}")
    slice_size = total // pages
    rows: list[dict[str, Any]] = []
    for k in range(pages):
        lo = k * slice_size
        hi = max(lo, min(total - page_len, (k + 1) * slice_size - page_len))
        offset = rng.randint(lo, hi) if hi > lo else lo
        page, _ = _get_page(client, source, offset, page_len)
        rows.extend(page)
    return rows[:n_rows]


def fetch_rows_from_jsonl(
    client: httpx.Client,
    source: DataSource,
    n_rows: int,
    *,
    seed: int = 20261212,
    max_bytes: int = 400_000_000,
) -> list[dict[str, Any]]:
    """Fallback: lê o JSONL bruto do repo em *streaming* e faz amostragem por reservatório.

    Usado quando o datasets-server não consegue gerar pré-visualização (erros 501). A amostra
    por reservatório cobre o ficheiro inteiro (até `max_bytes`), evitando o viés das primeiras
    linhas. Só lê dados públicos para medição — não implica uso em treino.
    """
    assert source.probe is not None and source.probe.data_file
    url = f"https://huggingface.co/datasets/{source.id}/resolve/main/{source.probe.data_file}"
    rng = random.Random(f"{seed}:{source.id}:{source.probe.data_file}")
    reservoir: list[dict[str, Any]] = []
    seen = 0
    read_bytes = 0
    with client.stream("GET", url) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            read_bytes += len(line) + 1
            if read_bytes > max_bytes:
                break
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            seen += 1
            if len(reservoir) < n_rows:
                reservoir.append(row)
            else:
                j = rng.randint(0, seen - 1)
                if j < n_rows:
                    reservoir[j] = row
    return reservoir


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Auditoria de Fontes — {report['target_model']}",
        "",
        f"- Data: `{report['generated_at']}`",
        f"- Registo: `{report['registry']}` (auditado em {report['registry_audited_at']})",
        f"- Linhas por sonda: `{report['probe_rows']}`",
        "",
        "## Metadados do Hub",
        "",
        "| Fonte | Tier | Licença registada | Licença no Hub | Classe | Estado |",
        "|---|---|---|---|---|---|",
    ]
    for f in report["hub_findings"]:
        lines.append(
            f"| `{f['source_id']}` | {f['tier']} | `{f['expected_license'] or '—'}` | "
            f"`{f['hub_license'] or '—'}` | {f['hub_license_class']} | **{f['status']}** |"
        )
    if report["probes"]:
        lines += [
            "",
            "## Sonda de Qualidade (detetor determinístico — medição, não alvo)",
            "",
            "| Fonte | Linhas | pt-BR core % | pt-BR all % | Qualquer marca % | Pedidos pt-BR all % | "
            "Pré-AO90 /1k pal. | Mediana pal. | Curtas % | Perg. repetidas % | Veredito |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for p in report["probes"]:
            if "error" in p:
                lines.append(f"| `{p['source_id']}` | — | — | — | — | — | — | — | — | — | erro: {p['error'][:80]} |")
                continue
            s = p["stats"]
            lines.append(
                f"| `{p['source_id']}` | {s['rows_with_assistant_text']} | "
                f"{s['pt_br_rows_core_pct']:.1f} | {s['pt_br_rows_all_pct']:.1f} | "
                f"{s['pt_br_any_hit_rows_pct']:.1f} | "
                f"{(str(round(s['user_pt_br_rows_all_pct'], 1)) if s['rows_with_user_text'] else '—')} | "
                f"{s['pre_ao90_per_1k_words']:.2f} | {s['median_assistant_words']:.0f} | "
                f"{s['short_answer_turns_pct']:.1f} | {s['repeated_user_turn_rows_pct']:.1f} | "
                f"{p['verdict']} |"
            )
    actionable = [f for f in report["hub_findings"] if f["status"] in ACTIONABLE]
    lines += ["", "## Alterações acionáveis", ""]
    if actionable:
        lines += [f"- `{f['source_id']}`: **{f['status']}** — {f['message']}" for f in actionable]
    else:
        lines.append("- Nenhuma.")
    lines += ["", "## Legenda dos tiers", ""]
    lines += [f"- **{k}** — {v}" for k, v in TIERS.items()]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", default=str(ROOT / "configs/data/phase4_35b_sources.yaml"))
    parser.add_argument("--probe-rows", type=int, default=0, help="Linhas por sonda (0 = sem sonda).")
    parser.add_argument("--only", nargs="*", default=None, help="Auditar só estes IDs.")
    parser.add_argument("--out-dir", default=str(ROOT / "results/data_audit"))
    parser.add_argument("--watch", action="store_true", help="Imprime só alterações acionáveis.")
    args = parser.parse_args()

    registry = load_source_registry(args.registry)
    sources = [s for s in registry.sources if not args.only or s.id in args.only]

    findings = []
    probes = []
    with httpx.Client(timeout=60.0, follow_redirects=True, headers={"User-Agent": "camoes-audit/1.0"}) as client:
        for source in sources:
            if not source.is_hf:
                continue
            finding = evaluate_hub_metadata(source, fetch_hub_info(client, source))
            findings.append(finding.to_dict())
            if not args.watch:
                print(f"[{finding.status:>22}] {source.id} ({source.tier}) hub={finding.hub_license or '—'}")
            if args.probe_rows > 0 and source.probe is not None:
                try:
                    try:
                        rows = fetch_sample_rows(client, source, args.probe_rows)
                    except RuntimeError as server_exc:
                        if not source.probe.data_file:
                            raise
                        print(f"    datasets-server indisponível ({str(server_exc)[:60]}…); fallback JSONL")
                        rows = fetch_rows_from_jsonl(client, source, args.probe_rows)
                    stats = probe_rows(rows, source.probe)
                    verdict = probe_verdict(stats, roles=source.roles)
                    probes.append({"source_id": source.id, "tier": source.tier, "stats": stats.to_dict(), "verdict": verdict})
                    if not args.watch:
                        print(
                            f"    sonda: {stats.rows_with_assistant_text} linhas | pt-BR(all) "
                            f"{stats.pt_br_rows_all_pct:.1f}% (marca {stats.pt_br_any_hit_rows_pct:.1f}%) | "
                            f"pedidos pt-BR {stats.user_pt_br_rows_all_pct:.1f}% | pré-AO90 {stats.pre_ao90_per_1k_words:.2f}/1k | "
                            f"curtas {stats.short_answer_turns_pct:.1f}% → {verdict}"
                        )
                except Exception as exc:  # noqa: BLE001 — registar e continuar
                    probes.append({"source_id": source.id, "tier": source.tier, "error": str(exc)})
                    print(f"    sonda falhou: {exc}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "registry": str(Path(args.registry).relative_to(ROOT)) if Path(args.registry).is_relative_to(ROOT) else args.registry,
        "registry_audited_at": registry.audited_at,
        "target_model": registry.target_model,
        "probe_rows": args.probe_rows,
        "hub_findings": findings,
        "probes": probes,
    }
    out_dir = Path(args.out_dir) / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "source_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "source_audit.md").write_text(render_markdown(report), encoding="utf-8")

    actionable = [f for f in findings if f["status"] in ACTIONABLE]
    for f in actionable:
        print(f"⚠️  {f['source_id']}: {f['status']} — {f['message']}")
    print(f"Relatório: {out_dir / 'source_audit.md'}")
    return 3 if actionable else 0


if __name__ == "__main__":
    raise SystemExit(main())
