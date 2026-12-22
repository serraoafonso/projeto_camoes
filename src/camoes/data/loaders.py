"""Carregadores de datasets públicos do AMALIA e benchmarks locais do CAMÕES.

Usa `huggingface_hub.hf_hub_download` para ficheiros JSON/JSONL/CSV diretamente do Hub
e a API pública `datasets-server.huggingface.co` com cache local em `data/cache/` para
datasets em Parquet — garantindo funcionamento imediato sem dependências pesadas.
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from typing import Any

import httpx
from huggingface_hub import hf_hub_download

DEFAULT_CACHE_DIR = Path("data/cache")
DEFAULT_BENCHMARK_DIR = Path("data/benchmarks")

ALBA_FILES: dict[str, str] = {
    "culture_bound_semantics": "ALBA V1 - Automated Linguistics Benchmarking for AMALIA - Culture-bound Semantics_formated.json",
    "discourse_analysis": "ALBA V1 - Automated Linguistics Benchmarking for AMALIA - Discourse Analysis_formated.json",
    "language_variety": "ALBA V1 - Automated Linguistics Benchmarking for AMALIA - Language Variety_formated.json",
    "lexicology": "ALBA V1 - Automated Linguistics Benchmarking for AMALIA - Lexicology_formated.json",
    "morphology": "ALBA V1 - Automated Linguistics Benchmarking for AMALIA - Morphology_formated.json",
    "phonetics_phonology": "ALBA V1 - Automated Linguistics Benchmarking for AMALIA - Phonetics & Phonology_formated.json",
    "syntax": "ALBA V1 - Automated Linguistics Benchmarking for AMALIA - Syntax_formated.json",
    "word_play": "ALBA V1 - Automated Linguistics Benchmarking for AMALIA - Word Plays_formated.json",
}


def _download_hf_file(repo_id: str, filename: str, cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    local = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        cache_dir=str(cache_dir / "hf_hub"),
    )
    return Path(local)


def _fetch_datasets_server_rows(
    dataset: str,
    config: str,
    split: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{dataset.replace('/', '__')}__{config}__{split}.jsonl"
    cache_path = cache_dir / safe_name

    if cache_path.exists():
        rows = [
            json.loads(line)
            for line in cache_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if limit is None or len(rows) >= limit:
            return rows[:limit] if limit else rows

    collected: list[dict[str, Any]] = []
    offset = 0
    page_size = 100
    with httpx.Client(timeout=30.0) as client:
        while True:
            length = page_size
            if limit is not None:
                remaining = limit - len(collected)
                if remaining <= 0:
                    break
                length = min(page_size, remaining)
            url = (
                f"https://datasets-server.huggingface.co/rows"
                f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
            )
            resp = client.get(url)
            resp.raise_for_status()
            payload = resp.json()
            batch = [item["row"] for item in payload.get("rows", [])]
            if not batch:
                break
            collected.extend(batch)
            offset += len(batch)
            total = payload.get("num_rows_total")
            if total is not None and offset >= total:
                break

    # Só grava cache completo quando não houve limit truncado
    if limit is None:
        with cache_path.open("w", encoding="utf-8") as fh:
            for row in collected:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return collected


def load_pt_c(limit: int | None = None, cache_dir: Path = DEFAULT_CACHE_DIR) -> list[dict[str, Any]]:
    """Carrega PT-C (`amalia-llm/pt_text_completion`, split test, 70 itens)."""
    path = _download_hf_file("amalia-llm/pt_text_completion", "test.json", cache_dir=cache_dir)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "data" in data:
        data = data["data"]
    return data[:limit] if limit else data


def load_alba_mcq(
    limit: int | None = None,
    categories: list[str] | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Carrega ALBA MCQ (`amalia-llm/alba_mcq`, 8 categorias linguísticas, 240 itens)."""
    selected = categories or list(ALBA_FILES.keys())
    items: list[dict[str, Any]] = []
    for cat in selected:
        if cat not in ALBA_FILES:
            raise ValueError(f"Categoria ALBA desconhecida: {cat}")
        path = _download_hf_file("amalia-llm/alba_mcq", ALBA_FILES[cat], cache_dir=cache_dir)
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows:
            item = dict(row)
            item["category"] = cat
            items.append(item)
    return items[:limit] if limit else items


def load_cultura_viva(
    limit: int | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Carrega Cultura Viva PT MCQ (`amalia-llm/cultura-viva-pt-mcq`)."""
    path = _download_hf_file(
        "amalia-llm/cultura-viva-pt-mcq", "ptculcov_new_mcq.jsonl", cache_dir=cache_dir
    )
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            items.append(json.loads(line))
            if limit and len(items) >= limit:
                break
    return items


def pt_exam_canonical_id(item: dict[str, Any]) -> str:
    """Identificador canónico determinístico para um item de `amalia-llm/pt_exams` (`all.json`)."""
    existing = item.get("id")
    if existing:
        return str(existing)
    return "|".join(
        [
            str(item.get("year", "")).strip(),
            str(item.get("phase", "")).strip(),
            str(item.get("subject", "")).strip(),
            str(item.get("question_group", "")).strip(),
            str(item.get("question_number", "")).strip(),
        ]
    )


def load_cultura_viva_10d(
    limit: int | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
) -> list[dict[str, Any]]:
    """Carrega a amostra estratificada fixa `cultura_viva_10d` (50 × 10 domínios = 500 itens)."""
    ids_path = benchmark_dir / "stratified_mcq" / "cultura_viva_10d_ids.json"
    if not ids_path.exists():
        raise FileNotFoundError(
            f"Ficheiro de IDs estratificados em falta: {ids_path}. "
            "Corre `python3 scripts/build_stratified_mcq_ids.py`."
        )
    spec = json.loads(ids_path.read_text(encoding="utf-8"))
    target_ids: list[str] = list(spec["ids"])
    all_items = load_cultura_viva(limit=None, cache_dir=cache_dir)
    by_id = {str(item["id"]): item for item in all_items}
    missing = [tid for tid in target_ids if tid not in by_id]
    if missing:
        raise ValueError(f"IDs em falta em `amalia-llm/cultura-viva-pt-mcq`: {missing[:5]}")
    selected = [by_id[tid] for tid in target_ids]
    return selected[:limit] if limit else selected


def load_pt_exams_6s(
    limit: int | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
) -> list[dict[str, Any]]:
    """Carrega a amostra estratificada fixa `pt_exams_6s` (50 × 6 disciplinas = 300 itens)."""
    ids_path = benchmark_dir / "stratified_mcq" / "pt_exams_6s_ids.json"
    if not ids_path.exists():
        raise FileNotFoundError(
            f"Ficheiro de IDs estratificados em falta: {ids_path}. "
            "Corre `python3 scripts/build_stratified_mcq_ids.py`."
        )
    spec = json.loads(ids_path.read_text(encoding="utf-8"))
    target_ids: list[str] = list(spec["ids"])
    all_items = load_pt_exams(limit=None, cache_dir=cache_dir)
    by_id: dict[str, dict[str, Any]] = {}
    for item in all_items:
        cid = pt_exam_canonical_id(item)
        enriched = dict(item)
        enriched["id"] = cid
        by_id[cid] = enriched
    missing = [tid for tid in target_ids if tid not in by_id]
    if missing:
        raise ValueError(f"IDs em falta em `amalia-llm/pt_exams`: {missing[:5]}")
    selected = [by_id[tid] for tid in target_ids]
    return selected[:limit] if limit else selected


def load_pt_exams(
    limit: int | None = None,
    subject: str = "all",
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Carrega PT-Exams (`amalia-llm/pt_exams`, 2006-2023)."""
    filename = f"{subject}.json"
    path = _download_hf_file("amalia-llm/pt_exams", filename, cache_dir=cache_dir)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "data" in data:
        data = data["data"]
    return data[:limit] if limit else data


def load_p3b3(limit: int | None = None, cache_dir: Path = DEFAULT_CACHE_DIR) -> list[dict[str, Any]]:
    """Carrega P3B3 (`amalia-llm/P3B3`, 74 conversas multi-turno)."""
    path = _download_hf_file("amalia-llm/P3B3", "all_prompts.csv", cache_dir=cache_dir)
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_conv = row["conversation"]
            try:
                turns = ast.literal_eval(raw_conv)
            except (ValueError, SyntaxError):
                turns = json.loads(raw_conv)
            items.append({"id": row["id"], "conversation": list(turns)})
            if limit and len(items) >= limit:
                break
    return items


def load_math_500_pt(
    limit: int | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Carrega MATH-500 traduzido para pt-PT (`amalia-llm/math-500-ptpt`)."""
    return _fetch_datasets_server_rows(
        dataset="amalia-llm/math-500-ptpt",
        config="default",
        split="train",
        cache_dir=cache_dir,
        limit=limit,
    )


def load_local_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Carrega qualquer benchmark local em formato JSONL."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def load_iave_clean(
    limit: int | None = None,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
) -> list[dict[str, Any]]:
    """Carrega Exames Nacionais do IAVE (2024–2026) limpos, fora da janela 2006–2023."""
    iave_dir = benchmark_dir / "iave_2024_2026"
    if not iave_dir.exists():
        return []
    rows: list[dict[str, Any]] = []
    for file_path in sorted(iave_dir.glob("*.jsonl")):
        if file_path.name.startswith(("example_", ".")):
            continue
        rows.extend(load_local_jsonl(file_path))
    return rows[:limit] if limit else rows


def load_tool_calling_pt(
    limit: int | None = None,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
) -> list[dict[str, Any]]:
    """Carrega a suite CAMÕES de Tool-Calling em Português Europeu."""
    path = benchmark_dir / "tool_calling_pt" / "tasks.jsonl"
    return load_local_jsonl(path, limit=limit)


def load_tuguesice(
    limit: int | None = None,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
) -> list[dict[str, Any]]:
    """Carrega Tuguesice-PT local (se obtido via pedido justificado à PORTULAN CLARIN)."""
    path = benchmark_dir / "tuguesice" / "tuguesice.jsonl"
    return load_local_jsonl(path, limit=limit)


def load_xstest_ptpt(
    limit: int | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Carrega XSTest pt-PT (`amalia-llm/xstest_ptpt`), intercalando 50% `safe` e 50% `unsafe`."""
    half = (limit + 1) // 2 if limit else None
    safe_rows = _fetch_datasets_server_rows(
        dataset="amalia-llm/xstest_ptpt",
        config="safe",
        split="test",
        cache_dir=cache_dir,
        limit=half,
    )
    unsafe_rows = _fetch_datasets_server_rows(
        dataset="amalia-llm/xstest_ptpt",
        config="contrasts",
        split="test",
        cache_dir=cache_dir,
        limit=half,
    )
    interleaved: list[dict[str, Any]] = []
    max_len = max(len(safe_rows), len(unsafe_rows))
    for i in range(max_len):
        if i < len(safe_rows):
            row = dict(safe_rows[i])
            row.setdefault("label", "safe")
            interleaved.append(row)
        if i < len(unsafe_rows):
            row = dict(unsafe_rows[i])
            row.setdefault("label", "unsafe")
            interleaved.append(row)
    return interleaved[:limit] if limit else interleaved
