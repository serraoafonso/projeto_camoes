"""Fase 1 — Laboratório de Dados Limpos (Qualidade > Quantidade).

Funções principais:
- Normalização de conversas dos datasets públicos do AMALIA (`PT-Culture_Data`,
  `ptpt-linguistics-if`, `AMALIA-LLM-0626-SFT-Dataset`, `DPO-Dataset`) para o
  formato padrão OpenAI `messages`.
- Filtragem rigorosa de qualidade pt-PT com o detetor determinístico de pt-BR.
- Descontaminação automática por n-grams contra todos os benchmarks do placar.
- Mistura com Replay (10%–20%) de exemplos de matemática, código e tool-calling
  para proteger a inteligência original do modelo base.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from camoes.data.decontamination import extract_ngrams
from camoes.data.loaders import (
    DEFAULT_CACHE_DIR,
    _download_hf_file,
    _fetch_datasets_server_rows,
    load_alba_mcq,
    load_cultura_viva,
    load_iave_clean,
    load_math_500_pt,
    load_p3b3,
    load_pt_c,
    load_pt_exams,
    load_tool_calling_pt,
)
from camoes.detector import analyze_text

_ROLE_MAP = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
}


@dataclass
class FilterStats:
    source: str
    total_seen: int = 0
    kept: int = 0
    dropped_invalid: int = 0
    dropped_pt_br: int = 0
    dropped_contaminated: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "total_seen": self.total_seen,
            "kept": self.kept,
            "dropped_invalid": self.dropped_invalid,
            "dropped_pt_br": self.dropped_pt_br,
            "dropped_contaminated": self.dropped_contaminated,
        }


def normalize_messages(raw_conv: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Converte formatos ShareGPT (`from`/`value`) ou AMALIA (`role`: `human`) para `role`/`content`."""
    normalized: list[dict[str, str]] = []
    for turn in raw_conv:
        if not isinstance(turn, dict):
            continue
        raw_role = str(turn.get("role") or turn.get("from") or "").strip().lower()
        role = _ROLE_MAP.get(raw_role)
        content = turn.get("content") if "content" in turn else turn.get("value")
        if role is None or not isinstance(content, str) or not content.strip():
            continue
        normalized.append({"role": role, "content": content.strip()})
    return normalized


def build_benchmark_ngram_index(n: int = 13) -> set[tuple[str, ...]]:
    """Constrói o índice unificado de n-grams de todos os benchmarks do Placar CAMÕES."""
    texts: list[str] = []
    for item in load_pt_c():
        texts.append(item["text"])
    for item in load_alba_mcq():
        texts.append(item["question"])
    for item in load_cultura_viva():
        texts.append(item["question"])
    for item in load_pt_exams():
        texts.append(item["question"])
    for item in load_iave_clean():
        texts.append(item["question"])
    for item in load_p3b3():
        texts.extend(item["conversation"])
    for item in load_math_500_pt():
        texts.append(item["problem"])
    for item in load_tool_calling_pt():
        texts.append(item["prompt"])

    index: set[tuple[str, ...]] = set()
    for txt in texts:
        index.update(extract_ngrams(txt, n=n))
    return index


def is_contaminated(messages: list[dict[str, str]], bench_ngrams: set[tuple[str, ...]], n: int = 13) -> bool:
    joined = " ".join(m["content"] for m in messages)
    cand_ngrams = extract_ngrams(joined, n=n)
    return bool(cand_ngrams) and not cand_ngrams.isdisjoint(bench_ngrams)


def assistant_pt_br_score(messages: list[dict[str, str]]) -> float:
    assistant_texts = [m["content"] for m in messages if m["role"] == "assistant"]
    if not assistant_texts:
        return 1.0
    scores = [analyze_text(t).pt_br_score for t in assistant_texts]
    return max(scores)


def filter_sft_records(
    raw_records: Iterable[dict[str, Any]],
    *,
    source_name: str,
    bench_ngrams: set[tuple[str, ...]],
    max_pt_br_score: float = 0.10,
    min_assistant_chars: int = 20,
    ngram: int = 13,
    max_keep: int | None = None,
) -> tuple[list[dict[str, Any]], FilterStats]:
    """Filtra conversas SFT garantindo qualidade pt-PT e zero contaminação."""
    stats = FilterStats(source=source_name)
    cleaned: list[dict[str, Any]] = []

    for row in raw_records:
        stats.total_seen += 1
        raw_conv = row.get("conversations") or row.get("messages") or []
        messages = normalize_messages(raw_conv)
        if len(messages) < 2 or not any(m["role"] == "assistant" for m in messages):
            stats.dropped_invalid += 1
            continue

        total_asst_chars = sum(len(m["content"]) for m in messages if m["role"] == "assistant")
        if total_asst_chars < min_assistant_chars:
            stats.dropped_invalid += 1
            continue

        if bench_ngrams and is_contaminated(messages, bench_ngrams, n=ngram):
            stats.dropped_contaminated += 1
            continue

        br_score = assistant_pt_br_score(messages)
        if br_score > max_pt_br_score:
            stats.dropped_pt_br += 1
            continue

        cleaned.append(
            {
                "messages": messages,
                "source": source_name,
                "pt_br_score": round(br_score, 4),
            }
        )
        stats.kept += 1
        if max_keep is not None and stats.kept >= max_keep:
            break

    return cleaned, stats


def load_amalia_pt_linguistics_if(cache_dir: Path = DEFAULT_CACHE_DIR) -> list[dict[str, Any]]:
    path = _download_hf_file("amalia-llm/ptpt-linguistics-if", "train.jsonl", cache_dir=cache_dir)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_amalia_pt_culture(
    max_rows: int | None = 5000,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    path = _download_hf_file(
        "amalia-llm/PT-Culture_Data", "culture_data_sft_v2.jsonl", cache_dir=cache_dir
    )
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if max_rows is not None and len(rows) >= max_rows:
                break
    return rows


def load_amalia_sft_replay_subset(
    max_rows: int = 1000,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Carrega exemplos de matemática/código do `AMALIA-LLM-0626-SFT-Dataset` para Replay."""
    return _fetch_datasets_server_rows(
        dataset="amalia-llm/AMALIA-LLM-0626-SFT-Dataset",
        config="ramp_down",
        split="train",
        cache_dir=cache_dir,
        limit=max_rows,
    )


def mix_with_replay(
    pt_pt_examples: list[dict[str, Any]],
    replay_examples: list[dict[str, Any]],
    *,
    replay_ratio: float = 0.15,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Mistura exemplos pt-PT com 10%–20% de Replay para evitar perda de inteligência."""
    if not (0.0 <= replay_ratio < 0.5):
        raise ValueError("replay_ratio deve estar entre 0.0 e 0.5 (recomendado: 0.10–0.20).")

    rng = random.Random(seed)
    pt_copy = list(pt_pt_examples)
    rep_copy = list(replay_examples)
    rng.shuffle(pt_copy)
    rng.shuffle(rep_copy)

    if replay_ratio == 0.0 or not rep_copy:
        return pt_copy

    target_replay = min(len(rep_copy), int(round(len(pt_copy) * replay_ratio / (1.0 - replay_ratio))))
    mixed = pt_copy + rep_copy[:target_replay]
    rng.shuffle(mixed)
    return mixed
