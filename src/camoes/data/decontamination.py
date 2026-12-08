"""Verificação de contaminação (sobreposição de n-grams) entre treino e benchmarks.

Garante a regra da Fase 1: zero fuga de dados dos testes para os conjuntos de SFT/DPO.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_for_ngrams(text: str) -> list[str]:
    """Normaliza texto para minúsculas sem acentos nem pontuação."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _TOKEN_RE.findall(ascii_text)


def extract_ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    tokens = normalize_for_ngrams(text)
    if len(tokens) < n:
        return {tuple(tokens)} if len(tokens) >= max(4, n // 2) else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


@dataclass
class ContaminationReport:
    n: int
    total_candidates: int
    contaminated_count: int
    contaminated_indices: list[int]

    @property
    def clean_count(self) -> int:
        return self.total_candidates - self.contaminated_count

    @property
    def contamination_rate(self) -> float:
        if self.total_candidates == 0:
            return 0.0
        return self.contaminated_count / self.total_candidates


def find_contaminated_examples(
    benchmark_texts: Iterable[str],
    candidate_texts: Iterable[str],
    *,
    n: int = 13,
) -> ContaminationReport:
    """Identifica exemplos de treino com sobreposição exata de n-grams nos benchmarks."""
    bench_ngrams: set[tuple[str, ...]] = set()
    for text in benchmark_texts:
        bench_ngrams.update(extract_ngrams(text, n=n))

    contaminated_indices: list[int] = []
    total = 0
    for idx, cand in enumerate(candidate_texts):
        total += 1
        cand_ngrams = extract_ngrams(cand, n=n)
        if cand_ngrams and not cand_ngrams.isdisjoint(bench_ngrams):
            contaminated_indices.append(idx)

    return ContaminationReport(
        n=n,
        total_candidates=total,
        contaminated_count=len(contaminated_indices),
        contaminated_indices=contaminated_indices,
    )
