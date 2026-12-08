"""Motor de avaliação do Placar CAMÕES."""

from camoes.eval.benchmarks import (
    BENCHMARK_REGISTRY,
    PHASE0_DEFAULT_BENCHMARKS,
    BenchmarkResult,
)
from camoes.eval.runner import compare_scoreboards, run_evaluation

__all__ = [
    "BENCHMARK_REGISTRY",
    "PHASE0_DEFAULT_BENCHMARKS",
    "BenchmarkResult",
    "compare_scoreboards",
    "run_evaluation",
]
