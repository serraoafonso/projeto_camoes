"""Testes unitários de extratores, descontaminação e suite de tool-calling."""

import json
from pathlib import Path

from camoes.clients.llm import split_thinking
from camoes.data.decontamination import find_contaminated_examples
from camoes.eval.extractors import (
    extract_math_answer,
    extract_mcq_letter,
    math_answers_equivalent,
)


def test_extract_mcq_letter_variants() -> None:
    assert extract_mcq_letter("B") == "B"
    assert extract_mcq_letter("Resposta: C") == "C"
    assert extract_mcq_letter("Depois de analisar tudo, a opção correta é **D**.") == "D"
    assert extract_mcq_letter("\\boxed{A}") == "A"
    assert extract_mcq_letter("Resposta: E", valid_letters="ABCD") is None


def test_extract_math_and_equivalence() -> None:
    assert extract_math_answer("Logo obtemos \\boxed{\\frac{9}{2}}.") == "\\frac{9}{2}"
    assert math_answers_equivalent("\\frac{9}{2}", "4.5") is True
    assert math_answers_equivalent("4,5", "4.5") is True
    assert math_answers_equivalent("12", "13") is False


def test_split_thinking_block() -> None:
    visible, reasoning = split_thinking("<think>Passo 1: pensar.</think>\nResposta: B")
    assert visible == "Resposta: B"
    assert reasoning == "Passo 1: pensar."

    vis_trunc, reas_trunc = split_thinking("<think>Passo 1: raciocínio truncado sem fecho")
    assert vis_trunc == ""
    assert reas_trunc == "Passo 1: raciocínio truncado sem fecho"


def test_decontamination_detects_exact_ngram_overlap() -> None:
    bench = [
        "Qual é a capital histórica da região do Minho mencionada no documento oficial de 2025?"
    ]
    cands = [
        "Um exemplo completamente diferente sobre receitas de bacalhau à Brás em Lisboa.",
        "Texto copiado: Qual é a capital histórica da região do Minho mencionada no documento oficial de 2025?",
    ]
    report = find_contaminated_examples(bench, cands, n=8)
    assert report.total_candidates == 2
    assert report.contaminated_count == 1
    assert report.contaminated_indices == [1]


def test_tool_calling_tasks_jsonl_is_valid() -> None:
    path = Path("data/benchmarks/tool_calling_pt/tasks.jsonl")
    assert path.exists()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 20
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
    no_tool_rows = [r for r in rows if r["expected_tool"] is None]
    assert len(no_tool_rows) >= 4
