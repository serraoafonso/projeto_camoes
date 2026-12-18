"""Testes unitários de extratores, descontaminação e suite de tool-calling."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from camoes.clients.llm import split_thinking
from camoes.data.decontamination import find_contaminated_examples
from camoes.eval.extractors import (
    extract_math_answer,
    extract_mcq_letter,
    math_answers_equivalent,
)
from camoes.eval.judge import judge_pt_pt_conversation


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


def test_judge_pt_pt_conversation_retries_on_context_size_overflow() -> None:
    calls: list[str] = []

    class _FakeJudgeClient:
        config = SimpleNamespace(model="granite4.2:8b")

        def chat(self, messages, temperature=0.0, max_tokens=300):  # noqa: ANN001, ARG002
            content = messages[-1]["content"]
            calls.append(content)
            if len(calls) == 1:
                raise RuntimeError(
                    "HTTP 400: prompt length (5624 tokens) exceeds the available context size (4096 tokens)"
                )
            return SimpleNamespace(
                content='{"score": 95, "variety": "pt-PT", "reason": "Português Europeu natural."}'
            )

    long_turn = "Resposta longa em português europeu. " * 250
    verdict = judge_pt_pt_conversation(
        _FakeJudgeClient(),  # type: ignore[arg-type]
        user_turns=["Pergunta 1", "Pergunta 2", "Pergunta 3"],
        assistant_turns=[long_turn, long_turn, long_turn],
    )
    assert len(calls) == 2
    assert len(calls[1]) < len(calls[0])
    assert "[…]" in calls[1]
    assert verdict.score == 95.0
    assert verdict.variety == "pt-PT"
    assert verdict.parse_error is None


def test_judge_pt_pt_conversation_propagates_non_context_errors() -> None:
    class _FailingClient:
        config = SimpleNamespace(model="granite4.2:8b")

        def chat(self, messages, temperature=0.0, max_tokens=300):  # noqa: ANN001, ARG002
            raise RuntimeError("Connection refused")

    with pytest.raises(RuntimeError, match="Connection refused"):
        judge_pt_pt_conversation(
            _FailingClient(),  # type: ignore[arg-type]
            user_turns=["Olá"],
            assistant_turns=["Olá, em que posso ajudar?"],
        )
