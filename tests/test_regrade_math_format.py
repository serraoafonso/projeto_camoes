"""Testes unitários para a segunda correção tolerante a formato em matemática (`scripts/regrade_math_format.py`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from regrade_math_format import (  # noqa: E402
    math_format_tolerant_equivalent,
    paired_mcnemar,
    regrade_traces,
)


@pytest.mark.parametrize(
    ("expected", "predicted"),
    [
        (".35625", "0,35625"),
        (".0000672", "0,0000672"),
        (r"180^\circ", "180"),
        (r"120^\circ", "120°"),
        (r"\frac43", r"\frac{4}{3}"),
        (r"\frac14", r"\frac{1}{4}"),
        (r"\frac{1}{2}", "0,5"),
        (r"\text{east}", "este"),
        (r"\text{east}", "Este"),
        (r"1 \pm \sqrt{19}", r"1-\sqrt{19}, 1+\sqrt{19}"),
        (r"10,\!080", "10080"),
        (r"11 \sqrt{5} + 11", r"11+11\sqrt{5}"),
        (r"(2,\infty)", r"(2,+\infty)"),
        ("x=5", "5"),
        (r"11\sqrt2", r"11\sqrt{2}"),
    ],
)
def test_regrade_math_format_positive_cases(expected: str, predicted: str) -> None:
    """Confirma que diferenças estritamente de formato são aceites."""
    assert math_format_tolerant_equivalent(expected, predicted) is True


@pytest.mark.parametrize(
    ("expected", "predicted"),
    [
        ("180", "181"),
        ("5", "-5"),
        (r"\frac{4}{3}", r"\frac{3}{4}"),
        (r"\text{east}", "oeste"),
        (r"1 \pm \sqrt{19}", r"1+\sqrt{19}"),
        ("a-b", "b-a"),
        ("10080", "1080"),
        ("42", ""),
        ("", "42"),
        ("0,35625", "0,35626"),
    ],
)
def test_regrade_math_format_negative_cases(expected: str, predicted: str) -> None:
    """Confirma que respostas matematicamente diferentes continuam a ser rejeitadas."""
    assert math_format_tolerant_equivalent(expected, predicted) is False


def test_regrade_math_format_cli_and_mcnemar(tmp_path: Path) -> None:
    """Valida CLI ponta-a-ponta com caminhos por argumento e McNemar emparelhado."""
    t_a = tmp_path / "a.jsonl"
    t_b = tmp_path / "b.jsonl"
    rows_a = [
        {"id": "1", "expected": ".35625", "predicted": "0,35625", "correct": False},
        {"id": "2", "expected": "180^\\circ", "predicted": "180", "correct": False},
        {"id": "3", "expected": "5", "predicted": "6", "correct": False},
    ]
    rows_b = [
        {"id": "1", "expected": ".35625", "predicted": "0,35625", "correct": False},
        {"id": "2", "expected": "180^\\circ", "predicted": "90", "correct": False},
        {"id": "3", "expected": "5", "predicted": "5", "correct": True},
    ]
    t_a.write_text("\n".join(json.dumps(r) for r in rows_a) + "\n", encoding="utf-8")
    t_b.write_text("\n".join(json.dumps(r) for r in rows_b) + "\n", encoding="utf-8")

    ra = regrade_traces(rows_a)
    rb = regrade_traces(rows_b)
    assert ra["official_correct"] == 0 and ra["format_tolerant_correct"] == 2
    assert rb["official_correct"] == 1 and rb["format_tolerant_correct"] == 2
    mc = paired_mcnemar(ra["scores_by_id"], rb["scores_by_id"])
    assert mc["gains"] == 1 and mc["losses"] == 1 and mc["p_mcnemar_exact"] == 1.0

    out_json = tmp_path / "out.json"
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/regrade_math_format.py"),
            "--trace", f"a={t_a}",
            "--trace", f"b={t_b}",
            "--compare", "a:b",
            "--out-json", str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"regrade_math_format.py falhou:\n{res.stdout}\n{res.stderr}"
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["models"]["a"]["format_tolerant_correct"] == 2
    assert data["comparisons"]["a_vs_b"]["gains"] == 1
