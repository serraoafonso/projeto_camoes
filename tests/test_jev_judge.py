"""Testes unitários para o juiz calibrado e A/B sem viés de posição TypeSafe Jev."""

from __future__ import annotations

from typing import Any

from camoes.eval.jev_judge import JevClient, combine_position_debiased


def test_combine_position_debiased_consistent_x_win() -> None:
    fwd = {"choice": "A", "probabilities": {"A": 0.90, "B": 0.05, "tie": 0.05}}
    rev = {"choice": "B", "probabilities": {"A": 0.10, "B": 0.85, "tie": 0.05}}
    res = combine_position_debiased("pt_pt_winner", fwd, rev)
    assert res.winner == "X"
    assert res.position_consistent is True
    assert round(res.prob_x, 4) == 0.875
    assert round(res.prob_y, 4) == 0.075


def test_combine_position_debiased_cancels_position_bias_to_tie() -> None:
    # Se o juiz escolher sempre 'A' por viés de posição, as probabilidades anulam-se num empate
    fwd = {"choice": "A", "probabilities": {"A": 0.70, "B": 0.20, "tie": 0.10}}
    rev = {"choice": "A", "probabilities": {"A": 0.70, "B": 0.20, "tie": 0.10}}
    res = combine_position_debiased("overall_winner", fwd, rev)
    assert res.position_consistent is False
    assert res.winner == "tie"
    assert round(res.prob_x, 4) == 0.45
    assert round(res.prob_y, 4) == 0.45


def test_jev_client_single_and_ab_mock(monkeypatch: Any) -> None:
    client = JevClient(api_key="test-key")
    seen_calls: list[tuple[str, list[str]]] = []

    def fake_decide(state: str, questions: dict[str, Any]) -> dict[str, Any]:
        seen_calls.append((state, sorted(questions.keys())))
        if "pt_pt_authenticity" in questions:
            return {
                "model": "jev-1.14.0",
                "answers": {
                    "pt_pt_authenticity": {"type": "score", "score": 3.8},
                    "helpfulness_quality": {"type": "score", "score": 3.6},
                    "variety": {"type": "choice", "choice": "pt-PT", "probabilities": {"pt-PT": 0.95}},
                    "is_natural_pt_pt": {"type": "noul", "noul": 0.92},
                },
                "usage": {"input_tokens": 100, "output_tokens": 20},
            }
        # Na ordem direta X está em A; na invertida X está em B
        x_is_a = "Assistente A: Estou a preparar" in state
        win = "A" if x_is_a else "B"
        probs = {"A": 0.92, "B": 0.04, "tie": 0.04} if x_is_a else {"A": 0.04, "B": 0.92, "tie": 0.04}
        answers: dict[str, Any] = {}
        if "pt_pt_winner" in questions:
            answers["pt_pt_winner"] = {"type": "choice", "choice": win, "probabilities": probs}
        if "helpfulness_winner" in questions:
            answers["helpfulness_winner"] = {
                "type": "choice",
                "choice": "tie",
                "probabilities": {"A": 0.2, "B": 0.2, "tie": 0.6},
            }
        if "overall_winner" in questions:
            answers["overall_winner"] = {"type": "choice", "choice": win, "probabilities": probs}
        return {
            "model": "jev-1.14.0",
            "answers": answers,
            "usage": {"input_tokens": 200, "output_tokens": 30},
        }

    monkeypatch.setattr(client, "decide", fake_decide)

    single = client.evaluate_single_conversation(["Olá"], ["Estou a preparar o pequeno-almoço."])
    assert single["pt_pt_score_pct"] == 95.0
    assert single["helpfulness_score_pct"] == 90.0
    assert single["variety"] == "pt-PT"

    # Protocolo v2 (default): intercalado turno a turno e pt_pt_winner isolado (4 chamadas A/B)
    ab_v2 = client.evaluate_ab_pair_debiased(
        ["O que fazes?"],
        ["Estou a preparar o pequeno-almoço."],
        ["Estou preparando o café da manhã."],
    )
    assert ab_v2["protocol"] == "v2"
    assert ab_v2["dimensions"]["pt_pt_winner"]["winner"] == "X"
    assert ab_v2["dimensions"]["pt_pt_winner"]["position_consistent"] is True
    assert ab_v2["dimensions"]["helpfulness_winner"]["winner"] == "tie"
    assert ab_v2["dimensions"]["overall_winner"]["winner"] == "X"
    ab_calls = seen_calls[1:]
    assert len(ab_calls) == 4
    assert all("=== TURNO 1 ===" in st for st, _ in ab_calls)
    assert [qs for _, qs in ab_calls] == [
        ["pt_pt_winner"],
        ["pt_pt_winner"],
        ["helpfulness_winner", "overall_winner"],
        ["helpfulness_winner", "overall_winner"],
    ]

    # Protocolo v1 (legado) permanece retrocompatível
    ab_v1 = client.evaluate_ab_pair_debiased(
        ["O que fazes?"],
        ["Estou a preparar o pequeno-almoço."],
        ["Estou preparando o café da manhã."],
        protocol="v1",
    )
    assert ab_v1["protocol"] == "v1"
    assert ab_v1["dimensions"]["pt_pt_winner"]["winner"] == "X"
