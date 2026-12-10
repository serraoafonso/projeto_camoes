"""Testes unitários da máscara assistant-only do SFT e das métricas/estatística do Placar."""

from __future__ import annotations

import json
from pathlib import Path

from camoes.data.sft_masking import IGNORE_INDEX, mask_assistant_only_labels
from camoes.eval.runner import compare_scoreboards
from camoes.eval.stats import (
    compare_binary_traces,
    is_degenerate_loop,
    is_truncated_turn,
    mcnemar_exact_pvalue,
    wilson_ci_95,
)


def test_mask_assistant_only_labels_masks_system_user_and_tool_response() -> None:
    # Vocabulário sintético simulando tokens do template Qwen3.5
    SYS_H = [10, 11]       # <|im_start|>system\n
    USR_H = [10, 12]       # <|im_start|>user\n
    AST_H = [10, 13]       # <|im_start|>assistant\n
    IM_END = [99]          # <|im_end|>
    NL = [1]

    seq = (
        SYS_H + [100, 101, 102] + IM_END + NL              # system + # Tools
        + USR_H + [200, 201] + IM_END + NL                 # user pergunta
        + AST_H + [300, 301, 302] + IM_END + NL            # assistant <tool_call>
        + USR_H + [400, 401, 402] + IM_END + NL            # <tool_response> dentro de user
        + AST_H + [500, 501] + IM_END + NL                 # assistant resposta final
    )

    labels, unmasked = mask_assistant_only_labels(seq, AST_H, IM_END)

    # Esperamos ativos apenas [300, 301, 302, 99] e [500, 501, 99] -> 7 tokens
    assert unmasked == 7
    active_tokens = [tok for tok, lbl in zip(seq, labels) if lbl != IGNORE_INDEX]
    assert active_tokens == [300, 301, 302, 99, 500, 501, 99]

    # Garantir que system, user, tool_response e cabeçalhos ficaram todos a -100
    for forbidden in (100, 101, 102, 200, 201, 400, 401, 402, 10, 11, 12, 13):
        for tok, lbl in zip(seq, labels):
            if tok == forbidden:
                assert lbl == IGNORE_INDEX


def test_mask_assistant_only_labels_handles_truncated_sequence() -> None:
    AST_H = [10, 13]
    IM_END = [99]
    # Exemplo truncado antes de começar qualquer resposta de assistente
    labels, unmasked = mask_assistant_only_labels([10, 11, 100, 99, 10, 12, 200], AST_H, IM_END)
    assert unmasked == 0
    assert all(lbl == IGNORE_INDEX for lbl in labels)


def test_loop_and_truncation_detectors() -> None:
    clean = "Os frigoríficos mantêm a comida fresca entre 0 °C e 5 °C durante vários dias."
    truncated = "Os frigoríficos mantêm a comida fresca entre 0 °C e"
    looping = (
        "Os desportos de inverno incluem "
        + "a patinagem de velocidade em pista curta, a patinagem de velocidade em pista longa, " * 10
    )

    assert is_truncated_turn(clean) is False
    assert is_truncated_turn(truncated) is True
    assert is_degenerate_loop(clean) is False
    assert is_degenerate_loop(looping) is True


def test_wilson_ci_and_mcnemar_and_compare(tmp_path: Path) -> None:
    lo, hi = wilson_ci_95(27, 30)
    assert 73.0 < lo < 75.0
    assert 96.0 < hi < 98.0

    # 10 vs 0 discordantes -> altamente significativo
    assert mcnemar_exact_pvalue(10, 0) < 0.005
    # 5 vs 4 discordantes -> ruído
    assert mcnemar_exact_pvalue(5, 4) == 1.0

    traces_a = [{"id": f"q{i}", "correct": i < 10} for i in range(20)]
    traces_b = [{"id": f"q{i}", "correct": i < 18} for i in range(20)]
    res = compare_binary_traces(traces_a, traces_b)
    assert res is not None
    assert res["n_paired"] == 20
    assert res["only_a"] == 0
    assert res["only_b"] == 8
    assert res["mcnemar_p"] < 0.01

    # Verificar compare_scoreboards com formato GPU (`label`) e traces emparelhados
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    (run_a / "traces").mkdir(parents=True)
    (run_b / "traces").mkdir(parents=True)
    (run_a / "scoreboard.json").write_text(
        json.dumps(
            {
                "label": "Modelo A",
                "benchmarks": {
                    "pt_exams": {
                        "primary_score": 50.0,
                        "num_items": 20,
                        "metrics": {"correct": 10},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (run_b / "scoreboard.json").write_text(
        json.dumps(
            {
                "label": "Modelo B",
                "benchmarks": {
                    "pt_exams": {
                        "primary_score": 90.0,
                        "num_items": 20,
                        "metrics": {"correct": 18},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (run_a / "traces" / "pt_exams.jsonl").write_text(
        "\n".join(json.dumps(r) for r in traces_a) + "\n", encoding="utf-8"
    )
    (run_b / "traces" / "pt_exams.jsonl").write_text(
        "\n".join(json.dumps(r) for r in traces_b) + "\n", encoding="utf-8"
    )

    md = compare_scoreboards([run_a, run_b])
    assert "Modelo A" in md and "Modelo B" in md
    assert "McNemar" in md
    assert "sim (p<0,05)" in md
