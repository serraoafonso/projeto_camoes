"""Testes unitários da máscara assistant-only do SFT e das métricas/estatística do Placar."""

from __future__ import annotations

import json
from pathlib import Path

from camoes.clients.llm import LLMResponse, ModelConfig
from camoes.data.sft_masking import (
    IGNORE_INDEX,
    count_truncated_assistant_turns,
    mask_assistant_only_labels,
)
from camoes.eval import benchmarks as bench_mod
from camoes.eval.runner import compare_scoreboards
from camoes.eval.stats import (
    compare_binary_traces,
    evaluate_dpo_health,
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


def test_mask_assistant_only_labels_masks_truncated_last_turn_without_im_end() -> None:
    USR_H = [10, 12]
    AST_H = [10, 13]
    IM_END = [99]
    # Turno 1 completo (com IM_END) + Turno 2 cortado por max_length (sem IM_END)
    seq = USR_H + [200] + IM_END + AST_H + [300, 301] + IM_END + USR_H + [201] + IM_END + AST_H + [400, 401, 402]

    assert count_truncated_assistant_turns(seq, AST_H, IM_END) == 1

    # Por omissão, o turno 2 truncado fica a -100 para não ensinar o modelo a não emitir <|im_end|>
    labels, unmasked = mask_assistant_only_labels(seq, AST_H, IM_END)
    active = [tok for tok, lbl in zip(seq, labels) if lbl != IGNORE_INDEX]
    assert active == [300, 301, 99]
    assert unmasked == 3

    # Com mask_truncated_turn=False, preserva o comportamento legado
    labels_legacy, unmasked_legacy = mask_assistant_only_labels(
        seq, AST_H, IM_END, mask_truncated_turn=False
    )
    active_legacy = [tok for tok, lbl in zip(seq, labels_legacy) if lbl != IGNORE_INDEX]
    assert active_legacy == [300, 301, 99, 400, 401, 402]
    assert unmasked_legacy == 6


def test_loop_and_truncation_detectors() -> None:
    clean = "Os frigoríficos mantêm a comida fresca entre 0 °C e 5 °C durante vários dias."
    truncated = "Os frigoríficos mantêm a comida fresca entre 0 °C e"
    looping = (
        "Os desportos de inverno incluem "
        + "a patinagem de velocidade em pista curta, a patinagem de velocidade em pista longa, " * 10
    )
    # Caso real p31 T1 (enumeração natural curta em pt-PT: 0 falsos positivos)
    healthy_enumeration = (
        "Na padaria, encontram-se diversos tipos de pães, incluindo o pão branco tradicional, "
        "o pão integral, o pão de centeio, o pão de milho e o pão de fermentação natural. "
        "Também são comuns os pães especiais, como o pão de ló, o pão de queijo e o pão de alho."
    )
    # Caso real p5 T1 (repetição degenerada curta repetida 20x)
    short_phrase_loop = "Os doces típicos incluem " + ", ".join(["**docinho de limão**"] * 20) + "."

    assert is_truncated_turn(clean) is False
    assert is_truncated_turn(truncated) is True
    assert is_degenerate_loop(clean) is False
    assert is_degenerate_loop(healthy_enumeration) is False
    assert is_degenerate_loop(looping) is True
    assert is_degenerate_loop(short_phrase_loop) is True


def test_eval_p3b3_incremental_save_and_resume(tmp_path: Path, monkeypatch) -> None:
    fake_items = [
        {"id": "p0", "conversation": ["Olá, como está o tempo?", "E amanhã?"]},
        {"id": "p1", "conversation": ["Gosto de viajar de comboio."]},
    ]
    monkeypatch.setattr(bench_mod, "load_p3b3", lambda limit=None: fake_items[:limit] if limit else fake_items)

    class FakeClient:
        def __init__(self) -> None:
            self.config = ModelConfig(name="fake", model="fake", max_tokens=256)
            self.calls = 0

        def chat(self, messages, **kwargs) -> LLMResponse:  # noqa: ANN001, ARG002
            self.calls += 1
            return LLMResponse(
                content="Estou a responder em Português Europeu com toda a clareza.",
                raw_content="Estou a responder em Português Europeu com toda a clareza.",
                latency_s=0.01,
                model="fake",
            )

    trace_file = tmp_path / "p3b3.jsonl"
    # Simular que a conversa p0 já tinha sido gravada antes de uma interrupção
    c1 = FakeClient()
    res_first = bench_mod.eval_p3b3(c1, limit=1, trace_path=trace_file, resume=False)
    assert c1.calls == 2
    assert res_first.num_items == 1
    assert len(trace_file.read_text(encoding="utf-8").splitlines()) == 1

    # Retomar com limit=2: p0 vem do disco (0 chamadas) e só p1 chama o modelo (1 chamada)
    c2 = FakeClient()
    res_resumed = bench_mod.eval_p3b3(c2, limit=2, trace_path=trace_file, resume=True)
    assert c2.calls == 1
    assert res_resumed.num_items == 2
    assert [t["id"] for t in res_resumed.traces] == ["p0", "p1"]
    assert res_resumed.metrics["pt_pt_rule_fidelity_pct"] == 100.0
    assert res_resumed.metrics["degenerate_loop_conversations"] == 0
    assert res_resumed.metrics["pre_ao90_hit_count"] == 0
    assert res_resumed.metrics["pre_ao90_conversations"] == 0
    assert res_resumed.metrics["pre_ao90_conversation_ids"] == []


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


def test_evaluate_dpo_health_healthy_and_warning() -> None:
    healthy = evaluate_dpo_health(
        [
            {"step": 20, "rewards/chosen": 0.25, "rewards/rejected": -0.60, "rewards/margins": 0.85},
            {"step": 60, "rewards/chosen": 0.14, "rewards/rejected": -1.26, "rewards/margins": 1.40},
        ]
    )
    assert healthy["status"] == "healthy"
    assert healthy["alerts"] == []
    assert healthy["final_rewards_chosen"] == 0.14
    assert healthy["final_rewards_margins"] == 1.4

    overopt = evaluate_dpo_health(
        [
            {"step": 45, "rewards/chosen": 0.19, "rewards/rejected": -0.92, "rewards/margins": 1.11},
            {"step": 55, "rewards/chosen": -0.15, "rewards/rejected": -2.23, "rewards/margins": 2.08},
            {"step": 110, "rewards/chosen": -0.98, "rewards/rejected": -5.24, "rewards/margins": 4.26},
        ]
    )
    assert overopt["status"] == "warning"
    assert len(overopt["alerts"]) == 2
    assert overopt["first_negative_chosen_step"] == 55
    assert overopt["max_rewards_margins"] == 4.26
