"""Testes unitários para o exportador e agregador de revisão humana cega A/B."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_module(script_name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_blind_ab_balance_and_unblinding():
    exp = _load_module("export_blind_ab_human_review.py")
    scr = _load_module("score_blind_ab_human_review.py")

    cand = {
        f"p{i}": {"id": f"p{i}", "user_turns": [f"u{i}"], "assistant_turns": [f"cand_{i}"]}
        for i in range(10)
    }
    base = {
        f"p{i}": {"id": f"p{i}", "user_turns": [f"u{i}"], "assistant_turns": [f"base_{i}"]}
        for i in range(10)
    }
    amalia = {
        f"p{i}": {"id": f"p{i}", "user_turns": [f"u{i}"], "assistant_turns": [f"amalia_{i}"]}
        for i in range(10)
    }

    blind_items, key = exp.build_blind_ab_pairs(
        "CAMÕES-v1.1",
        cand,
        [("Base", base), ("AMALIA", amalia)],
        pairs_per_opponent=4,
        seed=123,
    )
    assert len(blind_items) == 8
    assert len(key) == 8

    # Verificar balanço 50/50 de posição A/B por confronto
    for opp in ("Base", "AMALIA"):
        sub = [k for k in key if k["opponent_label"] == opp]
        assert len(sub) == 4
        assert sum(1 for k in sub if k["model_a"] == "CAMÕES-v1.1") == 2
        assert sum(1 for k in sub if k["model_b"] == "CAMÕES-v1.1") == 2

    # Simular revisor que escolhe sempre o candidato em pt-PT e empata no último
    verdicts = []
    for idx, k in enumerate(key):
        cand_side = "A" if k["model_a"] == "CAMÕES-v1.1" else "B"
        verdicts.append(
            {
                "pair_id": k["pair_id"],
                "revisor_nome": "Afonso",
                "pt_pt_winner": cand_side,
                "overall_winner": "TIE" if idx == 0 else cand_side,
                "notas": "",
            }
        )

    report = scr.score_blind_verdicts(verdicts, {"pairs": key})
    assert report["completed_pairs"] == 8
    assert report["reviewers"] == ["Afonso"]
    total_pt_wins = sum(m["pt_pt"]["candidate_wins"] for m in report["matchups"].values())
    total_ov_ties = sum(m["overall"]["ties"] for m in report["matchups"].values())
    assert total_pt_wins == 8
    assert total_ov_ties == 1
