"""Testes unitários dos filtros da Proposta 1b (`scripts/mine_muse_proposta1b.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from mine_muse_proposta1b import check_proposta1b_edit_quality, primary_swap_key  # noqa: E402


def test_proposta1b_blocklist_and_internal_uppercase():
    ok, reason, _ = check_proposta1b_edit_quality(
        "Encosta o carro no acostamento com cuidado.",
        "Encosta o carro no ombro com cuidado.",
    )
    assert not ok and reason == "blocked_new_term:ombro"

    ok2, reason2, _ = check_proposta1b_edit_quality(
        "Usa dois bule de chá.",
        "Usa dois buleS de chá.",
    )
    assert not ok2 and reason2 == "internal_uppercase:buleS"

    ok3, reason3, _ = check_proposta1b_edit_quality(
        "Ligue o pisca de emergência na autoestrada.",
        "Ligue o pisca-alerta na autoestrada.",
    )
    assert not ok3 and reason3 == "blocked_new_term:pisca-alerta"


def test_proposta1b_discards_trivial_case_and_neutral_synonyms():
    ok1, r1, _ = check_proposta1b_edit_quality("Olá, bom dia!", "olá, bom dia.")
    assert not ok1 and r1 == "trivial_case_or_punct_only"

    ok2, r2, _ = check_proposta1b_edit_quality(
        "Combine os ingredientes numa taça grande.",
        "Junte os ingredientes numa taça grande.",
    )
    assert not ok2 and r2 == "neutral_synonym_or_case_only"


def test_proposta1b_accepts_real_ptpt_and_ao90_edits():
    # Acento diferencial AO90 (`pára` -> `para`) NÃO pode ser descartado como só pontuação/maiúsculas!
    ok1, r1, cw1 = check_proposta1b_edit_quality(
        "O autocarro pára em frente à estação.",
        "O autocarro para em frente à estação.",
    )
    assert ok1 and r1 == "ok" and primary_swap_key(cw1) == "pára->para"

    ok2, r2, cw2 = check_proposta1b_edit_quality(
        "Podes reformares-te aos 66 anos se tiveres os descontos completos.",
        "Podes reformar-te aos 66 anos se tiveres os descontos completos.",
    )
    assert ok2 and r2 == "ok" and primary_swap_key(cw2) == "reformares-te->reformar-te"
