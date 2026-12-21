from camoes.data.minimal_edit_dpo import (
    build_rewrite_messages,
    changed_words,
    collect_flags,
    validate_minimal_edit,
)

ORIGINAL = (
    "### Sopa de legumes\n\n"
    "- Corta a abobrinha em cubos e junta ao caldo.\n"
    "- Guarda as sobras numa caixa de papelão no sector frio do frigorífico.\n"
    "- Serve com uma fatia de pão."
)

FIXED = (
    "### Sopa de legumes\n\n"
    "- Corta a curgete em cubos e junta ao caldo.\n"
    "- Guarda as sobras numa caixa de cartão no setor frio do frigorífico.\n"
    "- Serve com uma fatia de pão."
)


def test_collect_flags_finds_ptbr_and_ao90_with_suggestions():
    flags = collect_flags(ORIGINAL)
    kinds = {(f.kind, f.text.lower()) for f in flags}
    assert ("pt_br", "abobrinha") in kinds
    assert ("pt_br", "papelão") in kinds
    assert ("pre_ao90", "sector") in kinds
    assert all(f.suggestion for f in flags)


def test_clean_ptpt_text_has_no_flags():
    assert collect_flags(FIXED) == []
    assert collect_flags("Estou a preparar o pequeno-almoço e vou enviar-te pelo telemóvel.") == []


def test_extra_lexical_hint_porcelanato():
    flags = collect_flags("O chão de porcelanato é fácil de limpar.")
    assert any(f.kind == "lexical_hint" and "grés porcelânico" in f.suggestion for f in flags)


def test_rewrite_messages_list_every_flag():
    flags = collect_flags(ORIGINAL)
    msgs = build_rewrite_messages(ORIGINAL, flags)
    assert msgs[0]["role"] == "system" and "EDIÇÃO MÍNIMA" in msgs[0]["content"]
    for f in flags:
        assert f"«{f.text}»" in msgs[1]["content"]
    assert ORIGINAL in msgs[1]["content"]


def test_validate_accepts_true_minimal_edit():
    chosen, rep = validate_minimal_edit(ORIGINAL, f"<<<\n{FIXED}\n>>>")
    assert chosen == FIXED
    assert rep.accepted, rep.reasons
    assert rep.flags_before >= 3 and rep.flags_after == 0
    assert ("abobrinha", "curgete") in changed_words(ORIGINAL, chosen)


def test_validate_rejects_rewrite_that_changes_structure_or_length():
    rewritten = "Corta a curgete, junta ao caldo e guarda as sobras numa caixa de cartão no setor frio."
    _, rep = validate_minimal_edit(ORIGINAL, rewritten)
    assert not rep.accepted
    assert any(r.startswith(("low_similarity", "length_drift", "structure_changed")) for r in rep.reasons)


def test_validate_rejects_incomplete_fix_and_unchanged():
    partial = FIXED.replace("cartão", "papelão")
    _, rep = validate_minimal_edit(ORIGINAL, partial)
    assert not rep.accepted and any(r.startswith("still_flagged") for r in rep.reasons)
    _, rep2 = validate_minimal_edit(ORIGINAL, ORIGINAL)
    assert not rep2.accepted and "unchanged" in rep2.reasons


def test_validate_rejects_when_nothing_to_fix():
    _, rep = validate_minimal_edit(FIXED, FIXED + " ")
    assert not rep.accepted and "nothing_to_fix" in rep.reasons
