from camoes.data.minimal_edit_dpo import (
    build_rewrite_messages,
    build_token_diff_weights,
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


def test_expanded_lexical_and_contextual_hints():
    # Palavras pt-BR / pré-AO90 de hifenização apanhadas na sonda Muse
    txt = (
        "No fim-de-semana fomos fazer duas baldeações com você para comprar rejuntes "
        "e limpar o box da casa de banho e as encimeiras da cozinha."
    )
    flags = collect_flags(txt)
    texts = {f.text.lower() for f in flags}
    assert "fim-de-semana" in texts
    assert "baldeações" in texts
    assert "com você" in texts
    assert "rejuntes" in texts
    assert "box" in texts
    assert "encimeiras" in texts

    # Zero falsos positivos: "box" fora de contexto de casa de banho (ex.: box de televisão/boxe)
    tv_txt = "A box da operadora de televisão reiniciou durante a noite e voltou a ligar."
    assert not any(f.text.lower() == "box" for f in collect_flags(tv_txt))

    # v0.3.0: coifa, embutidos, leite integral, sob demanda, câmbio (em contexto automóvel), anti-bolor
    v3_txt = (
        "A coifa da cozinha precisa de limpeza, evita embutidos e leite integral, "
        "usa tinta anti-bolor e verifica o câmbio do automóvel sob demanda."
    )
    v3_texts = {f.text.lower() for f in collect_flags(v3_txt)}
    for expected in ("coifa", "embutidos", "leite integral", "anti-bolor", "câmbio", "sob demanda"):
        assert expected in v3_texts

    # Zero falsos positivos: "câmbio" em contexto financeiro (taxa de câmbio) e "anti-humidade" (AO90 válido!)
    fin_txt = "A taxa de câmbio entre o euro e o dólar subiu; aplica tinta anti-humidade na parede."
    fin_texts = {f.text.lower() for f in collect_flags(fin_txt)}
    assert "câmbio" not in fin_texts
    assert "anti-humidade" not in fin_texts

    # Zero falsos positivos: preposição "a" em "sabor a queijo" / "cheira a café" não é erro de género
    assert collect_flags("A levedura nutricional dá um sabor umami a queijo fantástico e cheira a pão quente.") == []
    # "bonde" é pt-BR -> elétrico
    assert any(f.text.lower() == "bonde" for f in collect_flags("Apanhámos o bonde no centro histórico."))


def test_build_token_diff_weights_focuses_on_changed_spans():
    # Prompt tokens (3) + response tokens (7), only index 5 changed (10 -> 99)
    prompt = [1, 2, 3]
    rej = prompt + [10, 11, 12, 13, 14, 15, 16]
    cho = prompt + [10, 11, 99, 13, 14, 15, 16]
    rej_lbl = [-100, -100, -100, 10, 11, 12, 13, 14, 15, 16]
    cho_lbl = [-100, -100, -100, 10, 11, 99, 13, 14, 15, 16]

    # bg_weight=1.0 => exact standard DPO (all response tokens = 1.0, prompt = 0.0)
    cw_std, rw_std, stats = build_token_diff_weights(
        cho, rej, chosen_labels=cho_lbl, rejected_labels=rej_lbl, bg_weight=1.0, context_window=1
    )
    assert cw_std[:3] == [0.0, 0.0, 0.0]
    assert cw_std[3:] == [1.0] * 7
    assert rw_std[3:] == [1.0] * 7
    assert stats["chosen_diff_tokens"] == 3  # index 5 +/- 1

    # bg_weight=0.1 => diff span + window gets 1.0, rest gets 0.1
    cw_f, rw_f, _ = build_token_diff_weights(
        cho, rej, chosen_labels=cho_lbl, rejected_labels=rej_lbl, bg_weight=0.1, context_window=1
    )
    assert cw_f == [0.0, 0.0, 0.0, 0.1, 1.0, 1.0, 1.0, 0.1, 0.1, 0.1]
    assert rw_f == [0.0, 0.0, 0.0, 0.1, 1.0, 1.0, 1.0, 0.1, 0.1, 0.1]
