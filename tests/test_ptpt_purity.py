"""Testes unitários do porteiro ortográfico/lexical pt-PT (`ptpt_purity.py`) e reforço `ao90.py`."""

from __future__ import annotations

from camoes.detector.ao90 import analyze_pre_ao90
from camoes.detector.ptpt_purity import (
    ENGLISH_INTRUSION_WORDS,
    SPANISH_PORTUNHOL_WORDS,
    check_ptpt_purity,
    get_ptpt_dictionary,
)


def test_clean_ptpt_passes_strict_purity_gate() -> None:
    clean_samples = [
        "Estou a preparar o pequeno-almoço antes de apanhar o comboio para o Porto.",
        "Antes de pintar o teto, confirma com um eletricista se o quadro elétrico tem ligação à terra.",
        "Usa um pano húmido com detergente neutro e evita raspar o pavimento vinílico ou o pladur.",
        "Podes comer uma sandes de queijo e fiambre, sopa de curgete e jogar matraquilhos no café.",
        "O pagamento pode ser feito por MB Way ou referência Multibanco, com fatura no e-Fatura.",
        "O aspeto mais importante para evitar infiltrações é aplicar um bom selante e verificar o capoto.",
        "Quando o sistema aciona o alarme, deves retificar a ligação e pedir uma inspeção técnica.",
    ]
    for sample in clean_samples:
        rep = check_ptpt_purity(sample, check_oov=True, max_oov=0)
        assert rep.is_pure, f"Falso positivo em pt-PT limpo: {sample!r} -> {rep.to_dict()}"


def test_rejects_cjk_and_foreign_scripts() -> None:
    rep = check_ptpt_purity("Na passagem de ano de 旧年 celebramos em família com passas.")
    assert not rep.is_pure
    assert rep.cjk_hits >= 2
    assert any(r.startswith("foreign_script:") for r in rep.reasons)


def test_rejects_blind_audit_portunhol_and_invented_words() -> None:
    bad_samples = [
        "As árbores de algarrobo e adelfa crescem junto às glorietas.",
        "Limpa o vidrio e a alfombra com cuidado no microcemento.",
        "Usa um creme anti-arrugas com colagén nas parfumerias ou um sérun.",
        "Cozinha a berinjena às rodajas com levadura e anacardo antes do helado.",
        "Veste um Esmokado ou Patana e leva o sacatortil com poupa térmica.",
        "No fim do dia encontrei um vasilho cheio de mangarrombos e apontalápises.",
        "Leva os resíduos recicláveis aos pontos limpa do teu município.",
    ]
    for sample in bad_samples:
        rep = check_ptpt_purity(sample, check_oov=True, max_oov=0)
        assert not rep.is_pure, f"Deveria rejeitar portunhol/alucinação: {sample!r}"


def test_rejects_english_code_switching_while_allowing_prompt_echo_and_code() -> None:
    rep_bad = check_ptpt_purity(
        "Estes componentes actuator e mechanismo exigem repair slowly em certain circumstances."
    )
    assert not rep_bad.is_pure
    assert len(rep_bad.english_hits) >= 4

    # Código inline e blocos de código não devem disparar falso positivo
    code_sample = (
        "Em Python podes usar ```python\nfor item in those_items:\n    repair(item)\n``` "
        "ou chamar a função `check_repair()` diretamente no terminal."
    )
    rep_code = check_ptpt_purity(code_sample, check_oov=True, max_oov=0)
    assert rep_code.is_pure, f"Código foi penalizado indevidamente: {rep_code.to_dict()}"

    # Palavra presente no próprio prompt do utilizador é tolerada como eco legítimo
    rep_echo = check_ptpt_purity(
        "O modo Kubernetes ajuda a gerir contentores em produção.",
        prompt_text="Para que serve o Kubernetes em produção?",
        check_oov=True,
        max_oov=0,
    )
    assert rep_echo.is_pure, f"Eco do prompt rejeitado: {rep_echo.to_dict()}"


def test_rejects_gender_agreement_errors() -> None:
    for sample in [
        "Verifica o bagagem antes de entrar no avião.",
        "Trouxe um sandes de atum e a fiambre para o lanche.",
        "Acende as piscas antes de sair da rotunda.",
        "Prepara o guarda-chuva porque o trovoada vem a caminho.",
    ]:
        rep = check_ptpt_purity(sample, check_oov=True, max_oov=0)
        assert not rep.is_pure
        assert rep.gender_hits, f"Deveria apanhar erro de género: {sample!r}"


def test_ao90_v02_catches_new_blind_audit_families() -> None:
    res = analyze_pre_ao90(
        "O sistema acciona o alarme, pede a recepção da factura e rectifica o pólo norte; "
        "quando o motor pára, o técnico lecciona sobre a concepção."
    )
    assert res.hit_count >= 7
    families = set(res.family_counts)
    assert {"accionar", "recepcao", "factura", "rectificar", "acento_diferencial", "leccionar"} <= families

    # Zero falsos positivos nas formas AO90 corretas + para-brisas sem duplicação
    clean = analyze_pre_ao90(
        "O sistema aciona o alarme, pede a receção da fatura e retifica o polo norte; "
        "quando o motor para, o técnico leciona sobre a conceção e o facto."
    )
    assert clean.hit_count == 0, clean.matches

    pb = analyze_pre_ao90("Limpa o pára-brisas antes da inspeção.")
    assert pb.hit_count == 1  # Sem duplicação com ao90_acento_diferencial


def test_english_blacklist_has_zero_overlap_with_ptpt_dictionary() -> None:
    d = get_ptpt_dictionary(auto_download=False)
    if d is None:
        return
    collisions = sorted(w for w in ENGLISH_INTRUSION_WORDS if d.lookup(w))
    assert not collisions, f"Palavras inglesas na blacklist existem em pt-PT: {collisions}"
    # Exceções conhecidas de falsos amigos arcaicos no Hunspell (intencionalmente bloqueadas)
    intentional_archaic = {"arruga", "arrugas", "anti-arrugas", "estaciones", "inquino", "levadura"}
    es_collisions = sorted(w for w in SPANISH_PORTUNHOL_WORDS if d.lookup(w) and w not in intentional_archaic)
    assert not es_collisions, f"Espanholismos na blacklist existem em pt-PT: {es_collisions}"
