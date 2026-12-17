"""Testes unitários do detetor determinístico de pt-BR."""

from camoes.detector import analyze_conversation, analyze_text, pt_pt_grpo_reward


def test_clean_pt_pt_sentences_have_zero_score() -> None:
    pt_pt_samples = [
        "Estou a preparar o pequeno-almoço antes de apanhar o comboio para o Porto.",
        "Pode dizer-me onde fica a casa de banho e a paragem do autocarro?",
        "Este ficheiro tem os registos económicos do último trimestre no ecrã.",
        "Diga-me, por favor, se há algum problema com a encomenda de camisolas.",
        "Vou ao cinema com a minha equipa depois do treino de andebol.",
        "Considerando os resultados do exame, a análise continua a evoluir positivamente.",
        "É importante garantir o quadro legal e o controlo de qualidade da aplicação.",
        "O utilizador deve iniciar sessão e aceder à sua conta à ordem.",
        "Quando o mundo muda, segundo o relatório, o fundo de investimento adapta-se.",
        "Tendo em conta a calçada portuguesa, o passeio até à estação foi agradável.",
        "Espero que ele controle a situação com rigor e serenidade.",
        "Ele comprou um fato novo para a festa e umas calças de fato de treino.",
        "O canalizador arranjou a fuga de água na sanita e no lava-loiça com uma chave de fendas.",
        "Comi uma sandes de queijo e fiambre, brócolos com alho-francês e orégãos, e vesti o fato de banho.",
        "O avião iniciou a descolagem com a bagagem de porão e o carro parou na berma com bons travões.",
        "Foi um gesto terno junto à pia batismal da igreja antiga.",
        "Trocaram olhares ternos enquanto ouviam as baladas de Coimbra no concerto.",
        "O pintor terminou a tela a óleo e verificou a conta corrente de fornecedores.",
        "A crítica serviu de freio aos excessos; tirei uma senha no balcão da farmácia.",
        "Precisei da Apostila de Haia e da prorrogação do prazo do contrato.",
        "Ele calça o 42, trabalha na fiação de algodão e ligou o ar condicionado.",
    ]
    for sample in pt_pt_samples:
        res = analyze_text(sample, rule_scope="all")
        assert res.hit_count == 0, f"Falso positivo em pt-PT: {sample!r} -> {res.matches}"
        assert res.pt_br_score == 0.0
        assert res.is_pt_br is False
        assert res.pt_pt_reward == 1.0


def test_detects_progressive_gerunds_pt_br() -> None:
    text = "Estou fazendo o café da manhã e ela estava estudando para a prova."
    res = analyze_text(text)
    assert res.is_pt_br is True
    assert res.category_counts.get("gerundio_progressivo", 0) >= 2
    assert res.category_counts.get("vocabulario_br", 0) >= 1
    assert res.pt_br_score > 0.5


def test_detects_lexical_and_orthographic_pt_br() -> None:
    text = (
        "O usuário acessou o aplicativo pelo celular no ônibus para verificar "
        "o impacto econômico e o prêmio eletrônico."
    )
    res = analyze_text(text)
    assert res.is_pt_br is True
    assert res.category_counts.get("vocabulario_br", 0) >= 3
    assert res.category_counts.get("ortografia_br", 0) >= 3


def test_detects_pronoun_and_syntax_pt_br() -> None:
    samples = [
        "Me diga como posso te ajudar hoje.",
        "Você pode enviar o teu relatório antes de ir no cinema?",
        "Não tem problema, deixa eu explicar quando chegar em casa.",
    ]
    for sample in samples:
        res = analyze_text(sample)
        assert res.is_pt_br is True, f"Deveria detetar pt-BR em: {sample!r}"
        assert res.category_counts.get("pronomes_sintaxe_br", 0) >= 1


def test_ignores_code_blocks_and_thinking_blocks() -> None:
    text = (
        "<think>Estou pensando no problema e checando o usuário.</think>\n"
        "Aqui está o código em Python para medir o tempo:\n"
        "```python\n"
        "import time\n"
        "def cadastrar_usuario():\n"
        "    return 'celular'\n"
        "```\n"
        "Podes copiar o ficheiro `controle_remoto.py` e correr a aplicação localmente."
    )
    res = analyze_text(text)
    assert res.hit_count == 0, f"Não deveria sinalizar código nem <think>: {res.matches}"
    assert res.is_pt_br is False


def test_conversation_drift_tracking() -> None:
    turns = [
        "Olá! Em que posso ajudar-te hoje com a tua aplicação?",
        "Claro, vamos analisar o ficheiro e verificar o desempenho do sistema.",
        "Agora estou verificando o aplicativo no celular para ver se tem problema.",
        "Me diga se você precisa que eu acesse o cadastro do usuário na tela.",
    ]
    drift = analyze_conversation(turns)
    assert drift.any_pt_br is True
    assert drift.first_drift_turn == 3
    assert drift.drift_delta > 0.3
    assert drift.turn_results[0].pt_br_score == 0.0
    assert drift.turn_results[2].pt_br_score > 0.3


def test_detects_v12_subtle_pt_br_slips() -> None:
    samples = [
        "O encanador usou água sanitária perto do vaso sanitário e da pia da cozinha.",
        "Guardei o maiô e a jaqueta com zíper no porta-malas e freei no acostamento.",
        "Temperei a abobrinha, o alho-poró e os brócolis com orégano para o sanduíche.",
        "A decolagem e a aterrissagem correram bem com a bagagem despachada.",
    ]
    for sample in samples:
        res = analyze_text(sample)
        assert res.is_pt_br is True, f"Deveria detetar pt-BR v1.2 em: {sample!r}"
        assert res.category_counts.get("vocabulario_br", 0) >= 3


def test_detects_v12_audit_syntax_and_lexical_gaps() -> None:
    samples = [
        "Tu fez o jantar com creme de leite e carne moída.",
        "Encontrei ela depois de baixar a aplicação e criar uma senha forte.",
        "Te disse para chutar à baliza e fazer um curativo no joelho.",
    ]
    for sample in samples:
        res = analyze_text(sample)
        assert res.is_pt_br is True, f"Deveria detetar lacunas v1.2.1 em: {sample!r}"
        assert res.hit_count >= 2


def test_grpo_reward_prefers_pt_pt() -> None:
    rewards = pt_pt_grpo_reward(
        [
            "Estou a verificar o ficheiro no ecrã do computador.",
            "Estou checando o aplicativo na tela do celular.",
        ]
    )
    assert len(rewards) == 2
    assert rewards[0] == 1.0
    assert rewards[1] < 0.5


def test_held_out_rules_isolated_from_core_and_grpo() -> None:
    sample = (
        "O modo de preparo usa colágeno, fita crepe e apostilas; "
        "o jogo foi para a prorrogação depois de ver a calça social e o patinagem."
    )
    # Core (usado nos filtros de treino e GRPO) deve ficar cego às regras held-out
    core_res = analyze_text(sample, rule_scope="core")
    assert core_res.hit_count == 0
    assert pt_pt_grpo_reward([sample])[0] == 1.0

    # Held-out e All devem detetar todas as marcas
    ho_res = analyze_text(sample, rule_scope="held_out")
    assert ho_res.is_pt_br is True
    assert ho_res.hit_count >= 5

    all_res = analyze_text(sample, rule_scope="all")
    assert all_res.hit_count == ho_res.hit_count


def test_core_plural_fixes_shampoos_and_pias() -> None:
    res = analyze_text("Limpei as pias da cozinha e arrumei os shampoos no armário.", rule_scope="core")
    assert res.is_pt_br is True
    assert res.hit_count >= 2


def test_ter_existencial_ignores_pt_pt_possessive_after_comma_and_tem_como_objetivo() -> None:
    """Falsos positivos encontrados na auditoria de fontes da Fase 4 (Bagaço2 / textos jurídicos)."""
    pt_pt_samples = [
        "A associação, que foi fundada em 1990, tem como objetivo apoiar os idosos do concelho.",
        "O projeto, financiado pela câmara, tem como missão a inclusão digital.",
        "O Porto, por exemplo, tem muitos turistas durante o verão.",
        "A empresa, segundo o relatório, tem algum atraso nos pagamentos.",
    ]
    for sample in pt_pt_samples:
        res = analyze_text(sample, rule_scope="all")
        assert "synt_ter_existencial" not in [m.rule_id for m in res.matches], sample
        assert res.is_pt_br is False, f"Falso positivo em pt-PT real: {sample!r}"


def test_ter_existencial_still_detects_pt_br_existential_uses() -> None:
    pt_br_samples = [
        "Não tem como fazer isso hoje.",
        "Olha, tem como você me ajudar com o relatório?",
        "Lá tem muita gente no fim de semana.",
        "Não tem problema nenhum.",
    ]
    for sample in pt_br_samples:
        res = analyze_text(sample, rule_scope="all")
        assert "synt_ter_existencial" in [m.rule_id for m in res.matches], sample


def test_travesseiros_de_sintra_not_flagged_as_pt_br() -> None:
    pt_pt = "Comi dois travesseiros de Sintra e uma queijada na vila histórica."
    res_pt = analyze_text(pt_pt, rule_scope="all")
    assert res_pt.hit_count == 0, res_pt.matches

    pt_br = "Troquei a fronha do travesseiro e arrumei os travesseiros na cama."
    res_br = analyze_text(pt_br, rule_scope="all")
    assert res_br.is_pt_br is True
    assert any(m.rule_id == "lex_012" for m in res_br.matches)
