"""Testes unitários do detetor determinístico de regressão ortográfica pré-AO90."""

from camoes.detector import analyze_conversation_pre_ao90, analyze_pre_ao90


def test_clean_pt_pt_ao90_has_zero_false_positives() -> None:
    """Formas AO90 válidas em Portugal, marcas e termos técnicos nunca podem ser sinalizados."""
    ao90_samples = [
        "A humidade no quarto deixou a parede húmida, mas o desumidificador resolveu o problema.",
        "De facto, o contacto com o técnico foi excelente e o acordo manteve-se intacto.",
        "Assinaram um pacto com tato e enviaram um pacote compacto para a secção de logística.",
        "A ficção científica e a convicção do autor são características marcantes desta obra.",
        "É preciso adaptar o pneu, capturar a imagem e escolher a melhor opção disponível.",
        "O frigorífico Electrolux tem um interruptor silencioso e grande impacto na poupança.",
        "O novo project manager analisou a collection no software e verificou o espectro de luz.",
        "As bactérias e a lactose afetam produtos lácteos; a expectativa é conectar o equipamento.",
        "A ACT (Autoridade para as Condições do Trabalho) publicou o guia em formato pt-PT.",
        "O objetivo direto é atualizar o projeto, otimizar o setor e desinfetar o teto.",
        "Usar protetor solar no espetáculo noturno do ano letivo e limpar o para-brisas do trator.",
        "Espécies autóctones e eucalipto, répteis e um movimento elíptico sem interrupção.",
        "O intelectual egípcio e os adeptos visitaram a exposição sobre o Egito antigo.",
    ]
    for sample in ao90_samples:
        res = analyze_pre_ao90(sample)
        assert res.hit_count == 0, f"Falso positivo pré-AO90 em: {sample!r} -> {res.matches}"
        assert res.has_pre_ao90 is False


def test_detects_pre_ao90_mute_consonants_and_compounds() -> None:
    samples = [
        ("O objectivo directo é actuar rapidamente no projecto electrónico.", 5),
        ("Está exactamente correcto adoptar a nova selecção e colecção de dados.", 5),
        ("A arquitectura do tecto e a protecção do espectáculo foram excelentes.", 4),
        ("É óptimo desinfectar a área e detectar qualquer reacção ou excepção.", 5),
        ("A factura do sector nocturno no ano lectivo afecta o tractor e o pára-brisas.", 6),
        ("Os actores e actrizes da direcção receberam a inspecção efectiva.", 5),
        ("Baptizar a atracção turística e verificar o extractor e os factores do Egipto.", 5),
    ]
    for text, min_hits in samples:
        res = analyze_pre_ao90(text)
        assert res.has_pre_ao90 is True, f"Deveria detetar pré-AO90 em: {text!r}"
        assert res.hit_count >= min_hits, f"Esperava >= {min_hits} hits em {text!r}, obtive {res.hit_count}: {res.matches}"


def test_ignores_code_and_thinking_blocks() -> None:
    text = (
        "<think>O objectivo directo é actuar no projecto eléctrico.</think>\n"
        "Exemplo em código:\n"
        "```python\n"
        "objectivo = 'directamente'\n"
        "```\n"
        "Executa `selecção_directa()` para atualizar o projeto."
    )
    res = analyze_pre_ao90(text)
    assert res.hit_count == 0
    assert res.has_pre_ao90 is False


def test_conversation_pre_ao90_aggregation() -> None:
    turns = [
        "O objetivo é melhorar a proteção da casa com um bom detetor.",
        "Podes actuar directamente no tecto e verificar a electricidade.",
        "Também convém consultar a factura e o pára-choques do carro.",
    ]
    res = analyze_conversation_pre_ao90(turns)
    assert res.any_pre_ao90 is True
    assert res.total_hits == 6
    assert [r.hit_count for r in res.turn_results] == [0, 4, 2]
    assert res.to_dict()["per_turn_hits"] == [0, 4, 2]


def test_ao90_orthography_dpo_catalog_purity() -> None:
    from camoes.data.natural_pt_dpo_catalog import build_ao90_orthography_dpo_pairs
    from camoes.detector import analyze_text

    pairs = build_ao90_orthography_dpo_pairs()
    assert len(pairs) >= 25
    for pair in pairs:
        assert pair["pillar"] == "ao90_orthography_contrast"
        assert pair["license"] == "apache-2.0"
        chosen_text = pair["chosen"][0]["content"]
        rejected_text = pair["rejected"][0]["content"]
        assert analyze_pre_ao90(chosen_text).hit_count == 0, f"Chosen pré-AO90 em {pair['id']}"
        assert analyze_pre_ao90(rejected_text).hit_count >= 1, f"Rejected sem pré-AO90 em {pair['id']}"
        assert analyze_text(chosen_text).pt_br_score == 0.0, f"Chosen com pt-BR em {pair['id']}"


def test_load_iave_clean_skips_appledouble_dotfiles(tmp_path) -> None:
    import json
    from camoes.data.loaders import load_iave_clean

    iave_dir = tmp_path / "iave_2024_2026"
    iave_dir.mkdir()
    # Ficheiro AppleDouble binário inválido que o macOS tar pode criar
    (iave_dir / "._exame.jsonl").write_bytes(b"\x00\x05\x16\x07\xa3\xff")
    sample = {
        "id": "iave_test_1",
        "subject": "Filosofia",
        "year": 2026,
        "question": "Qual é a opção correta?",
        "choices": ["A", "B", "C", "D"],
        "answer": "A",
    }
    (iave_dir / "exame_2026.jsonl").write_text(json.dumps(sample) + "\n", encoding="utf-8")
    items = load_iave_clean(benchmark_dir=tmp_path)
    assert len(items) == 1
    assert items[0]["id"] == "iave_test_1"
