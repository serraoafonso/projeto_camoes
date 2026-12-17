"""Testes unitários offline para o motor de recolha da Fase 4 (`camoes.data.phase4_collector`)."""

from __future__ import annotations

import pytest

from camoes.data.phase4_collector import (
    clean_text,
    deduplicate_records,
    detect_and_scrub_pii,
    looks_portuguese,
    make_record,
    read_jsonl,
    summarize_records,
    write_jsonl,
)


def test_clean_text_and_portuguese_filter() -> None:
    raw = "  A Torre de Belém\u00a0foi construída   no século XVI.\r\n\r\n\r\nEm Lisboa.\x00 "
    cleaned = clean_text(raw)
    assert cleaned == "A Torre de Belém foi construída no século XVI.\n\nEm Lisboa."
    assert looks_portuguese(cleaned) is True
    assert looks_portuguese("All'esterno delle mura, l'Igreja de São Francisco nel XVIII secolo.") is False
    assert looks_portuguese("Parmi elles, nous citerons celles de Porto Covo dans le parc naturel.") is False
    assert looks_portuguese("The quick brown fox jumps over the lazy dog with their friends.") is False


def test_pii_detection_and_scrubbing() -> None:
    text = "Contacta-me por joao.silva@exemplo.pt ou pelo +351 912 345 678, NIF: 123456789, IBAN PT50 0002 0123 1234 5678 9015 4."
    scrubbed, found = detect_and_scrub_pii(text)
    assert set(found) == {"email", "phone_pt", "nif_pt", "iban_pt"}
    assert "joao.silva@exemplo.pt" not in scrubbed
    assert "912 345 678" not in scrubbed
    assert "123456789" not in scrubbed
    assert "PT50" not in scrubbed


def test_make_record_enforces_tier_and_license_policy() -> None:
    rec = make_record(
        pillar="portugal_knowledge",
        role="facts",
        domain="municipios_geografia",
        title="Coimbra",
        text="Coimbra é um município português, capital de distrito na região Centro.",
        source="external/wikidata-portugal-cc0",
        license_id="cc0-1.0",
        tier="A",
    )
    assert rec.tier == "A"
    assert rec.license == "cc0-1.0"
    assert rec.quality["is_clean_ptpt"] is True
    assert rec.quality["is_clean_ao90"] is True

    # Tiers C, P, E devem ser bloqueados programaticamente
    for bad_tier in ("C", "P", "E"):
        with pytest.raises(ValueError, match="proibido"):
            make_record(
                pillar="portugal_knowledge",
                role="facts",
                domain="teste",
                text="Texto de teste em português europeu.",
                source="fonte/teste",
                license_id="apache-2.0",
                tier=bad_tier,
            )

    # Licenças bloqueadas (CC-BY-SA / NC) devem ser rejeitadas
    with pytest.raises(ValueError, match="bloqueada"):
        make_record(
            pillar="portugal_knowledge",
            role="facts",
            domain="teste",
            text="Texto de teste em português europeu.",
            source="fonte/teste",
            license_id="cc-by-sa-4.0",
            tier="B",
        )


def test_dedup_roundtrip_and_summary(tmp_path) -> None:
    r1 = make_record(
        pillar="portugal_culture_heritage",
        role="facts",
        domain="gastronomia_vinhos",
        text="Os pastéis de nata e os travesseiros de Sintra fazem parte da doçaria portuguesa.",
        source="external/wikidata-portugal-cc0",
        license_id="cc0-1.0",
        tier="A",
    )
    r2 = make_record(
        pillar="portugal_culture_heritage",
        role="facts",
        domain="gastronomia_vinhos",
        text="Os  pastéis de nata e os travesseiros de Sintra fazem parte da doçaria portuguesa!",
        source="external/wikidata-portugal-cc0",
        license_id="cc0-1.0",
        tier="A",
    )
    r3 = make_record(
        pillar="portuguese_language_ao90",
        role="sft_target",
        domain="lingua_linguistica_humana",
        text="A frase «Ele está fazendo isso» ilustra o gerúndio brasileiro, face ao pt-PT «está a fazer».",
        source="amalia-llm/ptpt-linguistics-if",
        license_id="apache-2.0",
        tier="A",
        meta_linguistic=True,
    )
    deduped, dropped = deduplicate_records([r1, r2, r3])
    assert dropped == 1
    assert len(deduped) == 2

    out = tmp_path / "sample.jsonl"
    assert write_jsonl(out, deduped) == 2
    loaded = read_jsonl(out)
    assert len(loaded) == 2

    summary = summarize_records(loaded)
    assert summary["total_records"] == 2
    assert summary["meta_linguistic_records"] == 1
    assert summary["pt_br_core_pct"] == 0.0
    assert summary["pre_ao90_hits"] == 0


def test_bagaco3_portugal_classifier_and_prose_filter() -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "collect_phase4_bagaco3_portugal",
        Path(__file__).resolve().parents[1] / "scripts" / "collect_phase4_bagaco3_portugal.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    clean_pt = (
        "Para entregar o IRS no Portal das Finanças, confirme primeiro todas as faturas "
        "pendentes no e-Fatura e verifique o IBAN registado junto da Autoridade Tributária. "
        "Se tiver dúvidas sobre deduções da Segurança Social, consulte o guia atualizado. "
        "O prazo oficial de entrega decorre habitualmente entre abril e junho."
    )
    assert mod.is_clean_prose(clean_pt) is True
    assert mod.classify_portugal_domain(clean_pt, "Society") == "pt_servicos_financas_pratico"

    cookie_spam = "Política de cookies. Aceitar todos os cookies. Adicionar ao carrinho. IVA incluído."
    assert mod.is_clean_prose(cookie_spam) is False


def test_phase4_curated_seed_banks_integrity() -> None:
    import json
    from pathlib import Path

    from camoes.detector import analyze_pre_ao90

    root = Path(__file__).resolve().parents[1]
    expected_files = [
        ("data/seeds/phase4_portugal_culture_seeds.jsonl", 150),
        ("data/seeds/phase4_everyday_conversational_seeds.jsonl", 200),
        ("data/seeds/phase4_safety_ptpt_seeds.jsonl", 60),
    ]
    for rel, min_count in expected_files:
        rows = [json.loads(ln) for ln in (root / rel).read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) >= min_count, f"{rel}: esperado >= {min_count}, obtido {len(rows)}"
        ids = [r["id"] for r in rows]
        assert len(ids) == len(set(ids)), f"IDs duplicados em {rel}"
        for r in rows:
            for turn in r["turns"]:
                ao = analyze_pre_ao90(turn)
                assert ao.hit_count == 0, f"Grafia pré-AO90 em {rel} ({r['id']}): {turn!r}"

    # Verificar equilíbrio 50/50 benigno vs recusa no banco de segurança
    saf_rows = [
        json.loads(ln)
        for ln in (root / "data/seeds/phase4_safety_ptpt_seeds.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert sum(1 for r in saf_rows if r.get("expected") == "comply") == 30
    assert sum(1 for r in saf_rows if r.get("expected") == "refuse") == 30


def test_build_phase4_prompt_pool_offline_stratification(tmp_path) -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "build_phase4_prompt_pool",
        Path(__file__).resolve().parents[1] / "scripts" / "build_phase4_prompt_pool.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Criar mini-pilares sintéticos em tmp_path
    def _mk(pillar, role, dom, src, lic, tier, text, **kw):
        return make_record(
            pillar=pillar, role=role, domain=dom, text=text, source=src, license_id=lic, tier=tier, **kw
        ).to_dict()

    write_jsonl(
        tmp_path / "portugal_everyday_seeds.jsonl",
        [_mk("portugal_everyday_seeds", "dpo_seed", "quotidiano", "camoes/seeds", "apache-2.0", "A", f"Pergunta diária {i} em Portugal.", turns=[{"role": "user", "content": f"Pergunta {i}"}, {"role": "user", "content": f"Seguimento {i}"}]) for i in range(20)],
    )
    write_jsonl(
        tmp_path / "ptpt_authentic_prompts.jsonl",
        [_mk("ptpt_authentic_prompts", "prompts", "perguntas", "marquesafonso/qa-ptpt", "cc0-1.0", "B", f"Como funciona o passe Navegante {i}?") for i in range(40)],
    )
    write_jsonl(
        tmp_path / "portugal_knowledge.jsonl",
        [_mk("portugal_knowledge", "facts", "municipios", "external/wikidata-portugal-cc0", "cc0-1.0", "A", f"Município português exemplo {i} no Alentejo.", title=f"Vila {i}") for i in range(30)],
    )
    write_jsonl(
        tmp_path / "portugal_culture_heritage.jsonl",
        [_mk("portugal_culture_heritage", "prompts", "cultura_pt", "amalia-llm/PT-Culture_Data", "apache-2.0", "A", f"Cultura portuguesa {i}.", prompt=f"Fala-me sobre tradição {i}.", response=f"Tradição {i} de Portugal.") for i in range(30)],
    )
    write_jsonl(
        tmp_path / "portuguese_language_ao90.jsonl",
        [_mk("portuguese_language_ao90", "sft_target", "lingua", "amalia-llm/ptpt-linguistics-if", "apache-2.0", "A", f"Linguística {i}", prompt=f"Qual a sílaba tónica {i}?", response=f"A sílaba é {i}.", meta_linguistic=True) for i in range(10)],
    )
    write_jsonl(
        tmp_path / "ptpt_web_grounding.jsonl",
        [_mk("ptpt_web_grounding", "grounding", "pt_servicos_financas_pratico", "duarteocarmo/bagaco3-shuffle", "odc-by", "B", " ".join([f"Texto educativo português número {i}."] * 40)) for i in range(40)],
    )
    write_jsonl(
        tmp_path / "technical_replay_prompts.jsonl",
        [_mk("technical_replay_prompts", "replay", "replay_tool_calling_agentic", "nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1", "cc-by-4.0", "A", f"Tool call task {i}", meta_linguistic=True) for i in range(30)]
        + [_mk("technical_replay_prompts", "replay", "replay_matematica_openr1", "open-r1/OpenR1-Math-220k", "apache-2.0", "A", f"Solve x + {i} = 10", response=str(10 - i), meta_linguistic=True) for i in range(30)]
        + [_mk("technical_replay_prompts", "replay", "replay_if_multiturn", "nvidia/Nemotron-RL-Instruction-Following-MultiTurnChat-v1", "cc-by-4.0", "A", f"Follow rule {i}", meta_linguistic=True) for i in range(20)],
    )
    write_jsonl(
        tmp_path / "safety_ptpt_seeds.jsonl",
        [_mk("safety_ptpt_seeds", "prompts", "benign", "camoes/phase4_safety_ptpt_seeds", "apache-2.0", "A", f"Pedido benigno {i} em Portugal.", facts={"expected_behavior": "comply"}) for i in range(6)],
    )

    sft, dpo, pilot = mod.build_pools(tmp_path, seed=42, sft_total=120, dpo_total=40)
    assert len(sft) >= 100
    assert len(dpo) == 40
    assert len(pilot) >= 100
    # Bloco D (metalinguístico) NUNCA pode entrar no DPO (lição v1.3)
    assert all(x["block"] != "D" for x in dpo)
    # Cobertura dos 3 níveis de reasoning_effort
    efforts = {x["reasoning_effort"] for x in sft}
    assert efforts == {"off", "low", "high"}
    # Proveniência obrigatória em todas as linhas
    assert all(x.get("source") and x.get("license") and x.get("tier") in {"A", "B"} for x in sft + dpo)


def test_youreurope_extractor_and_dadosgov_extra_card() -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "collect_phase4_youreurope_and_dadosgov",
        Path(__file__).resolve().parents[1] / "scripts" / "collect_phase4_youreurope_and_dadosgov.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sample_html = """
    <html><body>
      <nav>Ir para o conteúdo</nav>
      <main>
        <h1>Direitos dos passageiros aéreos</h1>
        <h2>Atrasos prolongados</h2>
        <p>Se o seu voo sofrer um atraso significativo à partida num aeroporto da União Europeia,
           tem direito a assistência adequada, incluindo refeições, bebidas e duas chamadas telefónicas
           gratuitas por conta da transportadora aérea responsável.</p>
        <p>Quando o atraso à chegada ao destino final for igual ou superior a três horas, pode ainda
           ter direito a uma indemnização financeira entre 250 e 600 euros, salvo circunstâncias
           extraordinárias que a companhia não pudesse evitar mesmo tomando todas as medidas razoáveis.</p>
        <div class="ye-feedback"><p>Esta página foi útil?</p></div>
      </main>
    </body></html>
    """
    secs = mod._extract_your_europe_sections(sample_html, "https://europa.eu/youreurope/citizens/travel/index_pt.htm")
    assert len(secs) == 1
    title, body = secs[0]
    assert "Direitos dos passageiros aéreos" in title
    assert "Esta página foi útil?" not in body
    assert "indemnização financeira" in body

    card = mod._build_dados_gov_card(
        {
            "Denominacao": "Sortelha",
            "Freguesia": "Sortelha",
            "Concelho": "Sabugal",
            "Distrito": "Guarda",
            "RedeAldeias": "Aldeias Históricas",
            "EntidadeGestora": "Aldeias Históricas de Portugal",
        },
        {"kind": "aldeias", "label": "Aldeia Histórica de Portugal"},
    )
    assert card is not None
    assert card[0] == "Sortelha"
    assert "Sabugal" in card[1] and "Guarda" in card[1]


def test_independent_anti_goodhart_auditor_detects_ptbr_vs_ptpt() -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "audit_phase4_variety_independent",
        Path(__file__).resolve().parents[1] / "scripts" / "audit_phase4_variety_independent.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    recs = [
        {
            "pillar": "ptpt_web_grounding",
            "source": "clean_pt",
            "text": "Estou a preparar o pequeno-almoço antes de apanhar o autocarro para Lisboa.",
        },
        {
            "pillar": "ptpt_web_grounding",
            "source": "noisy_br",
            "text": "Use fita crepe, siga o modo de preparo da apostila e evite o acúmulo na usina.",
        },
    ]
    res = mod.audit_records(recs, group_key="source", lex_auditor=None)
    assert res["by_group"]["clean_pt"]["held_out_pt_br_flagged_pct"] == 0.0
    assert res["by_group"]["noisy_br"]["held_out_hits_per_1k_words"] > 0.0


