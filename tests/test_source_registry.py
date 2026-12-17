"""Testes do registo de fontes da Fase 4 (`CAMÕES-35B`) e da sonda de qualidade de dados."""

from __future__ import annotations

from pathlib import Path

import pytest

from camoes.data.source_registry import (
    ProbeSpec,
    classify_license,
    evaluate_hub_metadata,
    load_source_registry,
    normalize_license,
    probe_rows,
    probe_verdict,
    split_row_turns,
)

REGISTRY = Path(__file__).resolve().parents[1] / "configs" / "data" / "phase4_35b_sources.yaml"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("apache-2.0", "allowed"),
        ("Apache_2.0", "allowed"),
        ("license:mit", "allowed"),
        ("cc0-1.0", "allowed"),
        (["cc-by-4.0", "apache-2.0", "mit"], "allowed"),
        ("odc-by", "review"),
        ("other", "review"),
        ("openmdw-1.1", "review"),
        ("cc-by-sa-4.0", "blocked"),
        ("cc-by-nc-4.0", "blocked"),
        ("cc-by-nc-sa-4.0", "blocked"),
        ("apache-2.0,cc-by-sa-4.0", "blocked"),
        ("apache-2.0,odc-by", "review"),
        ("", "missing"),
        (None, "missing"),
    ],
)
def test_classify_license(raw, expected) -> None:
    assert classify_license(raw) == expected


def test_normalize_license_lists_are_sorted_and_deduplicated() -> None:
    assert normalize_license(["MIT", "license:apache-2.0", "mit"]) == "apache-2.0,mit"


def test_registry_loads_and_respects_policy() -> None:
    reg = load_source_registry(REGISTRY)
    assert reg.target_model == "Qwen/Qwen4-35B-A3B"
    assert reg.sources, "registo vazio"
    # Todas as fontes A têm licença permissiva sem ressalvas (validado no carregamento).
    for s in reg.by_tier("A"):
        assert classify_license(s.expected_license) == "allowed", s.id
    # Licença Apache-2.0 confirmada pela equipa AMALIA (2026-12-14): tier A, só alvo SFT humano
    # (conteúdo metalinguístico nunca entra em DPO — lição v1.3).
    ling = reg.get("amalia-llm/ptpt-linguistics-if")
    assert ling.tier == "A" and ling.expected_license == "apache-2.0"
    assert "dpo_seed" not in ling.roles
    # Fontes com termos restritivos/variedade errada nunca podem estar em A/B.
    for blocked in (
        "amalia-llm/smoltalk2_everyday_conv_pt",
        "amalia-llm/CorEGe-PT",
        "Polygl0t/gigaverbo-v2-sft",
        "PleIAs/Portuguese-PD",
        "amalia-llm/AMALIA-9B-0626-DPO",
    ):
        assert reg.get(blocked).tier == "C", blocked
    # Benchmarks do placar ficam só para avaliação.
    for bench in ("amalia-llm/saudade-pt", "amalia-llm/IFEval-mt-pt", "amalia-llm/CARAVELA"):
        assert reg.get(bench).tier == "E", bench


def test_registry_rejects_tier_a_with_non_permissive_license(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "version: 1\nsources:\n  - id: x/y\n    tier: A\n    expected_license: cc-by-sa-4.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="tier A"):
        load_source_registry(bad)


def test_registry_rejects_duplicates(tmp_path: Path) -> None:
    dup = tmp_path / "dup.yaml"
    dup.write_text(
        "version: 1\nsources:\n"
        "  - {id: x/y, tier: B, expected_license: odc-by}\n"
        "  - {id: x/y, tier: B, expected_license: odc-by}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicadas"):
        load_source_registry(dup)


def _info(license_tag: str | None, gated=False) -> dict:
    tags = [f"license:{license_tag}"] if license_tag else []
    return {"tags": tags, "cardData": {}, "gated": gated, "lastModified": "2026-12-12T00:00:00Z"}


def test_hub_watch_detects_pending_license_becoming_available() -> None:
    src = load_source_registry(REGISTRY).get("amalia-llm/EGSciQA-ptPT-V1")
    assert evaluate_hub_metadata(src, _info(None)).status == "still_pending"
    assert evaluate_hub_metadata(src, _info("apache-2.0")).status == "license_now_available"
    assert evaluate_hub_metadata(src, _info("cc-by-nc-4.0")).status == "license_now_declared"


def test_hub_confirms_linguistics_if_after_license_fix() -> None:
    """O cartão do Hub passou a declarar Apache-2.0 (2026-12-14): o registo tem de bater certo."""
    src = load_source_registry(REGISTRY).get("amalia-llm/ptpt-linguistics-if")
    assert evaluate_hub_metadata(src, _info("apache-2.0")).status == "ok"
    assert evaluate_hub_metadata(src, _info(None)).status == "license_removed"


def test_hub_detects_license_change_and_unreachable() -> None:
    src = load_source_registry(REGISTRY).get("amalia-llm/PT-Culture_Data")
    assert evaluate_hub_metadata(src, _info("apache-2.0")).status == "ok"
    assert evaluate_hub_metadata(src, _info("cc-by-sa-4.0")).status == "license_changed"
    assert evaluate_hub_metadata(src, _info(None)).status == "license_removed"
    assert evaluate_hub_metadata(src, None).status == "unreachable"
    assert evaluate_hub_metadata(src, _info("apache-2.0", gated="manual")).status == "gated"


def test_split_row_turns_supports_common_chat_schemas() -> None:
    chat = ProbeSpec(format="chat")
    row_messages = {"messages": [{"role": "user", "content": "Olá"}, {"role": "assistant", "content": "Bom dia!"}]}
    row_sharegpt = {"conversations": [{"from": "human", "value": "Olá"}, {"from": "gpt", "value": "Viva!"}]}
    row_culture = {"conversations": [{"role": "human", "content": "Olá"}, {"role": "gpt", "content": "Boas!"}]}
    assert split_row_turns(row_messages, chat) == (["Olá"], ["Bom dia!"])
    assert split_row_turns(row_sharegpt, chat) == (["Olá"], ["Viva!"])
    assert split_row_turns(row_culture, chat) == (["Olá"], ["Boas!"])
    fields = ProbeSpec(format="fields", user_field="q", assistant_field="a")
    assert split_row_turns({"q": "P?", "a": "R."}, fields) == (["P?"], ["R."])
    text = ProbeSpec(format="text", text_field="sentence")
    assert split_row_turns({"sentence": "Acordam no Supremo."}, text) == ([], ["Acordam no Supremo."])
    with pytest.raises(ValueError):
        split_row_turns({}, ProbeSpec(format="xml"))


def test_probe_rows_flags_pt_br_and_pre_ao90_but_not_clean_pt_pt() -> None:
    spec = ProbeSpec(format="chat")
    clean = [
        {
            "messages": [
                {"role": "user", "content": "O que é o pequeno-almoço típico em Portugal?"},
                {
                    "role": "assistant",
                    "content": "Em Portugal, o pequeno-almoço costuma ser simples: um café, uma torrada "
                    "ou um pão com manteiga. Estou a preparar uma lista para te enviar.",
                },
            ]
        }
    ] * 4
    stats_clean = probe_rows(clean, spec)
    assert stats_clean.pt_br_rows_all_pct == 0.0
    assert stats_clean.pre_ao90_hits == 0
    assert probe_verdict(stats_clean) == "limpo"

    br = [
        {
            "messages": [
                {"role": "user", "content": "Pode me ajudar?"},
                {
                    "role": "assistant",
                    "content": "Claro! Você pode baixar o arquivo no seu celular e eu estou fazendo "
                    "o café da manhã agora, tá bom?",
                },
            ]
        }
    ] * 4
    stats_br = probe_rows(br, spec)
    assert stats_br.pt_br_rows_all_pct == 100.0
    assert "pt-BR dominante" in probe_verdict(stats_br)

    old = [{"messages": [{"role": "assistant", "content": "O director actual tomou uma acção óptima."}]}]
    stats_old = probe_rows(old, spec)
    assert stats_old.pre_ao90_hits >= 2
    assert "pré-AO90" in probe_verdict(stats_old)


def test_probe_rows_measures_user_prompts_separately_from_responses() -> None:
    # Caso WildChat: pedido pt-PT autêntico, resposta original em pt-BR (GPT).
    spec = ProbeSpec(format="chat")
    rows = [
        {
            "conversation": [
                {"role": "user", "content": "Estou a fazer um trabalho e preciso de ajuda com o código, podes ver?"},
                {"role": "assistant", "content": "Claro! Você pode me mandar o código que eu estou analisando agora."},
            ]
        }
    ] * 3
    stats = probe_rows(rows, spec)
    assert stats.rows_with_user_text == 3
    assert stats.user_pt_br_rows_all_pct == 0.0
    assert stats.user_pt_br_any_hit_rows_pct == 0.0
    assert stats.pt_br_rows_all_pct == 100.0
    assert stats.pt_br_any_hit_rows_pct == 100.0


def test_probe_rows_detects_telegraphic_answers_and_repeated_questions() -> None:
    spec = ProbeSpec(format="chat")
    rows = [
        {
            "messages": [
                {"role": "user", "content": "Quando nasceu?"},
                {"role": "assistant", "content": "1941-12-01"},
                {"role": "user", "content": "Quando  nasceu?"},
                {"role": "assistant", "content": "1941-12-01"},
            ]
        }
    ]
    stats = probe_rows(rows, spec)
    assert stats.short_answer_turns_pct == 100.0
    assert stats.repeated_user_turn_rows_pct == 100.0
    verdict = probe_verdict(stats)
    assert "respostas telegráficas" in verdict and "perguntas repetidas" in verdict
    # Documentos de grounding não são penalizados por serem curtos.
    assert "respostas telegráficas" not in probe_verdict(stats, roles=("grounding",))
