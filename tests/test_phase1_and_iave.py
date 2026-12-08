"""Testes unitários do Laboratório de Dados (Fase 1) e Ingestão IAVE."""

import importlib.util
from pathlib import Path

from camoes.data.decontamination import extract_ngrams
from camoes.data.phase1_lab import filter_sft_records, mix_with_replay, normalize_messages


def test_normalize_messages_handles_sharegpt_and_amalia() -> None:
    sharegpt = [
        {"from": "user", "value": "Qual é a capital de Portugal?"},
        {"from": "assistant", "value": "A capital de Portugal é Lisboa."},
    ]
    amalia = [
        {"role": "human", "content": "Diz-me um provérbio."},
        {"role": "gpt", "content": "Grão a grão enche a galinha o papo."},
    ]
    assert normalize_messages(sharegpt) == [
        {"role": "user", "content": "Qual é a capital de Portugal?"},
        {"role": "assistant", "content": "A capital de Portugal é Lisboa."},
    ]
    assert normalize_messages(amalia) == [
        {"role": "user", "content": "Diz-me um provérbio."},
        {"role": "assistant", "content": "Grão a grão enche a galinha o papo."},
    ]

    nemotron_json_strings = [
        '{"role": "user", "content": "Solve 2+2"}',
        '{"role": "assistant", "content": "The answer is \\\\boxed{4}."}',
    ]
    assert normalize_messages(nemotron_json_strings) == [
        {"role": "user", "content": "Solve 2+2"},
        {"role": "assistant", "content": "The answer is \\boxed{4}."},
    ]

    tool_conv = [
        {"role": "user", "content": "Consulta o stock."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "stock", "arguments": "{}"}}]},
        {"role": "tool", "name": "stock", "tool_call_id": "c1", "content": '{"unidades": 10}'},
        {"role": "assistant", "content": "Existem 10 unidades disponíveis."},
    ]
    norm_tool = normalize_messages(tool_conv)
    assert len(norm_tool) == 4
    assert norm_tool[1]["tool_calls"][0]["function"]["name"] == "stock"
    assert norm_tool[2]["role"] == "tool"


def test_filter_sft_records_drops_pt_br_and_contaminated() -> None:
    bench_ngrams = extract_ngrams(
        "Qual é a relevância histórica de Vasco da Gama na viagem marítima para a Índia?",
        n=8,
    )
    rows = [
        {
            "conversations": [
                {"role": "human", "content": "Explica-me como chegar à estação de comboios."},
                {
                    "role": "assistant",
                    "content": "Podes apanhar o autocarro na paragem central e sair junto à estação de comboios.",
                },
            ]
        },
        {
            "conversations": [
                {"role": "human", "content": "Como chego na estação?"},
                {
                    "role": "assistant",
                    "content": "Estou te explicando: você pode pegar o ônibus e conferir no aplicativo do celular.",
                },
            ]
        },
        {
            "conversations": [
                {
                    "role": "human",
                    "content": "Qual é a relevância histórica de Vasco da Gama na viagem marítima para a Índia?",
                },
                {
                    "role": "assistant",
                    "content": "Vasco da Gama comandou a primeira viagem marítima direta da Europa à Índia.",
                },
            ]
        },
    ]

    cleaned, stats = filter_sft_records(
        rows,
        source_name="test",
        bench_ngrams=bench_ngrams,
        max_pt_br_score=0.10,
        ngram=8,
    )
    assert stats.total_seen == 3
    assert stats.kept == 1
    assert stats.dropped_pt_br == 1
    assert stats.dropped_contaminated == 1
    assert len(cleaned) == 1


def test_mix_with_replay_respects_ratio() -> None:
    pt_rows = [{"id": f"pt_{i}"} for i in range(85)]
    rep_rows = [{"id": f"rep_{i}"} for i in range(50)]
    mixed = mix_with_replay(pt_rows, rep_rows, replay_ratio=0.15, seed=42)
    assert len(mixed) == 100
    rep_count = sum(1 for r in mixed if r["id"].startswith("rep_"))
    assert rep_count == 15


def test_iave_parser_rejects_pre_2024_and_parses_mcq() -> None:
    spec = importlib.util.spec_from_file_location("ingest_iave_pdf", Path("scripts/ingest_iave_pdf.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    exam_sample = (
        "GRUPO I\n"
        "1. Qual das afirmações caracteriza corretamente a teoria de Kant?\n"
        "(A) O valor moral depende apenas das consequências.\n"
        "(B) O imperativo categórico exige universalizabilidade.\n"
        "(C) A felicidade é o único critério do dever.\n"
        "(D) As emoções determinam o dever moral.\n"
    )
    crit_sample = "1. (B)\n"
    answers = mod.parse_criteria_answers(crit_sample)
    assert answers == {"1": 1}

    items = mod.parse_exam_mcq(
        exam_sample,
        answers,
        year=2025,
        phase="1.ª Fase",
        subject="Filosofia",
        source_url="https://provas.iave.pt/",
    )
    assert len(items) == 1
    assert items[0]["answer"] == 1
    assert items[0]["year"] == 2025
