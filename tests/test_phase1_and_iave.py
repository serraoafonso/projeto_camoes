"""Testes unitários do Laboratório de Dados (Fase 1) e Ingestão IAVE."""

import importlib.util
from pathlib import Path

from camoes.data.decontamination import extract_ngrams
from camoes.data.phase1_lab import (
    filter_sft_records,
    mix_with_replay,
    normalize_messages,
    prepare_chat_template_inputs,
)
from camoes.data.self_replay_catalog import DOMAIN_TOOLS, build_tool_replay_scenarios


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


def test_prepare_chat_template_inputs_normalizes_tool_arguments_to_dict() -> None:
    record = {
        "tools": DOMAIN_TOOLS["armazem"][:1],
        "messages": [
            {"role": "system", "content": "Responde em pt-PT."},
            {"role": "user", "content": "Qual é o stock do SKU-1 em Setúbal?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "consultar_stock_armazem",
                            "arguments": '{"sku": "SKU-1", "armazem": "Setúbal"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "consultar_stock_armazem",
                "content": '{"unidades": 12}',
            },
            {"role": "assistant", "content": "Existem 12 unidades disponíveis em Setúbal."},
        ],
    }
    messages, tools = prepare_chat_template_inputs(record)
    assert tools is not None and len(tools) == 1
    args = messages[2]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(args, dict)
    assert args == {"sku": "SKU-1", "armazem": "Setúbal"}

    # Verifica renderização real com o chat_template.jinja do Qwen3.5 se presente localmente
    tpl_path = Path("outputs/camoes_v01_sft_l4/final_adapter/chat_template.jinja")
    if tpl_path.exists():
        import json
        from jinja2 import Environment

        env = Environment()
        env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
        rendered = env.from_string(tpl_path.read_text(encoding="utf-8")).render(
            messages=messages,
            tools=tools,
            add_generation_prompt=False,
        )
        assert "<tools>" in rendered
        assert "<tool_call>\n<function=consultar_stock_armazem>" in rendered
        assert "<parameter=sku>\nSKU-1\n</parameter>" in rendered
        assert "</tool_call><|im_end|>" in rendered
        assert "<tool_response>" in rendered


def test_self_replay_catalog_is_large_and_disjoint_from_eval() -> None:
    import json

    scenarios = build_tool_replay_scenarios()
    assert len(scenarios) >= 200
    modes = {s["mode"] for s in scenarios}
    assert modes == {"call_only", "full_loop", "no_tool"}

    sr_tool_names = {t["function"]["name"] for tl in DOMAIN_TOOLS.values() for t in tl}
    eval_path = Path("data/benchmarks/tool_calling_pt/tasks.jsonl")
    eval_tool_names = {
        t["function"]["name"]
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for t in json.loads(line)["tools"]
    }
    assert sr_tool_names.isdisjoint(eval_tool_names)


def test_parse_qwen35_tool_calls_xml_and_types() -> None:
    spec = importlib.util.spec_from_file_location("eval_adapter_gpu", Path("scripts/eval_adapter_gpu.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "farmacias_servico",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "concelho": {"type": "string"},
                        "apenas_abertas": {"type": "boolean"},
                        "limite": {"type": "integer"},
                    },
                },
            },
        }
    ]
    raw = (
        "<tool_call>\n"
        "<function=farmacias_servico>\n"
        "<parameter=concelho>\nBraga\n</parameter>\n"
        "<parameter=apenas_abertas>\ntrue\n</parameter>\n"
        "<parameter=limite>\n5\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    calls, visible = mod.parse_qwen35_tool_calls(raw, tools=tools)
    assert len(calls) == 1
    assert calls[0].name == "farmacias_servico"
    assert calls[0].parse_error is None
    assert calls[0].arguments == {"concelho": "Braga", "apenas_abertas": True, "limite": 5}
    assert visible == ""
