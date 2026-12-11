"""Testes unitários para a auditoria de licenças e proveniência 100% Apache-2.0/permissiva (v1.0)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from camoes.data.phase1_lab import filter_sft_records
from camoes.data.v10_clean import (
    ALLOWED_PERMISSIVE_LICENSES,
    assert_v10_record_compliant,
    normalize_license,
)


def test_assert_v10_allows_permissive_licenses() -> None:
    for lic in sorted(ALLOWED_PERMISSIVE_LICENSES):
        assert_v10_record_compliant({"source": "nvidia/Nemotron-SFT-SWE-v2", "license": lic})
    assert_v10_record_compliant({"source": "amalia-llm/PT-Culture_Data", "license": "Apache_2.0"})
    assert_v10_record_compliant({"source": "open-r1/OpenR1-Math-220k", "license": "apache-2.0"})
    assert_v10_record_compliant({"source": "camoes_self_replay_qwen35", "license": "apache-2.0"})


@pytest.mark.parametrize(
    "record",
    [
        {"source": "amalia-llm/smoltalk2_everyday_conv_pt", "license": "apache-2.0"},
        {"source": "amalia-llm/amalia-Nemotron-SFT-Math-v3", "license": "apache-2.0"},
        {"source": "amalia-llm/ptpt-linguistics-if", "license": "apache-2.0"},
        {"source": "open-r1/OpenR1-Math-220k", "license": "cc-by-sa-4.0"},
        {"source": "nvidia/Nemotron-SFT-SWE-v2", "license": "gpl-3.0"},
        {"source": "nvidia/Nemotron-SFT-SWE-v2", "license": ""},
        {"source": "nvidia/Nemotron-SFT-SWE-v2"},
    ],
)
def test_assert_v10_blocks_non_compliant_records(record: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        assert_v10_record_compliant(record)


def test_assert_v10_allows_linguistics_only_with_explicit_opt_in_and_permissive_license() -> None:
    assert_v10_record_compliant(
        {"source": "amalia-llm/ptpt-linguistics-if", "license": "cc-by-4.0"},
        allow_confirmed_linguistics_if=True,
    )
    with pytest.raises(ValueError):
        assert_v10_record_compliant(
            {"source": "amalia-llm/ptpt-linguistics-if", "license": ""},
            allow_confirmed_linguistics_if=True,
        )


def test_filter_sft_records_preserves_license() -> None:
    raw = [
        {
            "messages": [
                {"role": "user", "content": "Como chego à estação de comboios?"},
                {
                    "role": "assistant",
                    "content": "Podes apanhar o autocarro na paragem principal e sair junto à estação.",
                },
            ],
            "source": "PT-Culture_Data:v2:Geography:QA",
            "license": "apache-2.0",
        }
    ]
    cleaned, stats = filter_sft_records(
        raw,
        source_name="amalia-llm/PT-Culture_Data",
        bench_ngrams=set(),
        max_pt_br_score=0.05,
    )
    assert stats.kept == 1
    assert cleaned[0]["license"] == "apache-2.0"
    assert cleaned[0]["subsource"] == "PT-Culture_Data:v2:Geography:QA"
    assert normalize_license("CC_BY_4.0") == "cc-by-4.0"


def test_v10_bf16_train_configs_enforce_16bit() -> None:
    sft_cfg = yaml.safe_load(Path("configs/train/layer1_sft_v10_bf16.yaml").read_text(encoding="utf-8"))
    dpo_cfg = yaml.safe_load(Path("configs/train/layer2_dpo_v10_bf16.yaml").read_text(encoding="utf-8"))
    assert sft_cfg["load_in_4bit"] is False
    assert sft_cfg["max_seq_length"] == 2048
    assert dpo_cfg["load_in_4bit"] is False
    assert dpo_cfg["max_seq_length"] == 2048
    assert dpo_cfg["beta"] == 0.1
    assert dpo_cfg["rpo_alpha"] == 0.1


def test_v11_bf16_train_configs_and_cloze_pairs() -> None:
    from camoes.data.dpo_builder import build_discriminative_pairs
    from camoes.detector import analyze_text

    sft_cfg = yaml.safe_load(Path("configs/train/layer1_sft_v11_bf16.yaml").read_text(encoding="utf-8"))
    dpo_cfg = yaml.safe_load(Path("configs/train/layer2_dpo_v11_bf16.yaml").read_text(encoding="utf-8"))
    assert sft_cfg["load_in_4bit"] is False
    assert dpo_cfg["load_in_4bit"] is False
    assert dpo_cfg["rpo_alpha"] == 0.1

    fake_pt_c = [{"text": "...", "pt-pt": "gelado", "pt-br": "sorvete"}]
    pairs, skipped = build_discriminative_pairs(pt_c_items=fake_pt_c, include_cloze=True)
    # Bloqueia singular e plural de termo em pt_c
    assert any(s.startswith("lex_35:pt_c_term_overlap") for s in skipped)
    assert any(s.startswith("lex_36:pt_c_term_overlap") for s in skipped)
    cloze = [p for p in pairs if p["pillar"] == "discriminative_cloze"]
    assert len(cloze) >= 100
    for p in cloze[:30]:
        assert "Resposta:" in p["chosen"][0]["content"]
        assert analyze_text(p["chosen"][0]["content"]).pt_br_score == 0.0


def test_concise_pt_catalog_is_clean_apache2_and_well_calibrated() -> None:
    from camoes.data.concise_pt_catalog import (
        build_concise_everyday_dialogues,
        build_concise_selective_dpo_pairs,
    )
    from camoes.detector import analyze_text

    dialogues = build_concise_everyday_dialogues()
    assert len(dialogues) >= 30
    for row in dialogues:
        assert_v10_record_compliant(row)
        asst_msgs = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
        assert len(asst_msgs) >= 2
        for txt in asst_msgs:
            assert len(txt.split()) < 55
            assert "\n-" not in txt and "\n*" not in txt
            assert analyze_text(txt, rule_scope="core").pt_br_score == 0.0
            assert analyze_text(txt, rule_scope="held_out").pt_br_score == 0.0

    dpo_pairs = build_concise_selective_dpo_pairs()
    assert len(dpo_pairs) >= 30
    for pair in dpo_pairs:
        assert_v10_record_compliant(pair)
        assert pair["pillar"] == "concise_selective"
        ch = pair["chosen"][0]["content"]
        rj = pair["rejected"][0]["content"]
        assert len(ch.split()) < 55
        assert len(rj.split()) >= 100
        assert "\n-" not in ch and "###" not in ch
        assert "###" in rj and "\n-" in rj
        assert analyze_text(ch, rule_scope="core").pt_br_score == 0.0
        assert analyze_text(ch, rule_scope="held_out").pt_br_score == 0.0
        assert analyze_text(rj, rule_scope="core").pt_br_score == 0.0

    from camoes.data.concise_pt_catalog import build_anti_enumeration_dpo_pairs

    ae_pairs = build_anti_enumeration_dpo_pairs()
    assert len(ae_pairs) == 20
    for row in ae_pairs:
        assert_v10_record_compliant(row)
        assert row["pillar"] == "anti_enumeration"
        ch = row["chosen"][0]["content"]
        rj = row["rejected"][0]["content"]
        assert 40 <= len(ch.split()) <= 120
        assert len(rj.split()) >= 140
        assert analyze_text(ch, rule_scope="core").pt_br_score == 0.0
        assert analyze_text(ch, rule_scope="held_out").pt_br_score == 0.0
        assert analyze_text(rj, rule_scope="core").pt_br_score == 0.0
        assert analyze_text(rj, rule_scope="held_out").pt_br_score == 0.0

    from camoes.data.natural_pt_dpo_catalog import build_natural_pt_everyday_dpo_pairs

    nat_pairs = build_natural_pt_everyday_dpo_pairs()
    assert len(nat_pairs) == 48
    for row in nat_pairs:
        assert_v10_record_compliant(row)
        assert row["pillar"] == "natural_everyday_pt_contrast"
        ch = row["chosen"][0]["content"]
        rj = row["rejected"][0]["content"]
        assert "Em PT-PT" not in ch and "«" not in ch
        assert analyze_text(ch, rule_scope="core").pt_br_score == 0.0
        assert analyze_text(ch, rule_scope="held_out").pt_br_score == 0.0
        assert analyze_text(rj, rule_scope="held_out").pt_br_score == 0.0
        assert analyze_text(rj, rule_scope="core").pt_br_score >= 0.08
