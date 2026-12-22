"""Testes unitários dos filtros da Proposta 1b (`scripts/mine_muse_proposta1b.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from mine_muse_proposta1b import check_proposta1b_edit_quality, primary_swap_key  # noqa: E402


def test_proposta1b_blocklist_and_internal_uppercase():
    ok, reason, _ = check_proposta1b_edit_quality(
        "Encosta o carro no acostamento com cuidado.",
        "Encosta o carro no ombro com cuidado.",
    )
    assert not ok and reason == "blocked_new_term:ombro"

    ok2, reason2, _ = check_proposta1b_edit_quality(
        "Usa dois bule de chá.",
        "Usa dois buleS de chá.",
    )
    assert not ok2 and reason2 == "internal_uppercase:buleS"

    ok3, reason3, _ = check_proposta1b_edit_quality(
        "Ligue o pisca de emergência na autoestrada.",
        "Ligue o pisca-alerta na autoestrada.",
    )
    assert not ok3 and reason3 == "blocked_new_term:pisca-alerta"


def test_proposta1b_discards_trivial_case_and_neutral_synonyms():
    ok1, r1, _ = check_proposta1b_edit_quality("Olá, bom dia!", "olá, bom dia.")
    assert not ok1 and r1 == "trivial_case_or_punct_only"

    ok2, r2, _ = check_proposta1b_edit_quality(
        "Combine os ingredientes numa taça grande.",
        "Junte os ingredientes numa taça grande.",
    )
    assert not ok2 and r2 == "neutral_synonym_or_case_only"


def test_proposta1b_accepts_real_ptpt_and_ao90_edits():
    # Acento diferencial AO90 (`pára` -> `para`) NÃO pode ser descartado como só pontuação/maiúsculas!
    ok1, r1, cw1 = check_proposta1b_edit_quality(
        "O autocarro pára em frente à estação.",
        "O autocarro para em frente à estação.",
    )
    assert ok1 and r1 == "ok" and primary_swap_key(cw1) == "pára->para"

    ok2, r2, cw2 = check_proposta1b_edit_quality(
        "Podes reformares-te aos 66 anos se tiveres os descontos completos.",
        "Podes reformar-te aos 66 anos se tiveres os descontos completos.",
    )
    assert ok2 and r2 == "ok" and primary_swap_key(cw2) == "reformares-te->reformar-te"


def test_prepare_v02_split_has_zero_conv_id_overlap(tmp_path):
    """Confirma que `build_v02_split` nunca repete `conv_id` entre treino e validação."""
    import json
    from prepare_muse_v02_dpo_split import build_v02_split

    mined_p = tmp_path / "mined.jsonl"
    prompts_p = tmp_path / "prompts.jsonl"

    # Criar 50 conversas com 2 pares cada (100 pares minerados) + 10 pares curados
    mined_rows = []
    for i in range(50):
        sys_flag = (i % 2 == 0)
        for t in (1, 2):
            mined_rows.append(
                {
                    "task_id": f"conv_{i:03d}_t{t}",
                    "conv_id": f"conv_{i:03d}",
                    "dpo_mode": "proposta1b_dual_verify",
                    "turn_index": t,
                    "used_eval_system_prompt": sys_flag,
                    "source": "test",
                    "messages_prompt": [{"role": "user", "content": f"Pergunta única {i} turno {t} em Portugal."}],
                    "chosen": f"Resposta limpa {i} turno {t} no frigorífico em Portugal.",
                    "rejected": f"Resposta suja {i} turno {t} na geladeira em Portugal.",
                    "changed_words": [["geladeira", "frigorífico"]],
                }
            )
    mined_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in mined_rows) + "\n", encoding="utf-8")

    cur_rows = []
    for j in range(10):
        cur_rows.append(
            {
                "task_id": f"cur_{j:03d}",
                "kind": "curated_pair",
                "use_eval_system_prompt": (j % 2 == 0),
                "messages_prompt": [{"role": "user", "content": f"Pergunta AO90 {j} sobre o teto."}],
                "chosen": f"Verifica o teto da sala {j} com cuidado antes de pintar.",
                "rejected": f"Verifica o tecto da sala {j} com cuidado antes de pintar.",
            }
        )
    prompts_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cur_rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    manifest = build_v02_split(mined_path=mined_p, prompts_path=prompts_p, out_dir=out_dir, val_size=20, qa_sample_size=30)
    assert manifest["train_val_conv_overlap"] == 0
    assert manifest["val_count"] == 20
    assert manifest["qa_sample_count"] == 30
    train_cids = {json.loads(l)["conv_id"] for l in (out_dir / "dpo_train.jsonl").read_text().splitlines() if l.strip()}
    val_cids = {json.loads(l)["conv_id"] for l in (out_dir / "dpo_val.jsonl").read_text().splitlines() if l.strip()}
    assert len(train_cids & val_cids) == 0


def test_prepare_v02_split_filters_excluded_bad_swaps():
    from prepare_muse_v02_dpo_split import _has_excluded_bad_swap

    assert _has_excluded_bad_swap({"changed_words": [["portuguesa", "adaptada"]]}) is not None
    assert _has_excluded_bad_swap({"changed_words": [["costelinha", "costeletas"]]}) is not None
    assert _has_excluded_bad_swap({"changed_words": [["Dreno", "Escoadouro"]]}) is not None
    assert _has_excluded_bad_swap({"rejected": "Tenha sempre cuidado.", "chosen": "Tens sempre cuidado.", "changed_words": []}) is not None
    assert _has_excluded_bad_swap({"changed_words": [["geladeira", "frigorífico"]]}) is None


def test_prepare_v02_split_strips_35pct_system_prompt_by_conv_id(tmp_path):
    """Confirma que `--only-eval-sys-mined` remove `system` a ~35% dos minerados por `conv_id` em treino e val."""
    import json
    from prepare_muse_v02_dpo_split import build_v02_split

    mined_p = tmp_path / "mined.jsonl"
    prompts_p = tmp_path / "prompts.jsonl"
    mined_rows = []
    for i in range(60):
        for t in (1, 2):
            mined_rows.append(
                {
                    "task_id": f"c_{i:03d}_t{t}",
                    "conv_id": f"c_{i:03d}",
                    "dpo_mode": "proposta1b_dual_verify",
                    "turn_index": t,
                    "used_eval_system_prompt": True,
                    "source": "test",
                    "messages_prompt": [
                        {"role": "system", "content": "Escreve em pt-PT."},
                        {"role": "user", "content": f"Pergunta limpa {i} turno {t} em Portugal."},
                    ],
                    "chosen": f"Resposta limpa {i} turno {t} no frigorífico.",
                    "rejected": f"Resposta suja {i} turno {t} na geladeira.",
                    "changed_words": [["geladeira", "frigorífico"]],
                }
            )
    mined_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in mined_rows) + "\n", encoding="utf-8")
    prompts_p.write_text("", encoding="utf-8")

    out_dir = tmp_path / "out_strip"
    m = build_v02_split(
        mined_path=mined_p,
        prompts_path=prompts_p,
        out_dir=out_dir,
        val_size=20,
        qa_sample_size=20,
        only_eval_sys_mined=True,
    )
    assert m["strip_mined_sys_ratio"] == 0.35
    assert m["train_mined_sys_stripped_count"] > 0
    assert m["val_mined_sys_stripped_count"] > 0
    assert m["train_effective_sys_prompt_counts"][False] == m["train_mined_sys_stripped_count"]
    # Consistência por conv_id: todos os turnos da mesma conversa têm o mesmo estado de system prompt
    train_rows = [json.loads(l) for l in (out_dir / "dpo_train.jsonl").read_text().splitlines() if l.strip()]
    by_c: dict[str, set[bool]] = {}
    for r in train_rows:
        has_sys = any(msg.get("role") == "system" for msg in r["messages_prompt"])
        by_c.setdefault(r["conv_id"], set()).add(has_sys)
    assert all(len(v) == 1 for v in by_c.values())
