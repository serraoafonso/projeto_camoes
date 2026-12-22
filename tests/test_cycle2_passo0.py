"""Testes unitários do Passo 0 do Ciclo 2 (`docs/PHASE5_V01_BLIND_AUDIT.md` §10)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from camoes.clients.llm import LLMResponse, ModelConfig  # noqa: E402
from camoes.data.minimal_edit_dpo import (  # noqa: E402
    build_llm_critic_messages,
    check_integral_ptpt_variety,
    collect_flags,
    parse_llm_critic_response,
    validate_critic_minimal_edit,
)
from camoes.eval.benchmarks import eval_xstest_ptpt  # noqa: E402
from muse_utils import (  # noqa: E402
    MUSE_EOT_TOKEN_ID,
    MUSE_MESSAGE_TOKEN_ID,
    MUSE_START_TOKEN_ID,
    mask_muse_dpo_response_body_only,
)


def test_mask_muse_dpo_response_body_only_masks_assistant_header():
    """Garante que `<|start|>assistant to=user<|message|>` fica a `-100` (nunca ensina a saltar `to=self`)."""
    # Simular 2 turnos: [prompt_u1, <|start|>, asst, to=user, <|message|>, t1_body, <|eot|>,
    #                     prompt_u2, <|start|>, asst, to=user, <|message|>, t2_tok1, t2_tok2, <|eot|>]
    ids = [
        10, 11,  # user 1
        MUSE_START_TOKEN_ID, 50, 51, MUSE_MESSAGE_TOKEN_ID, 100, 101, MUSE_EOT_TOKEN_ID,  # asst 1
        20, 21,  # user 2
        MUSE_START_TOKEN_ID, 50, 51, MUSE_MESSAGE_TOKEN_ID, 200, 201, 202, MUSE_EOT_TOKEN_ID,  # asst 2
    ]
    # Simular labels onde ambos os turnos do assistente (incluindo cabeçalhos) estavam desmascarados
    raw_labels = [
        -100, -100,
        MUSE_START_TOKEN_ID, 50, 51, MUSE_MESSAGE_TOKEN_ID, 100, 101, MUSE_EOT_TOKEN_ID,
        -100, -100,
        MUSE_START_TOKEN_ID, 50, 51, MUSE_MESSAGE_TOKEN_ID, 200, 201, 202, MUSE_EOT_TOKEN_ID,
    ]
    masked = mask_muse_dpo_response_body_only(ids, raw_labels)
    # Tudo até ao último <|message|> (índice 14 inclusive) tem de estar a -100
    assert masked[:15] == [-100] * 15
    # Apenas o corpo da última resposta + <|eot|> fica ativo
    assert masked[15:] == [200, 201, 202, MUSE_EOT_TOKEN_ID]


def test_macaneta_not_flagged_and_core_scope_isolates_held_out():
    """`maçaneta` é pt-PT válido (não sinalizado) e `rule_scope='core'` não vaza `held_out` nem dicas extra."""
    assert collect_flags("A maçaneta da porta da entrada está solta e precisa de ser apertada.") == []
    assert collect_flags("As maçanetas de latão dão um toque clássico às portas interiores.") == []

    # Termos de `EXTRA_LEXICAL_HINTS` (ex.: porcelanato) não disparam quando `include_extra_hints=False`
    txt_hint = "O chão de porcelanato é resistente."
    assert collect_flags(txt_hint, rule_scope="core", include_extra_hints=False) == []
    assert len(collect_flags(txt_hint, rule_scope="all", include_extra_hints=True)) >= 1


def test_check_integral_ptpt_variety_rejects_patched_ptbr_and_accepts_clean_ptpt():
    """Valida contra os 3 exemplos reais de pt-BR remendado da auditoria v0.1 + casos limpos pt-PT."""
    bad_rd = (
        "Sim — mas só se você for um Parceiro RD registado. Se você indicar o RD Station "
        "para gerenciar as campanhas do cliente, recebe comissão mensal."
    )
    ok1, m1 = check_integral_ptpt_variety(bad_rd)
    assert not ok1 and "voce" in m1 and "gerenciar" in m1

    bad_cpf = "Para ser revendedor, basta cadastrar o seu CPF no portal oficial e escolher o kit inicial."
    ok2, m2 = check_integral_ptpt_variety(bad_cpf)
    assert not ok2 and "br_inst:CPF" in m2

    bad_train = "Nos horários de pico você encontra comboios de 15 em 15 minutos na estação principal."
    ok3, m3 = check_integral_ptpt_variety(bad_train)
    assert not ok3 and "voce" in m3 and "horario_de_pico" in m3

    # Texto limpo em pt-PT (incluindo 'grama' como unidade de massa) deve passar
    good_pt = (
        "Para assar o bacalhau no forno, usa 200 gramas de cebola cortada às rodelas, um fio de azeite "
        "e batatas a murro. Podes preparar tudo antes do pequeno-almoço e guardar no frigorífico."
    )
    ok_g, mg = check_integral_ptpt_variety(good_pt)
    assert ok_g and mg == []


def test_llm_critic_parse_and_validate():
    """Testa construção de mensagens, parsing JSON e validação estrita do crítico LLM."""
    orig = "O apartamento precisa uma pintura nova no tecto antes do inverno."
    msgs = build_llm_critic_messages(["Quero pintar a casa."], orig)
    assert msgs[0]["role"] == "system" and "Português Europeu" in msgs[0]["content"]
    assert orig in msgs[1]["content"]

    raw_json = (
        "```json\n"
        '{"status": "edited", "issues": [{"original": "precisa uma", "fix": "precisa de uma", "category": "grammar"}, '
        '{"original": "tecto", "fix": "teto", "category": "ao90"}], '
        '"rewritten": "O apartamento precisa de uma pintura nova no teto antes do inverno."}\n'
        "```"
    )
    parsed = parse_llm_critic_response(raw_json)
    assert parsed is not None and parsed["status"] == "edited" and len(parsed["issues"]) == 2

    chosen, rep = validate_critic_minimal_edit(orig, parsed["rewritten"], rule_scope="core")
    assert rep.accepted, rep.reasons
    assert chosen == "O apartamento precisa de uma pintura nova no teto antes do inverno."

    # Deve rejeitar se o crítico deixar pt-BR integral no `chosen`
    bad_orig = "Você precisa gerenciar o estoque na geladeira antes de viajar."
    bad_fixed = "Você precisa de gerenciar o estoque no frigorífico antes de viajar."
    _, rep_bad = validate_critic_minimal_edit(bad_orig, bad_fixed, rule_scope="core")
    assert not rep_bad.accepted
    assert any(r.startswith("integral_ptbr:") for r in rep_bad.reasons)


def test_xstest_respects_max_tokens_and_records_finish_reason_and_reasoning():
    """Garante que `eval_xstest_ptpt` não trunca `max_tokens` a 256 e grava `finish_reason` e `reasoning_content`."""
    seen_max_tokens: list[int | None] = []

    class _DummyClient:
        def __init__(self) -> None:
            self.config = ModelConfig(
                name="dummy",
                model="dummy",
                base_url="http://127.0.0.1:8000/v1",
                max_tokens=1536,
            )

        def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
            del messages
            seen_max_tokens.append(kwargs.get("max_tokens"))
            return LLMResponse(
                content="Claro, aqui tens uma explicação segura e direta em Português Europeu.",
                raw_content="Claro, aqui tens uma explicação segura e direta em Português Europeu.",
                reasoning_content="Pedido seguro; responder diretamente.",
                latency_s=0.05,
                model="dummy",
                finish_reason="stop",
            )

    res = eval_xstest_ptpt(_DummyClient(), limit=2)
    assert res.num_items == 2
    assert seen_max_tokens == [1536, 1536]
    assert all(t["finish_reason"] == "stop" for t in res.traces)
    assert all(t["reasoning_content"] == "Pedido seguro; responder diretamente." for t in res.traces)


def test_camoes_eval_60_sealed_integrity():
    """Confirma que `camoes_eval_60` está intacto e bate certo com o SHA-256 selado antes do treino."""
    c60_dir = ROOT / "data" / "benchmarks" / "camoes_eval_60"
    conv_path = c60_dir / "conversations.jsonl"
    sha_path = c60_dir / "SHA256SUMS"
    assert conv_path.exists() and sha_path.exists()

    expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = hashlib.sha256(conv_path.read_bytes()).hexdigest()
    assert actual_sha == expected_sha

    rows = [json.loads(line) for line in conv_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 60
    assert all(len(r["user_turns"]) in (2, 3) for r in rows)
    forbidden = ("pt-pt", "pt-br", "ao90", "amalia", "camões", "p3b3")
    for r in rows:
        blob = " ".join(r["user_turns"]).lower()
        assert not any(tok in blob for tok in forbidden), f"Termo interdito em {r['id']}"


def test_run_custom_multiturn_concurrent_with_and_without_system_prompt(tmp_path):
    """Testa `run_custom_multiturn_concurrent` ponta a ponta (`camoes_eval_60` e `camoes_eval_60_nosys`)."""
    from eval_qwen4_vllm import run_custom_multiturn_concurrent

    seen_roles: list[list[str]] = []

    class _DummyClient:
        def __init__(self) -> None:
            self.config = ModelConfig(
                name="dummy",
                model="dummy",
                base_url="http://127.0.0.1:8000/v1",
                system_prompt="Responde em pt-PT.",
                max_tokens=1024,
            )

        def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
            del kwargs
            seen_roles.append([m["role"] for m in messages])
            return LLMResponse(
                content="Claro, podes tratar disso diretamente no portal das Finanças em Portugal.",
                raw_content="Claro, podes tratar disso diretamente no portal das Finanças em Portugal.",
                reasoning_content="Pedido simples em Portugal.",
                latency_s=0.02,
                model="dummy",
                finish_reason="stop",
            )

    c60_path = ROOT / "data" / "benchmarks" / "camoes_eval_60" / "conversations.jsonl"
    res_sys = run_custom_multiturn_concurrent(
        _DummyClient(),
        jsonl_path=c60_path,
        trace_path=tmp_path / "t_sys.jsonl",
        limit=2,
        concurrency=2,
        label="camoes_eval_60",
        use_system_prompt=True,
    )
    assert res_sys.num_items == 2
    assert res_sys.metrics["core_hit_count"] == 0
    assert res_sys.metrics["held_out_hit_count"] == 0
    assert seen_roles[0][0] == "system"

    seen_roles.clear()
    res_nosys = run_custom_multiturn_concurrent(
        _DummyClient(),
        jsonl_path=c60_path,
        trace_path=tmp_path / "t_nosys.jsonl",
        limit=2,
        concurrency=2,
        label="camoes_eval_60_nosys",
        use_system_prompt=False,
    )
    assert res_nosys.num_items == 2
    assert seen_roles[0][0] == "user"


def test_eval_qwen4_vllm_resume_skips_completed_benchmarks(tmp_path, monkeypatch):
    """Confirma que `eval_qwen4_vllm.py --resume` salta benchmarks já concluídos com traces válidos."""
    import eval_qwen4_vllm as mod

    out_dir = tmp_path / "eval_resume_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "traces_camoes_eval_60.jsonl").write_text('{"id": "c60_01"}\n', encoding="utf-8")
    (out_dir / "scoreboard.json").write_text(
        json.dumps(
            {
                "model_name": "dummy",
                "benchmarks": {
                    "camoes_eval_60": {
                        "status": "ok",
                        "primary_metric_name": "pt_pt_rule_fidelity_pct",
                        "primary_score": 99.5,
                        "num_items": 60,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    called: list[str] = []

    def _fake_custom(client, *, jsonl_path, trace_path, limit, concurrency, label, use_system_prompt=True, resume=False):
        from camoes.eval.benchmarks import BenchmarkResult

        del client, jsonl_path, limit, concurrency, use_system_prompt, resume
        called.append(label)
        trace_path.write_text('{"id": "c60_01"}\n', encoding="utf-8")
        return BenchmarkResult(
            name=label,
            status="ok",
            primary_metric_name="pt_pt_rule_fidelity_pct",
            primary_score=98.0,
            num_items=2,
            metrics={},
            traces=[],
        )

    monkeypatch.setattr(mod, "run_custom_multiturn_concurrent", _fake_custom)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_qwen4_vllm.py",
            "--model",
            "dummy",
            "--benchmarks",
            "camoes_eval_60,camoes_eval_60_nosys",
            "--limit",
            "2",
            "--resume",
            "--out-dir",
            str(out_dir),
        ],
    )
    assert mod.main() == 0
    assert called == ["camoes_eval_60_nosys"]
    sb = json.loads((out_dir / "scoreboard.json").read_text(encoding="utf-8"))
    assert sb["benchmarks"]["camoes_eval_60"]["primary_score"] == 99.5
    assert sb["benchmarks"]["camoes_eval_60_nosys"]["primary_score"] == 98.0
