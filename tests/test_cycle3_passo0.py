"""Testes unitários e validação ponta-a-ponta em CPU/MPS (modelo minúsculo) do Passo 0 do Ciclo 3."""

from __future__ import annotations

import hashlib
import http.server
import json
import socketserver
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _create_tiny_causal_lm(out_dir: Path) -> Path:
    """Cria um LlamaForCausalLM minúsculo em disco com tokenizer char/word e chat_template simples."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    vocab_words = [
        "<pad>", "<bos>", "<eos>", "<unk>", "<|start|>", "<|message|>", "<|eot|>",
        "system", "user", "assistant", "to=user",
        "o", "a", "um", "uma", "de", "da", "do", "em", "na", "no", "que", "se", "não",
        "podes", "pode", "deves", "deve", "faças", "fazes", "uses", "usas", "precisas",
        "fazer", "bloqueio", "reembolso", "solução", "cartão", "banco", "casa", "água",
        "contrato", "fatura", "morada", "telemóvel", "autocarro", "comboio", "pequeno",
        "almoço", "Portugal", "Lisboa", "Porto", "breve", "claro", "pt", "PT", "AO90",
        "verifica", "verifique", "confirma", "confirme", "caso", "seja", "é", "tenhas",
        "tens", "quiseres", "queres", "encontra", "encontra-se", "trata", "trata-se",
        "porque", "porquê", "funciona", "bem", "muito", "agora", "aqui", "logo", "sempre",
        "ajuda", "pedido", "resposta", "texto", "erro", "certo", "errado", "teste", "1", "2", "3",
        ".", ",", ":", "?", "!", "-", "\n",
    ]
    vocab = {w: i for i, w in enumerate(dict.fromkeys(vocab_words))}
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    tok.chat_template = (
        "{% for m in messages %}"
        "{% if m['role'] == 'assistant' %}"
        "{% generation %}<|start|> assistant to=user <|message|> {{ m['content'] }} <|eot|> {% endgeneration %}"
        "{% else %}"
        "<|start|> {{ m['role'] }} <|message|> {{ m['content'] }} <|eot|> "
        "{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|start|> assistant to=user <|message|> {% endif %}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(str(out_dir))

    cfg = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        bos_token_id=vocab["<bos>"],
        eos_token_id=vocab["<eos>"],
        pad_token_id=vocab["<pad>"],
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg)
    model.save_pretrained(str(out_dir))
    return out_dir


def test_camoes_eval_100_sealed_integrity():
    """Confirma integridade, selo SHA-256, equilíbrio 50/50 sys/nosys e 0 termos interditos em `camoes_eval_100`."""
    c100_dir = ROOT / "data/benchmarks/camoes_eval_100"
    conv_path = c100_dir / "conversations.jsonl"
    sha_path = c100_dir / "SHA256SUMS"
    assert conv_path.exists() and sha_path.exists()

    expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = hashlib.sha256(conv_path.read_bytes()).hexdigest()
    assert actual_sha == expected_sha

    rows = [json.loads(l) for l in conv_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 100
    assert sum(1 for r in rows if r["use_system_prompt"] is True) == 50
    assert sum(1 for r in rows if r["use_system_prompt"] is False) == 50
    assert all(len(r["user_turns"]) in (2, 3) for r in rows)
    forbidden = ("pt-pt", "pt-br", "ao90", "amalia", "camões", "p3b3")
    for r in rows:
        blob = " ".join(r["user_turns"]).lower()
        assert not any(tok in blob for tok in forbidden), f"Termo interdito em {r['id']}"


def test_align_student_teacher_and_chunked_kl_distill_loss():
    """Valida alinhamento exato com prefixos diferentes e perda KL reversa/JSD em blocos."""
    from muse_utils import align_student_teacher_response_positions, chunked_muse_kl_distill_loss

    # Aluno sem system prompt (prefixo curto); Professor com system prompt (prefixo longo)
    s_ids = [1, 10, 11, 20, 21, 22, 23, 24]
    s_lbl = [-100, -100, -100, 20, 21, 22, 23, 24]
    t_ids = [1, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24]
    t_lbl = [-100, -100, -100, -100, -100, -100, -100, -100, 20, 21, 22, 23, 24]

    s_pos, t_pos, tgts = align_student_teacher_response_positions(s_ids, s_lbl, t_ids, t_lbl)
    assert tgts == [20, 21, 22, 23, 24]
    assert s_pos == [2, 3, 4, 5, 6]
    assert t_pos == [7, 8, 9, 10, 11]

    torch.manual_seed(42)
    lm_head = torch.nn.Linear(16, 40, bias=False)
    s_h = torch.randn(1, len(s_ids), 16, requires_grad=True)
    t_h = torch.randn(1, len(t_ids), 16)

    for mode in ("reverse_kl", "forward_kl", "jsd"):
        loss, kl, nll = chunked_muse_kl_distill_loss(
            s_h, t_h, lm_head, s_pos, t_pos, tgts, mode=mode, sft_alpha=0.05, chunk_size=2
        )
        assert float(kl.item()) >= 0.0
        assert float(nll.item()) > 0.0
        assert torch.isfinite(loss)
        loss.backward()
        assert s_h.grad is not None and torch.isfinite(s_h.grad).all()
        s_h.grad = None


def test_grammar_error_injector_rules_and_clean_filter():
    """Confirma que o gerador de erros gramaticais produz erros inequívocos e filtra textos sujos."""
    from generate_grammar_error_pairs import find_candidate_injections, is_response_spotless_ptpt

    clean_text = (
        "Se quiseres resolver o problema com o bloqueio do cartão rapidamente, não faças várias tentativas "
        "seguidas na aplicação. Lembra-te de que precisas de confirmar a situação junto do teu banco, "
        "porque é que isso evita novos atrasos. Caso tenhas dúvidas, verifica também o contrato que se "
        "encontra disponível na tua área de cliente e confirma a morada antes de pedir a solução final."
    )
    ok, reason = is_response_spotless_ptpt(clean_text)
    assert ok, f"Texto limpo rejeitado inesperadamente: {reason}"

    cands = find_candidate_injections(clean_text)
    cats = {c["category"] for c in cands}
    assert "gender_agreement" in cats
    assert "imperative_neg" in cats
    assert "clitic_proclisis" in cats
    assert "regencia" in cats
    assert "subjunctive_mood" in cats
    assert "tu_voce_mix" in cats
    assert all(c["rejected"] != clean_text for c in cands)

    dirty_text = clean_text.replace("telemóvel", "celular") + " Podes ir ao banheiro usar o celular."
    ok_dirty, _ = is_response_spotless_ptpt(dirty_text)
    assert not ok_dirty

    # Regressão QA v1: `se fores`/`se quiseres`/`se tiveres`/`se puderes` nunca devem ser injetadas
    subcats = {c["subcategory"] for c in cands}
    assert not (subcats & {"se_fores", "se_quiseres", "se_tiveres", "se_puderes"})


def test_minimal_pairs_ruler_sealed_integrity():
    """Confirma selo SHA-256, >= 300 pares mínimos verificados e origem registada na régua."""
    r_dir = ROOT / "data/benchmarks/ptpt_minimal_pairs_ruler"
    r_path = r_dir / "ruler.jsonl"
    sha_path = r_dir / "SHA256SUMS"
    assert r_path.exists() and sha_path.exists()

    expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = hashlib.sha256(r_path.read_bytes()).hexdigest()
    assert actual_sha == expected_sha

    rows = [json.loads(l) for l in r_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) >= 300
    for r in rows:
        assert r["wrong_span"] != r["correct_span"]
        assert r["wrong_span"] in r["wrong_sentence"]
        assert r["wrong_sentence"].replace(r["wrong_span"], r["correct_span"], 1) == r["correct_sentence"]
        assert r["origin_audit"] and r["origin_conv_id"] and r["origin_model"]


def test_stratified_mcq_ids_loaders_and_full_file_decontamination():
    """Valida `cultura_viva_10d` (50×10=500), `pt_exams_6s` (50×6=300), SHA-256 e descontaminação completa."""
    from collections import Counter
    from camoes.data import (
        load_cultura_viva,
        load_cultura_viva_10d,
        load_pt_exams,
        load_pt_exams_6s,
    )
    from camoes.eval.benchmarks import BENCHMARK_REGISTRY

    s_dir = ROOT / "data/benchmarks/stratified_mcq"
    sha_lines = [l.strip() for l in (s_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(sha_lines) == 2
    for line in sha_lines:
        exp_sha, fname = line.split()
        assert hashlib.sha256((s_dir / fname).read_bytes()).hexdigest() == exp_sha

    assert "cultura_viva_10d" in BENCHMARK_REGISTRY
    assert "pt_exams_6s" in BENCHMARK_REGISTRY

    cv_full = load_cultura_viva(limit=None)
    pe_full = load_pt_exams(limit=None)
    assert len(cv_full) == 2463
    assert len(pe_full) == 1819
    # Confirmar o motivo histórico: primeiros 240 eram apenas audiovisual e apenas Portuguese
    assert set(x["domain"] for x in cv_full[:240]) == {"audiovisual"}
    assert set(x["subject"] for x in pe_full[:240]) == {"Portuguese"}

    cv_10d = load_cultura_viva_10d()
    pe_6s = load_pt_exams_6s()
    assert len(cv_10d) == 500
    assert len(pe_6s) == 300
    cv_counts = Counter(x["domain"] for x in cv_10d)
    pe_counts = Counter(x["subject"] for x in pe_6s)
    assert len(cv_counts) == 10 and all(v == 50 for v in cv_counts.values())
    assert len(pe_counts) == 6 and all(v == 50 for v in pe_counts.values())
    # Round-robin: os primeiros 10 itens de cultura_viva_10d cobrem os 10 domínios, os 6 de pt_exams_6s as 6 disciplinas
    assert len({x["domain"] for x in load_cultura_viva_10d(limit=10)}) == 10
    assert len({x["subject"] for x in load_pt_exams_6s(limit=6)}) == 6


def test_apache2_license_file_present():
    """Confirma que o texto oficial da Licença Apache-2.0 está na raiz do repositório."""
    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in lic
    assert "Version 2.0, January 2004" in lic
    assert "http://www.apache.org/licenses/" in lic


def test_end_to_end_tiny_model_dpo_opcd_and_ruler_cli(tmp_path):
    """Executa ponta-a-ponta em CPU com modelo minúsculo: DPO (--save-every), OPCD (multi-adapter) e Régua (soma/escala)."""
    model_dir = _create_tiny_causal_lm(tmp_path / "tiny_lm")

    # 1. Dataset DPO minúsculo -> corre `scripts/train_muse_dpo.py` real via CLI (2 adaptadores `5a` e `6a` + checkpoints!)
    dpo_rows = []
    for i in range(4):
        dpo_rows.append(
            {
                "task_id": f"dpo_{i}",
                "messages_prompt": [
                    {"role": "system", "content": "pt PT AO90"},
                    {"role": "user", "content": f"o pedido de reembolso {i % 3 + 1} ?"},
                ],
                "chosen": "não faças o bloqueio do cartão , verifica o contrato e a solução logo .",
                "rejected": "não fazes a bloqueio do cartão , verifique o contrato e o solução logo .",
                "reason": "test_grammar",
            }
        )
    dpo_path = tmp_path / "dpo.jsonl"
    dpo_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows) + "\n", encoding="utf-8")

    adp_5a = tmp_path / "adp_5a"
    adp_6a = tmp_path / "adp_6a"
    for seed, out_adp in ((11, adp_5a), (22, adp_6a)):
        res = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/train_muse_dpo.py"),
                "--model-id", str(model_dir),
                "--dataset", str(dpo_path),
                "--output-dir", str(out_adp),
                "--max-seq-len", "128",
                "--lora-r", "4",
                "--lora-alpha", "8",
                "--diff-bg-weight", "0.15",
                "--epochs", "1.0",
                "--grad-accum", "1",
                "--save-every", "2",
                "--disable-chosen-reward-stop",
                "--optimizer", "adamw",
                "--chunk-size", "16",
                "--seed", str(seed),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"train_muse_dpo.py falhou:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert (out_adp / "adapter_config.json").exists()
        assert (out_adp / "checkpoint-step-002" / "adapter_config.json").exists()
        ts = json.loads((out_adp / "train_summary.json").read_text(encoding="utf-8"))
        assert ts["steps_completed"] == 4
        assert len(ts["saved_checkpoints"]) >= 1

    # 2. Dataset OPCD minúsculo (`chat` revKL + fwdKL + `replay`) -> corre `scripts/train_muse_opcd.py` real via CLI!
    opcd_rows = [
        {
            "task_id": "opcd_chat_1",
            "kind": "chat",
            "subkind": "chat_student_revkl",
            "kl_mode": "reverse_kl",
            "has_detector_marks": True,
            "sft_alpha_override": 0.0,
            "student_messages": [{"role": "user", "content": "o pedido de bloqueio do cartão ?"}],
            "teacher_messages": [
                {"role": "system", "content": "breve pt PT AO90"},
                {"role": "user", "content": "o pedido de bloqueio do cartão ?"},
            ],
            "response_text": "verifica o contrato e a solução logo em Portugal .",
        },
        {
            "task_id": "opcd_chat_2",
            "kind": "chat",
            "subkind": "chat_teacher_fwdkl",
            "kl_mode": "forward_kl",
            "student_messages": [
                {"role": "user", "content": "como resolver o problema na casa ?"},
                {"role": "assistant", "content": "verifica a água ."},
                {"role": "user", "content": "e depois ?"},
            ],
            "teacher_messages": [
                {"role": "system", "content": "breve pt PT AO90"},
                {"role": "user", "content": "como resolver o problema na casa ?"},
                {"role": "assistant", "content": "verifica a água ."},
                {"role": "user", "content": "e depois ?"},
            ],
            "response_text": "não faças o erro , confirma a morada e o prazo .",
        },
        {
            "task_id": "opcd_replay_1",
            "kind": "replay",
            "subkind": "replay_math",
            "kl_mode": "reverse_kl",
            "student_messages": [{"role": "user", "content": "1 + 2 ?"}],
            "teacher_messages": [{"role": "user", "content": "1 + 2 ?"}],
            "response_text": "a resposta é 3 .",
        },
        {
            "task_id": "opcd_chat_3",
            "kind": "chat",
            "subkind": "chat_teacher_fwdkl",
            "kl_mode": "forward_kl",
            "student_messages": [{"role": "user", "content": "precisas de ajuda ?"}],
            "teacher_messages": [
                {"role": "system", "content": "breve pt PT AO90"},
                {"role": "user", "content": "precisas de ajuda ?"},
            ],
            "response_text": "podes confirmar o reembolso no banco logo .",
        },
    ]
    opcd_path = tmp_path / "opcd.jsonl"
    opcd_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in opcd_rows) + "\n", encoding="utf-8")
    adp_opcd = tmp_path / "adp_opcd"
    res_opcd = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/train_muse_opcd.py"),
            "--model-id", str(model_dir),
            "--dataset", str(opcd_path),
            "--output-dir", str(adp_opcd),
            "--teacher-adapter", str(adp_6a),
            "--student-init-adapter", str(adp_6a),
            "--teacher-system-prompt", "breve pt PT AO90",
            "--kl-mode", "reverse_kl",
            "--max-seq-len", "128",
            "--epochs", "1.0",
            "--grad-accum", "1",
            "--save-every", "2",
            "--optimizer", "adamw",
            "--chunk-size", "16",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_opcd.returncode == 0, f"train_muse_opcd.py falhou:\nSTDOUT:\n{res_opcd.stdout}\nSTDERR:\n{res_opcd.stderr}"
    assert (adp_opcd / "adapter_config.json").exists()
    assert (adp_opcd / "checkpoint-step-002" / "adapter_config.json").exists()
    ts_opcd = json.loads((adp_opcd / "train_summary.json").read_text(encoding="utf-8"))
    assert ts_opcd["num_chat"] == 3 and ts_opcd["num_replay"] == 1
    assert ts_opcd["num_reverse_kl"] == 2 and ts_opcd["num_forward_kl"] == 2
    assert ts_opcd["num_sft_alpha_zero"] == 1
    assert ts_opcd["num_chat_multiturn"] == 1
    assert ts_opcd["dropped"] == 0 and ts_opcd["dropped_by_num_turns"] == {}
    assert ts_opcd["steps_completed"] == 4

    # Trava --max-drop-pct: 1 linha vazia em 4 (25% > 10%) tem de abortar antes do 1.º passo!
    opcd_bad_drop = tmp_path / "opcd_drop.jsonl"
    opcd_bad_drop.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in opcd_rows[:3] + [{"task_id": "empty_1", "kind": "chat", "student_messages": [{"role": "user", "content": "olá"}], "teacher_messages": [{"role": "user", "content": "olá"}], "response_text": ""}]) + "\n",
        encoding="utf-8",
    )
    res_drop = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/train_muse_opcd.py"),
            "--model-id", str(model_dir),
            "--dataset", str(opcd_bad_drop),
            "--output-dir", str(tmp_path / "adp_opcd_drop"),
            "--max-seq-len", "128",
            "--max-drop-pct", "10.0",
            "--optimizer", "adamw",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_drop.returncode != 0 and "ABORTADO" in (res_drop.stderr + res_drop.stdout)

    # 3. Régua minúscula (`with_sp` + `no_sp`, origem AMALIA + Base, `combination_type="cat"`, KV cache + trava 5 CU)
    ruler_rows = [
        {
            "id": "r_1",
            "category": "grammar",
            "subcategory": "gender",
            "origin_audit": "v02_c60_p1",
            "origin_model": "Muse-Glimmer-1.5-30B-Base",
            "messages_prefix": [
                {"role": "system", "content": "pt PT AO90"},
                {"role": "user", "content": "o pedido ?"},
            ],
            "context_prefix": "verifica ",
            "correct_continuation": "o bloqueio do cartão .",
            "wrong_continuation": "a bloqueio do cartão .",
        },
        {
            "id": "r_2",
            "category": "pt_br",
            "subcategory": "lexical",
            "origin_audit": "v01_p3b3",
            "origin_model": "AMALIA-9B-0626-DPO",
            "messages_prefix": [
                {"role": "system", "content": "pt PT AO90"},
                {"role": "user", "content": "o pequeno almoço ?"},
            ],
            "context_prefix": "usa o ",
            "correct_continuation": "telemóvel no comboio .",
            "wrong_continuation": "erro no comboio .",
        },
    ]
    ruler_path = tmp_path / "ruler.jsonl"
    ruler_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ruler_rows) + "\n", encoding="utf-8")
    out_ruler = tmp_path / "ruler_scores.json"
    res_r = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/score_minimal_pairs_ruler.py"),
            "--model-id", str(model_dir),
            "--ruler", str(ruler_path),
            "--origins", "unbiased",
            "--include-no-sys",
            "--injected-pairs", str(dpo_path),
            "--spec", "base",
            "--spec", f"5a={adp_5a}:1.0",
            "--spec", f"6a={adp_6a}:1.0",
            "--spec", f"sum_1_1={adp_5a}:1.0+{adp_6a}:1.0",
            "--spec", f"sum_07_07={adp_5a}:0.7+{adp_6a}:0.7",
            "--spec", f"opcd={adp_opcd}:1.0",
            "--max-seq-len", "128",
            "--chunk-size", "16",
            "--probe-items", "2",
            "--max-projected-cu", "5.0",
            "--bootstrap-samples", "200",
            "--out-json", str(out_ruler),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_r.returncode == 0, f"score_minimal_pairs_ruler.py falhou:\nSTDOUT:\n{res_r.stdout}\nSTDERR:\n{res_r.stderr}"
    scored = json.loads(out_ruler.read_text(encoding="utf-8"))
    for key in ("base", "5a", "6a", "sum_1_1", "sum_07_07", "opcd"):
        assert key in scored["specs_summary"]
        assert scored["specs_summary"][key]["overall"]["n"] == 4  # 2 itens × (with_sp + no_sp)
        assert set(scored["specs_summary"][key]["by_prompt_mode"].keys()) == {"with_sp", "no_sp"}
        assert scored["specs_summary"][key]["shared_prefix_kv_used"] is True
        kv_chk = scored["specs_summary"][key]["kv_margin_check"]
        assert kv_chk["passed"] is True and kv_chk["mean_abs_margin_diff_nats"] <= 0.2
    assert "5a_vs_base_amalia_pt_br" in scored["validation_check_amalia_only"]
    assert "sum_1_1_vs_5a" in scored["paired_unbiased_bootstrap"]
    assert "sum_07_07" in scored["candidate_selection_unbiased"]
    assert scored["injected_pairs_base_check"]["overall"]["n"] == 4
    assert scored["is_partial"] is False
    assert scored["completed_specs"] == ["base", "5a", "6a", "sum_1_1", "sum_07_07", "opcd"]

    # Testar retomada (`--resume`) a partir de um JSON parcial (só `base` gravado)
    partial_path = tmp_path / "ruler_partial.json"
    partial_payload = {
        **scored,
        "is_partial": True,
        "completed_specs": ["base"],
        "specs_summary": {"base": scored["specs_summary"]["base"]},
        "per_item": {"base": scored["per_item"]["base"]},
    }
    partial_path.write_text(json.dumps(partial_payload, ensure_ascii=False), encoding="utf-8")
    res_resume = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/score_minimal_pairs_ruler.py"),
            "--model-id", str(model_dir),
            "--ruler", str(ruler_path),
            "--origins", "unbiased",
            "--include-no-sys",
            "--spec", "base",
            "--spec", f"5a={adp_5a}:1.0",
            "--max-seq-len", "128",
            "--chunk-size", "16",
            "--probe-items", "0",
            "--max-projected-cu", "0",
            "--bootstrap-samples", "200",
            "--resume",
            "--out-json", str(partial_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_resume.returncode == 0, f"score_minimal_pairs_ruler --resume falhou:\n{res_resume.stdout}\n{res_resume.stderr}"
    assert "[RESUME SKIP]" in res_resume.stdout
    resumed_data = json.loads(partial_path.read_text(encoding="utf-8"))
    assert resumed_data["is_partial"] is False
    assert resumed_data["completed_specs"] == ["base", "5a"]

    # Verificar que a trava de custo aborta (exit 2) quando projeção > max-projected-cu
    res_abort = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/score_minimal_pairs_ruler.py"),
            "--model-id", str(model_dir),
            "--ruler", str(ruler_path),
            "--origins", "unbiased",
            "--spec", "base",
            "--probe-items", "2",
            "--max-projected-cu", "1e-9",
            "--out-json", str(tmp_path / "ruler_abort.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_abort.returncode == 2
    assert json.loads((tmp_path / "ruler_abort.json").read_text(encoding="utf-8"))["aborted_budget_exceeded"] is True


def test_eval_qwen4_vllm_end_to_end_eval100_seed_temp_and_limits(tmp_path):
    """Testa `eval_qwen4_vllm.py` ponta-a-ponta contra um servidor OpenAI HTTP local (2048/4096, seed, temp, eval100)."""
    seen_payloads: list[dict[str, Any]] = []

    class _MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_payloads.append(body)
            resp = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "model": body.get("model", "dummy"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Claro, podes tratar disso diretamente nas Finanças em Portugal.",
                            "reasoning_content": "Pedido simples.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    eval100_mini = tmp_path / "mini_eval100.jsonl"
    eval100_mini.write_text(
        "\n".join(
            [
                json.dumps({"id": "c100_001", "domain": "financas", "register": "tu", "use_system_prompt": True, "user_turns": ["Como peço senha das Finanças?", "E quanto tempo demora?"]}),
                json.dumps({"id": "c100_002", "domain": "saude", "register": "formal", "use_system_prompt": False, "user_turns": ["Como marco consulta no centro de saúde?", "Posso fazê-lo online?"]}),
            ]
        ) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "eval_out"
    with socketserver.TCPServer(("127.0.0.1", 0), _MockHandler) as httpd:
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/eval_qwen4_vllm.py"),
                    "--base-url", f"http://127.0.0.1:{port}/v1",
                    "--api-key", "EMPTY",
                    "--model", "dummy-muse",
                    "--model-family", "muse_glimmer",
                    "--eval100-path", str(eval100_mini),
                    "--benchmarks", "camoes_eval_100",
                    "--use-brief-system-prompt",
                    "--seed", "42",
                    "--concurrency", "2",
                    "--out-dir", str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        finally:
            httpd.shutdown()

    assert res.returncode == 0, f"eval_qwen4_vllm.py falhou:\n{res.stdout}\n{res.stderr}"
    sb = json.loads((out_dir / "scoreboard.json").read_text(encoding="utf-8"))
    assert sb["seed"] == 42
    assert sb["p3b3_max_tokens"] == 2048
    assert sb["math_max_tokens"] == 4096
    b = sb["benchmarks"]["camoes_eval_100"]
    assert b["temperature"] == 0.0
    assert b["seed"] == 42
    assert b["max_tokens"] == 2048
    assert b["metrics"]["with_sys_count"] == 1
    assert b["metrics"]["no_sys_count"] == 1
    # Confirmar que a API recebeu seed=42, max_tokens=2048 e respeitou system prompt 1 sim / 1 não
    assert all(p.get("seed") == 42 and p.get("max_tokens") == 2048 for p in seen_payloads)
    first_roles = [p["messages"][0]["role"] for p in seen_payloads]
    assert "system" in first_roles and "user" in first_roles

    # Testar também os novos estratificados `cultura_viva_10d` e `pt_exams_6s` ponta-a-ponta via HTTP mock
    out_dir_strat = tmp_path / "eval_strat"
    with socketserver.TCPServer(("127.0.0.1", 0), _MockHandler) as httpd2:
        port2 = httpd2.server_address[1]
        th2 = threading.Thread(target=httpd2.serve_forever, daemon=True)
        th2.start()
        try:
            res2 = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/eval_qwen4_vllm.py"),
                    "--base-url", f"http://127.0.0.1:{port2}/v1",
                    "--api-key", "EMPTY",
                    "--model", "dummy-muse",
                    "--model-family", "muse_glimmer",
                    "--benchmarks", "cultura_viva_10d,pt_exams_6s",
                    "--limit", "2",
                    "--mcq-max-tokens", "1536",
                    "--seed", "42",
                    "--concurrency", "2",
                    "--out-dir", str(out_dir_strat),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        finally:
            httpd2.shutdown()
    assert res2.returncode == 0, f"eval_qwen4_vllm.py estratificados falhou:\n{res2.stdout}\n{res2.stderr}"
    sb2 = json.loads((out_dir_strat / "scoreboard.json").read_text(encoding="utf-8"))
    assert sb2["benchmarks"]["cultura_viva_10d"]["num_items"] == 2
    assert sb2["benchmarks"]["pt_exams_6s"]["num_items"] == 2
    assert len(sb2["benchmarks"]["cultura_viva_10d"]["metrics"]["per_domain_pct"]) == 2
    assert len(sb2["benchmarks"]["pt_exams_6s"]["metrics"]["per_subject_pct"]) == 2


def test_peft_cat_exact_lora_sum_matches_w1_d1_plus_w2_d2():
    """Teste bloqueante #1: garante erro ~0 com `combination_type='cat'` face a `w1·Δ5A + w2·Δ6A`."""
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(7)

    class _LinMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = torch.nn.Linear(16, 16, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.q_proj(x)

    pm = get_peft_model(_LinMod(), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], bias="none"), adapter_name="a5")
    pm.add_adapter("a6", LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], bias="none"))
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_" in n:
                p.normal_(0.0, 0.5)

    x = torch.randn(4, 16)
    with pm.disable_adapter():
        y0 = pm(x).clone()
    pm.set_adapter("a5")
    d5 = pm(x) - y0
    pm.set_adapter("a6")
    d6 = pm(x) - y0

    for name, weights in (("cat_1_1", [1.0, 1.0]), ("cat_07_07", [0.7, 0.7])):
        pm.add_weighted_adapter(["a5", "a6"], weights=weights, adapter_name=name, combination_type="cat")
        pm.set_adapter(name)
        dc = pm(x) - y0
        expected = weights[0] * d5 + weights[1] * d6
        rel_err = float((dc - expected).norm().item() / max(1e-9, expected.norm().item()))
        assert rel_err < 1e-5, f"Erro relativo excessivo em {name}: {rel_err}"
        pm.delete_adapter(name)


def test_opcd_fails_loudly_without_kind_and_rollout_generator_end_to_end(tmp_path):
    """Testes bloqueantes #2, #3, #4, #5: `train_muse_opcd` exige `kind` e gerador OPCD filtra/combina ponta-a-ponta."""
    from train_muse_opcd import render_opcd_example

    model_dir = _create_tiny_causal_lm(tmp_path / "tiny_tok")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    with pytest.raises(ValueError, match="kind"):
        render_opcd_example(
            tok,
            {
                "task_id": "bad_no_kind",
                "student_messages": [{"role": "user", "content": "o pedido ?"}],
                "teacher_messages": [{"role": "user", "content": "o pedido ?"}],
                "response_text": "verifica o contrato logo .",
            },
        )

    # Servidor HTTP mock que devolve respostas limpas, 1 corte `finish_reason=length` e 1 pt-BR `celular`
    call_counter = {"n": 0}

    class _RolloutMock(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            call_counter["n"] += 1
            last_u = body["messages"][-1]["content"]
            has_tools = bool(body.get("tools"))
            if "FORCE_TRUNC" in last_u:
                msg = {"role": "assistant", "content": "Texto cortado a meio sem terminar"}
                fr = "length"
            elif "FORCE_PTBR" in last_u:
                msg = {"role": "assistant", "content": "Você precisa usar o celular para abrir o aplicativo agora mesmo."}
                fr = "stop"
            elif has_tools and body["messages"][-1]["role"] == "user":
                msg = {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Chamar ferramenta.",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "ver_clima", "arguments": '{"cidade":"Lisboa"}'}}
                    ],
                }
                fr = "tool_calls"
            else:
                is_brief = body["messages"][0].get("role") == "system" and "30% a 40% mais curtas" in body["messages"][0]["content"]
                text = (
                    "Podes resolver isso no portal em dois minutos com o cartão."
                    if is_brief
                    else "Para resolveres essa situação com calma em Portugal, convém primeiro reunires os documentos todos, confirmares o contrato e só depois submeteres o pedido completo no portal."
                )
                msg = {"role": "assistant", "content": text, "reasoning_content": "Resposta direta em pt-PT."}
                fr = "stop"
            raw = json.dumps(
                {
                    "id": "cmpl",
                    "object": "chat.completion",
                    "model": body.get("model", "m"),
                    "choices": [{"index": 0, "message": msg, "finish_reason": fr}],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    prompts_path = tmp_path / "opcd_prompts.jsonl"
    brief_path = tmp_path / "brief_prompts.jsonl"
    brief_path.write_text(
        json.dumps({"id": "b1", "domain": "casa", "user_turns": ["Como limpo o filtro?", "E com que frequência?"]}) + "\n",
        encoding="utf-8",
    )
    prompts_rows = [
        {"task_id": "c1", "kind": "chat", "subkind": "chat_student_revkl", "kl_mode": "reverse_kl", "rollout_source": "student_6a_nosys", "user_turns": ["Como marco consulta?", "E online?"], "source": "s1", "license": "apache-2.0"},
        {"task_id": "c2", "kind": "chat", "subkind": "chat_teacher_fwdkl", "kl_mode": "forward_kl", "rollout_source": "teacher_6a_brief", "user_turns": ["Como poupo luz?", "E no inverno?"], "source": "s2", "license": "apache-2.0"},
        {"task_id": "c3_trunc", "kind": "chat", "subkind": "chat_student_revkl", "kl_mode": "reverse_kl", "rollout_source": "student_6a_nosys", "user_turns": ["FORCE_TRUNC pergunta"], "source": "s1", "license": "apache-2.0"},
        {"task_id": "c4_ptbr_fwd", "kind": "chat", "subkind": "chat_teacher_fwdkl", "kl_mode": "forward_kl", "rollout_source": "teacher_6a_brief", "user_turns": ["FORCE_PTBR pergunta"], "source": "s2", "license": "apache-2.0"},
        {"task_id": "c5_ptbr_rev", "kind": "chat", "subkind": "chat_student_revkl", "kl_mode": "reverse_kl", "rollout_source": "student_6a_nosys", "user_turns": ["FORCE_PTBR aluno", "E agora?"], "source": "s3", "license": "apache-2.0"},
        {"task_id": "m1", "kind": "replay", "subkind": "replay_math", "kl_mode": "reverse_kl", "rollout_source": "base", "prompt_messages": [{"role": "system", "content": "pt-PT"}, {"role": "user", "content": "Quanto é 2+2?"}], "source": "open-r1", "license": "apache-2.0"},
        {"task_id": "t1", "kind": "replay", "subkind": "replay_tool", "kl_mode": "reverse_kl", "rollout_source": "base", "tools": [{"type": "function", "function": {"name": "ver_clima", "parameters": {"type": "object", "properties": {"cidade": {"type": "string"}}}}}], "prompt_messages": [{"role": "system", "content": "pt-PT"}, {"role": "user", "content": "Tempo em Lisboa?"}], "source": "camoes", "license": "apache-2.0"},
    ]
    prompts_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in prompts_rows) + "\n", encoding="utf-8")

    with socketserver.TCPServer(("127.0.0.1", 0), _RolloutMock) as srv:
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{port}/v1"
            for cmd in (
                [sys.executable, str(ROOT / "scripts/generate_cycle3_opcd_rollouts.py"), "--mode", "brief_teacher_40", "--prompts", str(brief_path), "--base-url", url, "--output", str(tmp_path / "bt/pairs.jsonl"), "--concurrency", "2"],
                [sys.executable, str(ROOT / "scripts/generate_cycle3_opcd_rollouts.py"), "--mode", "chat_6a", "--prompts", str(prompts_path), "--base-url", url, "--output", str(tmp_path / "chat.jsonl"), "--concurrency", "2"],
                [sys.executable, str(ROOT / "scripts/generate_cycle3_opcd_rollouts.py"), "--mode", "replay_base", "--prompts", str(prompts_path), "--base-url", url, "--output", str(tmp_path / "replay.jsonl"), "--concurrency", "2"],
            ):
                r = subprocess.run(cmd, capture_output=True, text=True, check=False)
                assert r.returncode == 0, f"Falhou {cmd}:\n{r.stdout}\n{r.stderr}"
        finally:
            srv.shutdown()

    # `combine` deve FALHAR por omissão quando chat < 350!
    r_fail_min = subprocess.run(
        [sys.executable, str(ROOT / "scripts/generate_cycle3_opcd_rollouts.py"), "--mode", "combine", "--chat-rollouts", str(tmp_path / "chat.jsonl"), "--replay-rollouts", str(tmp_path / "replay.jsonl"), "--output", str(tmp_path / "combined_fail.jsonl")],
        capture_output=True, text=True, check=False,
    )
    assert r_fail_min.returncode != 0
    assert "350" in (r_fail_min.stderr + r_fail_min.stdout)

    # Com --min-chat 1 passa e valida `reverse_kl` marcado mantido com `sft_alpha_override=0.0`!
    r_ok = subprocess.run(
        [sys.executable, str(ROOT / "scripts/generate_cycle3_opcd_rollouts.py"), "--mode", "combine", "--min-chat", "1", "--chat-rollouts", str(tmp_path / "chat.jsonl"), "--replay-rollouts", str(tmp_path / "replay.jsonl"), "--output", str(tmp_path / "combined.jsonl")],
        capture_output=True, text=True, check=False,
    )
    assert r_ok.returncode == 0, f"combine falhou:\n{r_ok.stdout}\n{r_ok.stderr}"

    bt_sum = json.loads((tmp_path / "bt/brief_teacher_summary.json").read_text(encoding="utf-8"))
    assert bt_sum["length_criterion_ge_25pct_passed"] is True
    assert (tmp_path / "bt/blind_package/RUBRICA_CEGA.md").exists()
    chat_sum = json.loads((tmp_path / "chat_summary.json").read_text(encoding="utf-8"))
    assert chat_sum["kept_total"] == 3  # c1 + c2 + c5_ptbr_rev (mantido!)
    assert chat_sum["kept_reverse_kl_with_marks_sft0"] == 1
    assert chat_sum["discarded_total"] == 2  # c3_trunc + c4_ptbr_fwd descartados!
    assert chat_sum["kept_multiturn_pct"] == 100.0
    chat_lines = [json.loads(l) for l in (tmp_path / "chat.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    c5 = next(r for r in chat_lines if r["task_id"] == "c5_ptbr_rev")
    assert c5["has_detector_marks"] is True and c5["sft_alpha_override"] == 0.0
    comb_man = json.loads((tmp_path / "combined_manifest.json").read_text(encoding="utf-8"))
    assert comb_man["total_examples"] == 5
    assert comb_man["by_kind"] == {"chat": 3, "replay": 2}
    assert comb_man["by_kl_mode"] == {"reverse_kl": 4, "forward_kl": 1}
    assert comb_man["sft_alpha_zero_count"] == 1


def test_real_muse_tokenizer_all_rows_and_stage1_driver_dry_run():
    """Testes obrigatórios #11 e #12: tokenizer REAL do Muse em 100% das linhas + driver Etapa 1 `--dry-run`."""
    r11 = subprocess.run(
        [sys.executable, str(ROOT / "scripts/verify_muse_real_tokenizer.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r11.returncode == 0, f"verify_muse_real_tokenizer.py falhou:\n{r11.stdout}\n{r11.stderr}"
    assert "[SUCESSO TOTAL]" in r11.stdout

    r12 = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_phase5_cycle3_stage1_driver.py"), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r12.returncode == 0, f"Driver dry-run falhou:\n{r12.stdout}\n{r12.stderr}"
    plan = json.loads(r12.stdout)
    assert plan["max_cu"] == 35.0
    assert plan["total_est_cu"] <= 35.0
    assert plan["missing_local_files"] == []


def test_validate_tool_prompt_sequence_and_merge_weights_math(tmp_path):
    """Confirma rejeição de `user -> tool` (#4) e soma ponderada exata `--weights` em `merge_muse_lora_for_vllm.py` (#1)."""
    from build_cycle3_opcd_prompts import validate_tool_prompt_sequence
    from merge_muse_lora_for_vllm import merge_muse_adapters_to_dir
    from safetensors.torch import load_file, save_file

    assert validate_tool_prompt_sequence([{"role": "user", "content": "olá"}, {"role": "tool", "content": "{}"}]) is False
    assert (
        validate_tool_prompt_sequence(
            [
                {"role": "user", "content": "olá"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": {}}}]},
                {"role": "tool", "content": "{}"},
            ]
        )
        is True
    )

    # Validar `--weights [0.7, 0.7]` num snapshot sintético safetensors
    snap = tmp_path / "snap"
    snap.mkdir()
    w0 = torch.zeros((4, 4), dtype=torch.bfloat16)
    save_file({"model.layers.0.q_proj.weight": w0}, str(snap / "model-00001-of-00001.safetensors"))
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.layers.0.q_proj.weight": "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )

    adp1 = tmp_path / "adp1"
    adp2 = tmp_path / "adp2"
    adp1.mkdir()
    adp2.mkdir()
    a1 = torch.ones((2, 4), dtype=torch.float32)
    b1 = torch.full((4, 2), 2.0, dtype=torch.float32)
    a2 = torch.full((2, 4), 3.0, dtype=torch.float32)
    b2 = torch.ones((4, 2), dtype=torch.float32)
    for adir, la, lb in ((adp1, a1, b1), (adp2, a2, b2)):
        (adir / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8")
        save_file(
            {
                "base_model.model.model.layers.0.q_proj.lora_A.weight": la,
                "base_model.model.model.layers.0.q_proj.lora_B.weight": lb,
            },
            str(adir / "adapter_model.safetensors"),
        )

    out_merged = tmp_path / "merged"
    rep = merge_muse_adapters_to_dir(str(snap), [adp1, adp2], out_merged, weights=[0.7, 0.7], local_files_only=True)
    assert rep["weights"] == [0.7, 0.7]
    loaded = load_file(str(out_merged / "model-00001-of-00001.safetensors"))["model.layers.0.q_proj.weight"].float()
    expected = (0.7 * 2.0) * (b1 @ a1) + (0.7 * 2.0) * (b2 @ a2)
    assert torch.allclose(loaded, expected.to(torch.bfloat16).float(), atol=1e-2)


def test_stage1_driver_mock_colab_zero_syntax_errors_and_resilience(tmp_path, monkeypatch):
    """Simulador oficial do driver (2.ª revisão, Pontos 1–7): valida `ast.parse` a 0 erros, régua não-fatal, ledger e resume."""
    import ast
    import run_phase5_cycle3_stage1_driver as drv

    syntax_errors: list[str] = []
    exec_log: list[str] = []
    deleted_remote_dirs: list[str] = []
    dl_excludes: list[tuple[str, list[str] | None]] = []
    deleted_runtime = {"n": 0}
    fail_ruler_rc = {"step2": 0, "step4b": 0, "step5b": 0}

    class _MockRT(drv.Stage1ColabClient):
        def exec(self, code: str, *, timeout: int = 90, retries: int = 20) -> dict[str, Any]:
            del timeout, retries
            exec_log.append(code)
            try:
                ast.parse(code)
            except SyntaxError as exc:
                syntax_errors.append(f"SYNTAX {exc.msg} line {exc.lineno}: {(exc.text or '')[:160]!r}")
            if "PID=" in code:
                return {"stdout": "PID=123"}
            if "DONE=" in code:
                if "c3_step2_ruler.log" in code and fail_ruler_rc["step2"]:
                    return {"stdout": f"DONE=True RC={fail_ruler_rc['step2']}\n---TAIL---\n"}
                if "c3_step4_replay.log" in code and fail_ruler_rc["step4b"]:
                    return {"stdout": f"DONE=True RC={fail_ruler_rc['step4b']}\n---TAIL---\n"}
                if "c3_step5_ruler_ckpts.log" in code and fail_ruler_rc["step5b"]:
                    return {"stdout": f"DONE=True RC={fail_ruler_rc['step5b']}\n---TAIL---\n"}
                return {"stdout": "DONE=True RC=0\n---TAIL---\nok"}
            if "READY" in code:
                return {"stdout": "READY"}
            if "VRAM_USED_MB=" in code:
                return {"stdout": "VRAM_USED_MB=120"}
            if "glob" in code:
                return {
                    "stdout": json.dumps(
                        [
                            ["checkpoint_step_020", "outputs/muse_c3_opcd_pilot/checkpoint-step-020"],
                            ["final", "outputs/muse_c3_opcd_pilot"],
                        ]
                    )
                }
            return {"stdout": ""}

        def rm_remote_dir(self, remote_dir: str) -> None:
            deleted_remote_dirs.append(remote_dir)

        def download_file(self, remote_path: str, local_path: Path, *, timeout: int = 300) -> int:
            del timeout
            local_path.parent.mkdir(parents=True, exist_ok=True)
            if "ruler_step2" in remote_path:
                local_path.write_text(json.dumps({"candidate_selection_unbiased": {}}), encoding="utf-8")
            elif "ruler_opcd" in remote_path:
                local_path.write_text(
                    json.dumps({"specs_summary": {"final": {"overall": {"mean_margin_nats": 1.2}}}}),
                    encoding="utf-8",
                )
            else:
                local_path.write_text("{}", encoding="utf-8")
            return 10

        def download_dir(self, remote_dir: str, local_dir: Path, *, exclude_globs: list[str] | None = None) -> None:
            dl_excludes.append((remote_dir, exclude_globs))
            local_dir.mkdir(parents=True, exist_ok=True)
            if "brief_teacher_40" in remote_dir:
                (local_dir / "brief_teacher_summary.json").write_text(
                    json.dumps({"length_criterion_ge_25pct_passed": True, "median_word_reduction_pct": 33.0}),
                    encoding="utf-8",
                )
                (local_dir.parent / "BRIEF_TEACHER_VERDICT.json").write_text('{"passed": true}', encoding="utf-8")
            elif "eval_" in remote_dir:
                (local_dir / "scoreboard.json").write_text("{}", encoding="utf-8")
            elif "opcd_rollouts" in remote_dir:
                (local_dir / "chat_6a_rollouts.jsonl").write_text("{}\n", encoding="utf-8")
                (local_dir / "opcd_train_480.jsonl").write_text("{}\n", encoding="utf-8")
            elif "muse_c3_opcd_pilot" in remote_dir:
                (local_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

        def upload_dir(self, local_dir: Path, remote_dir: str) -> None:
            del local_dir, remote_dir

        def upload_file(self, local_path: Path, remote_path: str, chunk_bytes: int = 0) -> None:
            del local_path, remote_path, chunk_bytes

        def delete(self) -> None:
            deleted_runtime["n"] += 1

    monkeypatch.setattr(
        drv.Stage1ColabClient,
        "allocate_gpu_ge75gb",
        classmethod(
            lambda cls, **k: _MockRT(
                "r-mock",
                "s-mock",
                project=k["project"],
                out_dir=k["out_dir"],
                remaining_budget_s_fn=k.get("remaining_budget_s_fn"),
            )
        ),
    )
    monkeypatch.setattr(drv.time, "sleep", lambda _s: None)

    # 1) Corrida completa normal -> 0 SyntaxErrors, apaga merged_*, exclui checkpoint-step-*, grava cu_ledger.json
    out1 = tmp_path / "run1"
    best1 = tmp_path / "best1"
    monkeypatch.setattr(sys, "argv", ["drv", "--out-dir", str(out1), "--opcd-best-dir", str(best1)])
    assert drv.main() == 0
    assert syntax_errors == [], f"Erros de sintaxe nos códigos remotos: {syntax_errors}"
    assert deleted_runtime["n"] == 1
    assert "/content/merged_6a" in deleted_remote_dirs
    assert "/content/merged_opcd" in deleted_remote_dirs
    assert "/content/merged_5a" in deleted_remote_dirs
    assert any("VLLM::EngineCore" in c and "2048" in c for c in exec_log)
    assert any("df" in c and "/content" in c for c in exec_log)
    assert any("muse_c3_opcd_pilot" in r and ex == ["checkpoint-step-*"] for r, ex in dl_excludes)
    done1 = json.loads((out1 / "STAGE1_DONE.json").read_text(encoding="utf-8"))
    assert "step5_opcd" in done1["steps_completed"] and "step6_eval_opcd" in done1["steps_completed"]
    assert (out1 / "cu_ledger.json").exists()

    # 2) Corrida com régua a devolver exit 2 nos Passos 2 e 5b -> NÃO-FATAL, completa passos 3–6 usando `final`!
    fail_ruler_rc["step2"] = 2
    fail_ruler_rc["step5b"] = 2
    out2 = tmp_path / "run2_nonfatal"
    best2 = tmp_path / "best2"
    monkeypatch.setattr(sys, "argv", ["drv", "--out-dir", str(out2), "--opcd-best-dir", str(best2)])
    assert drv.main() == 0
    assert syntax_errors == []
    done2 = json.loads((out2 / "STAGE1_DONE.json").read_text(encoding="utf-8"))
    assert done2["step2_ruler_status"] == "nonfatal_rc_2"
    assert done2["step5b_ruler_status"] == "fallback_final_rc_2"
    assert done2["best_opcd_ckpt"] == "final"
    assert "step6_eval_opcd" in done2["steps_completed"]

    # 3) Step 4b `combine` falhado (não-fatal): descarrega opcd_rollouts, salta 5/6 e corre Passo 7!
    fail_ruler_rc["step2"] = 0
    fail_ruler_rc["step4b"] = 1
    fail_ruler_rc["step5b"] = 0
    out3 = tmp_path / "run3_step4b_nonfatal"
    best3 = tmp_path / "best3"
    monkeypatch.setattr(sys, "argv", ["drv", "--out-dir", str(out3), "--opcd-best-dir", str(best3)])
    assert drv.main() == 0
    assert syntax_errors == []
    done3 = json.loads((out3 / "STAGE1_DONE.json").read_text(encoding="utf-8"))
    assert done3["step4b_combine_status"] == "nonfatal_rc_1"
    assert "step5_opcd" not in done3["steps_completed"]
    assert "step6_eval_opcd" not in done3["steps_completed"]
    assert "step7_amalia_strat_mcq" in done3["steps_completed"]
    assert (out3 / "opcd_rollouts").is_dir()

    # 4) `--resume` sobre `out1` salta passos já no Mac; e ledger esgotado bloqueia alocação de GPU!
    fail_ruler_rc["step2"] = 0
    fail_ruler_rc["step4b"] = 0
    fail_ruler_rc["step5b"] = 0
    monkeypatch.setattr(sys, "argv", ["drv", "--out-dir", str(out1), "--opcd-best-dir", str(best1), "--resume"])
    assert drv.main() == 0
    assert syntax_errors == []

    (out1 / "cu_ledger.json").write_text(json.dumps({"cumulative_cu": 35.5, "sessions": []}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["drv", "--out-dir", str(out1), "--opcd-best-dir", str(best1), "--max-cu", "35.0"])
    with pytest.raises(drv.BudgetExhaustedError):
        drv.main()


def test_serialize_tool_call_arguments_does_not_mutate_original():
    """Garante que `serialize_tool_call_arguments` converte `dict -> str` sem alterar as mensagens originais."""
    from eval_qwen4_vllm import Qwen4OpenAIClient, serialize_tool_call_arguments

    orig_args = {"cidade": "Lisboa", "dias": 3}
    messages = [
        {"role": "system", "content": "pt-PT"},
        {"role": "user", "content": "Como está o tempo?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "ver_clima", "arguments": orig_args}},
                {"id": "c2", "type": "function", "function": {"name": "ja_str", "arguments": '{"ok": true}'}},
                {"id": "c3", "type": "function", "function": {"name": "vazio", "arguments": None}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "ver_clima", "content": '{"sol": true}'},
    ]

    conv = serialize_tool_call_arguments(messages)
    # Mensagem original intacta (mantém `dict` exigido pelo chat template!)
    assert isinstance(messages[2]["tool_calls"][0]["function"]["arguments"], dict)
    assert messages[2]["tool_calls"][0]["function"]["arguments"] is orig_args
    assert messages[2]["tool_calls"][2]["function"]["arguments"] is None

    # Cópia serializada em string JSON válida para a API OpenAI/vLLM
    tc0 = conv[2]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(tc0, str) and json.loads(tc0) == {"cidade": "Lisboa", "dias": 3}
    assert conv[2]["tool_calls"][1]["function"]["arguments"] == '{"ok": true}'
    assert conv[2]["tool_calls"][2]["function"]["arguments"] == "{}"

    # Confirmar via HTTP mock estrito que recusa HTTP 400 se qualquer `arguments` não for `str`
    class _StrictToolServer(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            for m in body.get("messages", []):
                for tc in m.get("tool_calls") or []:
                    if not isinstance((tc.get("function") or {}).get("arguments"), str):
                        self.send_response(400)
                        self.end_headers()
                        self.wfile.write(b'{"error":"arguments must be string"}')
                        return
            raw = json.dumps(
                {
                    "id": "cmpl",
                    "object": "chat.completion",
                    "model": "m",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Está sol em Lisboa."}, "finish_reason": "stop"}],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    with socketserver.TCPServer(("127.0.0.1", 0), _StrictToolServer) as srv:
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            client = Qwen4OpenAIClient(
                model="dummy",
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key="EMPTY",
                model_family="generic",
                max_retries=1,
            )
            resp = client.chat(messages, max_tokens=64)
            assert "sol" in resp.content.lower()
            # Original continua intocado após o pedido
            assert isinstance(messages[2]["tool_calls"][0]["function"]["arguments"], dict)
        finally:
            srv.shutdown()


def test_opcd_rollout_single_request_failure_does_not_abort_others(tmp_path):
    """Garante que a falha de 1 pedido (HTTP 500/400) vira descarte `request_error:*` sem derrubar os restantes."""

    class _FlakyServer(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            blob = " ".join(str(m.get("content", "")) for m in body.get("messages", []))
            if "FORCE_BAD_REQ" in blob:
                raw = b'{"error": {"message": "bad request simulated"}}'
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            raw = json.dumps(
                {
                    "id": "cmpl",
                    "object": "chat.completion",
                    "model": "m",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Podes tratar disso diretamente no portal em poucos minutos com os teus documentos.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    prompts_path = tmp_path / "flaky_prompts.jsonl"
    rows = [
        {"task_id": "c_ok_1", "kind": "chat", "subkind": "chat_student_revkl", "kl_mode": "reverse_kl", "rollout_source": "student_6a_nosys", "user_turns": ["Como peço a senha?"], "source": "s1", "license": "apache-2.0"},
        {"task_id": "c_bad_1", "kind": "chat", "subkind": "chat_teacher_fwdkl", "kl_mode": "forward_kl", "rollout_source": "teacher_6a_brief", "user_turns": ["FORCE_BAD_REQ erro"], "source": "s2", "license": "apache-2.0"},
        {"task_id": "r_ok_1", "kind": "replay", "subkind": "replay_math", "kl_mode": "reverse_kl", "rollout_source": "base", "prompt_messages": [{"role": "system", "content": "pt-PT"}, {"role": "user", "content": "2+2?"}], "source": "open-r1", "license": "apache-2.0"},
        {"task_id": "r_bad_1", "kind": "replay", "subkind": "replay_tool", "kl_mode": "reverse_kl", "rollout_source": "base", "prompt_messages": [{"role": "system", "content": "pt-PT"}, {"role": "user", "content": "FORCE_BAD_REQ tool"}], "source": "camoes", "license": "apache-2.0"},
    ]
    prompts_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    with socketserver.TCPServer(("127.0.0.1", 0), _FlakyServer) as srv:
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{port}/v1"
            r_chat = subprocess.run(
                [sys.executable, str(ROOT / "scripts/generate_cycle3_opcd_rollouts.py"), "--mode", "chat_6a", "--prompts", str(prompts_path), "--base-url", url, "--output", str(tmp_path / "chat.jsonl"), "--concurrency", "2"],
                capture_output=True, text=True, check=False,
            )
            r_rep = subprocess.run(
                [sys.executable, str(ROOT / "scripts/generate_cycle3_opcd_rollouts.py"), "--mode", "replay_base", "--prompts", str(prompts_path), "--base-url", url, "--output", str(tmp_path / "rep.jsonl"), "--concurrency", "2"],
                capture_output=True, text=True, check=False,
            )
            assert r_chat.returncode == 0, f"chat_6a caiu por 1 pedido:\n{r_chat.stdout}\n{r_chat.stderr}"
            assert r_rep.returncode == 0, f"replay_base caiu por 1 pedido:\n{r_rep.stdout}\n{r_rep.stderr}"
        finally:
            srv.shutdown()

    chat_sum = json.loads((tmp_path / "chat_summary.json").read_text(encoding="utf-8"))
    rep_sum = json.loads((tmp_path / "rep_summary.json").read_text(encoding="utf-8"))
    assert chat_sum["kept_total"] == 1 and chat_sum["discarded_total"] == 1
    assert any(k.startswith("request_error:") for k in chat_sum["discard_reasons"])
    assert rep_sum["kept_total"] == 1 and rep_sum["discarded_total"] == 1
    assert any(k.startswith("request_error:") for k in rep_sum["discard_reasons"])


def test_multiturn_eval_incremental_save_and_per_conversation_resume(tmp_path):
    """Confirma gravação imediata por conversa (mesmo em falha a meio) e `--resume` por conversa sem repetir chamadas."""
    fail_second = {"active": True}
    seen_user_texts: list[str] = []

    class _InterruptibleHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            u_txt = " ".join(str(m.get("content", "")) for m in body.get("messages", []) if m.get("role") == "user")
            seen_user_texts.append(u_txt)
            if fail_second["active"] and "SEGUNDA_CONV" in u_txt:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'{"error":"simulated crash"}')
                return
            raw = json.dumps(
                {
                    "id": "cmpl",
                    "object": "chat.completion",
                    "model": "m",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Podes tratar disso diretamente no portal em Portugal.",
                                "reasoning_content": "Claro.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    mini = tmp_path / "mini_2convs.jsonl"
    mini.write_text(
        "\n".join(
            [
                json.dumps({"id": "c_001", "domain": "financas", "register": "tu", "use_system_prompt": True, "user_turns": ["PRIMEIRA_CONV t1", "PRIMEIRA_CONV t2"]}),
                json.dumps({"id": "c_002", "domain": "saude", "register": "tu", "use_system_prompt": False, "user_turns": ["SEGUNDA_CONV t1", "SEGUNDA_CONV t2"]}),
            ]
        ) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "eval_mt_resume"

    with socketserver.TCPServer(("127.0.0.1", 0), _InterruptibleHandler) as srv:
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{port}/v1"
            # 1) Corrida 1 cai na 2.ª conversa -> a 1.ª conversa JÁ tem de estar gravada em disco!
            r1 = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/eval_qwen4_vllm.py"),
                    "--base-url", url,
                    "--model", "dummy",
                    "--model-family", "muse_glimmer",
                    "--eval100-path", str(mini),
                    "--benchmarks", "camoes_eval_100",
                    "--concurrency", "1",
                    "--out-dir", str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r1.returncode != 0
            trace_file = out_dir / "traces_camoes_eval_100.jsonl"
            assert trace_file.exists()
            saved_partial = [json.loads(l) for l in trace_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            assert [r["id"] for r in saved_partial] == ["c_001"]

            # 2) Corrida 2 com `--resume` reutiliza `c_001` e só pede `c_002` ao servidor!
            seen_user_texts.clear()
            fail_second["active"] = False
            r2 = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/eval_qwen4_vllm.py"),
                    "--base-url", url,
                    "--model", "dummy",
                    "--model-family", "muse_glimmer",
                    "--eval100-path", str(mini),
                    "--benchmarks", "camoes_eval_100",
                    "--concurrency", "1",
                    "--resume",
                    "--out-dir", str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r2.returncode == 0, f"resume multi-turno falhou:\n{r2.stdout}\n{r2.stderr}"
            assert "[RESUME] Reutilizadas 1/2 conversas" in r2.stdout
            assert len(seen_user_texts) == 2  # Apenas os 2 turnos da c_002!
            assert all("PRIMEIRA_CONV" not in t for t in seen_user_texts)
            final_traces = [json.loads(l) for l in trace_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            assert [r["id"] for r in final_traces] == ["c_001", "c_002"]
            sb = json.loads((out_dir / "scoreboard.json").read_text(encoding="utf-8"))
            assert sb["benchmarks"]["camoes_eval_100"]["num_items"] == 2
        finally:
            srv.shutdown()
