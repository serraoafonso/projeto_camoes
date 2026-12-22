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

    # 2. Dataset OPCD minúsculo (`chat` + `replay`) -> corre `scripts/train_muse_opcd.py` real via CLI!
    opcd_rows = [
        {
            "task_id": "opcd_chat_1",
            "kind": "chat",
            "messages_prompt": [{"role": "user", "content": "o pedido de bloqueio do cartão ?"}],
            "response_text": "verifica o contrato e a solução logo em Portugal .",
        },
        {
            "task_id": "opcd_chat_2",
            "kind": "chat",
            "messages_prompt": [{"role": "user", "content": "como resolver o problema na casa ?"}],
            "response_text": "não faças o erro , confirma a morada e o prazo .",
        },
        {
            "task_id": "opcd_replay_1",
            "kind": "replay",
            "messages_prompt": [{"role": "user", "content": "1 + 2 ?"}],
            "response_text": "a resposta é 3 .",
        },
        {
            "task_id": "opcd_chat_3",
            "kind": "chat",
            "messages_prompt": [{"role": "user", "content": "precisas de ajuda ?"}],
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
    assert ts_opcd["steps_completed"] == 4

    # 3. Régua minúscula + pares injetados -> corre `scripts/score_minimal_pairs_ruler.py` com soma e escalas sem fundir!
    ruler_rows = [
        {
            "id": "r_1",
            "category": "grammar",
            "subcategory": "gender",
            "origin_audit": "v02_c60_p1",
            "messages_prefix": [{"role": "user", "content": "o pedido ?"}],
            "context_prefix": "verifica ",
            "correct_continuation": "o bloqueio do cartão .",
            "wrong_continuation": "a bloqueio do cartão .",
        },
        {
            "id": "r_2",
            "category": "pt_br",
            "subcategory": "lexical",
            "origin_audit": "v01_p3b3",
            "messages_prefix": [{"role": "user", "content": "o pequeno almoço ?"}],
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
            "--injected-pairs", str(dpo_path),
            "--spec", "base",
            "--spec", f"5a={adp_5a}:1.0",
            "--spec", f"6a={adp_6a}:1.0",
            "--spec", f"sum_1_1={adp_5a}:1.0+{adp_6a}:1.0",
            "--spec", f"sum_07_07={adp_5a}:0.7+{adp_6a}:0.7",
            "--spec", f"6a_15={adp_6a}:1.5",
            "--spec", f"opcd={adp_opcd}:1.0",
            "--max-seq-len", "128",
            "--chunk-size", "16",
            "--out-json", str(out_ruler),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_r.returncode == 0, f"score_minimal_pairs_ruler.py falhou:\nSTDOUT:\n{res_r.stdout}\nSTDERR:\n{res_r.stderr}"
    scored = json.loads(out_ruler.read_text(encoding="utf-8"))
    for key in ("base", "5a", "6a", "sum_1_1", "sum_07_07", "6a_15", "opcd"):
        assert key in scored["specs_summary"]
        assert scored["specs_summary"][key]["overall"]["n"] == 2
    assert scored["injected_pairs_base_check"] is not None
    assert scored["injected_pairs_base_check"]["overall"]["n"] == 4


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
