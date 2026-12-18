"""Testes unitários do pipeline Fase 4 (`Qwen/Qwen4-35B-A3B`: prompts, geração, SFT, DPO e merge)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_phase4_qwen4_prompts import (  # noqa: E402
    _clean_fact_card_user_prompt,
    looks_portuguese,
)
from generate_phase4_qwen4_data import _check_math_match, _is_ptpt_clean  # noqa: E402
from merge_qwen4_lora_for_vllm import _load_lora_deltas  # noqa: E402
from train_qwen4_dpo import _sequence_logp_and_nll, apply_lora_adapter_inplace  # noqa: E402
from train_qwen4_sft import IM_END_ID, IM_START_ID, _mask_assistant_spans_by_tokens  # noqa: E402


def test_looks_portuguese_rejects_english_prompts() -> None:
    assert looks_portuguese("Como posso renovar o Cartão de Cidadão numa Loja de Cidadão em Lisboa?")
    assert not looks_portuguese(
        "The rain is still tapping the same rhythm as the last time I saw Eleanor play at the Blue Note."
    )


def test_clean_fact_card_user_prompt() -> None:
    raw = "Um utilizador pergunta-te o que deve saber sobre «Palácio de São Bento» em Portugal. Responde em português europeu natural com base nos factos abaixo."
    assert _clean_fact_card_user_prompt(raw) == "O que devo saber sobre Palácio de São Bento em Portugal?"


def test_is_ptpt_clean_rejects_ptbr_and_pre_ao90_and_truncation() -> None:
    ok, info = _is_ptpt_clean(
        "O procedimento correto é atualizar o teto e verificar o quadro elétrico antes de emitir a fatura.",
        "stop",
    )
    assert ok, info
    ok_ao, info_ao = _is_ptpt_clean(
        "O procedimento correcto é verificar o tecto e o quadro eléctrico.",
        "stop",
    )
    assert not ok_ao and info_ao["reason"] == "pre_ao90"
    ok_br, info_br = _is_ptpt_clean(
        "Você está fazendo isso pelo celular no banheiro agora mesmo.",
        "stop",
    )
    assert not ok_br and info_br["reason"] == "pt_br"
    ok_len, info_len = _is_ptpt_clean("Resposta cortada a meio", "length")
    assert not ok_len and info_len["reason"] == "finish_length"


def test_math_match_handles_portuguese_conventions() -> None:
    assert _check_math_match("Logo a resposta é $$\\boxed{4{,}5}$$", "4.5")
    assert _check_math_match("Concluímos $$\\boxed{x = 4}$$", "4")
    assert _check_math_match("Altura final $$\\boxed{h = 5 \\text{ cm}}$$", "5")
    assert not _check_math_match("Resposta $$\\boxed{5040}$$", "10080")


def test_mask_assistant_spans_by_tokens_assistant_only() -> None:
    class _FakeTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            assert text == "assistant\n"
            return [101, 102]

    # <im_start> user ... <im_end> <im_start> assistant\n 10 11 <im_end>
    ids = [IM_START_ID, 200, 201, IM_END_ID, IM_START_ID, 101, 102, 10, 11, IM_END_ID]
    labels = _mask_assistant_spans_by_tokens(ids, _FakeTok())
    assert labels == [-100, -100, -100, -100, -100, -100, -100, 10, 11, IM_END_ID]


def test_dpo_sequence_logp_and_nll_only_scores_unmasked_tokens() -> None:
    torch.manual_seed(0)
    logits = torch.randn(1, 5, 8)
    labels = torch.tensor([[-100, -100, 3, 5, 1]], dtype=torch.long)
    logp, nll = _sequence_logp_and_nll(logits, labels)
    assert logp.item() < 0.0
    assert nll.item() > 0.0
    assert abs((-logp.item() / 3.0) - nll.item()) < 1e-5


def test_load_lora_deltas_extracts_base_keys(tmp_path: Path) -> None:
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"r": 4, "lora_alpha": 8}), encoding="utf-8"
    )
    a = torch.ones((4, 6), dtype=torch.float32)
    b = torch.full((8, 4), 0.5, dtype=torch.float32)
    torch.save(
        {
            "base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.lora_A.weight": a,
            "base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.lora_B.weight": b,
        },
        str(tmp_path / "adapter_model.bin"),
    )
    deltas = _load_lora_deltas(tmp_path)
    key = "model.language_model.layers.0.mlp.shared_expert.down_proj.weight"
    assert key in deltas
    la, lb, scale = deltas[key]
    assert scale == 2.0
    assert torch.allclose(scale * (lb @ la), torch.full((8, 6), 4.0))


def test_apply_lora_adapter_inplace_updates_weights_without_moving_device(tmp_path: Path) -> None:
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8"
    )
    a = torch.ones((2, 4), dtype=torch.float32)
    b = torch.full((3, 2), 0.5, dtype=torch.float32)
    torch.save(
        {
            "base_model.model.proj.lora_A.weight": a,
            "base_model.model.proj.lora_B.weight": b,
        },
        str(tmp_path / "adapter_model.bin"),
    )
    mod = torch.nn.Module()
    mod.proj = torch.nn.Linear(4, 3, bias=False)
    with torch.no_grad():
        mod.proj.weight.zero_()
    applied = apply_lora_adapter_inplace(mod, tmp_path)
    assert applied == 1
    assert torch.allclose(mod.proj.weight, torch.full((3, 4), 2.0))
