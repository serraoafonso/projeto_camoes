from __future__ import annotations

import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from muse_utils import (  # noqa: E402
    MUSE_EOM_TOKEN_ID,
    MUSE_EOT_TOKEN_ID,
    MUSE_LORA_TARGET_MODULES_REGEX,
    MUSE_START_TOKEN_ID,
    build_muse_vllm_serve_command,
    chunked_muse_lm_head_logp_and_nll,
    chunked_sequence_logp_and_nll,
    chunked_sft_loss,
    isolate_last_assistant_turn_labels,
    mask_muse_assistant_spans_by_tokens,
    normalize_muse_effort,
)


def test_lora_regex_matches_only_text_layers():
    pat = re.compile(MUSE_LORA_TARGET_MODULES_REGEX)
    should_match = [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.self_attn.k_proj",
        "model.language_model.layers.0.self_attn.v_proj",
        "model.language_model.layers.0.self_attn.o_proj",
        "model.language_model.layers.0.self_attn.gate_proj",
        "model.language_model.layers.51.mlp.gate_proj",
        "model.language_model.layers.51.mlp.up_proj",
        "model.language_model.layers.51.mlp.down_proj",
    ]
    must_not_match = [
        "model.vision_tower.layers.0.attn.q_proj",
        "model.vision_tower.layers.0.attn.k_proj",
        "model.vision_tower.layers.0.attn.v_proj",
        "model.vision_tower.layers.0.mlp.fc1",
        "model.vision_adapter.fc1",
        "model.vision_projection",
        "model.language_model.embed_tokens",
        "lm_head",
    ]
    for name in should_match:
        assert pat.search(name), f"Deveria corresponder: {name}"
    for name in must_not_match:
        assert not pat.search(name), f"NÃO deveria corresponder: {name}"


def test_chunked_logp_and_grad_match_naive_log_softmax():
    torch.manual_seed(7)
    vocab = 512
    seq = 90
    logits_a = torch.randn(1, seq, vocab, dtype=torch.bfloat16, requires_grad=True)
    logits_b = logits_a.detach().clone().requires_grad_(True)
    labels = torch.randint(0, vocab, (1, seq))
    labels[:, :25] = -100
    weights = torch.ones((1, seq), dtype=torch.float32)
    weights[:, :25] = 0.0
    weights[:, 30:40] = 0.15

    # Naive FP32 reference
    sl = logits_a[:, :-1, :].float()
    sy = labels[:, 1:]
    sw = weights[:, 1:]
    mask = sy != -100
    lp = F.log_softmax(sl, dim=-1).gather(-1, sy.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    ref_raw = (lp * mask).sum()
    ref_w = (lp * mask * sw).sum()
    ref_nll = -ref_raw / mask.sum().clamp(min=1)
    (ref_w - 0.15 * ref_nll).backward()

    # Chunked (small chunk_size=16 to exercise multiple chunks)
    cw, craw, cnll = chunked_sequence_logp_and_nll(logits_b, labels, weights=weights, chunk_size=16)
    (cw - 0.15 * cnll).backward()

    assert torch.allclose(cw, ref_w, atol=1e-4, rtol=1e-4)
    assert torch.allclose(craw, ref_raw, atol=1e-4, rtol=1e-4)
    assert torch.allclose(cnll, ref_nll, atol=1e-4, rtol=1e-4)
    assert torch.allclose(logits_a.grad.float(), logits_b.grad.float(), atol=1e-3, rtol=1e-3)

    # SFT helper matches
    sft = chunked_sft_loss(logits_b.detach(), labels, chunk_size=16)
    assert torch.allclose(sft, ref_nll.detach(), atol=1e-4, rtol=1e-4)


def test_chunked_muse_lm_head_matches_exact_softcap_forward():
    torch.manual_seed(13)
    hidden_dim, vocab, seq = 32, 256, 70
    mult, softcap = 0.19611613513818404, 20.0
    lm_head = torch.nn.Linear(hidden_dim, vocab, bias=False, dtype=torch.bfloat16)
    h_a = torch.randn(1, seq, hidden_dim, dtype=torch.bfloat16, requires_grad=True)
    h_b = h_a.detach().clone().requires_grad_(True)
    labels = torch.randint(0, vocab, (1, seq))
    labels[:, :35] = -100  # Primeira metade mascarada (salta lm_head no chunked!)
    weights = torch.ones((1, seq), dtype=torch.float32)
    weights[:, :35] = 0.0
    weights[:, 40:50] = 0.15

    # Exato como em MuseGlimmerForConditionalGeneration.forward()
    logits = lm_head(h_a)
    logits = logits * mult
    logits = torch.tanh(logits / softcap) * softcap
    ref_w, ref_raw, ref_nll = chunked_sequence_logp_and_nll(logits, labels, weights=weights, chunk_size=100)
    (ref_w - 0.15 * ref_nll).backward()

    # Chunked lm_head + softcap
    cw, craw, cnll = chunked_muse_lm_head_logp_and_nll(
        h_b, lm_head, labels, output_multiplier=mult, final_logit_softcapping=softcap, weights=weights, chunk_size=12
    )
    (cw - 0.15 * cnll).backward()

    assert torch.allclose(cw, ref_w, atol=1e-4, rtol=1e-4)
    assert torch.allclose(craw, ref_raw, atol=1e-4, rtol=1e-4)
    assert torch.allclose(cnll, ref_nll, atol=1e-4, rtol=1e-4)
    assert torch.allclose(h_a.grad.float(), h_b.grad.float(), atol=1e-3, rtol=1e-3)


def test_mask_fallback_and_isolate_last_turn():
    class FakeTok:
        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            assert s == "assistant"
            return [999]

    # system + user1 + asst1 + user2 + asst2 (reasoning + answer)
    ids = [
        MUSE_START_TOKEN_ID, 10, 11, MUSE_EOT_TOKEN_ID,
        MUSE_START_TOKEN_ID, 20, 21, MUSE_EOT_TOKEN_ID,
        MUSE_START_TOKEN_ID, 999, 30, 31, MUSE_EOT_TOKEN_ID,
        MUSE_START_TOKEN_ID, 20, 22, MUSE_EOT_TOKEN_ID,
        MUSE_START_TOKEN_ID, 999, 40, MUSE_EOM_TOKEN_ID,
        MUSE_START_TOKEN_ID, 999, 50, 51, MUSE_EOT_TOKEN_ID,
    ]
    labels = mask_muse_assistant_spans_by_tokens(ids, FakeTok())
    # System and user turns masked
    assert labels[:8] == [-100] * 8
    # First assistant turn unmasked
    assert labels[8:13] == ids[8:13]
    # Second user turn masked
    assert labels[13:17] == [-100] * 4
    # Second assistant turn (both eom reasoning and eot answer) unmasked contiguously
    assert labels[17:] == ids[17:]

    # isolate_last_assistant_turn_labels keeps ONLY second assistant turn
    last_only = isolate_last_assistant_turn_labels(labels)
    assert last_only[:17] == [-100] * 17
    assert last_only[17:] == ids[17:]


def test_vllm_serve_cmd_and_effort_mapping():
    assert normalize_muse_effort("off") == "low"
    assert normalize_muse_effort("high") == "high"
    assert normalize_muse_effort("xhigh") == "xhigh"
    cmd = build_muse_vllm_serve_command(lora_modules={"camoes": "/tmp/lora"})
    assert "--language-model-only" in cmd
    assert "--generation-config" in cmd and "auto" in cmd
    assert "--tool-call-parser" in cmd and "muse_glimmer" in cmd
    assert "--reasoning-parser" in cmd
    assert "--enable-lora" in cmd and "camoes=/tmp/lora" in cmd
