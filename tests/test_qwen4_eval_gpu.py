"""Testes unitários offline para o avaliador GPU / Colab do `Qwen/Qwen4-35B-A3B`."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_eval_qwen4_module():
    spec = importlib.util.spec_from_file_location(
        "eval_qwen4_gpu",
        ROOT / "scripts" / "eval_qwen4_gpu.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_recommend_load_mode_hardware_tiers() -> None:
    mod = _load_eval_qwen4_module()
    assert mod.recommend_load_mode(141.0, 200.0, 1) == "bf16_auto"
    assert mod.recommend_load_mode(80.0, 160.0, 2) == "bf16_auto"
    assert mod.recommend_load_mode(79.6, 83.5, 1) == "bf16_ple_cpu"  # Colab A100/H100 80GB High-RAM
    assert mod.recommend_load_mode(40.0, 83.5, 1) == "4bit_auto"  # Colab A100 40GB
    assert mod.recommend_load_mode(24.0, 50.0, 1) == "4bit_auto"  # Colab L4 24GB
    assert mod.recommend_load_mode(80.0, 32.0, 1) == "4bit_auto"  # RAM insuficiente para PLE 38 GiB


def test_build_qwen4_ple_cpu_device_map_splits_layer1_cleanly() -> None:
    mod = _load_eval_qwen4_module()
    dmap = mod.build_qwen4_ple_cpu_device_map(num_layers=40)

    # Tabela PLE (~38 GiB), visão e MTP na CPU
    assert dmap["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"] == "cpu"
    assert dmap["model.visual"] == "cpu"
    assert dmap["mtp"] == "cpu"

    # Projeções leves do PLE e atenção/MLP da camada 1 na GPU (não deixar layers.1 inteira na CPU)
    assert "model.language_model.layers.1" not in dmap
    assert dmap["model.language_model.layers.1.ple.key_proj"] == 0
    assert dmap["model.language_model.layers.1.ple.value_proj"] == 0
    assert dmap["model.language_model.layers.1.linear_attn"] == 0
    assert dmap["model.language_model.layers.1.mlp"] == 0

    # Restantes camadas e cabeça LM na GPU
    assert dmap["model.language_model.layers.0"] == 0
    assert dmap["model.language_model.layers.39"] == 0
    assert dmap["model.language_model.embed_tokens"] == 0
    assert dmap["lm_head"] == 0


def test_qwen4_lora_target_regex_protects_visual_ple_indexer_and_router() -> None:
    mod = _load_eval_qwen4_module()
    rx = re.compile(mod.QWEN4_LORA_TARGET_MODULES_REGEX)

    should_match = [
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.in_proj_z",
        "model.language_model.layers.0.linear_attn.out_proj",
        "model.language_model.layers.3.self_attn.q_proj",
        "model.language_model.layers.3.self_attn.k_proj",
        "model.language_model.layers.3.self_attn.v_proj",
        "model.language_model.layers.3.self_attn.o_proj",
        "model.language_model.layers.12.mlp.shared_expert.gate_proj",
        "model.language_model.layers.12.mlp.shared_expert.up_proj",
        "model.language_model.layers.12.mlp.shared_expert.down_proj",
    ]
    for name in should_match:
        assert rx.match(name), f"Deveria fazer match: {name}"

    must_not_match = [
        "model.visual.blocks.0.attn.qkv",
        "model.visual.blocks.0.attn.proj",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj",
        "model.language_model.layers.0.mlp.gate",
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up",
        "mtp.fc_hidden",
        "lm_head",
    ]
    for name in must_not_match:
        assert not rx.match(name), f"NÃO pode fazer match (risco de corromper arquitetura): {name}"


def test_colab_phase4_notebook_is_valid_nbformat() -> None:
    nb_path = ROOT / "notebooks" / "camoes_phase4_qwen4_colab.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 8
    full_src = "\n".join("".join(c.get("source", [])) for c in data["cells"])
    assert "scripts/eval_qwen4_gpu.py" in full_src
    assert "scripts/eval_qwen4_vllm.py" in full_src
    assert "--lora-smoke-test" in full_src
    assert "--also-p3b3-ceiling" in full_src


def test_qwen4_tool_call_fallback_handles_stripped_special_tags() -> None:
    mod = _load_eval_qwen4_module()
    raw_without_tags = (
        "<function=obter_meteorologia>\n"
        "<parameter=cidade>\nCoimbra\n</parameter>\n"
        "<parameter=unidade>\ncelsius\n</parameter>\n"
        "</function><|im_end|>"
    )
    wrapped = raw_without_tags.replace("<|im_end|>", "").replace(
        "<function=", "<tool_call><function="
    ).replace("</function>", "</function></tool_call>")
    tcs, vis = mod.parse_qwen35_tool_calls(wrapped, tools=[])
    assert len(tcs) == 1
    assert tcs[0].name == "obter_meteorologia"
    assert tcs[0].arguments == {"cidade": "Coimbra", "unidade": "celsius"}
    assert vis == ""


def test_eval_qwen4_vllm_command_and_capture_replay() -> None:
    spec = importlib.util.spec_from_file_location(
        "eval_qwen4_vllm",
        ROOT / "scripts" / "eval_qwen4_vllm.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cmd = mod.build_vllm_serve_command("Qwen/Qwen4-35B-A3B", max_model_len=8192, text_only=True)
    assert "vllm" == cmd[0] and "serve" == cmd[1]
    assert "--language-model-only" in cmd
    assert "--tool-call-parser" in cmd and "qwen4" in cmd
    assert "--reasoning-parser" in cmd

    # Verificar Capture -> Parallel -> Replay com cliente mock determinístico
    from camoes.clients.llm import LLMResponse, ModelConfig

    class _MockClient:
        def __init__(self) -> None:
            self.config = ModelConfig(name="mock", model="mock", max_tokens=64)

        def chat(self, messages, **kw):
            idx = messages[-1]["content"]
            return LLMResponse(content=f"resp:{idx}", raw_content=f"resp:{idx}", latency_s=0.01, model="mock")

    def _fake_bench(client, *, limit=None):
        outs = [client.chat([{"role": "user", "content": str(i)}]).content for i in range(limit or 5)]
        return outs

    res = mod.run_single_turn_benchmark_concurrent(
        _fake_bench, _MockClient(), limit=6, concurrency=3, label="mock"
    )
    assert res == [f"resp:{i}" for i in range(6)]
    assert callable(mod.run_p3b3_concurrent)
