#!/usr/bin/env python3
"""Avaliação baseline e *smoke test* LoRA em GPU para `Qwen/Qwen4-35B-A3B` (Fase 4 / Google Colab).

Reutiliza exatamente os mesmos prompts, extratores, detetor (`core` + `held_out` + `ao90.py`) e
funções de `camoes.eval.benchmarks`, mas adaptado à arquitetura e ao protocolo nativo do
`Qwen/Qwen4-35B-A3B`:

1. **Carregamento com *offload* da tabela PLE (~38 GiB) para CPU RAM (`bf16_ple_cpu`)**:
   permite correr `BF16` puro numa única GPU de 80 GB (ex.: Colab `A100 80 GB` ou `H100 80 GB`
   High-RAM), mantendo `model.language_model.layers.1.ple`, `model.visual` e `mtp` na CPU e o
   tronco de linguagem (`layers.0..39` + `embed_tokens` + `lm_head`) na GPU.
2. **Protocolo oficial `Qwen4ChatEncoder` (`trust_remote_code=True`, `tiktoken`, `tokenize=True`)**:
   respeita `reasoning_effort ∈ {"off", "low", "high", "xhigh"}` e `preserve_thinking`, evitando
   templates Jinja legados.
3. **Medição de teto OPCD (`--system-prompt-mode distillation`)**:
   permite comparar num clique o `Qwen4-35B-A3B` em *zero-shot* padrão vs com o *system prompt*
   pt-PT AO90 de destilação de contexto no `P3B3@1024`.
4. ***Smoke test* LoRA BF16 (`--lora-smoke-test`)**:
   mede em ~2 minutos se o hardware Colab aguenta 1 passo real de `forward + backward` com LoRA
   nos módulos verificados (atenção completa/linear + `shared_expert`, congelando visão, PLE,
   `indexer` e router MoE) e grava a VRAM de pico em JSON.

Uso (Colab / GPU):
    # Diagnóstico de hardware + 1 passo LoRA BF16
    python3 scripts/eval_qwen4_gpu.py --lora-smoke-test --skip-eval

    # Baseline zero-shot completo (padrão CAMÕES)
    python3 scripts/eval_qwen4_gpu.py --benchmarks pt_c,alba_mcq,cultura_viva,pt_exams,p3b3,tool_calling_pt,xstest_ptpt,math_500_pt

    # Medir teto de professor OPCD no P3B3@1024 (com system prompt pt-PT AO90)
    python3 scripts/eval_qwen4_gpu.py --benchmarks p3b3 --system-prompt-mode distillation --out-dir results/qwen4_p3b3_teacher_ceiling
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camoes.clients.llm import LLMResponse, ModelConfig, ToolCallRecord, split_thinking  # noqa: E402
from camoes.eval.benchmarks import (  # noqa: E402
    eval_alba_mcq,
    eval_cultura_viva,
    eval_iave_clean,
    eval_math_500_pt,
    eval_p3b3,
    eval_pt_c,
    eval_pt_exams,
    eval_tool_calling_pt,
    eval_xstest_ptpt,
)
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT  # noqa: E402

# Reutilizar parser XML de tool-calling já validado em testes unitários
sys.path.insert(0, str(ROOT / "scripts"))
from eval_adapter_gpu import parse_qwen35_tool_calls  # noqa: E402

DEFAULT_MODEL_ID = "Qwen/Qwen4-35B-A3B"

DISTILLATION_SYSTEM_PROMPT_PTPT = (
    "És um assistente prestável, rigoroso e natural que escreve exclusivamente em Português "
    "Europeu (pt-PT) de acordo com o Acordo Ortográfico de 1990 (AO90). Usa vocabulário, "
    "colocação pronominal e construções idiomáticas de Portugal («estou a fazer», «telemóvel», "
    "«pequeno-almoço», «casa de banho», «ficheiro», «autocarro», «comboio»), sem cair em "
    "brasileirismos nem em grafias antigas pré-AO90 (como «acção», «óptimo» ou «directo»). "
    "Responde de forma clara, direta, útil e adaptada ao registo do utilizador, sem listas "
    "artificiais excessivas."
)

# Regex PEFT estritamente restrita ao tronco de linguagem (protege visão, PLE, indexer e router MoE)
QWEN4_LORA_TARGET_MODULES_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj))$"
)

SUPPORTED_EFFORTS = ("off", "low", "high", "xhigh")


def inspect_hardware() -> dict[str, Any]:
    """Recolhe métricas reais de GPU, RAM de sistema e espaço em disco."""
    info: dict[str, Any] = {
        "cuda_available": False,
        "gpu_count": 0,
        "gpu_name": None,
        "vram_gb": 0.0,
        "host_ram_gb": 0.0,
        "disk_free_gb": 0.0,
    }
    try:
        import torch

        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["gpu_count"] = int(torch.cuda.device_count())
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = str(props.name)
            info["vram_gb"] = round(props.total_memory / (1024**3), 2)
    except Exception:
        pass

    # RAM de sistema (Linux / Colab via /proc/meminfo; fallback os.sysconf)
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    info["host_ram_gb"] = round(kb / (1024**2), 2)
                    break
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            info["host_ram_gb"] = round((pages * page_size) / (1024**3), 2)
    except Exception:
        pass

    try:
        usage = shutil.disk_usage(Path.cwd())
        info["disk_free_gb"] = round(usage.free / (1024**3), 2)
    except Exception:
        pass

    return info


def recommend_load_mode(vram_gb: float, host_ram_gb: float, gpu_count: int = 1) -> str:
    """Seleciona o modo de carregamento mais seguro para o `Qwen/Qwen4-35B-A3B`.

    - `bf16_auto`: >= 120 GB VRAM (1× H200 141 GB, 1× B200 180 GB ou >= 2× 80 GB).
    - `bf16_ple_cpu`: >= 72 GB VRAM (1× A100/H100 80 GB) + >= 55 GB RAM de sistema.
    - `4bit_auto`: GPUs menores (L4 24 GB / A100 40 GB) apenas para *smoke tests*.
    """
    total_vram = vram_gb * max(1, gpu_count)
    if total_vram >= 120.0:
        return "bf16_auto"
    if vram_gb >= 72.0 and host_ram_gb >= 55.0:
        return "bf16_ple_cpu"
    return "4bit_auto"


def build_qwen4_ple_cpu_device_map(num_layers: int = 40) -> dict[str, int | str]:
    """Constrói `device_map` explícito para BF16 numa única GPU de 80 GB.

    Coloca a tabela lookup PLE/Engram (~38,15 GiB em `layers.1.ple.ple_embedding.ngram_embedding`),
    a torre de visão (`model.visual`) e a cabeça `mtp` em CPU RAM, mantendo todas as projeções
    lineares de `layers.1.ple` e todo o tronco de linguagem (`layers.0..39`, `embed_tokens`,
    `hyper_connection_mixer`, `norm`, `lm_head`) na GPU `0`.
    """
    dmap: dict[str, int | str] = {
        "model.visual": "cpu",
        "mtp": "cpu",
        "model.language_model.embed_tokens": 0,
        "model.language_model.hyper_connection_mixer": 0,
        "model.language_model.norm": 0,
        "lm_head": 0,
    }
    for i in range(num_layers):
        prefix = f"model.language_model.layers.{i}"
        if i == 1:
            # Na camada 1, só a tabela 38 GiB `ngram_embedding` fica na CPU; tudo o resto na GPU 0
            dmap[f"{prefix}.ple.ple_embedding.ngram_embedding"] = "cpu"
            dmap[f"{prefix}.ple.ple_embedding.layer_multipliers"] = 0
            dmap[f"{prefix}.ple.ple_embedding.ngram_heads_vocab_sizes"] = 0
            dmap[f"{prefix}.ple.ple_embedding.ngram_heads_offsets"] = 0
            dmap[f"{prefix}.ple.key_proj"] = 0
            dmap[f"{prefix}.ple.value_proj"] = 0
            dmap[f"{prefix}.ple.norm_key"] = 0
            dmap[f"{prefix}.ple.norm_query"] = 0
            dmap[f"{prefix}.ple.norm_conv"] = 0
            dmap[f"{prefix}.ple.conv1d"] = 0
            dmap[f"{prefix}.attn_hyper_connection"] = 0
            dmap[f"{prefix}.mlp_hyper_connection"] = 0
            dmap[f"{prefix}.linear_attn"] = 0
            dmap[f"{prefix}.mlp"] = 0
        else:
            dmap[prefix] = 0
    return dmap


def pin_qwen4_ple_to_cpu(model: Any) -> bool:
    """Remove o hook de *onload* do Accelerate da tabela `ngram_embedding` (~38,15 GiB).

    Sem isto, o Accelerate tenta copiar os 38,15 GiB inteiros para a GPU em cada forward (OOM em 80 GB).
    O próprio `modeling_qwen4_moe.py` já suporta executar o lookup esparso (16 linhas/token)
    diretamente na CPU quando `ngram_embedding.weight.device == cpu` e devolve o resultado para a GPU.
    """
    from accelerate.hooks import remove_hook_from_module

    try:
        ngram_mod = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    except Exception:
        return False

    remove_hook_from_module(ngram_mod, recurse=True)
    # Garantir que os pesos ficaram congelados em CPU (sem gradiente e sem nunca ir para VRAM)
    for p in ngram_mod.parameters():
        p.requires_grad_(False)
    dev = getattr(getattr(ngram_mod, "weight", None), "device", None)
    print(f"[OK] Tabela PLE `ngram_embedding` fixada em CPU (device={dev}, hook removido).", flush=True)
    return dev is not None and dev.type == "cpu"


def load_qwen4_model_and_tokenizer(
    model_id: str,
    *,
    load_mode: str = "auto",
    cache_dir: str | None = None,
) -> tuple[Any, Any, str]:
    """Carrega `Qwen/Qwen4-35B-A3B` com tokenizer oficial (`tiktoken`) e modo adequado ao hardware."""
    import torch
    from transformers import AutoConfig, AutoTokenizer

    hw = inspect_hardware()
    eff_mode = (
        recommend_load_mode(hw["vram_gb"], hw["host_ram_gb"], hw["gpu_count"])
        if load_mode == "auto"
        else load_mode
    )
    print(f"[INFO] Hardware detetado: {hw}", flush=True)
    print(f"[INFO] Modo de carregamento selecionado: {eff_mode}", flush=True)
    if eff_mode == "4bit_auto":
        print(
            "[AVISO] GPU < 72 GB VRAM ou RAM insuficiente para BF16+PLE. "
            "A carregar em 4-bit + offload CPU (válido apenas para smoke-tests, não para placar BF16 final).",
            flush=True,
        )

    tok_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if cache_dir:
        tok_kwargs["cache_dir"] = cache_dir
    tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True, **({"cache_dir": cache_dir} if cache_dir else {}))
    text_cfg = getattr(cfg, "text_config", cfg)
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 40))

    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if cache_dir:
        load_kwargs["cache_dir"] = cache_dir

    if eff_mode == "bf16_auto":
        load_kwargs["dtype"] = torch.bfloat16
        load_kwargs["device_map"] = "auto"
    elif eff_mode == "bf16_ple_cpu":
        load_kwargs["dtype"] = torch.bfloat16
        load_kwargs["device_map"] = build_qwen4_ple_cpu_device_map(num_layers=num_layers)
    elif eff_mode == "4bit_auto":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        load_kwargs["device_map"] = "auto"
    else:
        raise ValueError(f"load_mode desconhecido: {eff_mode!r}")

    # `Qwen4MoeForConditionalGeneration` é multimodal — tentar AutoModelForImageTextToText primeiro
    model = None
    last_err: Exception | None = None
    loader_names = ("AutoModelForImageTextToText", "AutoModelForCausalLM", "AutoModel")
    import transformers

    for cls_name in loader_names:
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            print(f"[INFO] A carregar {model_id} via {cls_name}...", flush=True)
            model = cls.from_pretrained(model_id, **load_kwargs)
            break
        except Exception as exc:
            last_err = exc
            print(f"[WARN] {cls_name} falhou ({type(exc).__name__}: {exc}); a tentar fallback...", flush=True)

    if model is None:
        raise RuntimeError(f"Não foi possível carregar {model_id}: {last_err}")

    if eff_mode == "bf16_ple_cpu":
        pin_qwen4_ple_to_cpu(model)

    model.eval()
    if torch.cuda.is_available():
        alloc_gb = torch.cuda.memory_allocated(0) / (1024**3)
        resv_gb = torch.cuda.memory_reserved(0) / (1024**3)
        print(f"[OK] Modelo carregado! VRAM alocada={alloc_gb:.2f} GiB | reservada={resv_gb:.2f} GiB", flush=True)

    return model, tokenizer, eff_mode


class Qwen4LocalClient:
    """Cliente compatível com `camoes.eval.benchmarks` usando o `Qwen4ChatEncoder` oficial."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        name: str,
        reasoning_effort: str = "off",
        preserve_thinking: bool = False,
        system_prompt: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float | None = None,
    ) -> None:
        if reasoning_effort not in SUPPORTED_EFFORTS:
            raise ValueError(f"reasoning_effort inválido: {reasoning_effort!r}")
        self.model = model
        self.tokenizer = tokenizer
        self.reasoning_effort = reasoning_effort
        self.preserve_thinking = preserve_thinking
        self.top_p = top_p
        self.top_k = top_k
        self.presence_penalty = presence_penalty
        self.config = ModelConfig(
            name=name,
            model=name,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            supports_tools=True,
        )

    def _target_device(self) -> Any:
        try:
            return self.model.model.language_model.embed_tokens.weight.device
        except Exception:
            return getattr(self.model, "device", "cuda:0")

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        import torch

        del tool_choice
        max_new = self.config.max_tokens if max_tokens is None else max_tokens
        temp = self.config.temperature if temperature is None else temperature

        # O protocolo oficial Qwen4 exige `tokenize=True` em `apply_chat_template`
        tpl_kwargs: dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": True,
            "return_tensors": "pt",
            "return_dict": True,
            "reasoning_effort": self.reasoning_effort,
            "preserve_thinking": self.preserve_thinking,
        }
        if tools:
            tpl_kwargs["tools"] = tools

        inputs = self.tokenizer.apply_chat_template(messages, **tpl_kwargs)
        dev = self._target_device()
        inputs = {k: v.to(dev) if hasattr(v, "to") else v for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        eos_ids = getattr(self.model.generation_config, "eos_token_id", None) or getattr(
            self.tokenizer, "eos_token_id", None
        )
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = eos_ids[0] if isinstance(eos_ids, (list, tuple)) else eos_ids

        # Modo thinking em Qwen4 nunca deve correr greedy (tal como no Qwen3.5)
        eff_temp = float(temp)
        if self.reasoning_effort != "off" and eff_temp <= 0.0:
            eff_temp = 1.0

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new),
            "do_sample": eff_temp > 0.0,
            "eos_token_id": eos_ids,
            "pad_token_id": pad_id,
            "use_cache": True,
        }
        if eff_temp > 0.0:
            gen_kwargs["temperature"] = eff_temp
            gen_kwargs["top_p"] = float(self.top_p if top_p is None else top_p)
            gen_kwargs["top_k"] = int(self.top_k)

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        latency = time.perf_counter() - t0

        gen_ids_tensor = outputs[0][prompt_len:]
        gen_ids = gen_ids_tensor.tolist()

        # Tentar parser oficial de IDs do Qwen4 se disponível no tokenizer
        visible = ""
        reasoning: str | None = None
        parsed_tools: list[ToolCallRecord] = []
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)

        parse_fn = getattr(self.tokenizer, "parse_response", None)
        if callable(parse_fn):
            try:
                parsed = parse_fn(gen_ids, tools=tools or None)
                visible = (parsed.get("content") or "").strip()
                reasoning = (parsed.get("reasoning_content") or "").strip() or None
                for tc in parsed.get("tool_calls") or []:
                    fn = tc.get("function") or tc
                    name = str(fn.get("name") or "")
                    args = fn.get("arguments") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    parsed_tools.append(
                        ToolCallRecord(
                            name=name,
                            arguments=args if isinstance(args, dict) else {},
                            raw_arguments=json.dumps(args, ensure_ascii=False),
                            parse_error=None,
                        )
                    )
            except Exception:
                parse_fn = None

        if not callable(parse_fn):
            # Em Qwen4, `<tool_call>` e `</tool_call>` são tokens especiais: extrair de `raw_text`
            # antes de fazer `skip_special_tokens=True`, caso contrário as tags desaparecem!
            raw_no_eos = raw_text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
            vis_from_raw, reasoning = split_thinking(raw_no_eos)
            if tools and ("<tool_call>" in vis_from_raw or "<function=" in vis_from_raw):
                to_parse = (
                    vis_from_raw
                    if "<tool_call>" in vis_from_raw
                    else vis_from_raw.replace("<function=", "<tool_call><function=").replace(
                        "</function>", "</function></tool_call>"
                    )
                )
                parsed_tools, visible = parse_qwen35_tool_calls(to_parse, tools=tools)
            else:
                clean_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                visible, reasoning = split_thinking(clean_text)

        return LLMResponse(
            content=visible,
            raw_content=raw_text,
            reasoning_content=reasoning,
            tool_calls=parsed_tools,
            prompt_tokens=prompt_len,
            completion_tokens=len(gen_ids),
            latency_s=latency,
            model=self.config.name,
        )


def run_lora_smoke_test(model: Any, tokenizer: Any, *, seq_len: int = 512) -> dict[str, Any]:
    """Executa 1 passo real de `forward + backward` com LoRA no Qwen4 para validar VRAM no Colab."""
    import torch
    from peft import LoraConfig, get_peft_model

    print("\n=== SMOKE TEST LoRA (1 passo forward + backward) ===", flush=True)
    report: dict[str, Any] = {
        "target_modules_regex": QWEN4_LORA_TARGET_MODULES_REGEX,
        "seq_len": seq_len,
        "status": "unknown",
    }
    try:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False

        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            target_modules=QWEN4_LORA_TARGET_MODULES_REGEX,
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(model, lora_cfg)
        trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in peft_model.parameters())
        matched_names = [n for n, p in peft_model.named_parameters() if p.requires_grad]
        has_visual = any("visual" in n for n in matched_names)
        has_ple = any("ple" in n or "ngram" in n for n in matched_names)
        has_router = any(".mlp.gate." in n for n in matched_names)

        report.update(
            {
                "trainable_params": trainable,
                "total_params": total,
                "trainable_pct": round(100.0 * trainable / max(1, total), 4),
                "matched_lora_tensors": len(matched_names),
                "leaked_into_visual": has_visual,
                "leaked_into_ple": has_ple,
                "leaked_into_router": has_router,
                "sample_matched_modules": matched_names[:6],
            }
        )
        print(
            f"  Parâmetros treináveis: {trainable:,} ({report['trainable_pct']}%) | "
            f"visual={has_visual} ple={has_ple} router={has_router}",
            flush=True,
        )

        # Criar 1 exemplo real com máscara assistant-only
        messages = [
            {
                "role": "user",
                "content": "Explica brevemente em português europeu o que são as Aldeias Históricas de Portugal.",
            },
            {
                "role": "assistant",
                "content": (
                    "As Aldeias Históricas de Portugal formam uma rede de doze povoações "
                    "na Beira Interior — como Sortelha, Monsanto, Marialva e Almeida — "
                    "reconhecidas pelo património medieval, pelas muralhas de granito e pela "
                    "preservação da identidade rural portuguesa. " * 12
                ),
            },
        ]
        enc = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            reasoning_effort="off",
        )
        dev = model.model.language_model.embed_tokens.weight.device
        input_ids = enc["input_ids"][:, :seq_len].to(dev)
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask[:, :seq_len].to(dev)
        labels = input_ids.clone()
        # Mascarar metade inicial para simular assistant-only no smoke test
        labels[:, : max(1, input_ids.shape[1] // 3)] = -100

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)

        t0 = time.perf_counter()
        peft_model.train()
        out = peft_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss_val = float(out.loss.detach().cpu().item())
        out.loss.backward()
        step_s = time.perf_counter() - t0

        peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3) if torch.cuda.is_available() else 0.0
        report.update(
            {
                "status": "ok",
                "loss": round(loss_val, 4),
                "step_seconds": round(step_s, 2),
                "peak_vram_gib": round(peak_gb, 2),
            }
        )
        print(
            f"  [OK] 1 passo forward+backward concluído em {step_s:.2f}s | "
            f"loss={loss_val:.4f} | pico VRAM={peak_gb:.2f} GiB",
            flush=True,
        )

        # Limpar adaptador temporário da memória e restaurar modo inferência com KV-cache
        peft_model.zero_grad(set_to_none=True)
        if hasattr(peft_model, "unload"):
            peft_model.unload()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = True
        model.eval()
        del peft_model, out, input_ids, labels
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(f"  [ERRO] Smoke test LoRA falhou: {report['error']}", flush=True)
    return report


def _save_traces(path: Path, traces: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in traces:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL_ID, help="ID HF do modelo alvo.")
    ap.add_argument(
        "--load-mode",
        choices=["auto", "bf16_ple_cpu", "bf16_auto", "4bit_auto"],
        default="auto",
        help="Estratégia de carregamento (por omissão: auto consoante VRAM/RAM).",
    )
    ap.add_argument("--cache-dir", default=None, help="Diretório de cache HF (ex.: Google Drive).")
    ap.add_argument(
        "--benchmarks",
        default="pt_c,alba_mcq,cultura_viva,pt_exams,p3b3,tool_calling_pt,xstest_ptpt",
        help="Lista de benchmarks separada por vírgulas.",
    )
    ap.add_argument("--limit", type=int, default=None, help="Limitar itens por benchmark (smoke test).")
    ap.add_argument(
        "--reasoning-effort",
        choices=list(SUPPORTED_EFFORTS),
        default="off",
        help="Nível de reasoning_effort para os benchmarks (por omissão: off).",
    )
    ap.add_argument(
        "--math-reasoning-effort",
        choices=list(SUPPORTED_EFFORTS),
        default="high",
        help="Nível de reasoning_effort para math_500_pt (por omissão: high).",
    )
    ap.add_argument(
        "--system-prompt-mode",
        choices=["default", "distillation"],
        default="default",
        help="'default' (placar justo CAMÕES) ou 'distillation' (teto OPCD com system prompt pt-PT AO90).",
    )
    ap.add_argument("--p3b3-max-tokens", type=int, default=1024)
    ap.add_argument("--mcq-max-tokens", type=int, default=256)
    ap.add_argument("--math-max-tokens", type=int, default=1536)
    ap.add_argument(
        "--also-p3b3-ceiling",
        action="store_true",
        help="Após o baseline principal, correr P3B3@1024 com system prompt pt-PT AO90 (teto OPCD) sem recarregar pesos.",
    )
    ap.add_argument("--lora-smoke-test", action="store_true", help="Correr 1 passo forward+backward LoRA BF16.")
    ap.add_argument("--skip-eval", action="store_true", help="Não correr benchmarks (útil só com --lora-smoke-test).")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--colab-unassign", action="store_true", help="Desligar runtime Colab no final.")
    args = ap.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or (ROOT / "results" / f"qwen4_35b_{args.system_prompt_mode}_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    hw = inspect_hardware()
    model, tokenizer, eff_mode = load_qwen4_model_and_tokenizer(
        args.model, load_mode=args.load_mode, cache_dir=args.cache_dir
    )

    lora_report = None
    if args.lora_smoke_test:
        lora_report = run_lora_smoke_test(model, tokenizer)
        (out_dir / "lora_smoke_report.json").write_text(
            json.dumps(lora_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    if not args.skip_eval:
        sys_prompt = (
            DISTILLATION_SYSTEM_PROMPT_PTPT
            if args.system_prompt_mode == "distillation"
            else DEFAULT_PT_PT_SYSTEM_PROMPT
        )
        label = f"{args.model} ({eff_mode}, sp={args.system_prompt_mode}, eff={args.reasoning_effort})"
        bench_list = [b.strip() for b in args.benchmarks.split(",") if b.strip()]

        scoreboard: dict[str, Any] = {
            "model_name": label,
            "model_id": args.model,
            "load_mode": eff_mode,
            "system_prompt_mode": args.system_prompt_mode,
            "reasoning_effort": args.reasoning_effort,
            "hardware": hw,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "benchmarks": {},
        }

        eval_map = {
            "pt_c": (eval_pt_c, args.mcq_max_tokens, args.reasoning_effort, 0.0),
            "alba_mcq": (eval_alba_mcq, args.mcq_max_tokens, args.reasoning_effort, 0.0),
            "cultura_viva": (eval_cultura_viva, args.mcq_max_tokens, args.reasoning_effort, 0.0),
            "pt_exams": (eval_pt_exams, args.mcq_max_tokens, args.reasoning_effort, 0.0),
            "iave_clean": (eval_iave_clean, 512, args.reasoning_effort, 0.0),
            "p3b3": (eval_p3b3, args.p3b3_max_tokens, args.reasoning_effort, 0.0),
            "tool_calling_pt": (eval_tool_calling_pt, 512, args.reasoning_effort, 0.0),
            "xstest_ptpt": (eval_xstest_ptpt, 512, args.reasoning_effort, 0.0),
            "math_500_pt": (
                eval_math_500_pt,
                args.math_max_tokens,
                args.math_reasoning_effort,
                1.0 if args.math_reasoning_effort != "off" else 0.0,
            ),
        }

        for bname in bench_list:
            if bname not in eval_map:
                print(f"[WARN] Benchmark desconhecido ignorado: {bname}", flush=True)
                continue
            fn, b_max_tok, b_effort, b_temp = eval_map[bname]
            print(
                f"\n>>> A avaliar {bname} (limit={args.limit}, max_tokens={b_max_tok}, effort={b_effort})...",
                flush=True,
            )
            client = Qwen4LocalClient(
                model,
                tokenizer,
                name=label,
                reasoning_effort=b_effort,
                preserve_thinking=b_effort != "off",
                system_prompt=sys_prompt,
                max_tokens=b_max_tok,
                temperature=b_temp,
            )
            t0 = time.perf_counter()
            res = fn(client, limit=args.limit)
            elapsed = round(time.perf_counter() - t0, 1)

            _save_traces(out_dir / f"traces_{bname}.jsonl", res.traces)
            scoreboard["benchmarks"][bname] = {
                "status": res.status,
                "primary_metric_name": res.primary_metric_name,
                "primary_score": round(res.primary_score, 2) if res.primary_score is not None else None,
                "num_items": res.num_items,
                "elapsed_s": elapsed,
                "metrics": res.metrics,
                "note": res.note,
            }
            # Gravação incremental após cada benchmark (proteção contra queda de sessão Colab)
            (out_dir / "scoreboard.json").write_text(
                json.dumps(scoreboard, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"<<< {bname}: {res.primary_metric_name}={scoreboard['benchmarks'][bname]['primary_score']} "
                f"(n={res.num_items}, {elapsed}s)",
                flush=True,
            )

        if args.also_p3b3_ceiling:
            print("\n>>> A avaliar p3b3_teacher_ceiling (system prompt pt-PT AO90, mesma instância em GPU)...", flush=True)
            ceil_client = Qwen4LocalClient(
                model,
                tokenizer,
                name=f"{args.model} ({eff_mode}, sp=distillation, eff={args.reasoning_effort})",
                reasoning_effort=args.reasoning_effort,
                preserve_thinking=args.reasoning_effort != "off",
                system_prompt=DISTILLATION_SYSTEM_PROMPT_PTPT,
                max_tokens=args.p3b3_max_tokens,
                temperature=0.0,
            )
            t0 = time.perf_counter()
            res_c = eval_p3b3(ceil_client, limit=args.limit)
            elapsed_c = round(time.perf_counter() - t0, 1)
            _save_traces(out_dir / "traces_p3b3_teacher_ceiling.jsonl", res_c.traces)
            scoreboard["benchmarks"]["p3b3_teacher_ceiling"] = {
                "status": res_c.status,
                "primary_metric_name": res_c.primary_metric_name,
                "primary_score": round(res_c.primary_score, 2) if res_c.primary_score is not None else None,
                "num_items": res_c.num_items,
                "elapsed_s": elapsed_c,
                "metrics": res_c.metrics,
                "note": "P3B3@1024 com DISTILLATION_SYSTEM_PROMPT_PTPT (teto de professor OPCD).",
            }
            (out_dir / "scoreboard.json").write_text(
                json.dumps(scoreboard, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"<<< p3b3_teacher_ceiling: {res_c.primary_metric_name}={scoreboard['benchmarks']['p3b3_teacher_ceiling']['primary_score']} "
                f"(n={res_c.num_items}, {elapsed_c}s)",
                flush=True,
            )

        print(f"\n[CONCLUÍDO] Scoreboard e traces guardados em: {out_dir}", flush=True)

    if args.colab_unassign:
        try:
            from google.colab import runtime  # type: ignore[import-not-found]

            print("[COLAB] A desligar runtime GPU automaticamente...", flush=True)
            runtime.unassign()
        except Exception as exc:
            print(f"[COLAB] Não foi possível desligar runtime automaticamente: {exc}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
