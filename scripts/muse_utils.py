#!/usr/bin/env python3
r"""Utilitários partilhados para `meta-models/Muse-Glimmer-1.5-30B` (Fase 5 — Projeto CAMÕES).

Centraliza:
- Constantes de arquitetura e tokens especiais verificados em `config.json` / `tokenizer_config.json`.
- Expressão regular estrita para LoRA (`MUSE_LORA_TARGET_MODULES_REGEX`) ancorada exclusivamente
  a `model.language_model.layers.\d+` (0 fuga para `vision_tower` / `vision_adapter`).
- Carregador BF16 texto-só (`load_muse_bf16_text_gpu`) que descarta o encoder visual (~1,8B / ~4 GB)
  antes de mover para CUDA, baixando a pegada de ~59,6 GB para ~55,6 GB num único A100 80 GB.
- Renderizador SFT/DPO *assistant-only* (`render_muse_sft_example`) usando a máscara nativa
  `return_assistant_tokens_mask=True` do `chat_template.jinja` (tags `{%- generation %}`), com
  fallback determinístico verificado pelos tokens especiais `<|start|>`, `<|message|>`, `<|eot|>`,
  e data fixa (`current_date`) para reprodutibilidade total.
- Cálculo de *log-probs* e NLL por blocos (`chunked_sequence_logp_and_nll`) que reduz a VRAM de
  pico dos logits (`vocab_size=202_048`) de ~5,0 GB para ~0,4 GB em `seq_len=2048`.
- Construtor do comando oficial `vllm serve` para BF16 texto-só com parsers nativos `muse_glimmer`.
"""

from __future__ import annotations

import gc
from typing import Any

import torch
import torch.nn.functional as F

MUSE_MODEL_ID = "meta-models/Muse-Glimmer-1.5-30B"

# Tokens especiais verificados em `meta-models/Muse-Glimmer-1.5-30B/tokenizer_config.json`
MUSE_BOS_TOKEN_ID = 200000       # <|begin_of_text|>
MUSE_EOS_TOKEN_ID = 200001       # <|end_of_text|>
MUSE_EOM_TOKEN_ID = 200007       # <|eom|>
MUSE_EOT_TOKEN_ID = 200008       # <|eot|>
MUSE_PAD_TOKEN_ID = 200018       # <|finetune_right_pad|>
MUSE_START_TOKEN_ID = 200022     # <|start|>
MUSE_MESSAGE_TOKEN_ID = 200023   # <|message|>

MUSE_SUPPORTED_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh")

# Regex estrita: adapta TODAS as 8 projeções lineares das 52 camadas de texto
# (atenção com gating `self_attn.gate_proj` + q/k/v/o + SwiGLU MLP gate/up/down),
# garantindo 0 adaptação em `model.vision_tower`, `vision_adapter` ou `vision_projection`.
MUSE_LORA_TARGET_MODULES_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)|mlp\.(gate_proj|up_proj|down_proj))$"
)

# Data fixa para o `chat_template.jinja` do Muse-Glimmer-1.5 (reprodutibilidade entre dias)
MUSE_DEFAULT_TRAIN_DATE = "2026-12-21"

# System prompt pt-PT AO90 breve e conciso para destilação (Proposta 3 — Ciclo 3)
MUSE_BRIEF_PTPT_SYSTEM_PROMPT = (
    "És um assistente útil que responde sempre em Português Europeu (pt-PT) segundo o Acordo Ortográfico de 1990. "
    "Mantém o registo do utilizador («tu» ou formal) de forma estritamente consistente do princípio ao fim, "
    "sem misturar pessoas gramaticais nem usar vocabulário ou construções do Brasil. "
    "Sê direto, claro e conciso: vai logo ao essencial, evita repetições, introduções longas e listas desnecessárias, "
    "dando respostas completas mas cerca de 30% a 40% mais curtas e fáceis de ler."
)


def normalize_muse_effort(effort: str | None) -> str:
    """Mapeia `reasoning_effort` do pipeline CAMÕES para os níveis nativos do Muse (`low..xhigh`)."""
    eff = (effort or "low").strip().lower()
    if eff in {"off", "none", ""}:
        return "low"
    if eff not in MUSE_SUPPORTED_EFFORTS:
        return "low"
    return eff


def unwrap_text_tokenizer(tokenizer_or_processor: Any) -> Any:
    """Extrai o tokenizer de texto caso o objeto carregado seja `MuseGlimmerProcessor`."""
    return getattr(tokenizer_or_processor, "tokenizer", tokenizer_or_processor)


def build_muse_vllm_serve_command(
    model_id: str = MUSE_MODEL_ID,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.92,
    dtype: str = "bfloat16",
    text_only: bool = True,
    lora_modules: dict[str, str] | None = None,
    max_lora_rank: int = 64,
) -> list[str]:
    """Constrói o comando oficial `vllm serve` para `Muse-Glimmer-1.5-30B` em 1× A100 80 GB."""
    cmd = [
        "vllm",
        "serve",
        model_id,
        "--host",
        host,
        "--port",
        str(port),
        "--dtype",
        dtype,
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--generation-config",
        "auto",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "muse_glimmer",
        "--reasoning-parser",
        "muse_glimmer",
    ]
    if text_only:
        cmd.append("--language-model-only")
    if lora_modules:
        cmd.extend(["--enable-lora", "--max-lora-rank", str(max_lora_rank), "--lora-modules"])
        for name, path in lora_modules.items():
            cmd.append(f"{name}={path}")
    return cmd


def load_muse_bf16_text_gpu(
    model_id: str = MUSE_MODEL_ID,
    *,
    device: str = "cuda:0",
    drop_vision: bool = True,
) -> tuple[Any, Any]:
    """Carrega `Muse-Glimmer-1.5-30B` em BF16 puro, descartando o encoder visual (~4 GB VRAM)."""
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # Carregar primeiro em CPU em BF16 puro para podermos podar o encoder visual antes de mover
    # para CUDA (evita pico de ~60 GB na GPU durante o carregamento).
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map=None,
    )
    if drop_vision and hasattr(model, "model"):
        for attr in ("vision_tower", "vision_adapter", "vision_projection", "perception_emb_norm"):
            if hasattr(model.model, attr):
                delattr(model.model, attr)
        gc.collect()

    model = model.to(device)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return model, tokenizer


def load_text_model_bf16(
    model_id: str = MUSE_MODEL_ID,
    *,
    device: str | None = None,
    drop_vision: bool = True,
) -> tuple[Any, Any]:
    """Carrega `Muse-Glimmer-1.5-30B` (BF16 texto-só) ou qualquer modelo causal genérico (para testes CPU/MPS)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if device is None:
        if torch.cuda.is_available():
            device = "cuda:0"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    cfg = AutoConfig.from_pretrained(model_id)
    is_multimodal = hasattr(cfg, "vision_config") or hasattr(cfg, "text_config")
    if is_multimodal:
        return load_muse_bf16_text_gpu(model_id, device=device, drop_vision=drop_vision)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, low_cpu_mem_usage=True)
    model = model.to(device)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return model, tokenizer


def get_text_backbone_meta(model: Any) -> dict[str, Any]:
    """Devolve metadados unificados do tronco de texto para Muse-Glimmer-1.5 e modelos causais genéricos."""
    base = model.base_model.model if hasattr(model, "base_model") and hasattr(model.base_model, "model") else model
    is_muse = hasattr(base, "model") and hasattr(base.model, "language_model")
    if is_muse:
        embed_param = base.model.language_model.embed_tokens.weight
        text_cfg = base.config.text_config
        target_modules: Any = MUSE_LORA_TARGET_MODULES_REGEX
    else:
        embed_param = base.get_input_embeddings().weight
        text_cfg = base.config
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
    return {
        "base_gen_model": base,
        "backbone": base.model if hasattr(base, "model") else base,
        "lm_head": base.lm_head,
        "device": embed_param.device,
        "output_multiplier": float(getattr(text_cfg, "output_multiplier", 1.0)),
        "final_logit_softcapping": getattr(text_cfg, "final_logit_softcapping", None),
        "lora_target_modules": target_modules,
        "is_muse": is_muse,
    }


def mask_muse_assistant_spans_by_tokens(
    input_ids: list[int],
    tokenizer: Any,
    *,
    start_id: int = MUSE_START_TOKEN_ID,
    eot_id: int = MUSE_EOT_TOKEN_ID,
    eom_id: int = MUSE_EOM_TOKEN_ID,
) -> list[int]:
    """Fallback determinístico de máscara *assistant-only* para o template nativo do Muse.

    O `chat_template.jinja` do Muse envolve cada turno do assistente em:
      `<|start|>assistant to=<recipient><|message|><body><|eom|>` (opcional: `self`, `commentary`, tool)
      ... terminando com `<|eot|>`.
    O prompt de geração (`add_generation_prompt=True`) termina em `<|start|>assistant`, pelo que
    os tokens treináveis de cada bloco do assistente incluem `<|start|>assistant ... <|eot|>`
    (ou a partir de `to=` até `<|eot|>`, alinhado com `{%- generation %}...{%- endgeneration %}`).
    """
    tok = unwrap_text_tokenizer(tokenizer)
    asst_toks = tok.encode("assistant", add_special_tokens=False)
    labels = [-100] * len(input_ids)
    n = len(input_ids)
    alen = len(asst_toks)
    i = 0
    while i < n:
        if input_ids[i] == start_id and input_ids[i + 1 : i + 1 + alen] == asst_toks:
            # Alinhado com `{%- generation %}`: inclui desde `<|start|>assistant...` até `<|eot|>` ou `<|eom|>`
            j = i
            while j < n:
                labels[j] = input_ids[j]
                if input_ids[j] in (eot_id, eom_id):
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1
    return labels


def _clean_messages_for_muse(record: dict[str, Any]) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    for m in record["messages"]:
        clean: dict[str, Any] = {"role": m["role"], "content": m.get("content", "")}
        if m.get("reasoning_content"):
            clean["reasoning_content"] = m["reasoning_content"]
        elif m.get("reasoning"):
            clean["reasoning_content"] = m["reasoning"]
        if m.get("tool_calls"):
            clean["tool_calls"] = m["tool_calls"]
        if m.get("tool_call_id"):
            clean["tool_call_id"] = m["tool_call_id"]
        if m.get("name"):
            clean["name"] = m["name"]
        msgs.append(clean)
    return msgs


def render_muse_sft_example(
    tokenizer: Any,
    record: dict[str, Any],
    *,
    max_seq_len: int = 2048,
    fixed_current_date: str = MUSE_DEFAULT_TRAIN_DATE,
) -> dict[str, Any] | None:
    """Renderiza 1 exemplo SFT para `Muse-Glimmer-1.5-30B` com máscara estrita *assistant-only*."""
    tok = unwrap_text_tokenizer(tokenizer)
    messages = _clean_messages_for_muse(record)
    tools = record.get("tools") or None
    effort = normalize_muse_effort(record.get("reasoning_effort"))

    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": False,
        "reasoning_effort": effort,
        "current_date": fixed_current_date,
    }
    if tools:
        kwargs["tools"] = tools

    used_native_mask = False
    input_ids: list[int]
    labels: list[int]

    try:
        out = tok.apply_chat_template(
            messages,
            return_dict=True,
            return_assistant_tokens_mask=True,
            **kwargs,
        )
        ids_raw = out["input_ids"]
        if isinstance(ids_raw, list) and ids_raw and isinstance(ids_raw[0], list):
            ids_raw = ids_raw[0]
        input_ids = [int(x) for x in ids_raw]
        mask = out.get("assistant_masks")
        if mask is not None:
            if isinstance(mask, list) and mask and isinstance(mask[0], list):
                mask = mask[0]
            labels = [t if int(m) == 1 else -100 for t, m in zip(input_ids, mask, strict=True)]
            used_native_mask = True
        else:
            labels = mask_muse_assistant_spans_by_tokens(input_ids, tok)
    except Exception:
        out = tok.apply_chat_template(messages, **kwargs)
        if isinstance(out, dict):
            out = out["input_ids"]
        if isinstance(out, list) and out and isinstance(out[0], list):
            out = out[0]
        input_ids = [int(x) for x in out]
        labels = mask_muse_assistant_spans_by_tokens(input_ids, tok)

    if len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        labels = labels[:max_seq_len]

    trainable_tokens = sum(1 for x in labels if x != -100)
    masked_tokens = sum(1 for x in labels if x == -100)
    if trainable_tokens < 4 or masked_tokens < 4:
        return None

    return {
        "task_id": record.get("task_id", ""),
        "input_ids": input_ids,
        "labels": labels,
        "trainable_tokens": trainable_tokens,
        "masked_tokens": masked_tokens,
        "used_native_mask": used_native_mask,
        "effort": effort,
        "has_tools": bool(tools),
    }


def isolate_last_assistant_turn_labels(labels: list[int]) -> list[int]:
    """Em conversas multi-turno DPO, mascara todos os turnos anteriores deixando só o último turno."""
    # Encontra a última transição `-100 -> != -100` (início do último bloco do assistente).
    # Se o último turno tiver vários sub-blocos (`to=self<|eom|><|start|>assistant to=user<|eot|>`),
    # eles são contíguos dentro do mesmo `{%- generation %}...{%- endgeneration %}`, logo há
    # apenas uma transição `-100 -> != -100` para todo o turno final do assistente!
    last_start = 0
    for i in range(1, len(labels)):
        if labels[i] != -100 and labels[i - 1] == -100:
            last_start = i
    return [-100 if i < last_start else v for i, v in enumerate(labels)]


def mask_muse_dpo_response_body_only(
    input_ids: list[int],
    labels: list[int],
    *,
    message_token_id: int = MUSE_MESSAGE_TOKEN_ID,
    tokenizer: Any | None = None,
) -> list[int]:
    """Isola o último turno do assistente e mascara o cabeçalho até ao último `<|message|>` a `-100`.

    Corrige o bug identificado na auditoria do Ciclo 1 (`docs/PHASE5_V01_BLIND_AUDIT.md` §6):
    sem isto, as *labels* DPO incluíam `<|start|>assistant to=user<|message|>` sem bloco `to=self`
    antes, ensinando o modelo a saltar o raciocínio nativo.
    """
    if tokenizer is not None:
        tok = unwrap_text_tokenizer(tokenizer)
        cand = tok.convert_tokens_to_ids("<|message|>")
        if isinstance(cand, int) and cand >= 0 and cand != getattr(tok, "unk_token_id", -1):
            message_token_id = cand
    isolated = isolate_last_assistant_turn_labels(labels)
    last_msg_idx = -1
    for i, (tid, lbl) in enumerate(zip(input_ids, isolated, strict=True)):
        if lbl != -100 and tid == message_token_id:
            last_msg_idx = i
    if last_msg_idx == -1:
        # Fallback: procurar o último `<|message|>` na sequência inteira
        for i in range(len(input_ids) - 1, -1, -1):
            if input_ids[i] == message_token_id:
                last_msg_idx = i
                break
    if last_msg_idx == -1:
        return isolated
    return [-100 if i <= last_msg_idx else v for i, v in enumerate(isolated)]


def chunked_sequence_logp_and_nll(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calcula `(weighted_logp_sum, raw_logp_sum, mean_nll)` em blocos sem explodir VRAM.

    Com `vocab_size = 202_048`, converter `(1, 2048, 202048)` inteiro para FP32 consome ~5 GB;
    processar em blocos de `chunk_size=256` mantém o pico abaixo de ~0,4 GB com resultado
    numericamente idêntico ao `log_softmax` completo em FP32.
    """
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    shift_weights = weights[:, 1:] if weights is not None else None

    seq_len = shift_labels.size(1)
    weighted_logp = torch.zeros((), dtype=torch.float32, device=logits.device)
    raw_logp = torch.zeros((), dtype=torch.float32, device=logits.device)
    tok_count = torch.zeros((), dtype=torch.float32, device=logits.device)

    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        lbl_chunk = shift_labels[:, start:end]
        mask_chunk = lbl_chunk != -100
        if not bool(mask_chunk.any().item()):
            continue
        logits_chunk = shift_logits[:, start:end, :].float()
        safe_lbl = lbl_chunk.clamp(min=0)
        # -cross_entropy(reduction='none') é exatamente per-token log_softmax gather, mas fundido!
        nll_chunk = F.cross_entropy(
            logits_chunk.reshape(-1, logits_chunk.size(-1)),
            safe_lbl.reshape(-1),
            reduction="none",
        ).reshape_as(safe_lbl)
        per_tok_logp = -nll_chunk * mask_chunk.float()
        raw_logp = raw_logp + per_tok_logp.sum()
        tok_count = tok_count + mask_chunk.float().sum()
        if shift_weights is not None:
            w_chunk = shift_weights[:, start:end].float()
            weighted_logp = weighted_logp + (per_tok_logp * w_chunk).sum()
        else:
            weighted_logp = weighted_logp + per_tok_logp.sum()

    mean_nll = -raw_logp / tok_count.clamp(min=1.0)
    return weighted_logp, raw_logp, mean_nll


def align_student_teacher_response_positions(
    student_ids: list[int],
    student_labels: list[int],
    teacher_ids: list[int],
    teacher_labels: list[int],
) -> tuple[list[int], list[int], list[int]]:
    """Alinha exatamente as posições preditoras `(s_pred_pos, t_pred_pos, target_token_ids)` entre aluno e professor.

    Permite prefixos de tamanhos diferentes (ex.: aluno sem *system prompt* vs professor com *system prompt* breve)
    garantindo alinhamento token-a-token exato na resposta ativa. Se houver uma fusão de fronteira no 1.º token,
    alinha pelo sufixo exato mais longo em comum.
    """
    s_pos = [i - 1 for i in range(1, len(student_labels)) if student_labels[i] != -100]
    t_pos = [i - 1 for i in range(1, len(teacher_labels)) if teacher_labels[i] != -100]
    s_toks = [student_ids[p + 1] for p in s_pos]
    t_toks = [teacher_ids[p + 1] for p in t_pos]

    if s_toks == t_toks:
        return s_pos, t_pos, s_toks

    # Alinhamento exato pelo sufixo comum (tolera diferença de fronteira no 1.º token do turno)
    k = 0
    max_k = min(len(s_toks), len(t_toks))
    while k < max_k and s_toks[len(s_toks) - 1 - k] == t_toks[len(t_toks) - 1 - k]:
        k += 1
    if k < 4:
        return [], [], []
    return s_pos[-k:], t_pos[-k:], s_toks[-k:]


def chunked_muse_kl_distill_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    lm_head: torch.nn.Module,
    student_pred_positions: list[int],
    teacher_pred_positions: list[int],
    target_token_ids: list[int],
    *,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float | None = None,
    mode: str = "reverse_kl",
    temperature: float = 1.0,
    sft_alpha: float = 0.0,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calcula perda OPCD (`reverse_kl`, `forward_kl` ou `jsd`) + NLL opcional em blocos de baixa VRAM.

    Evita materializar `(1, seq_len, vocab_size)` em FP32 para `vocab_size=202_048`.
    Devolve `(total_loss, mean_kl, mean_nll)`.
    """
    n_tok = len(target_token_ids)
    if n_tok == 0:
        z = torch.zeros((), dtype=torch.float32, device=student_hidden.device, requires_grad=True)
        return z, z.detach(), z.detach()

    dev = student_hidden.device
    s_idx = torch.tensor(student_pred_positions, dtype=torch.long, device=dev)
    t_idx = torch.tensor(teacher_pred_positions, dtype=torch.long, device=dev)
    tgt = torch.tensor(target_token_ids, dtype=torch.long, device=dev)

    s_act = student_hidden[0, s_idx, :]  # (M, D)
    t_act = teacher_hidden[0, t_idx, :].detach()  # (M, D)

    def _proj(h: torch.Tensor) -> torch.Tensor:
        lg = lm_head(h)
        if output_multiplier is not None and output_multiplier != 1.0:
            lg = lg * output_multiplier
        if final_logit_softcapping is not None and final_logit_softcapping > 0:
            lg = torch.tanh(lg / final_logit_softcapping) * final_logit_softcapping
        return lg.float() / float(temperature)

    kl_sum = torch.zeros((), dtype=torch.float32, device=dev)
    nll_sum = torch.zeros((), dtype=torch.float32, device=dev)

    for start in range(0, n_tok, chunk_size):
        end = min(n_tok, start + chunk_size)
        s_lg = _proj(s_act[start:end])
        with torch.no_grad():
            t_lg = _proj(t_act[start:end])
            log_pt = F.log_softmax(t_lg, dim=-1)
        log_ps = F.log_softmax(s_lg, dim=-1)

        if mode == "reverse_kl":
            ps = log_ps.exp()
            kl_c = (ps * (log_ps - log_pt)).sum(dim=-1)
        elif mode == "forward_kl":
            pt = log_pt.exp()
            kl_c = (pt * (log_pt - log_ps)).sum(dim=-1)
        elif mode == "jsd":
            ps = log_ps.exp()
            pt = log_pt.exp()
            m_prob = 0.5 * (ps + pt)
            log_m = torch.log(m_prob.clamp(min=1e-12))
            kl_c = 0.5 * ((ps * (log_ps - log_m)).sum(dim=-1) + (pt * (log_pt - log_m)).sum(dim=-1))
        else:
            raise ValueError(f"Modo KL desconhecido: {mode!r}")

        kl_sum = kl_sum + kl_c.sum()
        nll_c = F.cross_entropy(s_lg, tgt[start:end], reduction="sum")
        nll_sum = nll_sum + nll_c

    mean_kl = (kl_sum / float(n_tok)) * (float(temperature) ** 2)
    mean_nll = nll_sum / float(n_tok)
    total = mean_kl + float(sft_alpha) * mean_nll
    return total, mean_kl.detach(), mean_nll.detach()


def chunked_sft_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Loss SFT (cross-entropy média sobre `labels != -100`) em blocos de baixa VRAM."""
    _, _, mean_nll = chunked_sequence_logp_and_nll(logits, labels, chunk_size=chunk_size)
    return mean_nll


def chunked_muse_lm_head_logp_and_nll(
    hidden_states: torch.Tensor,
    lm_head: torch.nn.Module,
    labels: torch.Tensor,
    *,
    output_multiplier: float = 0.19611613513818404,
    final_logit_softcapping: float | None = 20.0,
    weights: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Projeta `lm_head` + softcapping nativo do Muse + log-prob APENAS nos blocos ativos.

    Evita materializar 5× tensores `(1, seq_len, 202_048)` no grafo autograd de
    `MuseGlimmerForConditionalGeneration.forward()` (poupa ~4,5 GB de VRAM em `seq_len=2048`
    e salta 100% dos tokens mascarados do prompt!). Numericamente idêntico ao `forward()` oficial:
      `logits = T * tanh((lm_head(h) * output_multiplier) / T)`.
    """
    shift_hidden = hidden_states[:, :-1, :]
    shift_labels = labels[:, 1:]
    shift_weights = weights[:, 1:] if weights is not None else None

    seq_len = shift_labels.size(1)
    weighted_logp = torch.zeros((), dtype=torch.float32, device=hidden_states.device)
    raw_logp = torch.zeros((), dtype=torch.float32, device=hidden_states.device)
    tok_count = torch.zeros((), dtype=torch.float32, device=hidden_states.device)

    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        lbl_chunk = shift_labels[:, start:end]
        mask_chunk = lbl_chunk != -100
        if not bool(mask_chunk.any().item()):
            continue
        h_chunk = shift_hidden[:, start:end, :]
        logits_chunk = lm_head(h_chunk)
        if output_multiplier is not None and output_multiplier != 1.0:
            logits_chunk = logits_chunk * output_multiplier
        if final_logit_softcapping is not None and final_logit_softcapping > 0:
            logits_chunk = torch.tanh(logits_chunk / final_logit_softcapping) * final_logit_softcapping
        logits_fp32 = logits_chunk.float()
        safe_lbl = lbl_chunk.clamp(min=0)
        nll_chunk = F.cross_entropy(
            logits_fp32.reshape(-1, logits_fp32.size(-1)),
            safe_lbl.reshape(-1),
            reduction="none",
        ).reshape_as(safe_lbl)
        per_tok_logp = -nll_chunk * mask_chunk.float()
        raw_logp = raw_logp + per_tok_logp.sum()
        tok_count = tok_count + mask_chunk.float().sum()
        if shift_weights is not None:
            w_chunk = shift_weights[:, start:end].float()
            weighted_logp = weighted_logp + (per_tok_logp * w_chunk).sum()
        else:
            weighted_logp = weighted_logp + per_tok_logp.sum()

    mean_nll = -raw_logp / tok_count.clamp(min=1.0)
    return weighted_logp, raw_logp, mean_nll


def align_student_teacher_response_positions(
    student_ids: list[int],
    student_labels: list[int],
    teacher_ids: list[int],
    teacher_labels: list[int],
) -> tuple[list[int], list[int], list[int]]:
    """Alinha exatamente as posições preditoras `(s_pred_pos, t_pred_pos, target_token_ids)` entre aluno e professor.

    Permite prefixos de tamanhos diferentes (ex.: aluno sem *system prompt* vs professor com *system prompt* breve)
    garantindo alinhamento token-a-token exato na resposta ativa. Se houver uma fusão de fronteira no 1.º token,
    alinha pelo sufixo exato mais longo em comum.
    """
    s_pos = [i - 1 for i in range(1, len(student_labels)) if student_labels[i] != -100]
    t_pos = [i - 1 for i in range(1, len(teacher_labels)) if teacher_labels[i] != -100]
    s_toks = [student_ids[p + 1] for p in s_pos]
    t_toks = [teacher_ids[p + 1] for p in t_pos]

    if s_toks == t_toks:
        return s_pos, t_pos, s_toks

    # Alinhamento exato pelo sufixo comum (tolera diferença de fronteira no 1.º token do turno)
    k = 0
    max_k = min(len(s_toks), len(t_toks))
    while k < max_k and s_toks[len(s_toks) - 1 - k] == t_toks[len(t_toks) - 1 - k]:
        k += 1
    if k < 4:
        return [], [], []
    return s_pos[-k:], t_pos[-k:], s_toks[-k:]


def chunked_muse_kl_distill_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    lm_head: torch.nn.Module,
    student_pred_positions: list[int],
    teacher_pred_positions: list[int],
    target_token_ids: list[int],
    *,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float | None = None,
    mode: str = "reverse_kl",
    temperature: float = 1.0,
    sft_alpha: float = 0.0,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calcula perda OPCD (`reverse_kl`, `forward_kl` ou `jsd`) + NLL opcional em blocos de baixa VRAM.

    Evita materializar `(1, seq_len, vocab_size)` em FP32 para `vocab_size=202_048`.
    Devolve `(total_loss, mean_kl, mean_nll)`.
    """
    n_tok = len(target_token_ids)
    if n_tok == 0:
        z = torch.zeros((), dtype=torch.float32, device=student_hidden.device, requires_grad=True)
        return z, z.detach(), z.detach()

    dev = student_hidden.device
    s_idx = torch.tensor(student_pred_positions, dtype=torch.long, device=dev)
    t_idx = torch.tensor(teacher_pred_positions, dtype=torch.long, device=dev)
    tgt = torch.tensor(target_token_ids, dtype=torch.long, device=dev)

    s_act = student_hidden[0, s_idx, :]  # (M, D)
    t_act = teacher_hidden[0, t_idx, :].detach()  # (M, D)

    def _proj(h: torch.Tensor) -> torch.Tensor:
        lg = lm_head(h)
        if output_multiplier is not None and output_multiplier != 1.0:
            lg = lg * output_multiplier
        if final_logit_softcapping is not None and final_logit_softcapping > 0:
            lg = torch.tanh(lg / final_logit_softcapping) * final_logit_softcapping
        return lg.float() / float(temperature)

    kl_sum = torch.zeros((), dtype=torch.float32, device=dev)
    nll_sum = torch.zeros((), dtype=torch.float32, device=dev)

    for start in range(0, n_tok, chunk_size):
        end = min(n_tok, start + chunk_size)
        s_lg = _proj(s_act[start:end])
        with torch.no_grad():
            t_lg = _proj(t_act[start:end])
            log_pt = F.log_softmax(t_lg, dim=-1)
        log_ps = F.log_softmax(s_lg, dim=-1)

        if mode == "reverse_kl":
            ps = log_ps.exp()
            kl_c = (ps * (log_ps - log_pt)).sum(dim=-1)
        elif mode == "forward_kl":
            pt = log_pt.exp()
            kl_c = (pt * (log_pt - log_ps)).sum(dim=-1)
        elif mode == "jsd":
            ps = log_ps.exp()
            pt = log_pt.exp()
            m_prob = 0.5 * (ps + pt)
            log_m = torch.log(m_prob.clamp(min=1e-12))
            kl_c = 0.5 * ((ps * (log_ps - log_m)).sum(dim=-1) + (pt * (log_pt - log_m)).sum(dim=-1))
        else:
            raise ValueError(f"Modo KL desconhecido: {mode!r}")

        kl_sum = kl_sum + kl_c.sum()
        nll_c = F.cross_entropy(s_lg, tgt[start:end], reduction="sum")
        nll_sum = nll_sum + nll_c

    mean_kl = (kl_sum / float(n_tok)) * (float(temperature) ** 2)
    mean_nll = nll_sum / float(n_tok)
    total = mean_kl + float(sft_alpha) * mean_nll
    return total, mean_kl.detach(), mean_nll.detach()
