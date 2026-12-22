#!/usr/bin/env python3
"""Treino BF16 LoRA DPO+RPO (com suporte a Token-Focused Minimal-Edit DPO) para `Muse-Glimmer-1.5-30B`.

Arquitetura desenhada para 1× A100 80 GB (~55,6 GB texto-só + ~6–8 GB treino):
1. Carrega `Muse-Glimmer-1.5-30B` em BF16 puro com `vision_tower` descartado.
2. Se `--sft-adapter` for fornecido, funde o adaptador SFT **in-place** em GPU/RAM (0 GB extra
   de disco/VRAM, ancorando exatamente o KL do DPO ao checkpoint SFT). Também suporta **DPO direto
   sobre o Base** (`--sft-adapter` omitido).
3. Pré-calcula `ref_weighted_logp` e `ref_raw_logp` UMA SÓ VEZ antes de anexar o LoRA DPO (poupa
   50% do tempo de treino e evita 2 *forward passes* por par!).
4. Suporta tanto DPO+RPO padrão (`--diff-bg-weight 1.0`) como **Token-Focused Minimal-Edit DPO+RPO**
   (`--diff-bg-weight 0.15`), concentrando o gradiente de preferência nos *spans* onde `chosen` e
   `rejected` diferem (ex.: `abobrinha → curgete`, `pára → para`, `porcelanato → grés porcelânico`)
   enquanto a âncora RPO (`rpo_alpha * nll_chosen`) mantém a distribuição global intacta sobre toda
   a resposta `chosen` (zero *likelihood displacement* / zero perda de inteligência).
5. Proteção anti-over-optimization (`--max-margin-guard`) + logs de `rewards/margins` e
   `raw_margins`, mais `chunked_sequence_logp_and_nll` (pico de loss < 0,4 GB VRAM).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from camoes.data.minimal_edit_dpo import build_token_diff_weights  # noqa: E402
from merge_qwen4_lora_for_vllm import _load_lora_deltas  # noqa: E402
from muse_utils import (  # noqa: E402
    MUSE_DEFAULT_TRAIN_DATE,
    MUSE_LORA_TARGET_MODULES_REGEX,
    MUSE_MODEL_ID,
    chunked_muse_lm_head_logp_and_nll,
    get_text_backbone_meta,
    load_text_model_bf16,
    mask_muse_dpo_response_body_only,
    render_muse_sft_example,
)


def apply_lora_adapter_inplace(model: Any, adapter_dir: Path) -> int:
    """Funde um adaptador LoRA diretamente nos pesos do modelo em VRAM/RAM sem `dispatch_model`."""
    deltas = _load_lora_deltas(adapter_dir)
    if not deltas:
        raise RuntimeError(f"Nenhum peso LoRA encontrado em {adapter_dir}")
    params = dict(model.named_parameters())
    applied = 0
    with torch.no_grad():
        for base_key, (lora_a, lora_b, scale) in deltas.items():
            target_key = None
            if base_key in params:
                target_key = base_key
            elif base_key.startswith("model.") and base_key[len("model.") :] in params:
                target_key = base_key[len("model.") :]
            elif f"model.{base_key}" in params:
                target_key = f"model.{base_key}"
            if target_key is None:
                raise KeyError(f"Parâmetro LoRA {base_key} não encontrado no modelo!")
            p = params[target_key]
            dev = p.device
            orig_dtype = p.dtype
            delta = scale * (lora_b.to(device=dev, dtype=torch.float32) @ lora_a.to(device=dev, dtype=torch.float32))
            p.data.copy_((p.data.float() + delta).to(orig_dtype))
            applied += 1
    return applied


def _make_optimizer(params: list[torch.nn.Parameter], *, lr: float, weight_decay: float, kind: str) -> tuple[Any, str]:
    if kind == "adamw8bit":
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay), "AdamW8bit"
        except Exception as exc:
            print(f"[WARN] AdamW8bit indisponível ({exc}); fallback para torch.optim.AdamW.", flush=True)
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay), "AdamW"


def _render_muse_dpo_pair(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    max_seq_len: int = 1792,
    fixed_date: str = MUSE_DEFAULT_TRAIN_DATE,
    diff_bg_weight: float = 1.0,
    diff_context_window: int = 1,
) -> dict[str, Any] | None:
    prompt_msgs = list(row["messages_prompt"])
    chosen_txt = str(row["chosen"]).strip()
    rejected_txt = str(row["rejected"]).strip()
    if not prompt_msgs or not chosen_txt or not rejected_txt or chosen_txt == rejected_txt:
        return None

    effort = row.get("reasoning_effort", "low")
    ch_rec = {
        "task_id": row.get("task_id", ""),
        "messages": prompt_msgs + [{"role": "assistant", "content": chosen_txt}],
        "reasoning_effort": effort,
    }
    rej_rec = {
        "task_id": row.get("task_id", ""),
        "messages": prompt_msgs + [{"role": "assistant", "content": rejected_txt}],
        "reasoning_effort": effort,
    }
    ch_ex = render_muse_sft_example(tokenizer, ch_rec, max_seq_len=max_seq_len, fixed_current_date=fixed_date)
    rej_ex = render_muse_sft_example(tokenizer, rej_rec, max_seq_len=max_seq_len, fixed_current_date=fixed_date)
    if ch_ex is None or rej_ex is None:
        return None

    ch_labels = mask_muse_dpo_response_body_only(ch_ex["input_ids"], ch_ex["labels"], tokenizer=tokenizer)
    rej_labels = mask_muse_dpo_response_body_only(rej_ex["input_ids"], rej_ex["labels"], tokenizer=tokenizer)
    if sum(1 for x in ch_labels if x != -100) < 4 or sum(1 for x in rej_labels if x != -100) < 4:
        return None

    c_weights, r_weights, diff_stats = build_token_diff_weights(
        ch_ex["input_ids"],
        rej_ex["input_ids"],
        chosen_labels=ch_labels,
        rejected_labels=rej_labels,
        bg_weight=diff_bg_weight,
        context_window=diff_context_window,
    )
    # Descartar pares onde a edição caiu fora da janela `max_seq_len` (0 tokens editados visíveis!)
    if diff_stats["chosen_diff_tokens"] == 0 and diff_stats["rejected_diff_tokens"] == 0:
        return None
    edited_tokens = max(
        1.0,
        0.5 * (float(diff_stats["chosen_diff_tokens"]) + float(diff_stats["rejected_diff_tokens"])),
    )
    return {
        "task_id": row.get("task_id", ""),
        "chosen_ids": ch_ex["input_ids"],
        "chosen_labels": ch_labels,
        "chosen_weights": c_weights,
        "rejected_ids": rej_ex["input_ids"],
        "rejected_labels": rej_labels,
        "rejected_weights": r_weights,
        "diff_stats": diff_stats,
        "edited_tokens": edited_tokens,
        "reason": row.get("reason", ""),
    }


def _evaluate_dpo_val_pairs(
    base_gen_model: Any,
    val_pairs: list[dict[str, Any]],
    *,
    dev: torch.device,
    out_mult: float,
    softcap: float | None,
    beta: float,
    chunk_size: int,
) -> dict[str, float]:
    """Avalia o conjunto fixo de validação DPO sem gradiente e devolve margem por token editado e rewards/chosen."""
    was_training = base_gen_model.training
    base_gen_model.eval()
    margins: list[float] = []
    margins_per_tok: list[float] = []
    rw_cs: list[float] = []
    rw_rs: list[float] = []
    hits = 0
    with torch.no_grad():
        for p in val_pairs:
            c_ids = torch.tensor([p["chosen_ids"]], dtype=torch.long, device=dev)
            c_lbl = torch.tensor([p["chosen_labels"]], dtype=torch.long, device=dev)
            c_w = torch.tensor([p["chosen_weights"]], dtype=torch.float32, device=dev)
            r_ids = torch.tensor([p["rejected_ids"]], dtype=torch.long, device=dev)
            r_lbl = torch.tensor([p["rejected_labels"]], dtype=torch.long, device=dev)
            r_w = torch.tensor([p["rejected_weights"]], dtype=torch.float32, device=dev)

            c_out = base_gen_model.model(input_ids=c_ids, attention_mask=torch.ones_like(c_ids), use_cache=False)
            pol_cw, _, _ = chunked_muse_lm_head_logp_and_nll(
                c_out.last_hidden_state,
                base_gen_model.lm_head,
                c_lbl,
                output_multiplier=out_mult,
                final_logit_softcapping=softcap,
                weights=c_w,
                chunk_size=chunk_size,
            )
            del c_out

            r_out = base_gen_model.model(input_ids=r_ids, attention_mask=torch.ones_like(r_ids), use_cache=False)
            pol_rw, _, _ = chunked_muse_lm_head_logp_and_nll(
                r_out.last_hidden_state,
                base_gen_model.lm_head,
                r_lbl,
                output_multiplier=out_mult,
                final_logit_softcapping=softcap,
                weights=r_w,
                chunk_size=chunk_size,
            )
            del r_out

            rw_c = beta * (float(pol_cw.cpu().item()) - p["ref_chosen_wlogp"])
            rw_r = beta * (float(pol_rw.cpu().item()) - p["ref_rejected_wlogp"])
            m = rw_c - rw_r
            margins.append(m)
            margins_per_tok.append(m / max(1.0, float(p.get("edited_tokens", 1.0))))
            rw_cs.append(rw_c)
            rw_rs.append(rw_r)
            if m > 0.0:
                hits += 1
            del c_ids, c_lbl, c_w, r_ids, r_lbl, r_w
    if was_training:
        base_gen_model.train()
    n = max(1, len(val_pairs))
    return {
        "val_margin": round(sum(margins) / n, 4),
        "val_margin_per_token": round(sum(margins_per_tok) / n, 4),
        "val_rewards/chosen": round(sum(rw_cs) / n, 4),
        "val_rewards/rejected": round(sum(rw_rs) / n, 4),
        "val_accuracy": round(hits / n, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default=MUSE_MODEL_ID)
    ap.add_argument("--sft-adapter", type=Path, default=None, help="Adaptador SFT opcional a fundir in-place antes do DPO.")
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--val-dataset", type=Path, default=None, help="Dataset fixo de validação DPO (ex.: 40 pares).")
    ap.add_argument("--val-every", type=int, default=10, help="Avaliar --val-dataset a cada N passos.")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-seq-len", type=int, default=1792)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--rpo-alpha", type=float, default=0.15)
    ap.add_argument(
        "--diff-bg-weight",
        type=float,
        default=1.0,
        help="Peso dos tokens idênticos fora do diff no DPO (1.0=DPO padrão; ex. 0.15=Token-Focused Minimal-Edit DPO).",
    )
    ap.add_argument("--diff-context-window", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--warmup-ratio", type=float, default=0.10)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-margin-guard", type=float, default=2.6, help="Travão legado de margem somada (desativado se --max-margin-per-token for definido).")
    ap.add_argument("--max-margin-per-token", type=float, default=None, help="Travão por token editado (ex.: 0.30). Avaliado em --val-dataset (ou média móvel de treino se sem val).")
    ap.add_argument("--min-chosen-reward", type=float, default=-0.50, help="Travão de colapso de chosen na validação/treino (ex.: -0.50).")
    ap.add_argument(
        "--disable-chosen-reward-stop",
        action="store_true",
        help="Desativa a paragem antecipada por rewards/chosen (Ciclo 3: guardar checkpoints a cada N passos e escolher pela régua).",
    )
    ap.add_argument(
        "--save-every",
        type=int,
        default=10,
        help="Guardar checkpoint LoRA intermédio `checkpoint-step-NNN` a cada N passos (0=desativado).",
    )
    ap.add_argument("--optimizer", choices=["adamw8bit", "adamw"], default="adamw8bit")
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--fixed-date", default=MUSE_DEFAULT_TRAIN_DATE)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=5)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw_rows: list[dict[str, Any]] = []
    with args.dataset.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                raw_rows.append(json.loads(line))
    print(f"[INFO] Dataset DPO Muse carregado: {len(raw_rows)} pares de {args.dataset}", flush=True)

    # 1. Carregar Base BF16 texto-só (ou modelo causal genérico em testes CPU/MPS)
    model, tokenizer = load_text_model_bf16(args.model_id, drop_vision=True)
    meta = get_text_backbone_meta(model)
    print(f"[INFO] Modelo {args.model_id} carregado em {meta['device']} (is_muse={meta['is_muse']}).", flush=True)

    # 2. Fundir SFT in-place se fornecido
    from peft import LoraConfig, get_peft_model

    if args.sft_adapter is not None:
        print(f"[INFO] A fundir adaptador SFT in-place de {args.sft_adapter}...", flush=True)
        n_merged = apply_lora_adapter_inplace(model, args.sft_adapter)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[OK] {n_merged} tensores SFT fundidos in-place.", flush=True)

    # 3. Renderizar pares + pesos diff (descartando pares cuja edição caiu fora da janela max_seq_len)
    pairs: list[dict[str, Any]] = []
    dropped = 0
    dropped_zero_diff = 0
    for row in raw_rows:
        p = _render_muse_dpo_pair(
            tokenizer,
            row,
            max_seq_len=args.max_seq_len,
            fixed_date=args.fixed_date,
            diff_bg_weight=args.diff_bg_weight,
            diff_context_window=args.diff_context_window,
        )
        if p is None:
            dropped += 1
            # Distinguir se caiu por 0 tokens editados dentro da janela max_seq_len
            if str(row.get("chosen", "")).strip() != str(row.get("rejected", "")).strip():
                dropped_zero_diff += 1
        else:
            pairs.append(p)
    if not pairs:
        raise RuntimeError("Nenhum par DPO válido para treino!")

    avg_diff_ratio = sum(
        p["diff_stats"]["chosen_diff_tokens"] / max(1, p["diff_stats"]["chosen_resp_tokens"]) for p in pairs
    ) / len(pairs)
    max_rendered_len = max(max(len(p["chosen_ids"]), len(p["rejected_ids"])) for p in pairs)
    print(
        f"[INFO] Pares DPO válidos: {len(pairs)} (descartados={dropped}, zero_diff_ou_trunc={dropped_zero_diff}) | "
        f"max_seq_len={args.max_seq_len} (max_real={max_rendered_len}) | "
        f"diff_bg_weight={args.diff_bg_weight} | fração média de tokens em diff={100*avg_diff_ratio:.1f}%",
        flush=True,
    )

    val_pairs: list[dict[str, Any]] = []
    if args.val_dataset is not None and args.val_dataset.exists():
        val_raw = [json.loads(line) for line in args.val_dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
        for row in val_raw:
            vp = _render_muse_dpo_pair(
                tokenizer,
                row,
                max_seq_len=args.max_seq_len,
                fixed_date=args.fixed_date,
                diff_bg_weight=args.diff_bg_weight,
                diff_context_window=args.diff_context_window,
            )
            if vp is not None:
                val_pairs.append(vp)
        print(f"[INFO] Pares de validação fixa DPO: {len(val_pairs)} (de {len(val_raw)} em {args.val_dataset})", flush=True)

    # 4. Pré-calcular reference log-probs UMA SÓ VEZ antes de anexar o LoRA DPO (treino + validação)
    dev = meta["device"]
    out_mult = meta["output_multiplier"]
    softcap = meta["final_logit_softcapping"]
    model.eval()
    t_ref = time.perf_counter()
    all_ref_pairs = pairs + val_pairs
    print(f"[INFO] A pré-calcular reference log-probs ({len(pairs)} treino + {len(val_pairs)} val)...", flush=True)
    with torch.no_grad():
        for idx, p in enumerate(all_ref_pairs, start=1):
            c_ids = torch.tensor([p["chosen_ids"]], dtype=torch.long, device=dev)
            c_lbl = torch.tensor([p["chosen_labels"]], dtype=torch.long, device=dev)
            c_w = torch.tensor([p["chosen_weights"]], dtype=torch.float32, device=dev)
            r_ids = torch.tensor([p["rejected_ids"]], dtype=torch.long, device=dev)
            r_lbl = torch.tensor([p["rejected_labels"]], dtype=torch.long, device=dev)
            r_w = torch.tensor([p["rejected_weights"]], dtype=torch.float32, device=dev)

            c_out = model.model(input_ids=c_ids, attention_mask=torch.ones_like(c_ids), use_cache=False)
            ref_cw, ref_craw, _ = chunked_muse_lm_head_logp_and_nll(
                c_out.last_hidden_state,
                model.lm_head,
                c_lbl,
                output_multiplier=out_mult,
                final_logit_softcapping=softcap,
                weights=c_w,
                chunk_size=args.chunk_size,
            )
            del c_out

            r_out = model.model(input_ids=r_ids, attention_mask=torch.ones_like(r_ids), use_cache=False)
            ref_rw, ref_rraw, _ = chunked_muse_lm_head_logp_and_nll(
                r_out.last_hidden_state,
                model.lm_head,
                r_lbl,
                output_multiplier=out_mult,
                final_logit_softcapping=softcap,
                weights=r_w,
                chunk_size=args.chunk_size,
            )
            del r_out

            p["ref_chosen_wlogp"] = float(ref_cw.cpu().item())
            p["ref_rejected_wlogp"] = float(ref_rw.cpu().item())
            p["ref_chosen_rawlogp"] = float(ref_craw.cpu().item())
            p["ref_rejected_rawlogp"] = float(ref_rraw.cpu().item())
            del c_ids, c_lbl, c_w, r_ids, r_lbl, r_w
            if idx % 100 == 0 or idx == len(all_ref_pairs):
                print(f"  [ref_logps] {idx}/{len(all_ref_pairs)} ({time.perf_counter() - t_ref:.1f}s)", flush=True)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. Anexar LoRA DPO novo (apenas tronco de linguagem)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=meta["lora_target_modules"],
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    matched = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    if any("vision" in n for n in matched) or not matched:
        raise RuntimeError("ABORTADO: verificação de módulos LoRA falhou!")
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    print(f"[OK] LoRA DPO Muse anexado ({len(matched)} tensores): {trainable:,} parâmetros treináveis.", flush=True)

    rng = random.Random(args.seed)
    order: list[int] = []
    full_epochs = int(math.floor(args.epochs))
    frac = args.epochs - full_epochs
    for _ in range(full_epochs):
        idxs = list(range(len(pairs)))
        rng.shuffle(idxs)
        order.extend(idxs)
    if frac > 1e-6:
        idxs = list(range(len(pairs)))
        rng.shuffle(idxs)
        order.extend(idxs[: max(1, int(round(len(pairs) * frac)))])

    total_opt_steps = max(1, math.ceil(len(order) / args.grad_accum))
    warmup_steps = max(1, int(round(total_opt_steps * args.warmup_ratio)))
    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer, opt_name = _make_optimizer(
        trainable_params, lr=args.lr, weight_decay=args.weight_decay, kind=args.optimizer
    )

    def _lr_at(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)

    peft_model.train()
    optimizer.zero_grad(set_to_none=True)
    history: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    recent_margins: list[float] = []
    recent_margins_per_tok: list[float] = []
    recent_rw_c: list[float] = []
    early_stopped = False
    early_stop_reason: str | None = None
    t_start = time.perf_counter()

    acc = {
        "loss": 0.0,
        "dpo_loss": 0.0,
        "nll": 0.0,
        "rw_c": 0.0,
        "rw_r": 0.0,
        "margin": 0.0,
        "margin_per_tok": 0.0,
        "raw_margin": 0.0,
        "hit": 0.0,
        "n": 0,
    }
    opt_step = 0

    saved_checkpoints: list[str] = []
    base_gen_model = peft_model.base_model.model

    for micro_idx, pair_idx in enumerate(order, start=1):
        p = pairs[pair_idx]
        c_ids = torch.tensor([p["chosen_ids"]], dtype=torch.long, device=dev)
        c_lbl = torch.tensor([p["chosen_labels"]], dtype=torch.long, device=dev)
        c_w = torch.tensor([p["chosen_weights"]], dtype=torch.float32, device=dev)
        r_ids = torch.tensor([p["rejected_ids"]], dtype=torch.long, device=dev)
        r_lbl = torch.tensor([p["rejected_labels"]], dtype=torch.long, device=dev)
        r_w = torch.tensor([p["rejected_weights"]], dtype=torch.float32, device=dev)

        c_out = base_gen_model.model(input_ids=c_ids, attention_mask=torch.ones_like(c_ids), use_cache=False)
        pol_cw, pol_craw, nll_c = chunked_muse_lm_head_logp_and_nll(
            c_out.last_hidden_state,
            base_gen_model.lm_head,
            c_lbl,
            output_multiplier=out_mult,
            final_logit_softcapping=softcap,
            weights=c_w,
            chunk_size=args.chunk_size,
        )
        del c_out

        r_out = base_gen_model.model(input_ids=r_ids, attention_mask=torch.ones_like(r_ids), use_cache=False)
        pol_rw, pol_rraw, _ = chunked_muse_lm_head_logp_and_nll(
            r_out.last_hidden_state,
            base_gen_model.lm_head,
            r_lbl,
            output_multiplier=out_mult,
            final_logit_softcapping=softcap,
            weights=r_w,
            chunk_size=args.chunk_size,
        )
        del r_out

        ref_cw = torch.tensor(p["ref_chosen_wlogp"], dtype=torch.float32, device=dev)
        ref_rw = torch.tensor(p["ref_rejected_wlogp"], dtype=torch.float32, device=dev)
        ref_craw = torch.tensor(p["ref_chosen_rawlogp"], dtype=torch.float32, device=dev)
        ref_rraw = torch.tensor(p["ref_rejected_rawlogp"], dtype=torch.float32, device=dev)

        rw_c = args.beta * (pol_cw - ref_cw)
        rw_r = args.beta * (pol_rw - ref_rw)
        margin = rw_c - rw_r
        raw_margin = args.beta * ((pol_craw - ref_craw) - (pol_rraw - ref_rraw))
        dpo_loss = -F.logsigmoid(margin)
        total_loss = dpo_loss + args.rpo_alpha * nll_c

        remaining_in_window = min(args.grad_accum, len(order) - ((micro_idx - 1) // args.grad_accum) * args.grad_accum)
        (total_loss / float(max(1, remaining_in_window))).backward()

        acc["loss"] += float(total_loss.detach().cpu().item())
        acc["dpo_loss"] += float(dpo_loss.detach().cpu().item())
        acc["nll"] += float(nll_c.detach().cpu().item())
        acc["rw_c"] += float(rw_c.detach().cpu().item())
        acc["rw_r"] += float(rw_r.detach().cpu().item())
        m_val = float(margin.detach().cpu().item())
        acc["margin"] += m_val
        acc["margin_per_tok"] += m_val / max(1.0, float(p.get("edited_tokens", 1.0)))
        acc["raw_margin"] += float(raw_margin.detach().cpu().item())
        acc["hit"] += 1.0 if m_val > 0.0 else 0.0
        acc["n"] += 1

        del c_ids, c_lbl, c_w, r_ids, r_lbl, r_w, pol_cw, pol_craw, pol_rw, pol_rraw, nll_c, rw_c, rw_r, margin, raw_margin, dpo_loss, total_loss

        is_step = (micro_idx % args.grad_accum == 0) or (micro_idx == len(order))
        if is_step:
            lr_now = _lr_at(opt_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            n = max(1, acc["n"])
            step_margin = acc["margin"] / n
            step_margin_per_tok = acc["margin_per_tok"] / n
            step_rw_c = acc["rw_c"] / n
            recent_margins.append(step_margin)
            recent_margins_per_tok.append(step_margin_per_tok)
            recent_rw_c.append(step_rw_c)
            if len(recent_margins) > 6:
                recent_margins.pop(0)
                recent_margins_per_tok.pop(0)
                recent_rw_c.pop(0)

            entry = {
                "step": opt_step,
                "total_steps": total_opt_steps,
                "loss": round(acc["loss"] / n, 4),
                "dpo_loss": round(acc["dpo_loss"] / n, 4),
                "nll_chosen": round(acc["nll"] / n, 4),
                "rewards/chosen": round(step_rw_c, 4),
                "rewards/rejected": round(acc["rw_r"] / n, 4),
                "rewards/margins": round(step_margin, 4),
                "rewards/margin_per_token": round(step_margin_per_tok, 4),
                "rewards/raw_margins": round(acc["raw_margin"] / n, 4),
                "rewards/accuracies": round(acc["hit"] / n, 4),
                "grad_norm": round(grad_norm, 4),
                "lr": round(lr_now, 8),
                "elapsed_s": round(time.perf_counter() - t_start, 1),
            }
            for k in acc:
                acc[k] = 0 if k == "n" else 0.0

            if opt_step == 1 or opt_step % args.log_every == 0 or opt_step == total_opt_steps:
                vram_now = torch.cuda.max_memory_allocated(0) / (1024**3) if torch.cuda.is_available() else 0.0
                entry["peak_vram_gib"] = round(vram_now, 2)
                history.append(entry)
                print(
                    f"  [Muse-DPO {opt_step:03d}/{total_opt_steps}] "
                    f"loss={entry['loss']:.4f} margin={entry['rewards/margins']:+.3f} "
                    f"(per_tok={entry['rewards/margin_per_token']:+.3f}) rw_c={entry['rewards/chosen']:+.3f} "
                    f"acc={entry['rewards/accuracies']:.2f} lr={lr_now:.2e} vram={vram_now:.2f}GiB ({entry['elapsed_s']:.0f}s)",
                    flush=True,
                )

            if args.save_every > 0 and opt_step % args.save_every == 0 and opt_step < total_opt_steps:
                ckpt_dir = args.output_dir / f"checkpoint-step-{opt_step:03d}"
                peft_model.save_pretrained(str(ckpt_dir))
                saved_checkpoints.append(str(ckpt_dir))
                print(f"  [CKPT] Checkpoint guardado em {ckpt_dir}", flush=True)

            # Avaliação fixa em --val-dataset a cada --val-every passos (e no fim)
            if val_pairs and (opt_step % args.val_every == 0 or opt_step == total_opt_steps):
                vm = _evaluate_dpo_val_pairs(
                    base_gen_model,
                    val_pairs,
                    dev=dev,
                    out_mult=out_mult,
                    softcap=softcap,
                    beta=args.beta,
                    chunk_size=args.chunk_size,
                )
                vm["step"] = opt_step
                val_history.append(vm)
                print(
                    f"  [VAL step {opt_step:03d}] margin={vm['val_margin']:+.3f} "
                    f"per_tok={vm['val_margin_per_token']:+.3f} rw_c={vm['val_rewards/chosen']:+.3f} "
                    f"acc={vm['val_accuracy']:.2f}",
                    flush=True,
                )
                if args.max_margin_per_token is not None and vm["val_margin_per_token"] > args.max_margin_per_token:
                    early_stopped = True
                    early_stop_reason = f"val_margin_per_token={vm['val_margin_per_token']:.4f} > {args.max_margin_per_token}"
                    print(f"  [GUARD] Paragem antecipada (val): {early_stop_reason}", flush=True)
                    if not history or history[-1]["step"] != opt_step:
                        history.append(entry)
                    break
                if (not args.disable_chosen_reward_stop) and vm["val_rewards/chosen"] < args.min_chosen_reward:
                    early_stopped = True
                    early_stop_reason = f"val_rewards/chosen={vm['val_rewards/chosen']:.4f} < {args.min_chosen_reward}"
                    print(f"  [GUARD] Paragem antecipada (val): {early_stop_reason}", flush=True)
                    if not history or history[-1]["step"] != opt_step:
                        history.append(entry)
                    break

            # Fallback de guarda sobre treino quando não há --val-dataset
            if not val_pairs and opt_step >= 12 and len(recent_margins) >= 5:
                if args.max_margin_per_token is not None:
                    avg_mpt = sum(recent_margins_per_tok) / len(recent_margins_per_tok)
                    avg_rwc = sum(recent_rw_c) / len(recent_rw_c)
                    if avg_mpt > args.max_margin_per_token:
                        early_stopped = True
                        early_stop_reason = f"train_margin_per_token={avg_mpt:.4f} > {args.max_margin_per_token}"
                    elif (not args.disable_chosen_reward_stop) and avg_rwc < args.min_chosen_reward:
                        early_stopped = True
                        early_stop_reason = f"train_rewards/chosen={avg_rwc:.4f} < {args.min_chosen_reward}"
                elif args.max_margin_guard > 0:
                    avg_m = sum(recent_margins) / len(recent_margins)
                    if avg_m > args.max_margin_guard:
                        early_stopped = True
                        early_stop_reason = f"train_margin={avg_m:.3f} > {args.max_margin_guard:.3f}"
                if early_stopped:
                    print(f"  [GUARD] Paragem antecipada no passo {opt_step}: {early_stop_reason}", flush=True)
                    if not history or history[-1]["step"] != opt_step:
                        history.append(entry)
                    break

            if opt_step % 20 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    peft_model.save_pretrained(str(args.output_dir))
    peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3) if torch.cuda.is_available() else 0.0
    steps_per_epoch = max(1, math.ceil(len(pairs) / args.grad_accum))
    summary = {
        "model_id": args.model_id,
        "sft_adapter": str(args.sft_adapter) if args.sft_adapter else None,
        "dataset": str(args.dataset),
        "val_dataset": str(args.val_dataset) if args.val_dataset else None,
        "max_seq_len": args.max_seq_len,
        "max_rendered_seq_len": max_rendered_len,
        "num_pairs": len(pairs),
        "num_val_pairs": len(val_pairs),
        "dropped_pairs": dropped,
        "dropped_zero_diff_or_trunc": dropped_zero_diff,
        "steps_per_epoch": steps_per_epoch,
        "max_margin_per_token": args.max_margin_per_token,
        "min_chosen_reward": args.min_chosen_reward,
        "beta": args.beta,
        "rpo_alpha": args.rpo_alpha,
        "diff_bg_weight": args.diff_bg_weight,
        "diff_context_window": args.diff_context_window,
        "avg_diff_token_fraction": round(avg_diff_ratio, 4),
        "lr": args.lr,
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "optimizer": opt_name,
        "steps_completed": opt_step,
        "total_steps_planned": total_opt_steps,
        "early_stopped_margin_guard": early_stopped,
        "early_stop_reason": early_stop_reason,
        "disable_chosen_reward_stop": args.disable_chosen_reward_stop,
        "save_every": args.save_every,
        "saved_checkpoints": saved_checkpoints,
        "peak_vram_gib": round(peak_gb, 2),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "final_metrics": history[-1] if history else None,
        "val_curve": val_history,
        "curve": history,
    }
    (args.output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[CONCLUÍDO] Adaptador DPO Muse guardado em {args.output_dir} (pico {peak_gb:.2f} GiB).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
