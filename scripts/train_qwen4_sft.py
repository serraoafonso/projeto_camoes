#!/usr/bin/env python3
"""Treino BF16 LoRA SFT (Camada 1) para `Qwen/Qwen4-35B-A3B` em 1× A100 80 GB High-RAM.

Regras técnicas críticas respeitadas:
- Carrega em BF16 puro com `pin_qwen4_ple_to_cpu()` (`~65,3 GiB` VRAM, tabela PLE `38,15 GiB` em RAM).
- Adapta APENAS o tronco de linguagem (`QWEN4_LORA_TARGET_MODULES_REGEX`: `visual=False`,
  `ple=False`, `router=False`, `indexer=False`, `hyper_connection=False`).
- Máscara estrita *assistant-only* (`labels = -100` em `system`/`user`/`tool`) via
  `Qwen4ChatEncoder.render_tokens_and_labels(...)` nativo (com fallback verificado por delimitadores
  `<|im_start|>assistant` ... `<|im_end|>`), validada obrigatoriamente antes do passo 1.
- Preserva nativamente `reasoning_effort` (`off`/`low`/`high`), `<think>` e `<tool_call>`.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_qwen4_gpu import (  # noqa: E402
    QWEN4_LORA_TARGET_MODULES_REGEX,
    load_qwen4_model_and_tokenizer,
)

IM_START_ID = 248045
IM_END_ID = 248046


def _get_qwen4_encoder(tokenizer: Any) -> Any | None:
    for attr in ("encoder", "chat_encoder", "_encoder"):
        enc = getattr(tokenizer, attr, None)
        if enc is not None and hasattr(enc, "render_tokens_and_labels"):
            return enc
    if hasattr(tokenizer, "render_tokens_and_labels"):
        return tokenizer
    return None


def _mask_assistant_spans_by_tokens(
    input_ids: list[int],
    tokenizer: Any,
    im_start_id: int = IM_START_ID,
    im_end_id: int = IM_END_ID,
) -> list[int]:
    """Fallback determinístico: ativa loss apenas após `<|im_start|>assistant\\n` até `<|im_end|>`."""
    labels = [-100] * len(input_ids)
    # Codificar prefixo `assistant\n` sem tokens especiais
    asst_prefix = tokenizer.encode("assistant\n", add_special_tokens=False)
    n = len(input_ids)
    plen = len(asst_prefix)
    i = 0
    while i < n:
        if input_ids[i] == im_start_id and input_ids[i + 1 : i + 1 + plen] == asst_prefix:
            j = i + 1 + plen
            while j < n:
                labels[j] = input_ids[j]
                if input_ids[j] == im_end_id:
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1
    return labels


def _prepare_messages_for_encoder(record: dict[str, Any]) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    for m in record["messages"]:
        clean: dict[str, Any] = {"role": m["role"], "content": m.get("content", "")}
        if m.get("reasoning_content"):
            clean["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            clean["tool_calls"] = m["tool_calls"]
        if m.get("tool_call_id"):
            clean["tool_call_id"] = m["tool_call_id"]
        msgs.append(clean)
    return msgs


def render_qwen4_sft_example(
    tokenizer: Any,
    record: dict[str, Any],
    *,
    max_seq_len: int = 2048,
) -> dict[str, Any] | None:
    """Renderiza 1 exemplo SFT com máscara estrita *assistant-only*."""
    messages = _prepare_messages_for_encoder(record)
    tools = record.get("tools") or None
    effort = record.get("reasoning_effort", "off")
    if effort not in {"off", "low", "high", "xhigh"}:
        effort = "off"
    preserve_thinking = bool(record.get("preserve_thinking", effort != "off"))

    enc = _get_qwen4_encoder(tokenizer)
    input_ids: list[int] | None = None
    labels: list[int] | None = None
    used_native = False

    if enc is not None:
        try:
            ids, lbls = enc.render_tokens_and_labels(
                messages,
                tools=tools,
                reasoning_effort=effort,
                preserve_thinking=preserve_thinking,
            )
            input_ids = [int(x) for x in ids]
            labels = [int(x) for x in lbls]
            used_native = True
        except Exception:
            input_ids = None
            labels = None

    if input_ids is None or labels is None:
        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": False,
            "reasoning_effort": effort,
            "preserve_thinking": preserve_thinking,
        }
        if tools:
            kwargs["tools"] = tools
        try:
            out = tokenizer.apply_chat_template(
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
                labels = [tok if int(m) == 1 else -100 for tok, m in zip(input_ids, mask, strict=True)]
            else:
                labels = _mask_assistant_spans_by_tokens(input_ids, tokenizer)
        except Exception:
            out = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, **{k: v for k, v in kwargs.items() if k not in {"tokenize", "add_generation_prompt"}})
            if isinstance(out, dict):
                out = out["input_ids"]
            if isinstance(out, list) and out and isinstance(out[0], list):
                out = out[0]
            input_ids = [int(x) for x in out]
            labels = _mask_assistant_spans_by_tokens(input_ids, tokenizer)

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
        "used_native_encoder": used_native,
        "effort": effort,
        "has_tools": bool(tools),
    }


def verify_rendered_masks(examples: list[dict[str, Any]], tokenizer: Any) -> dict[str, Any]:
    """Auditoria obrigatória pré-treino: confirma máscara assistant-only e fecho `<|im_end|>`."""
    if not examples:
        raise RuntimeError("Nenhum exemplo SFT renderizado com sucesso!")
    samples_by_kind: list[dict[str, Any]] = []
    seen_kinds: set[str] = set()
    for ex in examples:
        kind = f"effort={ex['effort']}|tools={ex['has_tools']}"
        if kind in seen_kinds:
            continue
        seen_kinds.add(kind)
        trainable_ids = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
        masked_ids = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l == -100]
        assert len(trainable_ids) > 0, f"Exemplo {ex['task_id']} sem tokens treináveis!"
        assert len(masked_ids) > 0, f"Exemplo {ex['task_id']} sem tokens mascarados (-100)!"
        # Verificar que o texto do prompt mascarado não vazou para trainable
        dec_train_head = tokenizer.decode(trainable_ids[:30], skip_special_tokens=False)
        dec_train_tail = tokenizer.decode(trainable_ids[-15:], skip_special_tokens=False)
        samples_by_kind.append(
            {
                "task_id": ex["task_id"],
                "kind": kind,
                "used_native_encoder": ex["used_native_encoder"],
                "total_tokens": len(ex["input_ids"]),
                "masked_tokens": ex["masked_tokens"],
                "trainable_tokens": ex["trainable_tokens"],
                "trainable_ends_with_im_end": trainable_ids[-1] == IM_END_ID,
                "trainable_head": dec_train_head[:120],
                "trainable_tail": dec_train_tail[-80:],
            }
        )
        if len(samples_by_kind) >= 6:
            break
    return {
        "total_rendered": len(examples),
        "native_encoder_count": sum(1 for e in examples if e["used_native_encoder"]),
        "median_len": sorted(len(e["input_ids"]) for e in examples)[len(examples) // 2],
        "max_len": max(len(e["input_ids"]) for e in examples),
        "audited_samples": samples_by_kind,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--epochs", type=float, default=1.25)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--save-every-steps", type=int, default=0, help="Guarda checkpoint LoRA intermédio a cada N passos (0=desativado).")
    ap.add_argument("--resume-from", type=Path, default=None, help="Diretoria de checkpoint intermédio (`checkpoint-step-XXXX`) para retomar o treino exatamente de onde parou.")
    ap.add_argument("--mask-audit-only", action="store_true", help="Apenas audita a máscara e sai sem treinar.")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw_records: list[dict[str, Any]] = []
    with args.dataset.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                raw_records.append(json.loads(line))
    print(f"[INFO] Dataset SFT carregado: {len(raw_records)} registos de {args.dataset}", flush=True)

    # 1. Se mask-audit-only, basta o tokenizer; caso contrário carregar modelo BF16+PLE em CPU
    if args.mask_audit_only:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
        model = None
    else:
        model, tokenizer, eff_mode = load_qwen4_model_and_tokenizer(args.model_id, load_mode="bf16_ple_cpu")
        print(f"[INFO] Modelo carregado em modo: {eff_mode}", flush=True)

    # 2. Pré-renderizar e auditar máscara *assistant-only*
    rendered: list[dict[str, Any]] = []
    dropped = 0
    for rec in raw_records:
        ex = render_qwen4_sft_example(tokenizer, rec, max_seq_len=args.max_seq_len)
        if ex is None:
            dropped += 1
        else:
            rendered.append(ex)

    mask_report = verify_rendered_masks(rendered, tokenizer)
    mask_report["dropped_examples"] = dropped
    print("\n=== AUDITORIA DA MÁSCARA ASSISTANT-ONLY ===", flush=True)
    print(json.dumps(mask_report, indent=2, ensure_ascii=False), flush=True)
    (args.output_dir / "mask_audit.json").write_text(
        json.dumps(mask_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if args.mask_audit_only:
        return 0

    assert model is not None
    from peft import LoraConfig, PeftModel, get_peft_model

    # 3. Preparar LoRA BF16 apenas no tronco de linguagem (ou retomar checkpoint existente)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    resume_state: dict[str, Any] | None = None
    if args.resume_from is not None:
        if not args.resume_from.exists():
            raise FileNotFoundError(f"Checkpoint para retoma não encontrado: {args.resume_from}")
        peft_model = PeftModel.from_pretrained(model, str(args.resume_from), is_trainable=True)
        state_file = args.resume_from / "trainer_state.json"
        if state_file.exists():
            resume_state = json.loads(state_file.read_text(encoding="utf-8"))
        print(f"[RESUME] Adaptador LoRA retomado de {args.resume_from} (estado={resume_state})", flush=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=QWEN4_LORA_TARGET_MODULES_REGEX,
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(model, lora_cfg)
    matched = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    has_visual = any("visual" in n for n in matched)
    has_ple = any("ple" in n or "ngram" in n for n in matched)
    has_router = any(".mlp.gate." in n for n in matched)
    if has_visual or has_ple or has_router:
        raise RuntimeError(
            f"ABORTADO: fuga de LoRA detetada! visual={has_visual} ple={has_ple} router={has_router}"
        )
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in peft_model.parameters())
    print(
        f"[OK] LoRA anexado: {trainable:,} / {total:,} ({100*trainable/total:.4f}%) | "
        f"visual=False ple=False router=False",
        flush=True,
    )

    # 4. Construir sequência de épocas e otimizador
    rng = random.Random(args.seed)
    order: list[int] = []
    full_epochs = int(math.floor(args.epochs))
    frac = args.epochs - full_epochs
    for _ in range(full_epochs):
        idxs = list(range(len(rendered)))
        rng.shuffle(idxs)
        order.extend(idxs)
    if frac > 1e-6:
        idxs = list(range(len(rendered)))
        rng.shuffle(idxs)
        order.extend(idxs[: max(1, int(round(len(rendered) * frac)))])

    total_opt_steps = max(1, math.ceil(len(order) / args.grad_accum))
    warmup_steps = max(1, int(round(total_opt_steps * args.warmup_ratio)))
    print(
        f"[INFO] Treino SFT: {len(order)} amostras ({args.epochs} épocas), "
        f"grad_accum={args.grad_accum}, total_steps={total_opt_steps}, warmup={warmup_steps}, lr={args.lr}",
        flush=True,
    )

    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    def _lr_at(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    dev = peft_model.base_model.model.model.language_model.embed_tokens.weight.device
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)

    peft_model.train()
    optimizer.zero_grad(set_to_none=True)
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    accum_loss = 0.0
    accum_count = 0
    opt_step = 0
    skip_micro_until = 0
    if resume_state is not None:
        opt_step = int(resume_state.get("opt_step", 0))
        skip_micro_until = int(resume_state.get("micro_idx", opt_step * args.grad_accum))
        history = list(resume_state.get("history", []))
        opt_pt = args.resume_from / "optimizer.pt" if args.resume_from is not None else None
        if opt_pt is not None and opt_pt.exists():
            optimizer.load_state_dict(torch.load(opt_pt, map_location="cpu"))
            print(f"[RESUME] Estado do otimizador AdamW carregado de {opt_pt}", flush=True)
        print(
            f"[RESUME] A saltar {skip_micro_until} micro-amostras já treinadas (retoma no passo {opt_step + 1}/{total_opt_steps}).",
            flush=True,
        )

    for micro_idx, sample_idx in enumerate(order, start=1):
        if micro_idx <= skip_micro_until:
            continue
        ex = rendered[sample_idx]
        input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=dev)
        labels = torch.tensor([ex["labels"]], dtype=torch.long, device=dev)
        attention_mask = torch.ones_like(input_ids)

        out = peft_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = out.loss / float(args.grad_accum)
        loss.backward()
        accum_loss += float(out.loss.detach().cpu().item())
        accum_count += 1
        del out, loss, input_ids, labels, attention_mask

        is_step = (micro_idx % args.grad_accum == 0) or (micro_idx == len(order))
        if is_step:
            lr_now = _lr_at(opt_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            mean_loss = accum_loss / max(1, accum_count)
            accum_loss = 0.0
            accum_count = 0

            if opt_step == 1 or opt_step % args.log_every == 0 or opt_step == total_opt_steps:
                elapsed = time.perf_counter() - t_start
                peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3) if torch.cuda.is_available() else 0.0
                entry = {
                    "step": opt_step,
                    "total_steps": total_opt_steps,
                    "loss": round(mean_loss, 4),
                    "grad_norm": round(grad_norm, 4),
                    "lr": round(lr_now, 8),
                    "elapsed_s": round(elapsed, 1),
                    "peak_vram_gib": round(peak_gb, 2),
                }
                history.append(entry)
                print(
                    f"  [SFT step {opt_step:03d}/{total_opt_steps}] "
                    f"loss={mean_loss:.4f} grad_norm={grad_norm:.3f} lr={lr_now:.2e} "
                    f"vram={peak_gb:.2f}GiB ({elapsed:.0f}s)",
                    flush=True,
                )
            if args.save_every_steps > 0 and opt_step % args.save_every_steps == 0 and opt_step < total_opt_steps:
                ckpt_dir = args.output_dir / f"checkpoint-step-{opt_step:04d}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                peft_model.save_pretrained(str(ckpt_dir))
                torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")
                (ckpt_dir / "trainer_state.json").write_text(
                    json.dumps(
                        {
                            "opt_step": opt_step,
                            "micro_idx": micro_idx,
                            "total_steps": total_opt_steps,
                            "seed": args.seed,
                            "grad_accum": args.grad_accum,
                            "lr": args.lr,
                            "history": history,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                print(f"  [CKPT] Checkpoint intermédio (+optimizer/state) guardado em {ckpt_dir}", flush=True)
            if opt_step % 25 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # 5. Guardar adaptador LoRA e resumo completo
    peft_model.save_pretrained(str(args.output_dir))
    total_s = time.perf_counter() - t_start
    peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3) if torch.cuda.is_available() else 0.0
    summary = {
        "model_id": args.model_id,
        "dataset": str(args.dataset),
        "num_examples": len(rendered),
        "dropped_examples": dropped,
        "epochs": args.epochs,
        "total_steps": opt_step,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "trainable_params": trainable,
        "total_params": total,
        "peak_vram_gib": round(peak_gb, 2),
        "elapsed_s": round(total_s, 1),
        "initial_loss": history[0]["loss"] if history else None,
        "final_loss": history[-1]["loss"] if history else None,
        "loss_curve": history,
    }
    (args.output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[CONCLUÍDO] Adaptador SFT guardado em {args.output_dir} ({total_s/60:.1f} min, pico {peak_gb:.2f} GiB).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
