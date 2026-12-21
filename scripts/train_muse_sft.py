#!/usr/bin/env python3
"""Treino BF16 LoRA SFT (Camada 1) para `meta-models/Muse-Glimmer-1.5-30B` em 1× A100 80 GB.

Caraterísticas principais:
- Carrega `Muse-Glimmer-1.5-30B` em BF16 puro, descartando o encoder visual (~4 GB poupados → ~55,6 GB VRAM).
- Adapta TODAS as 8 projeções lineares das 52 camadas de texto (`MUSE_LORA_TARGET_MODULES_REGEX`:
  atenção com gating `self_attn.{q,k,v,o,gate}_proj` + SwiGLU MLP `mlp.{gate,up,down}_proj`),
  com asserção obrigatória pré-passo 1 garantindo 0 fuga para `vision_*`.
- Máscara estrita *assistant-only* via `return_assistant_tokens_mask=True` nativo do
  `chat_template.jinja` do Muse (`{%- generation %}...{%- endgeneration %}`), auditada antes do treino.
- Cross-entropy por blocos (`chunked_sft_loss`, blocos de 256 tokens): reduz pico de VRAM dos
  logits (`vocab=202_048`) de ~5,0 GB para ~0,4 GB.
- Suporta `AdamW8bit` (bitsandbytes) com fallback automático para `torch.optim.AdamW`, além de
  checkpoints intermédios (`--save-every-steps`) e retoma exata (`--resume-from`).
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

from muse_utils import (  # noqa: E402
    MUSE_DEFAULT_TRAIN_DATE,
    MUSE_EOT_TOKEN_ID,
    MUSE_LORA_TARGET_MODULES_REGEX,
    MUSE_MODEL_ID,
    chunked_muse_lm_head_logp_and_nll,
    load_muse_bf16_text_gpu,
    render_muse_sft_example,
    unwrap_text_tokenizer,
)


def _make_optimizer(params: list[torch.nn.Parameter], *, lr: float, weight_decay: float, kind: str) -> tuple[Any, str]:
    if kind == "adamw8bit":
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay), "AdamW8bit"
        except Exception as exc:
            print(f"[WARN] AdamW8bit indisponível ({exc}); fallback para torch.optim.AdamW.", flush=True)
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay), "AdamW"


def verify_muse_masks(examples: list[dict[str, Any]], tokenizer: Any) -> dict[str, Any]:
    """Auditoria obrigatória pré-treino: confirma máscara assistant-only e fecho `<|eot|>`."""
    if not examples:
        raise RuntimeError("Nenhum exemplo SFT renderizado com sucesso!")
    tok = unwrap_text_tokenizer(tokenizer)
    samples: list[dict[str, Any]] = []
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
        samples.append(
            {
                "task_id": ex["task_id"],
                "kind": kind,
                "used_native_mask": ex["used_native_mask"],
                "total_tokens": len(ex["input_ids"]),
                "masked_tokens": ex["masked_tokens"],
                "trainable_tokens": ex["trainable_tokens"],
                "trainable_ends_with_eot": trainable_ids[-1] == MUSE_EOT_TOKEN_ID,
                "trainable_head": tok.decode(trainable_ids[:30], skip_special_tokens=False)[:140],
                "trainable_tail": tok.decode(trainable_ids[-15:], skip_special_tokens=False)[-90:],
            }
        )
        if len(samples) >= 6:
            break
    return {
        "total_rendered": len(examples),
        "native_mask_count": sum(1 for e in examples if e["used_native_mask"]),
        "median_len": sorted(len(e["input_ids"]) for e in examples)[len(examples) // 2],
        "max_len": max(len(e["input_ids"]) for e in examples),
        "audited_samples": samples,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default=MUSE_MODEL_ID)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--optimizer", choices=["adamw8bit", "adamw"], default="adamw8bit")
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--fixed-date", default=MUSE_DEFAULT_TRAIN_DATE)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--save-every-steps", type=int, default=0)
    ap.add_argument("--resume-from", type=Path, default=None)
    ap.add_argument("--mask-audit-only", action="store_true")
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
    print(f"[INFO] Dataset SFT Muse carregado: {len(raw_records)} registos de {args.dataset}", flush=True)

    if args.mask_audit_only:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        model = None
    else:
        model, tokenizer = load_muse_bf16_text_gpu(args.model_id, drop_vision=True)
        print("[INFO] Muse-Glimmer-1.5-30B carregado em BF16 texto-só (vision_tower descartado).", flush=True)

    rendered: list[dict[str, Any]] = []
    dropped = 0
    for rec in raw_records:
        ex = render_muse_sft_example(
            tokenizer,
            rec,
            max_seq_len=args.max_seq_len,
            fixed_current_date=args.fixed_date,
        )
        if ex is None:
            dropped += 1
        else:
            rendered.append(ex)

    mask_report = verify_muse_masks(rendered, tokenizer)
    mask_report["dropped_examples"] = dropped
    print("\n=== AUDITORIA DA MÁSCARA ASSISTANT-ONLY (MUSE) ===", flush=True)
    print(json.dumps(mask_report, indent=2, ensure_ascii=False), flush=True)
    (args.output_dir / "mask_audit.json").write_text(
        json.dumps(mask_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if args.mask_audit_only:
        return 0

    assert model is not None
    from peft import LoraConfig, PeftModel, get_peft_model

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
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
        print(f"[RESUME] Adaptador retomado de {args.resume_from}", flush=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=MUSE_LORA_TARGET_MODULES_REGEX,
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(model, lora_cfg)

    matched = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    if any("vision" in n for n in matched):
        raise RuntimeError("ABORTADO: fuga de LoRA detetada em módulos de visão!")
    if not matched:
        raise RuntimeError("ABORTADO: nenhum parâmetro LoRA correspondeu ao regex!")
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in peft_model.parameters())
    print(
        f"[OK] LoRA BF16 anexado ({len(matched)} tensores): {trainable:,} / {total:,} "
        f"({100 * trainable / total:.4f}%) | vision=False",
        flush=True,
    )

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
    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer, opt_name = _make_optimizer(
        trainable_params, lr=args.lr, weight_decay=args.weight_decay, kind=args.optimizer
    )
    print(
        f"[INFO] Treino SFT Muse: {len(order)} amostras ({args.epochs} ép.), grad_accum={args.grad_accum}, "
        f"steps={total_opt_steps}, warmup={warmup_steps}, lr={args.lr}, opt={opt_name}",
        flush=True,
    )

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

    base_gen_model = peft_model.base_model.model
    text_cfg = base_gen_model.config.text_config
    out_mult = float(getattr(text_cfg, "output_multiplier", 1.0))
    softcap = getattr(text_cfg, "final_logit_softcapping", None)

    for micro_idx, sample_idx in enumerate(order, start=1):
        if micro_idx <= skip_micro_until:
            continue
        ex = rendered[sample_idx]
        input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=dev)
        labels = torch.tensor([ex["labels"]], dtype=torch.long, device=dev)
        attention_mask = torch.ones_like(input_ids)

        backbone_out = base_gen_model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        _, _, sample_loss = chunked_muse_lm_head_logp_and_nll(
            backbone_out.last_hidden_state,
            base_gen_model.lm_head,
            labels,
            output_multiplier=out_mult,
            final_logit_softcapping=softcap,
            chunk_size=args.chunk_size,
        )
        # Escala exata no último passo parcial (evita bug de grad_accum com resto)
        remaining_in_window = min(args.grad_accum, len(order) - ((micro_idx - 1) // args.grad_accum) * args.grad_accum)
        (sample_loss / float(max(1, remaining_in_window))).backward()
        accum_loss += float(sample_loss.detach().cpu().item())
        accum_count += 1
        del backbone_out, sample_loss, input_ids, labels, attention_mask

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
                    f"  [Muse-SFT {opt_step:03d}/{total_opt_steps}] "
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
            if opt_step % 25 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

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
        "optimizer": opt_name,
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
    print(f"\n[CONCLUÍDO] Adaptador SFT Muse guardado em {args.output_dir} ({total_s/60:.1f} min, pico {peak_gb:.2f} GiB).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
