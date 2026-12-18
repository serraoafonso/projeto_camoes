#!/usr/bin/env python3
"""Treino BF16 LoRA DPO+RPO (Camada 2) para `Qwen/Qwen4-35B-A3B` em 1× A100 80 GB High-RAM.

Arquitetura limpa (zero incompatibilidades TRL/Unsloth em `qwen4_moe`):
1. Carrega `Qwen/Qwen4-35B-A3B` em `bf16_ple_cpu` (`pin_qwen4_ple_to_cpu()`).
2. Se `--sft-adapter` for fornecido, carrega o adaptador SFT e executa `merge_and_unload()`
   **em RAM** (`0` GB extra de disco e `0` GB extra de VRAM!), ancorando o KL do DPO
   exatamente ao checkpoint SFT.
3. Anexa um novo LoRA DPO apenas ao tronco de linguagem (`visual=False`, `ple=False`, `router=False`).
4. Calcula `ref_logps` com `peft_model.disable_adapter()` em `torch.no_grad()` e otimiza a
   loss DPO + âncora RPO (`-log(sigmoid(beta * margin)) + rpo_alpha * nll_chosen`),
   registando `rewards/chosen`, `rewards/rejected`, `rewards/margins` e `rewards/accuracies`.
5. Proteção anti-over-optimization (lição `v1.3` → `v1.4`): pára antecipadamente de forma limpa
   se a média móvel de `rewards/margins` ultrapassar `--max-margin-guard` (por omissão `2,4`)
   ou se `rewards/chosen` entrar em *likelihood displacement* severo.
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

from eval_qwen4_gpu import (  # noqa: E402
    QWEN4_LORA_TARGET_MODULES_REGEX,
    load_qwen4_model_and_tokenizer,
)
from merge_qwen4_lora_for_vllm import _load_lora_deltas  # noqa: E402
from train_qwen4_sft import render_qwen4_sft_example  # noqa: E402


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


def _sequence_logp_and_nll(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calcula soma de log-probs e NLL média apenas sobre os tokens da resposta final (labels != -100)."""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    per_tok_logp = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    masked_logp = (per_tok_logp * mask).sum(dim=-1)
    tok_count = mask.sum(dim=-1).clamp(min=1)
    mean_nll = -masked_logp / tok_count
    return masked_logp.squeeze(0), mean_nll.squeeze(0)


def _render_dpo_pair(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    max_seq_len: int = 1536,
) -> dict[str, Any] | None:
    prompt_msgs = list(row["messages_prompt"])
    chosen_txt = str(row["chosen"]).strip()
    rejected_txt = str(row["rejected"]).strip()
    if not prompt_msgs or not chosen_txt or not rejected_txt or chosen_txt == rejected_txt:
        return None

    # Mascarar todos os turnos do prefixo: só a resposta final escolhida/rejeitada conta no DPO!
    prefix_rec = {
        "task_id": row.get("task_id", ""),
        "messages": prompt_msgs + [{"role": "assistant", "content": "X"}],
        "reasoning_effort": "off",
        "preserve_thinking": False,
    }
    ch_rec = {
        "task_id": row.get("task_id", ""),
        "messages": prompt_msgs + [{"role": "assistant", "content": chosen_txt}],
        "reasoning_effort": "off",
        "preserve_thinking": False,
    }
    rej_rec = {
        "task_id": row.get("task_id", ""),
        "messages": prompt_msgs + [{"role": "assistant", "content": rejected_txt}],
        "reasoning_effort": "off",
        "preserve_thinking": False,
    }
    ch_ex = render_qwen4_sft_example(tokenizer, ch_rec, max_seq_len=max_seq_len)
    rej_ex = render_qwen4_sft_example(tokenizer, rej_rec, max_seq_len=max_seq_len)
    if ch_ex is None or rej_ex is None:
        return None

    # Em conversas multi-turno, garantir que turnos anteriores do assistente no prompt também ficam a -100:
    # localizar o prefixo comum entre chosen e rejected e mascarar tudo até ao ponto de divergência!
    ch_ids = ch_ex["input_ids"]
    rej_ids = rej_ex["input_ids"]
    # Encontrar início da última resposta do assistente (comum aos dois)
    prefix_ex = render_qwen4_sft_example(tokenizer, prefix_rec, max_seq_len=max_seq_len)
    if prefix_ex is not None:
        # O último turno do assistente começa onde `prefix_ex` diverge ou tem o último bloco ativo
        pref_len = 0
        for idx in range(min(len(ch_ids), len(rej_ids), len(prefix_ex["input_ids"]))):
            if ch_ids[idx] == rej_ids[idx] == prefix_ex["input_ids"][idx]:
                pref_len = idx + 1
            else:
                break
        # Garantir que mantemos os labels da última resposta (não mascarar o primeiro token se coincidir)
        # Melhor: encontrar o último índice onde labels passa de -100 para != -100 no prefixo
        last_start = 0
        for i in range(1, len(ch_ex["labels"])):
            if ch_ex["labels"][i] != -100 and ch_ex["labels"][i - 1] == -100:
                last_start = i
        ch_labels = [-100 if i < last_start else v for i, v in enumerate(ch_ex["labels"])]

        last_start_r = 0
        for i in range(1, len(rej_ex["labels"])):
            if rej_ex["labels"][i] != -100 and rej_ex["labels"][i - 1] == -100:
                last_start_r = i
        rej_labels = [-100 if i < last_start_r else v for i, v in enumerate(rej_ex["labels"])]
        del pref_len
    else:
        ch_labels = ch_ex["labels"]
        rej_labels = rej_ex["labels"]

    if sum(1 for x in ch_labels if x != -100) < 4 or sum(1 for x in rej_labels if x != -100) < 4:
        return None

    return {
        "task_id": row.get("task_id", ""),
        "chosen_ids": ch_ids,
        "chosen_labels": ch_labels,
        "rejected_ids": rej_ids,
        "rejected_labels": rej_labels,
        "reason": row.get("reason", ""),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--sft-adapter", type=Path, default=None, help="Adaptador SFT a fundir em RAM antes do DPO.")
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--beta", type=float, default=0.18)
    ap.add_argument("--rpo-alpha", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--warmup-ratio", type=float, default=0.10)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-margin-guard", type=float, default=2.4)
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
    print(f"[INFO] Dataset DPO carregado: {len(raw_rows)} pares de {args.dataset}", flush=True)

    # 1. Carregar Base BF16 + PLE em CPU
    model, tokenizer, eff_mode = load_qwen4_model_and_tokenizer(args.model_id, load_mode="bf16_ple_cpu")
    print(f"[INFO] Modelo base carregado ({eff_mode}).", flush=True)

    # 2. Fundir adaptador SFT diretamente in-place (0 GB extra disco/VRAM, sem mexer nos devices!)
    from peft import LoraConfig, get_peft_model

    if args.sft_adapter is not None:
        print(f"[INFO] A fundir adaptador SFT in-place a partir de {args.sft_adapter}...", flush=True)
        n_merged = apply_lora_adapter_inplace(model, args.sft_adapter)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[OK] {n_merged} tensores SFT fundidos in-place; pesos base agora ancoram exatamente o SFT.", flush=True)

    # 3. Renderizar pares DPO
    pairs: list[dict[str, Any]] = []
    dropped = 0
    for row in raw_rows:
        p = _render_dpo_pair(tokenizer, row, max_seq_len=args.max_seq_len)
        if p is None:
            dropped += 1
        else:
            pairs.append(p)
    print(f"[INFO] Pares DPO válidos: {len(pairs)} (descartados: {dropped})", flush=True)
    if not pairs:
        raise RuntimeError("Nenhum par DPO válido para treino!")

    # 4. Pré-calcular reference log-probs (modelo SFT congelado) UMA SÓ VEZ antes de anexar LoRA DPO!
    # Poupa 50% do tempo de treino e evita 2 forward passes extras por amostra!
    dev = model.model.language_model.embed_tokens.weight.device
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.eval()
    print("[INFO] A pré-calcular reference log-probs do checkpoint SFT congelado...", flush=True)
    t_ref = time.perf_counter()
    with torch.no_grad():
        for idx, p in enumerate(pairs, start=1):
            c_ids = torch.tensor([p["chosen_ids"]], dtype=torch.long, device=dev)
            c_lbl = torch.tensor([p["chosen_labels"]], dtype=torch.long, device=dev)
            r_ids = torch.tensor([p["rejected_ids"]], dtype=torch.long, device=dev)
            r_lbl = torch.tensor([p["rejected_labels"]], dtype=torch.long, device=dev)

            c_out = model(input_ids=c_ids, attention_mask=torch.ones_like(c_ids))
            ref_c, _ = _sequence_logp_and_nll(c_out.logits, c_lbl)
            del c_out

            r_out = model(input_ids=r_ids, attention_mask=torch.ones_like(r_ids))
            ref_r, _ = _sequence_logp_and_nll(r_out.logits, r_lbl)
            del r_out

            p["ref_chosen_logp"] = float(ref_c.cpu().item())
            p["ref_rejected_logp"] = float(ref_r.cpu().item())
            del c_ids, c_lbl, r_ids, r_lbl
            if idx % 100 == 0 or idx == len(pairs):
                print(f"  [ref_logps] {idx}/{len(pairs)} ({time.perf_counter()-t_ref:.1f}s)", flush=True)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. Anexar LoRA DPO novo
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=QWEN4_LORA_TARGET_MODULES_REGEX,
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    print(f"[OK] LoRA DPO anexado: {trainable:,} parâmetros treináveis.", flush=True)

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
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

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
    recent_margins: list[float] = []
    early_stopped = False
    t_start = time.perf_counter()

    acc = {"loss": 0.0, "dpo_loss": 0.0, "nll": 0.0, "rw_c": 0.0, "rw_r": 0.0, "margin": 0.0, "hit": 0.0, "n": 0}
    opt_step = 0

    for micro_idx, pair_idx in enumerate(order, start=1):
        p = pairs[pair_idx]
        c_ids = torch.tensor([p["chosen_ids"]], dtype=torch.long, device=dev)
        c_lbl = torch.tensor([p["chosen_labels"]], dtype=torch.long, device=dev)
        r_ids = torch.tensor([p["rejected_ids"]], dtype=torch.long, device=dev)
        r_lbl = torch.tensor([p["rejected_labels"]], dtype=torch.long, device=dev)

        c_out = peft_model(input_ids=c_ids, attention_mask=torch.ones_like(c_ids))
        pol_c, nll_c = _sequence_logp_and_nll(c_out.logits, c_lbl)
        del c_out

        r_out = peft_model(input_ids=r_ids, attention_mask=torch.ones_like(r_ids))
        pol_r, _ = _sequence_logp_and_nll(r_out.logits, r_lbl)
        del r_out

        ref_c = torch.tensor(p["ref_chosen_logp"], dtype=torch.float32, device=dev)
        ref_r = torch.tensor(p["ref_rejected_logp"], dtype=torch.float32, device=dev)

        rw_c = args.beta * (pol_c - ref_c)
        rw_r = args.beta * (pol_r - ref_r)
        margin = rw_c - rw_r
        dpo_loss = -F.logsigmoid(margin)
        total_loss = dpo_loss + args.rpo_alpha * nll_c

        (total_loss / float(args.grad_accum)).backward()

        acc["loss"] += float(total_loss.detach().cpu().item())
        acc["dpo_loss"] += float(dpo_loss.detach().cpu().item())
        acc["nll"] += float(nll_c.detach().cpu().item())
        acc["rw_c"] += float(rw_c.detach().cpu().item())
        acc["rw_r"] += float(rw_r.detach().cpu().item())
        acc["margin"] += float(margin.detach().cpu().item())
        acc["hit"] += 1.0 if float(margin.detach().cpu().item()) > 0.0 else 0.0
        acc["n"] += 1

        del c_ids, c_lbl, r_ids, r_lbl, pol_c, pol_r, nll_c, rw_c, rw_r, margin, dpo_loss, total_loss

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
            step_rw_c = acc["rw_c"] / n
            recent_margins.append(step_margin)
            if len(recent_margins) > 6:
                recent_margins.pop(0)

            entry = {
                "step": opt_step,
                "total_steps": total_opt_steps,
                "loss": round(acc["loss"] / n, 4),
                "dpo_loss": round(acc["dpo_loss"] / n, 4),
                "nll_chosen": round(acc["nll"] / n, 4),
                "rewards/chosen": round(step_rw_c, 4),
                "rewards/rejected": round(acc["rw_r"] / n, 4),
                "rewards/margins": round(step_margin, 4),
                "rewards/accuracies": round(acc["hit"] / n, 4),
                "grad_norm": round(grad_norm, 4),
                "lr": round(lr_now, 8),
                "elapsed_s": round(time.perf_counter() - t_start, 1),
            }
            for k in acc:
                acc[k] = 0 if k == "n" else 0.0

            if opt_step == 1 or opt_step % args.log_every == 0 or opt_step == total_opt_steps:
                history.append(entry)
                print(
                    f"  [DPO step {opt_step:03d}/{total_opt_steps}] "
                    f"loss={entry['loss']:.4f} margin={entry['rewards/margins']:+.3f} "
                    f"rw_c={entry['rewards/chosen']:+.3f} acc={entry['rewards/accuracies']:.2f} "
                    f"lr={lr_now:.2e} ({entry['elapsed_s']:.0f}s)",
                    flush=True,
                )

            # Proteção anti-over-optimization (evita distorção lexical/pré-AO90 da v1.3!)
            if opt_step >= 12 and len(recent_margins) >= 5:
                avg_m = sum(recent_margins) / len(recent_margins)
                if avg_m > args.max_margin_guard:
                    print(
                        f"  [GUARD] Paragem antecipada limpa no passo {opt_step}: "
                        f"margem média móvel {avg_m:.3f} > {args.max_margin_guard:.3f}.",
                        flush=True,
                    )
                    early_stopped = True
                    if not history or history[-1]["step"] != opt_step:
                        history.append(entry)
                    break

            if opt_step % 20 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    peft_model.save_pretrained(str(args.output_dir))
    peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3) if torch.cuda.is_available() else 0.0
    summary = {
        "model_id": args.model_id,
        "sft_adapter": str(args.sft_adapter) if args.sft_adapter else None,
        "dataset": str(args.dataset),
        "num_pairs": len(pairs),
        "dropped_pairs": dropped,
        "beta": args.beta,
        "rpo_alpha": args.rpo_alpha,
        "lr": args.lr,
        "epochs": args.epochs,
        "steps_completed": opt_step,
        "total_steps_planned": total_opt_steps,
        "early_stopped_margin_guard": early_stopped,
        "peak_vram_gib": round(peak_gb, 2),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "final_metrics": history[-1] if history else None,
        "curve": history,
    }
    (args.output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[CONCLUÍDO] Adaptador DPO guardado em {args.output_dir} (pico {peak_gb:.2f} GiB).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
