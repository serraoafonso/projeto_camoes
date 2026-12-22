#!/usr/bin/env python3
"""Treino BF16 LoRA de Destilação de Contexto On-Policy (OPCD — Proposta 3, Ciclo 3).

Arquitetura de 1 só modelo base em VRAM (~62 GiB na A100 80 GB, zero recarregamentos e zero dupla fusão):
  - Modelo base carregado uma única vez (`Muse-Glimmer-1.5-30B` BF16 texto-só em GPU, ou modelo
    causal genérico em CPU/MPS para validação local).
  - **Aluno (`student`)**: adaptador LoRA treinável inicializado a partir de `--student-init-adapter`
    (ex.: `outputs/muse_exp6a_dpo`) ou LoRA novo sobre o Base. Recebe prompts **sem *system prompt***
    nos exemplos `kind == "chat"` (`85%`) e prompts padrão nos exemplos `kind == "replay"` (`15%`
    matemática + *tool-calling*).
  - **Professor (`teacher`)**:
      * Para `kind == "chat"`: adaptador congelado `teacher` (`--teacher-adapter`, ex.: `outputs/muse_exp6a_dpo`)
        com o ***system prompt* breve pt-PT AO90** (`MUSE_BRIEF_PTPT_SYSTEM_PROMPT`).
      * Para `kind == "replay"`: **`Muse Base` puro (`disable_adapter()`)** — ancora diretamente a Regra 2
        ao modelo Base!
  - **Perda:** KL reversa (`KL(pi_student || pi_teacher)`), KL direta ou JSD token-a-token em blocos
    de baixa VRAM (`chunked_muse_kl_distill_loss`), com alinhamento exato dos tokens de resposta entre
    os prefixos de comprimento distinto (`align_student_teacher_response_positions`) e máscara do cabeçalho
    `to=user` (`mask_muse_dpo_response_body_only` nos exemplos `chat`, preservando `reasoning_content`
    nos exemplos `replay`!).
  - **Seleção pela régua (Passo 0 / B.6):** guarda um checkpoint LoRA a cada `--save-every 10` passos
    (`checkpoint-step-010`, `020`, ...) para seleção objetiva posterior na régua de pares mínimos.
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
    MUSE_BRIEF_PTPT_SYSTEM_PROMPT,
    MUSE_DEFAULT_TRAIN_DATE,
    MUSE_MODEL_ID,
    align_student_teacher_response_positions,
    chunked_muse_kl_distill_loss,
    get_text_backbone_meta,
    isolate_last_assistant_turn_labels,
    load_text_model_bf16,
    mask_muse_dpo_response_body_only,
    render_muse_sft_example,
)


def _make_optimizer(params: list[torch.nn.Parameter], *, lr: float, weight_decay: float, kind: str) -> tuple[Any, str]:
    if kind == "adamw8bit":
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay), "AdamW8bit"
        except Exception as exc:
            print(f"[WARN] AdamW8bit indisponível ({exc}); fallback para torch.optim.AdamW.", flush=True)
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay), "AdamW"


def _strip_system_messages(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(m) for m in msgs if m.get("role") != "system"]


def _with_system_prompt(msgs: list[dict[str, Any]], sys_prompt: str) -> list[dict[str, Any]]:
    body = _strip_system_messages(msgs)
    return [{"role": "system", "content": sys_prompt}] + body


def render_opcd_example(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    teacher_system_prompt: str = MUSE_BRIEF_PTPT_SYSTEM_PROMPT,
    default_kl_mode: str = "reverse_kl",
    max_seq_len: int = 3072,
    teacher_max_seq_len: int | None = None,
    fixed_date: str = MUSE_DEFAULT_TRAIN_DATE,
) -> dict[str, Any] | None:
    """Renderiza e alinha exatamente um exemplo OPCD `(student_ids, teacher_ids, s_pos, t_pos, targets)`.

    Falha explicitamente (`ValueError`) se `kind` estiver em falta ou for inválido, impedindo que
    exemplos de replay sejam silenciosamente tratados como chat.

    Com `student_reasoning` e/ou `teacher_reasoning` (Ciclo 4), cada lado mantém o seu próprio raciocínio
    no prefixo e a perda incide só no corpo da resposta, que é o único texto comum aos dois.
    """
    if "kind" not in row or str(row["kind"]).strip().lower() not in {"chat", "replay"}:
        raise ValueError(
            f"Campo `kind` obrigatório ('chat' ou 'replay') em falta ou inválido em task_id={row.get('task_id')!r}: "
            f"recebido {row.get('kind')!r}."
        )
    kind = str(row["kind"]).strip().lower()
    kl_mode = str(row.get("kl_mode") or default_kl_mode).strip().lower()
    if kl_mode not in {"reverse_kl", "forward_kl", "jsd"}:
        raise ValueError(f"Campo `kl_mode` inválido em task_id={row.get('task_id')!r}: {kl_mode!r}")

    response_text = str(row.get("response_text", row.get("response", ""))).strip()
    reasoning_text = row.get("reasoning_content")
    tool_calls = row.get("tool_calls")
    tools = row.get("tools")
    effort = row.get("reasoning_effort", "low")

    if not response_text and not tool_calls:
        return None

    separate_reasoning = "student_reasoning" in row or "teacher_reasoning" in row

    def _assistant_message(reasoning: str | None) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": response_text}
        if reasoning:
            msg["reasoning_content"] = reasoning
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return msg

    s_asst = _assistant_message(row.get("student_reasoning", reasoning_text))
    t_asst = _assistant_message(row.get("teacher_reasoning", reasoning_text))

    if "student_messages" in row and "teacher_messages" in row:
        s_prompt = list(row["student_messages"])
        t_prompt = list(row["teacher_messages"])
    elif "messages_prompt" in row:
        base_prompt = list(row["messages_prompt"])
        if kind == "chat":
            s_prompt = _strip_system_messages(base_prompt)
            t_prompt = _with_system_prompt(base_prompt, teacher_system_prompt)
        else:
            s_prompt = list(base_prompt)
            t_prompt = list(base_prompt)
    else:
        raise ValueError(
            f"Registo OPCD sem `student_messages`/`teacher_messages` nem `messages_prompt`: task_id={row.get('task_id')!r}"
        )

    s_rec = {
        "task_id": row.get("task_id", ""),
        "messages": s_prompt + [s_asst],
        "reasoning_effort": effort,
        "tools": tools,
    }
    t_rec = {
        "task_id": row.get("task_id", ""),
        "messages": t_prompt + [t_asst],
        "reasoning_effort": row.get("teacher_reasoning_effort", effort),
        "tools": tools,
    }
    s_ex = render_muse_sft_example(tokenizer, s_rec, max_seq_len=max_seq_len, fixed_current_date=fixed_date)
    t_ex = render_muse_sft_example(
        tokenizer, t_rec, max_seq_len=teacher_max_seq_len or max_seq_len, fixed_current_date=fixed_date
    )
    if s_ex is None or t_ex is None:
        return None

    # Com raciocínios separados só o corpo da resposta é comum aos dois lados.
    # Em `chat` sem reasoning_content, mascarar cabeçalho `to=user` para não ensinar a saltar raciocínio!
    # Em `replay` (ou se houver reasoning_content explícito), preservar o último turno completo!
    if separate_reasoning or (kind == "chat" and not reasoning_text):
        s_labels = mask_muse_dpo_response_body_only(s_ex["input_ids"], s_ex["labels"], tokenizer=tokenizer)
        t_labels = mask_muse_dpo_response_body_only(t_ex["input_ids"], t_ex["labels"], tokenizer=tokenizer)
    else:
        s_labels = isolate_last_assistant_turn_labels(s_ex["labels"])
        t_labels = isolate_last_assistant_turn_labels(t_ex["labels"])

    s_pos, t_pos, target_ids = align_student_teacher_response_positions(
        s_ex["input_ids"], s_labels, t_ex["input_ids"], t_labels
    )
    if len(target_ids) < 4:
        return None

    sft_alpha_override = row.get("sft_alpha_override")
    if sft_alpha_override is None and row.get("has_detector_marks"):
        sft_alpha_override = 0.0

    return {
        "task_id": row.get("task_id", ""),
        "kind": kind,
        "subkind": str(row.get("subkind", kind)),
        "kl_mode": kl_mode,
        "sft_alpha_override": float(sft_alpha_override) if sft_alpha_override is not None else None,
        "num_turns": int(row.get("num_turns", sum(1 for m in s_prompt if m.get("role") == "user"))),
        "student_ids": s_ex["input_ids"],
        "teacher_ids": t_ex["input_ids"],
        "s_pos": s_pos,
        "t_pos": t_pos,
        "target_ids": target_ids,
    }


def _copy_adapter_weights(peft_model: Any, src_adapter: str, dst_adapter: str) -> int:
    """Copia os pesos LoRA de `src_adapter` para `dst_adapter` in-place (inicialização do aluno)."""
    state = dict(peft_model.named_parameters())
    copied = 0
    with torch.no_grad():
        for name, param in state.items():
            src_marker = f".{src_adapter}."
            if src_marker in name:
                dst_name = name.replace(src_marker, f".{dst_adapter}.")
                if dst_name in state:
                    state[dst_name].data.copy_(param.data)
                    copied += 1
    return copied


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default=MUSE_MODEL_ID)
    ap.add_argument("--dataset", type=Path, required=True, help="JSONL de rollouts OPCD (`chat` + `replay`).")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument(
        "--teacher-adapter",
        type=Path,
        default=None,
        help="Adaptador LoRA congelado do professor para `kind=chat` (ex.: outputs/muse_exp6a_dpo). Se omitido, usa Base.",
    )
    ap.add_argument(
        "--student-init-adapter",
        type=Path,
        default=None,
        help="Adaptador LoRA de partida para inicializar o aluno (ex.: outputs/muse_exp6a_dpo). Se omitido, LoRA novo no Base.",
    )
    ap.add_argument("--teacher-system-prompt", type=str, default=MUSE_BRIEF_PTPT_SYSTEM_PROMPT)
    ap.add_argument("--kl-mode", choices=["reverse_kl", "forward_kl", "jsd"], default="reverse_kl")
    ap.add_argument("--kl-temperature", type=float, default=1.0)
    ap.add_argument("--sft-alpha", type=float, default=0.05, help="Âncora NLL ligeira sobre os tokens do rollout (0=KL puro).")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument(
        "--teacher-max-seq-len", type=int, default=None, help="Limite do lado do professor (contexto com fontes)."
    )
    ap.add_argument("--max-drop-pct", type=float, default=10.0, help="Aborta antes do 1.º passo se descartados > X%%.")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--warmup-ratio", type=float, default=0.10)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=20, help="Guardar checkpoint LoRA do aluno a cada N passos.")
    ap.add_argument("--optimizer", choices=["adamw8bit", "adamw"], default="adamw8bit")
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--fixed-date", default=MUSE_DEFAULT_TRAIN_DATE)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=5)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = [json.loads(l) for l in args.dataset.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[INFO] Dataset OPCD carregado: {len(raw_rows)} exemplos de {args.dataset}", flush=True)

    model, tokenizer = load_text_model_bf16(args.model_id, drop_vision=True)
    meta = get_text_backbone_meta(model)
    dev = meta["device"]
    out_mult = meta["output_multiplier"]
    softcap = meta["final_logit_softcapping"]
    print(f"[INFO] Modelo base {args.model_id} carregado em {dev} (is_muse={meta['is_muse']}).", flush=True)

    examples: list[dict[str, Any]] = []
    dropped = 0
    dropped_by_num_turns: dict[str, int] = {}
    for row in raw_rows:
        ex = render_opcd_example(
            tokenizer,
            row,
            teacher_system_prompt=args.teacher_system_prompt,
            default_kl_mode=args.kl_mode,
            max_seq_len=args.max_seq_len,
            teacher_max_seq_len=args.teacher_max_seq_len,
            fixed_date=args.fixed_date,
        )
        if ex is None:
            dropped += 1
            s_msgs = row.get("student_messages") or row.get("messages_prompt") or []
            nt = str(int(row.get("num_turns", sum(1 for m in s_msgs if m.get("role") == "user"))))
            dropped_by_num_turns[nt] = dropped_by_num_turns.get(nt, 0) + 1
        else:
            examples.append(ex)
    if not examples:
        raise RuntimeError("Nenhum exemplo OPCD válido após alinhamento!")
    drop_pct = 100.0 * dropped / max(1, len(raw_rows))
    if drop_pct > args.max_drop_pct:
        raise RuntimeError(
            f"ABORTADO antes do 1.º passo: descartados {dropped}/{len(raw_rows)} ({drop_pct:.1f}% > limite {args.max_drop_pct:.1f}%), "
            f"por n.º de turnos: {dropped_by_num_turns}."
        )
    n_chat = sum(1 for e in examples if e["kind"] == "chat")
    n_rep = len(examples) - n_chat
    n_rev = sum(1 for e in examples if e["kl_mode"] == "reverse_kl")
    n_fwd = sum(1 for e in examples if e["kl_mode"] == "forward_kl")
    n_mt = sum(1 for e in examples if e["kind"] == "chat" and e["num_turns"] >= 2)
    n_sft0 = sum(1 for e in examples if e.get("sft_alpha_override") == 0.0)
    print(
        f"[INFO] Exemplos OPCD alinhados: {len(examples)} "
        f"(chat={n_chat} [mt={n_mt}], replay={n_rep}, revKL={n_rev}, fwdKL={n_fwd}, sft0={n_sft0}, descartados={dropped})",
        flush=True,
    )

    # Configurar adaptadores PEFT num único modelo base em VRAM
    from peft import LoraConfig, PeftModel, get_peft_model

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    has_teacher_adapter = args.teacher_adapter is not None
    if args.student_init_adapter is not None:
        peft_model = PeftModel.from_pretrained(
            model, str(args.student_init_adapter), adapter_name="student", is_trainable=True
        )
        print(f"[OK] Aluno inicializado de {args.student_init_adapter}", flush=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=meta["lora_target_modules"],
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(model, lora_cfg, adapter_name="student")
        print("[OK] Aluno inicializado como LoRA novo sobre o modelo base.", flush=True)

    if has_teacher_adapter:
        peft_model.load_adapter(str(args.teacher_adapter), adapter_name="teacher", is_trainable=False)
        print(f"[OK] Professor congelado carregado de {args.teacher_adapter}", flush=True)

    # Garantir que APENAS os parâmetros do adaptador `student` têm gradiente ativo
    peft_model.set_adapter("student")
    for n, p in peft_model.named_parameters():
        p.requires_grad = ".student." in n

    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("ABORTADO: 0 parâmetros treináveis no adaptador `student`!")
    print(
        f"[OK] Parâmetros treináveis (`student`): {sum(p.numel() for p in trainable_params):,} ({len(trainable_params)} tensores)",
        flush=True,
    )

    rng = random.Random(args.seed)
    order: list[int] = []
    full_epochs = int(math.floor(args.epochs))
    frac = args.epochs - full_epochs
    for _ in range(full_epochs):
        idxs = list(range(len(examples)))
        rng.shuffle(idxs)
        order.extend(idxs)
    if frac > 1e-6:
        idxs = list(range(len(examples)))
        rng.shuffle(idxs)
        order.extend(idxs[: max(1, int(round(len(examples) * frac)))])

    total_opt_steps = max(1, math.ceil(len(order) / args.grad_accum))
    warmup_steps = max(1, int(round(total_opt_steps * args.warmup_ratio)))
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

    base_gen = peft_model.base_model.model
    backbone = base_gen.model if hasattr(base_gen, "model") else base_gen
    lm_head = base_gen.lm_head

    optimizer.zero_grad(set_to_none=True)
    history: list[dict[str, Any]] = []
    saved_checkpoints: list[str] = []
    t_start = time.perf_counter()
    acc = {"loss": 0.0, "kl": 0.0, "nll": 0.0, "n": 0}
    opt_step = 0

    for micro_idx, ex_idx in enumerate(order, start=1):
        ex = examples[ex_idx]
        s_ids = torch.tensor([ex["student_ids"]], dtype=torch.long, device=dev)
        t_ids = torch.tensor([ex["teacher_ids"]], dtype=torch.long, device=dev)

        # 1. Forward do Professor (sem gradiente): `teacher` (6A+brief SP) para chat; `Base` para replay!
        peft_model.eval()
        with torch.no_grad():
            if ex["kind"] == "chat" and has_teacher_adapter:
                peft_model.set_adapter("teacher")
                t_out = backbone(input_ids=t_ids, attention_mask=torch.ones_like(t_ids), use_cache=False)
                t_hidden = t_out.last_hidden_state.detach()
                del t_out
            else:
                with peft_model.disable_adapter():
                    t_out = backbone(input_ids=t_ids, attention_mask=torch.ones_like(t_ids), use_cache=False)
                    t_hidden = t_out.last_hidden_state.detach()
                    del t_out

        # 2. Forward do Aluno (com gradiente) sob o adaptador `student`
        peft_model.set_adapter("student")
        peft_model.train()
        s_out = backbone(input_ids=s_ids, attention_mask=torch.ones_like(s_ids), use_cache=False)
        eff_sft_alpha = (
            float(ex["sft_alpha_override"]) if ex.get("sft_alpha_override") is not None else float(args.sft_alpha)
        )
        total_loss, mean_kl, mean_nll = chunked_muse_kl_distill_loss(
            s_out.last_hidden_state,
            t_hidden,
            lm_head,
            ex["s_pos"],
            ex["t_pos"],
            ex["target_ids"],
            output_multiplier=out_mult,
            final_logit_softcapping=softcap,
            mode=ex["kl_mode"],
            temperature=args.kl_temperature,
            sft_alpha=eff_sft_alpha,
            chunk_size=args.chunk_size,
        )
        del s_out, t_hidden

        remaining = min(args.grad_accum, len(order) - ((micro_idx - 1) // args.grad_accum) * args.grad_accum)
        (total_loss / float(max(1, remaining))).backward()

        acc["loss"] += float(total_loss.detach().cpu().item())
        acc["kl"] += float(mean_kl.cpu().item())
        acc["nll"] += float(mean_nll.cpu().item())
        acc["n"] += 1
        del s_ids, t_ids, total_loss, mean_kl, mean_nll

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
            entry = {
                "step": opt_step,
                "total_steps": total_opt_steps,
                "loss": round(acc["loss"] / n, 4),
                "kl": round(acc["kl"] / n, 4),
                "nll": round(acc["nll"] / n, 4),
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
                    f"  [Muse-OPCD {opt_step:03d}/{total_opt_steps}] "
                    f"loss={entry['loss']:.4f} kl={entry['kl']:.4f} nll={entry['nll']:.4f} "
                    f"gn={entry['grad_norm']:.2f} lr={lr_now:.2e} vram={vram_now:.2f}GiB ({entry['elapsed_s']:.0f}s)",
                    flush=True,
                )

            if args.save_every > 0 and opt_step % args.save_every == 0 and opt_step < total_opt_steps:
                ckpt_dir = args.output_dir / f"checkpoint-step-{opt_step:03d}"
                peft_model.save_pretrained(str(ckpt_dir), selected_adapters=["student"])
                # Mover subpasta `student/` para a raiz do checkpoint se o PEFT criar subpasta
                sub = ckpt_dir / "student"
                if sub.is_dir():
                    for f in sub.iterdir():
                        f.replace(ckpt_dir / f.name)
                    sub.rmdir()
                saved_checkpoints.append(str(ckpt_dir))
                print(f"  [CKPT] Checkpoint OPCD guardado em {ckpt_dir}", flush=True)

            if opt_step % 20 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # Guardar adaptador final do aluno na raiz de --output-dir
    peft_model.set_adapter("student")
    peft_model.save_pretrained(str(args.output_dir), selected_adapters=["student"])
    sub = args.output_dir / "student"
    if sub.is_dir():
        for f in sub.iterdir():
            f.replace(args.output_dir / f.name)
        sub.rmdir()

    peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3) if torch.cuda.is_available() else 0.0
    summary = {
        "model_id": args.model_id,
        "dataset": str(args.dataset),
        "teacher_adapter": str(args.teacher_adapter) if args.teacher_adapter else None,
        "student_init_adapter": str(args.student_init_adapter) if args.student_init_adapter else None,
        "kl_mode": args.kl_mode,
        "kl_temperature": args.kl_temperature,
        "sft_alpha": args.sft_alpha,
        "num_examples": len(examples),
        "num_chat": n_chat,
        "num_chat_multiturn": n_mt,
        "num_replay": n_rep,
        "num_reverse_kl": n_rev,
        "num_forward_kl": n_fwd,
        "num_sft_alpha_zero": n_sft0,
        "dropped": dropped,
        "drop_pct": round(drop_pct, 2),
        "dropped_by_num_turns": dict(sorted(dropped_by_num_turns.items())),
        "max_seq_len": args.max_seq_len,
        "teacher_max_seq_len": args.teacher_max_seq_len,
        "lr": args.lr,
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "optimizer": opt_name,
        "steps_completed": opt_step,
        "total_steps_planned": total_opt_steps,
        "save_every": args.save_every,
        "saved_checkpoints": saved_checkpoints,
        "peak_vram_gib": round(peak_gb, 2),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "final_metrics": history[-1] if history else None,
        "curve": history,
    }
    (args.output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\n[CONCLUÍDO] Adaptador OPCD guardado em {args.output_dir} (pico {peak_gb:.2f} GiB).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
