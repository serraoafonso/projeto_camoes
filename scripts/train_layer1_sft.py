#!/usr/bin/env python3
"""Fase 2 — Camada 1: Ajuste leve SFT / LoRA (Unsloth + TRL).

Características:
- Preserva integralmente o chat template nativo, `<think>` e `<tool_call>` XML do modelo base.
- Renderiza os prompts em Python puro antes de `Dataset.from_list` (evita erros de schema Arrow
  quando coexistem exemplos com e sem `tool_calls`/`tools`).
- Suporta push frequente de checkpoints para o Hugging Face Hub (resiliência no Colab).
- Suporta `--colab-unassign` para desligar a GPU automaticamente no final.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import yaml

from camoes.data.phase1_lab import render_sft_example
from camoes.data.sft_masking import (
    IGNORE_INDEX,
    AssistantOnlyDataCollator,
    collect_repro_metadata,
    count_truncated_assistant_turns,
    mask_assistant_only_labels,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Camada 1 — SFT LoRA (CAMÕES)")
    parser.add_argument("--config", type=Path, default=Path("configs/train/layer1_sft.yaml"))
    parser.add_argument("--dataset", type=Path, default=Path("data/phase1/camoes_sft_clean.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/layer1_sft"))
    parser.add_argument(
        "--merge-16bit-dir",
        type=Path,
        default=None,
        help="Opcional: fundir o adaptador LoRA em pesos BF16 16-bit completos neste diretório.",
    )
    parser.add_argument("--hf-repo-id", type=str, default=None, help="Repo HF para checkpoints.")
    parser.add_argument(
        "--train-on-responses-only",
        action="store_true",
        help="Forçar cálculo da loss apenas nas respostas do assistente (sobrepõe YAML).",
    )
    parser.add_argument("--colab-unassign", action="store_true")
    return parser.parse_args()


def maybe_unassign_colab(enabled: bool) -> None:
    if not enabled:
        return
    try:
        from google.colab import runtime  # type: ignore[import-not-found]

        runtime.unassign()
    except Exception:  # noqa: BLE001
        pass


def main() -> int:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    try:
        import inspect
        import unsloth  # noqa: F401  # type: ignore[import-not-found]
        import torch
        from datasets import Dataset  # type: ignore[import-not-found]
        from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]

        rows = [
            json.loads(line)
            for line in args.dataset.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not rows:
            raise RuntimeError(f"Dataset SFT vazio: {args.dataset}")

        bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        load_in_4bit = bool(cfg.get("load_in_4bit", False)) or (vram_gb < 32.0)
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg["base_model"],
            max_seq_length=int(cfg["max_seq_length"]),
            dtype=torch.bfloat16 if bf16_ok else None,
            load_in_4bit=load_in_4bit,
        )

        model = FastLanguageModel.get_peft_model(
            model,
            r=int(cfg["lora_r"]),
            lora_alpha=int(cfg["lora_alpha"]),
            lora_dropout=float(cfg.get("lora_dropout", 0.0)),
            target_modules=list(cfg["target_modules"]),
            bias="none",
            use_gradient_checkpointing="unsloth",
        )

        # Renderiza em Python puro ANTES de Dataset.from_list para preservar `tools` e `tool_calls`
        rendered_rows: list[dict[str, str]] = []
        skipped = 0
        tool_call_rendered = 0
        composition: Counter[str] = Counter()
        for row in rows:
            try:
                text = render_sft_example(row, tokenizer)
            except Exception as exc:  # noqa: BLE001
                skipped += 1
                print(f"[AVISO] Exemplo ignorado ao renderizar chat_template: {exc}")
                continue
            rendered_rows.append({"text": text})
            if "<tool_call>" in text:
                tool_call_rendered += 1
            src_key = str(row.get("subsource") or row.get("source") or "unknown")
            composition[src_key] += 1

        if not rendered_rows:
            raise RuntimeError("Nenhum exemplo renderizado com sucesso.")

        train_responses_only = bool(cfg.get("train_on_responses_only", False)) or bool(
            args.train_on_responses_only
        )
        effective_packing = bool(cfg.get("packing", False))
        max_seq_len = int(cfg["max_seq_length"])
        text_tok = getattr(tokenizer, "tokenizer", tokenizer)
        if getattr(text_tok, "pad_token", None) is None and getattr(text_tok, "eos_token", None) is not None:
            text_tok.pad_token = text_tok.eos_token
        pad_id = int(getattr(text_tok, "pad_token_id", 0) or 0)

        truncated_no_assistant = 0
        truncated_assistant_turns = 0
        assistant_token_fraction: float | None = None
        data_collator = None

        if train_responses_only:
            if effective_packing:
                print(
                    "[INFO] `train_on_responses_only=true`: a desativar `packing` para evitar "
                    "contaminação cruzada entre conversas e preservar máscaras exatas."
                )
                effective_packing = False

            response_part = str(cfg.get("response_part", "<|im_start|>assistant\n"))
            im_end_token = str(cfg.get("im_end_token", "<|im_end|>"))
            assistant_header_ids = text_tok.encode(response_part, add_special_tokens=False)
            im_end_ids = text_tok.encode(im_end_token, add_special_tokens=False)
            if not assistant_header_ids or not im_end_ids:
                raise RuntimeError(
                    f"Delimitadores inválidos para máscara assistant-only: "
                    f"response_part={response_part!r} ({assistant_header_ids}), "
                    f"im_end={im_end_token!r} ({im_end_ids})"
                )

            tokenized_rows: list[dict[str, list[int]]] = []
            total_tokens = 0
            total_unmasked = 0
            for item in rendered_rows:
                ids = text_tok.encode(
                    item["text"],
                    add_special_tokens=False,
                    truncation=True,
                    max_length=max_seq_len,
                )
                truncated_assistant_turns += count_truncated_assistant_turns(
                    ids, assistant_header_ids, im_end_ids
                )
                labels, unmasked = mask_assistant_only_labels(
                    ids, assistant_header_ids, im_end_ids, mask_truncated_turn=True
                )
                if unmasked == 0:
                    truncated_no_assistant += 1
                    continue
                tokenized_rows.append(
                    {
                        "input_ids": ids,
                        "attention_mask": [1] * len(ids),
                        "labels": labels,
                    }
                )
                total_tokens += len(ids)
                total_unmasked += unmasked

            if not tokenized_rows:
                raise RuntimeError("Nenhum exemplo válido após aplicar máscara assistant-only.")

            assistant_token_fraction = round(total_unmasked / max(total_tokens, 1), 4)
            print(
                f"Dataset SFT assistant-only pronto: {len(tokenized_rows)} exemplos "
                f"(descartados sem resposta por truncagem={truncated_no_assistant}, "
                f"turnos truncados sem <|im_end|> mascarados={truncated_assistant_turns}, "
                f"com <tool_call>={tool_call_rendered}, "
                f"tokens de assistente ativos={assistant_token_fraction:.1%})"
            )
            ds = Dataset.from_list(tokenized_rows)
            data_collator = AssistantOnlyDataCollator(pad_token_id=pad_id)
        else:
            print(
                f"Dataset pronto: {len(rendered_rows)} exemplos renderizados "
                f"(com <tool_call>={tool_call_rendered}, ignorados={skipped})"
            )
            ds = Dataset.from_list(rendered_rows)

        sft_kwargs: dict[str, object] = {
            "output_dir": str(args.output_dir),
            "max_length": max_seq_len,
            "packing": effective_packing,
            "num_train_epochs": float(cfg["num_train_epochs"]),
            "per_device_train_batch_size": int(cfg["per_device_train_batch_size"]),
            "gradient_accumulation_steps": int(cfg["gradient_accumulation_steps"]),
            "learning_rate": float(cfg["learning_rate"]),
            "lr_scheduler_type": str(cfg.get("lr_scheduler_type", "cosine")),
            "weight_decay": float(cfg.get("weight_decay", 0.01)),
            "bf16": bf16_ok,
            "fp16": not bf16_ok,
            "logging_steps": int(cfg.get("logging_steps", 10)),
            "save_strategy": "steps",
            "save_steps": int(cfg.get("save_steps", 100)),
            "save_total_limit": 3,
            "seed": int(cfg.get("seed", 42)),
            "push_to_hub": bool(args.hf_repo_id),
            "hub_model_id": args.hf_repo_id,
            "hub_strategy": "every_save",
            "report_to": "none",
        }
        if not train_responses_only:
            sft_kwargs["dataset_text_field"] = "text"
        sft_params = inspect.signature(SFTConfig.__init__).parameters
        ignored_config_keys: list[str] = []
        if train_responses_only and "remove_unused_columns" in sft_params:
            sft_kwargs["remove_unused_columns"] = False
        warmup_val = float(cfg.get("warmup_ratio", 0.05))
        if "warmup_ratio" in sft_params:
            sft_kwargs["warmup_ratio"] = warmup_val
        elif "warmup_steps" in sft_params:
            # Em Transformers >=5.x, warmup_steps aceita float (fração) ou int
            sft_kwargs["warmup_steps"] = warmup_val
        else:
            ignored_config_keys.append("warmup_ratio")
        if cfg.get("max_steps") is not None:
            sft_kwargs["max_steps"] = int(cfg["max_steps"])

        trainer_kwargs: dict[str, object] = {
            "model": model,
            "processing_class": text_tok if train_responses_only else tokenizer,
            "train_dataset": ds,
            "args": SFTConfig(**sft_kwargs),
        }
        if data_collator is not None:
            trainer_kwargs["data_collator"] = data_collator

        trainer = SFTTrainer(**trainer_kwargs)

        if train_responses_only:
            # Verificação em runtime: garante que o TRL/Unsloth não sobrescreveu `labels`
            first_batch = next(iter(trainer.get_train_dataloader()))
            batch_labels = first_batch["labels"]
            masked_cnt = int((batch_labels == IGNORE_INDEX).sum().item())
            active_cnt = int((batch_labels != IGNORE_INDEX).sum().item())
            if masked_cnt == 0 or active_cnt == 0:
                raise RuntimeError(
                    f"Verificação da máscara assistant-only falhou no 1.º batch: "
                    f"masked={masked_cnt}, active={active_cnt}."
                )
            print(
                f"[OK] Máscara assistant-only verificada no 1.º batch: "
                f"masked={masked_cnt}, active={active_cnt} ({active_cnt / (masked_cnt + active_cnt):.1%})."
            )

        t0 = time.time()
        train_result = trainer.train()
        elapsed_s = round(time.time() - t0, 2)
        peak_vram_gb = (
            round(torch.cuda.max_memory_allocated() / (1024**3), 2)
            if torch.cuda.is_available()
            else 0.0
        )

        adapter_dir = args.output_dir / "final_adapter"
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))

        merged_dir_str: str | None = None
        if args.merge_16bit_dir is not None:
            args.merge_16bit_dir.mkdir(parents=True, exist_ok=True)
            print(f"[INFO] A fundir adaptador SFT em 16-bit BF16 para {args.merge_16bit_dir}...")
            model.save_pretrained_merged(
                str(args.merge_16bit_dir),
                tokenizer,
                save_method="merged_16bit",
            )
            merged_dir_str = str(args.merge_16bit_dir)

        effective_args = (
            trainer.args.to_dict() if hasattr(trainer.args, "to_dict") else dict(sft_kwargs)
        )
        log_history = list(getattr(getattr(trainer, "state", None), "log_history", []) or [])

        summary = {
            "config": str(args.config),
            "dataset": str(args.dataset),
            "base_model": cfg["base_model"],
            "load_in_4bit": load_in_4bit,
            "train_on_responses_only": train_responses_only,
            "assistant_token_fraction": assistant_token_fraction,
            "truncated_no_assistant": truncated_no_assistant,
            "truncated_assistant_turns": truncated_assistant_turns,
            "dataset_examples": len(ds),
            "tool_call_examples_rendered": tool_call_rendered,
            "skipped_examples": skipped,
            "composition": dict(composition),
            "packing": effective_packing,
            "max_seq_length": max_seq_len,
            "num_train_epochs": float(cfg["num_train_epochs"]),
            "max_steps": cfg.get("max_steps"),
            "global_step": int(getattr(train_result, "global_step", 0)),
            "effective_batch_size": int(cfg["per_device_train_batch_size"])
            * int(cfg["gradient_accumulation_steps"]),
            "learning_rate": float(cfg["learning_rate"]),
            "train_loss": round(float(getattr(train_result, "training_loss", 0.0)), 4),
            "peak_vram_gb": peak_vram_gb,
            "elapsed_s": elapsed_s,
            "adapter_dir": str(adapter_dir),
            "merged_16bit_dir": merged_dir_str,
            "ignored_config_keys": ignored_config_keys,
            "effective_trainer_args": effective_args,
            "log_history": log_history,
            "reproducibility": collect_repro_metadata(args.dataset),
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "train_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))

        if args.hf_repo_id:
            model.push_to_hub(args.hf_repo_id)
            tokenizer.push_to_hub(args.hf_repo_id)
        return 0
    finally:
        maybe_unassign_colab(args.colab_unassign)


if __name__ == "__main__":
    raise SystemExit(main())
