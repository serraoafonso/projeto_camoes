#!/usr/bin/env python3
"""Fase 2 — Camada 1: Ajuste leve SFT / BF16 LoRA (Unsloth + TRL).

Características:
- Preserva integralmente o chat template nativo e o modo thinking do modelo base.
- Suporta push frequente de checkpoints para o Hugging Face Hub (resiliência no Colab).
- Suporta `--colab-unassign` para desligar a GPU automaticamente no final.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Camada 1 — SFT BF16 LoRA (CAMÕES)")
    parser.add_argument("--config", type=Path, default=Path("configs/train/layer1_sft.yaml"))
    parser.add_argument("--dataset", type=Path, default=Path("data/phase1/camoes_sft_clean.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/layer1_sft"))
    parser.add_argument("--hf-repo-id", type=str, default=None, help="Repo HF para checkpoints.")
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

        def to_text(ex: dict[str, object]) -> dict[str, str]:
            # Preserva exatamente o chat template, tokens <think> e ferramentas nativas do modelo base
            kwargs: dict[str, object] = {
                "tokenize": False,
                "add_generation_prompt": False,
            }
            if ex.get("tools"):
                kwargs["tools"] = ex["tools"]
            return {"text": tokenizer.apply_chat_template(ex["messages"], **kwargs)}

        ds = Dataset.from_list(rows).map(to_text, remove_columns=list(rows[0].keys()))

        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=ds,
            args=SFTConfig(
                output_dir=str(args.output_dir),
                dataset_text_field="text",
                max_length=int(cfg["max_seq_length"]),
                packing=bool(cfg.get("packing", False)),
                num_train_epochs=float(cfg["num_train_epochs"]),
                per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
                gradient_accumulation_steps=int(cfg["gradient_accumulation_steps"]),
                learning_rate=float(cfg["learning_rate"]),
                lr_scheduler_type=str(cfg.get("lr_scheduler_type", "cosine")),
                warmup_ratio=float(cfg.get("warmup_ratio", 0.05)),
                weight_decay=float(cfg.get("weight_decay", 0.01)),
                bf16=bf16_ok,
                fp16=not bf16_ok,
                logging_steps=int(cfg.get("logging_steps", 10)),
                save_strategy="steps",
                save_steps=int(cfg.get("save_steps", 100)),
                save_total_limit=3,
                push_to_hub=bool(args.hf_repo_id),
                hub_model_id=args.hf_repo_id,
                hub_strategy="every_save",
                report_to="none",
            ),
        )

        trainer.train()
        model.save_pretrained(str(args.output_dir / "final_adapter"))
        tokenizer.save_pretrained(str(args.output_dir / "final_adapter"))
        if args.hf_repo_id:
            model.push_to_hub(args.hf_repo_id)
            tokenizer.push_to_hub(args.hf_repo_id)
        return 0
    finally:
        maybe_unassign_colab(args.colab_unassign)


if __name__ == "__main__":
    raise SystemExit(main())
