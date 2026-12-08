#!/usr/bin/env python3
"""Fase 2 — Camada 2: DPO multi-turno contra drift para pt-BR (Unsloth + TRL).

Ensina o modelo (a partir do checkpoint da Camada 1) a manter Português Europeu
consistente ao longo de diálogos multi-turno face às suas próprias respostas em pt-BR.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Camada 2 — DPO Multi-Turno (CAMÕES)")
    parser.add_argument("--config", type=Path, default=Path("configs/train/layer2_dpo.yaml"))
    parser.add_argument("--model-path", type=str, default=None, help="Adapter/modelo vindo da Camada 1.")
    parser.add_argument("--dataset", type=Path, default=Path("data/phase1/camoes_dpo_multiturn.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/layer2_dpo"))
    parser.add_argument("--hf-repo-id", type=str, default=None)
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
    model_name = args.model_path or cfg["init_model"]

    try:
        import torch
        from datasets import Dataset  # type: ignore[import-not-found]
        from trl import DPOConfig, DPOTrainer  # type: ignore[import-not-found]
        from unsloth import FastLanguageModel, PatchDPOTrainer  # type: ignore[import-not-found]

        PatchDPOTrainer()

        rows = [
            json.loads(line)
            for line in args.dataset.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not rows:
            raise RuntimeError(f"Dataset DPO vazio: {args.dataset}")

        bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=int(cfg["max_seq_length"]),
            dtype=torch.bfloat16 if bf16_ok else None,
            load_in_4bit=bool(cfg.get("load_in_4bit", False)),
        )

        # Se ainda não tiver LoRA carregado, anexa adaptador novo
        if not hasattr(model, "peft_config"):
            model = FastLanguageModel.get_peft_model(
                model,
                r=int(cfg["lora_r"]),
                lora_alpha=int(cfg["lora_alpha"]),
                lora_dropout=0.0,
                target_modules=list(cfg["target_modules"]),
                bias="none",
                use_gradient_checkpointing="unsloth",
            )

        ds = Dataset.from_list(
            [
                {
                    "prompt": r["prompt"],
                    "chosen": r["chosen"],
                    "rejected": r["rejected"],
                }
                for r in rows
            ]
        )

        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            processing_class=tokenizer,
            train_dataset=ds,
            args=DPOConfig(
                output_dir=str(args.output_dir),
                beta=float(cfg.get("beta", 0.1)),
                num_train_epochs=float(cfg["num_train_epochs"]),
                per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
                gradient_accumulation_steps=int(cfg["gradient_accumulation_steps"]),
                learning_rate=float(cfg["learning_rate"]),
                lr_scheduler_type="cosine",
                warmup_ratio=0.1,
                bf16=bf16_ok,
                fp16=not bf16_ok,
                logging_steps=10,
                save_strategy="steps",
                save_steps=int(cfg.get("save_steps", 50)),
                save_total_limit=3,
                push_to_hub=bool(args.hf_repo_id),
                hub_model_id=args.hf_repo_id,
                report_to="none",
            ),
        )

        trainer.train()
        model.save_pretrained(str(args.output_dir / "final_adapter"))
        tokenizer.save_pretrained(str(args.output_dir / "final_adapter"))
        return 0
    finally:
        maybe_unassign_colab(args.colab_unassign)


if __name__ == "__main__":
    raise SystemExit(main())
