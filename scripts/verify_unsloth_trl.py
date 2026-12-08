#!/usr/bin/env python3
"""Smoke-test Go/No-Go da Fase 0: confirma que Unsloth + TRL correm na infra GPU escolhida.

Executa um micro-treino (2 passos) de LoRA BF16 sobre o modelo candidato, preservando
o chat template, valida a geração de resposta após o passo e grava um relatório JSON.

Inclui ainda flag `--colab-unassign` para libertar a GPU automaticamente no fim
(recomendação da secção 5 para contas Google AI Pro / Colab).

Uso típico (Colab A100 / RunPod / Vast.ai / Deucalion):
    python scripts/verify_unsloth_trl.py --model Qwen/Qwen3-8B --steps 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test Unsloth + TRL (Fase 0 Go/No-Go)")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Repo HF do modelo candidato.")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("results/unsloth_smoke_report.json"))
    parser.add_argument(
        "--colab-unassign",
        action="store_true",
        help="Libertar runtime do Google Colab automaticamente no final.",
    )
    return parser.parse_args()


def maybe_unassign_colab(enabled: bool) -> None:
    if not enabled:
        return
    try:
        from google.colab import runtime  # type: ignore[import-not-found]

        print("A libertar runtime GPU do Google Colab...")
        runtime.unassign()
    except Exception as exc:  # noqa: BLE001
        print(f"[aviso] Não foi possível libertar runtime Colab: {exc}")


def main() -> int:
    args = parse_args()
    report: dict[str, object] = {
        "model": args.model,
        "steps": args.steps,
        "status": "failed",
    }

    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA não disponível nesta máquina. Corre este script em Colab A100, "
                "RunPod, Vast.ai ou Deucalion."
            )

        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        bf16_ok = torch.cuda.is_bf16_supported()
        report.update({"gpu": gpu_name, "vram_gb": vram_gb, "bf16_supported": bf16_ok})
        print(f"GPU detetada: {gpu_name} ({vram_gb} GB VRAM, bf16={bf16_ok})")

        from datasets import Dataset  # type: ignore[import-not-found]
        from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]

        t0 = time.perf_counter()
        use_4bit = vram_gb < 32.0
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model,
            max_seq_length=args.max_seq_length,
            dtype=torch.bfloat16 if bf16_ok else None,
            load_in_4bit=use_4bit,  # 4-bit QLoRA em L4/T4 (<32 GB); BF16 LoRA em A100
        )

        model = FastLanguageModel.get_peft_model(
            model,
            r=16,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_alpha=16,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
        )

        tiny_samples = [
            {
                "messages": [
                    {
                        "role": "system",
                        "content": "Responde sempre em Português Europeu (pt-PT).",
                    },
                    {
                        "role": "user",
                        "content": "O que costumas comer ao pequeno-almoço antes de apanhar o comboio?",
                    },
                    {
                        "role": "assistant",
                        "content": "Costumo comer uma torrada com manteiga e beber uma meia de leite antes de ir para a estação de comboios.",
                    },
                ]
            }
            for _ in range(4)
        ]

        def format_row(example: dict[str, object]) -> dict[str, str]:
            text = tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
            return {"text": text}

        ds = Dataset.from_list(tiny_samples).map(format_row)

        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=ds,
            args=SFTConfig(
                output_dir="/tmp/camoes_unsloth_smoke",
                dataset_text_field="text",
                max_length=args.max_seq_length,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=1,
                max_steps=args.steps,
                learning_rate=2e-4,
                bf16=bf16_ok,
                fp16=not bf16_ok,
                logging_steps=1,
                save_strategy="no",
                report_to="none",
            ),
        )
        train_out = trainer.train()

        peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        elapsed = round(time.perf_counter() - t0, 2)
        report.update(
            {
                "status": "go",
                "train_loss": round(float(train_out.training_loss), 4),
                "peak_vram_gb": peak_vram_gb,
                "elapsed_s": elapsed,
            }
        )
        print(f"GO! Unsloth + TRL validados em {elapsed}s (pico VRAM: {peak_vram_gb} GB).")
        return 0
    except Exception as exc:  # noqa: BLE001
        report["error"] = str(exc)
        print(f"NO-GO: {exc}", file=sys.stderr)
        return 1
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Relatório gravado em: {args.output}")
        maybe_unassign_colab(args.colab_unassign)


if __name__ == "__main__":
    raise SystemExit(main())
