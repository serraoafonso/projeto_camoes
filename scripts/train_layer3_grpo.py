#!/usr/bin/env python3
"""Fase 2 — Camada 3 (Bónus R&D): GRPO com recompensa determinística pt-PT.

Usa o detetor determinístico de pt-BR (`camoes.detector.pt_pt_grpo_reward`) como
função de recompensa verificável (custo 0€ e impossível de enganar) — explorando
diretamente uma das linhas deixadas como trabalho futuro no paper do AMALIA.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from camoes.detector import pt_pt_grpo_reward
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Camada 3 — GRPO com recompensa pt-PT (CAMÕES)")
    parser.add_argument("--model-path", type=str, required=True, help="Modelo ou adapter da Camada 2.")
    parser.add_argument("--prompts-jsonl", type=Path, required=True, help="JSONL com campo 'prompt' (str ou messages).")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/layer3_grpo"))
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--colab-unassign", action="store_true")
    return parser.parse_args()


def _extract_completion_texts(completions: list[object]) -> list[str]:
    texts: list[str] = []
    for item in completions:
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, list) and item and isinstance(item[0], dict):
            texts.append(str(item[-1].get("content", "")))
        elif isinstance(item, dict):
            texts.append(str(item.get("content", "")))
        else:
            texts.append(str(item))
    return texts


def camoes_grpo_reward_func(completions: list[object], **kwargs: object) -> list[float]:
    """Combina fidelidade determinística pt-PT com sanidade mínima de comprimento."""
    texts = _extract_completion_texts(completions)
    base_rewards = pt_pt_grpo_reward(texts, **kwargs)
    adjusted: list[float] = []
    for txt, rew in zip(texts, base_rewards):
        # Penalizar respostas vazias ou degeneradas (evita reward hacking de responder 1 palavra)
        if len(txt.strip()) < 40:
            adjusted.append(0.0)
        else:
            adjusted.append(rew)
    return adjusted


def main() -> int:
    args = parse_args()

    try:
        import torch
        from datasets import Dataset  # type: ignore[import-not-found]
        from trl import GRPOConfig, GRPOTrainer  # type: ignore[import-not-found]
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]

        raw_rows = [
            json.loads(line)
            for line in args.prompts_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        formatted_prompts = []
        for row in raw_rows:
            p = row["prompt"]
            if isinstance(p, str):
                formatted_prompts.append(
                    {
                        "prompt": [
                            {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
                            {"role": "user", "content": p},
                        ]
                    }
                )
            else:
                formatted_prompts.append({"prompt": p})

        bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model_path,
            max_seq_length=2048,
            dtype=torch.bfloat16 if bf16_ok else None,
            load_in_4bit=False,
        )

        trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=[camoes_grpo_reward_func],
            train_dataset=Dataset.from_list(formatted_prompts),
            args=GRPOConfig(
                output_dir=str(args.output_dir),
                max_steps=args.max_steps,
                num_generations=args.num_generations,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=4,
                learning_rate=args.learning_rate,
                bf16=bf16_ok,
                logging_steps=5,
                save_steps=50,
                report_to="none",
            ),
        )
        trainer.train()
        model.save_pretrained(str(args.output_dir / "final_adapter"))
        tokenizer.save_pretrained(str(args.output_dir / "final_adapter"))
        return 0
    finally:
        if args.colab_unassign:
            try:
                from google.colab import runtime  # type: ignore[import-not-found]

                runtime.unassign()
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    raise SystemExit(main())
