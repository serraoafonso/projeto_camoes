#!/usr/bin/env python3
"""Fase 2 — Camada 2: DPO multi-turno e discriminativo contra drift pt-BR (Unsloth + TRL).

Características:
- Pré-renderiza `(prompt, chosen, rejected)` em Python puro com o `chat_template` nativo
  (`enable_thinking=False`), garantindo fidelidade exata ao formato do `Qwen3.5-9B`.
- Suporta referência exata ao checkpoint SFT (`sft_ref` congelado via `load_adapter` +
  `ref_adapter_name`, quando suportado pelo `DPOConfig`) para preservar 100% do SFT e do
  *tool-calling* com regularização KL exata em torno de `CAMÕES-v0.2-SFT`.
- Desembrulha `text_tok = getattr(tokenizer, "tokenizer", tokenizer)` para compatibilidade
  com processadores multimodais do `Qwen3.5-9B` em Transformers >= 5.x.
- Regista `train_summary.json` completo com composição, perdas, VRAM de pico e tempo.
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from collections import Counter
from pathlib import Path

import yaml

from camoes.data.dpo_builder import render_dpo_example
from camoes.data.sft_masking import collect_repro_metadata
from camoes.eval.stats import evaluate_dpo_health


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Camada 2 — DPO Multi-Turno (CAMÕES)")
    parser.add_argument("--config", type=Path, default=Path("configs/train/layer2_dpo.yaml"))
    parser.add_argument("--model-path", type=str, default=None, help="Adapter/modelo vindo da Camada 1.")
    parser.add_argument("--dataset", type=Path, default=Path("data/phase1/camoes_dpo_v03_pilot.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/layer2_dpo"))
    parser.add_argument(
        "--merge-16bit-dir",
        type=Path,
        default=None,
        help="Opcional: fundir o adaptador DPO em pesos BF16 16-bit completos neste diretório.",
    )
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
        # Importar unsloth primeiro para aplicar patches antes de trl/transformers
        import unsloth  # noqa: F401  # type: ignore[import-not-found]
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
        vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        load_in_4bit = bool(cfg.get("load_in_4bit", False)) or (vram_gb < 32.0)

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=int(cfg["max_seq_length"]),
            dtype=torch.bfloat16 if bf16_ok else None,
            load_in_4bit=load_in_4bit,
        )

        # Garantir que existe LoRA treinável ativo
        if not hasattr(model, "peft_config"):
            model = FastLanguageModel.get_peft_model(
                model,
                r=int(cfg["lora_r"]),
                lora_alpha=int(cfg["lora_alpha"]),
                lora_dropout=float(cfg.get("lora_dropout", 0.0)),
                target_modules=list(cfg["target_modules"]),
                bias="none",
                use_gradient_checkpointing="unsloth",
            )
        else:
            # Ativar gradientes no adaptador carregado da Camada 1 + gradient checkpointing
            FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
            if hasattr(model, "set_adapter"):
                model.set_adapter("default")
            for name, param in model.named_parameters():
                if "lora_" in name and "sft_ref" not in name:
                    param.requires_grad = True

        # Carregar cópia congelada do adaptador SFT como referência exata (`sft_ref`),
        # ancorando o KL diretamente em `CAMÕES-v0.2-SFT` em vez do modelo base cru.
        # Nota: `PatchDPOTrainer()` do Unsloth pode embrulhar `DPOConfig.__init__` com `*args/**kwargs`,
        # pelo que combinamos `inspect.signature` com `__dataclass_fields__` para não perder parâmetros reais.
        dpo_params = set(inspect.signature(DPOConfig.__init__).parameters) | set(
            getattr(DPOConfig, "__dataclass_fields__", {}).keys()
        )
        use_sft_ref = False
        if (
            bool(cfg.get("anchor_to_sft_ref", True))
            and hasattr(model, "load_adapter")
            and "model_adapter_name" in dpo_params
            and "ref_adapter_name" in dpo_params
            and Path(model_name).exists()
        ):
            try:
                model.load_adapter(model_name, adapter_name="sft_ref", is_trainable=False)
                model.set_adapter("default")
                for name, param in model.named_parameters():
                    if "sft_ref" in name:
                        param.requires_grad = False
                use_sft_ref = True
                print("[INFO] Referência DPO ancorada em cópia congelada `sft_ref` do checkpoint SFT.")
            except Exception as exc:  # noqa: BLE001
                print(f"[AVISO] Não foi possível anexar `sft_ref` ({exc}); a usar `ref_model=None`.")

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if trainable_params == 0:
            raise RuntimeError("Nenhum parâmetro treinável encontrado após carregar o adaptador LoRA.")
        print(f"[INFO] Parâmetros LoRA treináveis: {trainable_params:,}")

        # Pré-renderizar em Python puro com o chat_template real (`enable_thinking=False`)
        rendered_rows: list[dict[str, str]] = []
        skipped = 0
        pillars: Counter[str] = Counter()
        for row in rows:
            try:
                rendered = render_dpo_example(row, tokenizer, enable_thinking=False)
            except Exception as exc:  # noqa: BLE001
                skipped += 1
                print(f"[AVISO] Par DPO ignorado ao renderizar template: {exc}")
                continue
            rendered_rows.append(rendered)
            pillars[str(row.get("pillar", "unknown"))] += 1

        if not rendered_rows:
            raise RuntimeError("Nenhum par DPO renderizado com sucesso.")
        print(f"Dataset DPO pronto: {len(rendered_rows)} pares renderizados (ignorados={skipped})")
        ds = Dataset.from_list(rendered_rows)

        # Desembrulhar tokenizer textual (evita erro do Qwen3_5Processor em Transformers 5.x)
        text_tok = getattr(tokenizer, "tokenizer", tokenizer)
        if getattr(text_tok, "pad_token", None) is None and getattr(text_tok, "eos_token", None) is not None:
            text_tok.pad_token = text_tok.eos_token

        dpo_kwargs: dict[str, object] = {
            "output_dir": str(args.output_dir),
            "beta": float(cfg.get("beta", 0.1)),
            "num_train_epochs": float(cfg["num_train_epochs"]),
            "per_device_train_batch_size": int(cfg["per_device_train_batch_size"]),
            "gradient_accumulation_steps": int(cfg["gradient_accumulation_steps"]),
            "learning_rate": float(cfg["learning_rate"]),
            "lr_scheduler_type": str(cfg.get("lr_scheduler_type", "cosine")),
            "bf16": bf16_ok,
            "fp16": not bf16_ok,
            "logging_steps": int(cfg.get("logging_steps", 5)),
            "save_strategy": "steps",
            "save_steps": int(cfg.get("save_steps", 50)),
            "save_total_limit": int(cfg.get("save_total_limit", 2)),
            "seed": int(cfg.get("seed", 42)),
            "push_to_hub": bool(args.hf_repo_id),
            "hub_model_id": args.hf_repo_id,
            "report_to": "none",
        }
        ignored_config_keys: list[str] = []
        warmup_val = float(cfg.get("warmup_ratio", 0.1))
        if "warmup_ratio" in dpo_params:
            dpo_kwargs["warmup_ratio"] = warmup_val
        elif "warmup_steps" in dpo_params:
            dpo_kwargs["warmup_steps"] = warmup_val
        else:
            ignored_config_keys.append("warmup_ratio")

        if "max_length" in dpo_params:
            dpo_kwargs["max_length"] = int(cfg["max_seq_length"])
        else:
            ignored_config_keys.append("max_length")

        if "max_prompt_length" in dpo_params:
            dpo_kwargs["max_prompt_length"] = int(cfg.get("max_prompt_length", 1024))
        elif cfg.get("max_prompt_length") is not None:
            ignored_config_keys.append("max_prompt_length")
            print(
                "[AVISO] `max_prompt_length` não existe na assinatura de `DPOConfig` desta versão "
                "do TRL; apenas `max_length` será aplicado."
            )

        if "rpo_alpha" in dpo_params and cfg.get("rpo_alpha") is not None:
            dpo_kwargs["rpo_alpha"] = float(cfg["rpo_alpha"])
        elif (
            "loss_type" in dpo_params
            and "loss_weights" in dpo_params
            and cfg.get("rpo_alpha") is not None
            and float(cfg["rpo_alpha"]) > 0.0
        ):
            # Em TRL >= 1.x, RPO é configurado via loss_type=["sigmoid", "sft"] + loss_weights
            dpo_kwargs["loss_type"] = ["sigmoid", "sft"]
            dpo_kwargs["loss_weights"] = [1.0, float(cfg["rpo_alpha"])]
        elif cfg.get("rpo_alpha") is not None and float(cfg["rpo_alpha"]) > 0.0:
            ignored_config_keys.append("rpo_alpha")
            print(
                "[AVISO] `rpo_alpha` / `loss_weights` não suportado por esta versão do TRL — "
                "âncora RPO não será aplicada!"
            )

        if use_sft_ref:
            dpo_kwargs["model_adapter_name"] = "default"
            dpo_kwargs["ref_adapter_name"] = "sft_ref"

        print(f"[INFO] DPOConfig efetivo: {json.dumps(dpo_kwargs, ensure_ascii=False)}")
        if ignored_config_keys:
            print(f"[AVISO] Chaves de config ignoradas por incompatibilidade TRL: {ignored_config_keys}")

        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            processing_class=text_tok,
            train_dataset=ds,
            args=DPOConfig(**dpo_kwargs),
        )

        t0 = time.time()
        train_result = trainer.train()
        elapsed_s = round(time.time() - t0, 2)
        peak_vram_gb = (
            round(torch.cuda.max_memory_allocated() / (1024**3), 2)
            if torch.cuda.is_available()
            else 0.0
        )

        # Remover o adaptador auxiliar `sft_ref` antes de gravar o adaptador final único
        if use_sft_ref and hasattr(model, "delete_adapter"):
            model.set_adapter("default")
            model.delete_adapter("sft_ref")

        adapter_dir = args.output_dir / "final_adapter"
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))

        merged_dir_str: str | None = None
        if args.merge_16bit_dir is not None:
            args.merge_16bit_dir.mkdir(parents=True, exist_ok=True)
            print(f"[INFO] A fundir adaptador DPO em 16-bit BF16 para {args.merge_16bit_dir}...")
            model.save_pretrained_merged(
                str(args.merge_16bit_dir),
                tokenizer,
                save_method="merged_16bit",
            )
            merged_dir_str = str(args.merge_16bit_dir)

        effective_args = (
            trainer.args.to_dict() if hasattr(trainer.args, "to_dict") else dict(dpo_kwargs)
        )
        log_history = list(getattr(getattr(trainer, "state", None), "log_history", []) or [])
        dpo_health_check = evaluate_dpo_health(log_history)
        if dpo_health_check["alerts"]:
            for alert in dpo_health_check["alerts"]:
                print(f"[AVISO] {alert}", flush=True)

        summary = {
            "config": str(args.config),
            "dataset": str(args.dataset),
            "init_model": str(model_name),
            "load_in_4bit": load_in_4bit,
            "anchored_to_sft_ref": use_sft_ref,
            "dataset_pairs": len(rendered_rows),
            "skipped_pairs": skipped,
            "pillars": dict(pillars),
            "beta": float(cfg.get("beta", 0.1)),
            "rpo_alpha": cfg.get("rpo_alpha"),
            "max_seq_length": int(cfg["max_seq_length"]),
            "max_prompt_length": int(cfg.get("max_prompt_length", 1024)),
            "num_train_epochs": float(cfg["num_train_epochs"]),
            "global_step": int(getattr(train_result, "global_step", 0)),
            "effective_batch_size": int(cfg["per_device_train_batch_size"])
            * int(cfg["gradient_accumulation_steps"]),
            "learning_rate": float(cfg["learning_rate"]),
            "train_loss": round(float(getattr(train_result, "training_loss", 0.0)), 4),
            "peak_vram_gb": peak_vram_gb,
            "elapsed_s": elapsed_s,
            "adapter_dir": str(adapter_dir),
            "merged_16bit_dir": merged_dir_str,
            "dpo_kwargs_applied": dpo_kwargs,
            "ignored_config_keys": ignored_config_keys,
            "effective_trainer_args": effective_args,
            "dpo_health_check": dpo_health_check,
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
