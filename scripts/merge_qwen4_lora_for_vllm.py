#!/usr/bin/env python3
"""Funde 1 ou 2 adaptadores LoRA (`SFT` ou `SFT + DPO`) nos shards BF16 do `Qwen/Qwen4-35B-A3B`
para servir em `vLLM` com uso mínimo de disco (symlinka todos os shards não modificados!).

Porquê este script cirúrgico?
- O `Qwen/Qwen4-35B-A3B` tem `105,84 GiB` em `33` shards safetensors (`~38,15 GiB` são a tabela
  PLE `ngram_embedding`, + visão + MTP + 256 experts congelados).
- No disco do Colab (`235 GiB`, com `~106 GiB` já ocupados na cache HF), reescrever todos os
  `106 GiB` correria risco de esgotar o disco.
- Este script lê o `model.safetensors.index.json` do snapshot HF local, identifica exatamente
  quais shards contêm tensores adaptados pelos LoRAs (atenção + `shared_expert`), **cria
  symlinks para todos os shards intactos** (poupa logo `~40+ GiB` de disco e tempo!) e aplica
  `W_merged = W_base + (alpha / r) * (B @ A)` em precisão FP32 → BF16 apenas nos tensores
  afetados, gravando os novos shards e copiando os metadados/tokenizer.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download


def _load_lora_deltas(adapter_dir: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scaling = float(cfg["lora_alpha"]) / float(cfg["r"])
    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.exists():
        from safetensors.torch import load_file

        weights = load_file(str(st_path), device="cpu")
    else:
        weights = torch.load(str(adapter_dir / "adapter_model.bin"), map_location="cpu", weights_only=True)

    grouped: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    for key, tensor in weights.items():
        # Ex.: base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.lora_A.weight
        clean = key
        if clean.startswith("base_model.model."):
            clean = clean[len("base_model.model.") :]
        if ".lora_A." in clean:
            base_name = clean.split(".lora_A.")[0] + ".weight"
            grouped[base_name]["A"] = tensor
        elif ".lora_B." in clean:
            base_name = clean.split(".lora_B.")[0] + ".weight"
            grouped[base_name]["B"] = tensor

    deltas: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for base_name, pair in grouped.items():
        if "A" in pair and "B" in pair:
            deltas[base_name] = (pair["A"], pair["B"], scaling)
    return deltas


def merge_qwen4_adapters_to_dir(
    model_id: str,
    adapter_dirs: list[Path],
    output_dir: Path,
    *,
    local_files_only: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    snap_dir = Path(snapshot_download(model_id, local_files_only=local_files_only))
    index_path = snap_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Índice safetensors não encontrado em {index_path}")

    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index_data["weight_map"]

    # Carregar sequência de adaptadores LoRA (ex.: [SFT] ou [SFT, DPO])
    adapter_deltas: list[dict[str, tuple[torch.Tensor, torch.Tensor, float]]] = []
    all_modified_keys: set[str] = set()
    for adir in adapter_dirs:
        d = _load_lora_deltas(adir)
        if not d:
            raise RuntimeError(f"Nenhum peso LoRA encontrado em {adir}")
        # Confirmar mapeamento exato contra weight_map (tratar prefixo `model.` opcional)
        resolved: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
        for k, v in d.items():
            if k in weight_map:
                resolved[k] = v
            elif k.startswith("model.") and k[len("model.") :] in weight_map:
                resolved[k[len("model.") :]] = v
            elif f"model.{k}" in weight_map:
                resolved[f"model.{k}"] = v
            else:
                raise KeyError(f"Tensor LoRA {k} não encontrado no weight_map de {model_id}!")
        adapter_deltas.append(resolved)
        all_modified_keys.update(resolved.keys())

    modified_shards = {weight_map[k] for k in all_modified_keys}
    all_shards = sorted(set(weight_map.values()))
    untouched_shards = [s for s in all_shards if s not in modified_shards]

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copiar/symlinkar todos os ficheiros de configuração, tokenizer e código remoto
    for item in snap_dir.iterdir():
        if item.name.endswith(".safetensors"):
            continue
        dst = output_dir / item.name
        if item.is_dir():
            os.symlink(item.resolve(), dst)
        else:
            shutil.copy2(item, dst)

    # 2. Symlinkar shards intactos (zero cópia de disco!)
    for shard_name in untouched_shards:
        os.symlink((snap_dir / shard_name).resolve(), output_dir / shard_name)

    # 3. Fundir apenas os shards que contêm tensores adaptados
    from safetensors import safe_open
    from safetensors.torch import save_file

    merged_tensors_count = 0
    for idx, shard_name in enumerate(sorted(modified_shards), start=1):
        src_shard = snap_dir / shard_name
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(src_shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                if key in all_modified_keys:
                    orig_dtype = t.dtype
                    t_fp32 = t.float()
                    for deltas in adapter_deltas:
                        if key in deltas:
                            lora_a, lora_b, scale = deltas[key]
                            # W_new = W + scale * (B @ A)
                            t_fp32 = t_fp32 + scale * (lora_b.float() @ lora_a.float())
                    out_tensors[key] = t_fp32.to(orig_dtype)
                    merged_tensors_count += 1
                else:
                    out_tensors[key] = t
        save_file(out_tensors, str(output_dir / shard_name), metadata={"format": "pt"})
        del out_tensors
        print(f"  [merge] shard {idx}/{len(modified_shards)}: {shard_name} pronto", flush=True)

    report = {
        "model_id": model_id,
        "adapters": [str(p) for p in adapter_dirs],
        "output_dir": str(output_dir),
        "total_shards": len(all_shards),
        "symlinked_untouched_shards": len(untouched_shards),
        "rewritten_merged_shards": len(modified_shards),
        "merged_tensors": merged_tensors_count,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (output_dir / "merge_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[CONCLUÍDO] Merge cirúrgico pronto em {output_dir}: {json.dumps(report, ensure_ascii=False)}", flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--adapters", nargs="+", type=Path, required=True, help="1 ou mais diretórios LoRA em ordem sequencial (ex.: SFT [DPO]).")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--allow-download", action="store_true")
    args = ap.parse_args()
    merge_qwen4_adapters_to_dir(
        args.model_id,
        args.adapters,
        args.output_dir,
        local_files_only=not args.allow_download,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
