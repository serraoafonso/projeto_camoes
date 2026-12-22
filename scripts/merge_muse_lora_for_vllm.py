#!/usr/bin/env python3
"""Funde 1 ou 2 adaptadores LoRA (`SFT` ou `SFT + DPO`) nos shards BF16 do `Muse-Glimmer-1.5-30B`.

Preserva integralmente os shards de visão intactos via symlinks (poupa disco e tempo) e funde
exatamente `W_new = W_base + (alpha / r) * (B @ A)` em FP32 → BF16 apenas nos tensores adaptados
(com suporte opcional a `modules_to_save`), gerando um diretório Hugging Face 100% pronto para
`vllm serve`, `llama.cpp` ou publicação no Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from merge_qwen4_lora_for_vllm import _load_lora_deltas  # noqa: E402
from muse_utils import MUSE_MODEL_ID  # noqa: E402


def _load_modules_to_save(adapter_dir: Path) -> dict[str, torch.Tensor]:
    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.exists():
        from safetensors.torch import load_file

        weights = load_file(str(st_path), device="cpu")
    else:
        weights = torch.load(str(adapter_dir / "adapter_model.bin"), map_location="cpu", weights_only=True)
    out: dict[str, torch.Tensor] = {}
    for key, tensor in weights.items():
        if ".modules_to_save.default." not in key:
            continue
        clean = key
        if clean.startswith("base_model.model."):
            clean = clean[len("base_model.model.") :]
        base_name = clean.replace(".modules_to_save.default.", ".")
        out[base_name] = tensor
    return out


def _resolve_key(key: str, weight_map: dict[str, str]) -> str:
    if key in weight_map:
        return key
    if key.startswith("model.") and key[len("model.") :] in weight_map:
        return key[len("model.") :]
    if f"model.{key}" in weight_map:
        return f"model.{key}"
    raise KeyError(f"Tensor {key} não encontrado no weight_map!")


def merge_muse_adapters_to_dir(
    model_id: str,
    adapter_dirs: list[Path],
    output_dir: Path,
    *,
    weights: list[float] | None = None,
    local_files_only: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if weights is None:
        eff_weights = [1.0] * len(adapter_dirs)
    else:
        if len(weights) != len(adapter_dirs):
            raise ValueError(
                f"Número de pesos ({len(weights)}) difere do número de adaptadores ({len(adapter_dirs)})."
            )
        eff_weights = [float(w) for w in weights]
    snap_dir = (
        Path(model_id)
        if Path(model_id).is_dir()
        else Path(snapshot_download(model_id, local_files_only=local_files_only))
    )
    index_path = snap_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Índice safetensors não encontrado em {index_path}")

    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index_data["weight_map"]

    adapter_deltas: list[dict[str, tuple[torch.Tensor, torch.Tensor, float]]] = []
    adapter_overrides: list[dict[str, torch.Tensor]] = []
    all_modified_keys: set[str] = set()

    for adir in adapter_dirs:
        d = _load_lora_deltas(adir)
        m = _load_modules_to_save(adir)
        if not d and not m:
            raise RuntimeError(f"Nenhum peso LoRA/modules_to_save encontrado em {adir}")
        resolved_d = {_resolve_key(k, weight_map): v for k, v in d.items()}
        resolved_m = {_resolve_key(k, weight_map): v for k, v in m.items()}
        adapter_deltas.append(resolved_d)
        adapter_overrides.append(resolved_m)
        all_modified_keys.update(resolved_d.keys())
        all_modified_keys.update(resolved_m.keys())

    modified_shards = {weight_map[k] for k in all_modified_keys}
    all_shards = sorted(set(weight_map.values()))
    untouched_shards = [s for s in all_shards if s not in modified_shards]

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for item in snap_dir.iterdir():
        if item.name.endswith(".safetensors"):
            continue
        dst = output_dir / item.name
        if item.is_dir():
            os.symlink(item.resolve(), dst)
        else:
            shutil.copy2(item, dst)

    for shard_name in untouched_shards:
        os.symlink((snap_dir / shard_name).resolve(), output_dir / shard_name)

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
                    for deltas, overrides, adp_w in zip(
                        adapter_deltas, adapter_overrides, eff_weights, strict=True
                    ):
                        if key in overrides:
                            t_fp32 = overrides[key].float()
                        if key in deltas:
                            lora_a, lora_b, scale = deltas[key]
                            t_fp32 = t_fp32 + (adp_w * scale) * (lora_b.float() @ lora_a.float())
                    out_tensors[key] = t_fp32.to(orig_dtype)
                    merged_tensors_count += 1
                else:
                    out_tensors[key] = t
        save_file(out_tensors, str(output_dir / shard_name), metadata={"format": "pt"})
        del out_tensors
        print(f"  [merge-muse] shard {idx}/{len(modified_shards)}: {shard_name} pronto", flush=True)

    report = {
        "model_id": model_id,
        "adapters": [str(p) for p in adapter_dirs],
        "weights": eff_weights,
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
    print(f"[CONCLUÍDO] Merge Muse pronto em {output_dir}: {json.dumps(report, ensure_ascii=False)}", flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default=MUSE_MODEL_ID)
    ap.add_argument("--adapters", nargs="+", type=Path, required=True)
    ap.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Pesos escalares por adaptador (ex.: `--weights 0.7 0.7` para `0,7·5A + 0,7·6A`). Por omissão 1.0.",
    )
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--allow-download", action="store_true")
    args = ap.parse_args()
    merge_muse_adapters_to_dir(
        args.model_id,
        args.adapters,
        args.output_dir,
        weights=args.weights,
        local_files_only=not args.allow_download,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
