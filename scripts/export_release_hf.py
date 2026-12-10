#!/usr/bin/env python3
"""Reconstrução exata 16-bit BF16, exportação GGUF (`Q8_0` / `Q4_K_M`) e pacote de release HF/Ollama.

Fluxo reprodutível (100% Apache-2.0 / permissivo):
1. Carrega `Qwen/Qwen3.5-9B` em `torch.bfloat16` (16-bit real);
2. Aplica o adaptador SFT BF16 (`merge_and_unload()`);
3. Aplica o adaptador DPO BF16 (`merge_and_unload()`);
4. Guarda os pesos fundidos 16-bit (`safetensors`) + tokenizer + `chat_template.jinja`;
5. Converte via `llama.cpp` para GGUF (`bf16`/`f16` -> `Q8_0` e `Q4_K_M`);
6. Gera `Modelfile` (Ollama nativo `qwen3.5`), `NOTICE` (`Apache-2.0`) e `README.md` (Model Card);
7. Opcionalmente publica no Hugging Face Hub com `--push-to-hub --repo-id <org/repo>`.
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import subprocess
from pathlib import Path


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _load_bf16_base(model_name_or_path: str):
    """Carrega modelo base em BF16 suportando `Qwen3_5ForConditionalGeneration` e CausalLM."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=False)
    archs = list(getattr(cfg, "architectures", None) or [])
    if any("ConditionalGeneration" in a or "VL" in a for a in archs):
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
    return AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )


def merge_two_stage_bf16(
    base_model: str,
    sft_adapter: Path,
    dpo_adapter: Path,
    output_dir: Path,
) -> Path:
    """Funde exatamente `Base -> SFT BF16 -> DPO BF16` em 16-bit real (`bfloat16`)."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/2] A carregar base BF16 ({base_model}) e fundir SFT: {sft_adapter}", flush=True)
    model = _load_bf16_base(base_model)
    model = PeftModel.from_pretrained(model, str(sft_adapter))
    model = model.merge_and_unload()
    print("[1/2] SFT BF16 fundido em memória.", flush=True)

    print(f"[2/2] A fundir DPO BF16: {dpo_adapter} -> {output_dir}", flush=True)
    model = PeftModel.from_pretrained(model, str(dpo_adapter))
    model = model.merge_and_unload()
    model.save_pretrained(str(output_dir), safe_serialization=True)
    dpo_tok = AutoTokenizer.from_pretrained(str(dpo_adapter))
    dpo_tok.save_pretrained(str(output_dir))

    # Preservar ficheiros do processador/template (Qwen3.5 multimodal + Jinja)
    for extra in ("chat_template.jinja", "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
        src = dpo_adapter / extra
        if src.exists() and not (output_dir / extra).exists():
            shutil.copy2(src, output_dir / extra)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Modelo 16-bit BF16 fundido com sucesso em {output_dir}", flush=True)
    return output_dir


def export_ggufs(
    merged_dir: Path,
    gguf_dir: Path,
    *,
    llama_cpp_dir: Path,
    quants: list[str],
    base_outtype: str = "bf16",
    model_prefix: str = "camoes-v1.1",
    keep_base_gguf: bool = False,
) -> dict[str, Path]:
    """Converte o checkpoint HF 16-bit para GGUF e quantiza via `llama.cpp`."""
    gguf_dir.mkdir(parents=True, exist_ok=True)
    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    quantize_bin = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    if not convert_script.exists():
        raise FileNotFoundError(f"Não encontrado {convert_script}")
    if not quantize_bin.exists():
        raise FileNotFoundError(f"Não encontrado {quantize_bin} (compila llama.cpp primeiro)")

    base_gguf = gguf_dir / f"{model_prefix}-{base_outtype}.gguf"
    _run(
        [
            "python3",
            str(convert_script),
            str(merged_dir),
            "--outfile",
            str(base_gguf),
            "--outtype",
            base_outtype,
        ]
    )

    outputs: dict[str, Path] = {}
    for q in quants:
        q_lower = q.lower()
        out_path = gguf_dir / f"{model_prefix}-{q_lower}.gguf"
        _run([str(quantize_bin), str(base_gguf), str(out_path), q.upper()])
        outputs[q.upper()] = out_path

    if not keep_base_gguf and base_gguf.exists():
        base_gguf.unlink()
    elif keep_base_gguf:
        outputs[base_outtype.upper()] = base_gguf

    return outputs


def write_ollama_modelfile(gguf_filename: str, output_path: Path) -> None:
    """Escreve Modelfile Ollama compatível com o renderer/parser nativo `qwen3.5`."""
    content = f"""FROM ./{gguf_filename}
TEMPLATE {{{{ .Prompt }}}}
RENDERER qwen3.5
PARSER qwen3.5
CAPABILITY completion
CAPABILITY tools
CAPABILITY thinking
PARAMETER min_p 0
PARAMETER presence_penalty 1.5
PARAMETER repeat_penalty 1
PARAMETER temperature 0.7
PARAMETER top_k 20
PARAMETER top_p 0.95
SYSTEM \"\"\"És o CAMÕES, um assistente útil, claro e rigoroso. Responde sempre em Português Europeu (pt-PT) natural, utilizando o vocabulário, a ortografia do Acordo Ortográfico em Portugal e a gramática europeia (por exemplo, "estar a + infinitivo" e colocação pronominal europeia), sem deslizar para Português do Brasil.\"\"\"
"""
    output_path.write_text(content, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge 16-bit BF16 e exportação GGUF do CAMÕES")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-9B")
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--dpo-adapter", type=Path, required=True)
    parser.add_argument("--merged-dir", type=Path, required=True)
    parser.add_argument("--skip-merge", action="store_true", help="Reutiliza --merged-dir já existente.")
    parser.add_argument("--gguf-dir", type=Path, default=None)
    parser.add_argument("--llama-cpp-dir", type=Path, default=Path("/content/llama.cpp"))
    parser.add_argument("--quants", type=str, default="Q4_K_M,Q8_0")
    parser.add_argument("--base-outtype", type=str, default="bf16")
    parser.add_argument("--model-prefix", type=str, default="camoes-v1.1")
    parser.add_argument("--release-docs-dir", type=Path, default=None, help="Diretório com README.md/NOTICE.")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--repo-id", type=str, default=None)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    if not args.skip_merge:
        merge_two_stage_bf16(
            args.base_model,
            args.sft_adapter,
            args.dpo_adapter,
            args.merged_dir,
        )

    if args.release_docs_dir and args.release_docs_dir.exists():
        for fname in ("README.md", "NOTICE", "LICENSE"):
            src = args.release_docs_dir / fname
            if src.exists():
                shutil.copy2(src, args.merged_dir / fname)

    gguf_outputs: dict[str, Path] = {}
    if args.gguf_dir is not None:
        quants = [q.strip() for q in args.quants.split(",") if q.strip()]
        gguf_outputs = export_ggufs(
            args.merged_dir,
            args.gguf_dir,
            llama_cpp_dir=args.llama_cpp_dir,
            quants=quants,
            base_outtype=args.base_outtype,
            model_prefix=args.model_prefix,
        )
        for q_name, gpath in gguf_outputs.items():
            write_ollama_modelfile(gpath.name, args.gguf_dir / f"Modelfile.{q_name.lower()}")
        if "Q4_K_M" in gguf_outputs:
            write_ollama_modelfile(gguf_outputs["Q4_K_M"].name, args.gguf_dir / "Modelfile")

    if args.push_to_hub:
        if not args.repo_id:
            raise ValueError("--repo-id é obrigatório quando --push-to-hub está ativo.")
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise EnvironmentError("Define HF_TOKEN no ambiente antes de usar --push-to-hub.")
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
        print(f"A publicar pesos 16-bit BF16 em https://huggingface.co/{args.repo_id}", flush=True)
        api.upload_folder(
            folder_path=str(args.merged_dir),
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Upload CAMÕES-v1.1-BF16 (16-bit safetensors, Apache-2.0)",
        )
        if args.gguf_dir and gguf_outputs:
            print("A publicar ficheiros GGUF + Modelfiles...", flush=True)
            api.upload_folder(
                folder_path=str(args.gguf_dir),
                path_in_repo="gguf",
                repo_id=args.repo_id,
                repo_type="model",
                commit_message="Upload GGUF (Q4_K_M, Q8_0) e Modelfile Ollama",
            )
        print("Publicação concluída no Hugging Face Hub!", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
