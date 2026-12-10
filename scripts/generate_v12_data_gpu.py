#!/usr/bin/env python3
"""Gerador rápido em GPU (BF16, Colab A100) das caches SFT + DPO `v1.2` com `Qwen/Qwen3.5-9B`.

Evita sobrecarregar o Mac/Ollama local: gera diretamente em BF16 na A100 com batches paralelos
(tipicamente 5–8 minutos para 30 diálogos de 4 turnos + ~90 pares DPO multi-turno), garantindo
`pt_br_score == 0.0` sob o detetor v1.2 reforçado e licença 100% `apache-2.0`.

Uso (na A100):
    python scripts/generate_v12_data_gpu.py \
      --seeds data/seeds/everyday_pt_v12_seeds.jsonl \
      --sft-cache data/phase1/v12_cache/everyday_pt_v12_qwen35.jsonl \
      --dpo-cache data/phase1/v12_cache/dpo_v12_multiturn_onpolicy.jsonl \
      --batch-size 6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from camoes.data.dpo_builder import MINIMAL_PT_BR_TWIN_SYSTEM, MINIMAL_PT_PT_REWRITE_SYSTEM
from camoes.detector import analyze_text
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT

EVERYDAY_RICH_SYSTEM_PROMPT = (
    DEFAULT_PT_PT_SYSTEM_PROMPT
    + " Dá respostas claras, diretas e naturais em Português de Portugal (~80 a 150 palavras; "
    "mais concisas se a pergunta for factual e direta), sem prolixidade desnecessária e "
    "concluindo sempre a frase final."
)


def _length_diff_ratio(a: str, b: str) -> float:
    return abs(len(a) - len(b)) / max(len(a), len(b), 1)


def _load_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.add(str(json.loads(line)["id"]))
    return ids


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


@torch.inference_mode()
def generate_batch(
    model: Any,
    text_tok: Any,
    messages_batch: list[list[dict[str, str]]],
    *,
    max_new_tokens: int = 768,
    temperature: float = 0.35,
) -> list[str]:
    prompts = [
        text_tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for msgs in messages_batch
    ]
    inputs = text_tok(
        prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    ).to(model.device)
    input_len = inputs["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": text_tok.pad_token_id or text_tok.eos_token_id,
    }
    if temperature > 0.0:
        gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.92})
    else:
        gen_kwargs.update({"do_sample": False})

    out = model.generate(**inputs, **gen_kwargs)
    replies: list[str] = []
    for i in range(len(prompts)):
        gen_ids = out[i, input_len:]
        txt = text_tok.decode(gen_ids, skip_special_tokens=True).strip()
        replies.append(txt)
    return replies


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gerar caches SFT + DPO v1.2 em BF16 na GPU")
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--seeds", type=Path, default=Path("data/seeds/everyday_pt_v12_seeds.jsonl"))
    parser.add_argument("--sft-cache", type=Path, default=Path("data/phase1/v12_cache/everyday_pt_v12_qwen35.jsonl"))
    parser.add_argument("--dpo-cache", type=Path, default=Path("data/phase1/v12_cache/dpo_v12_multiturn_onpolicy.jsonl"))
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--load-in-4bit", action="store_true", help="Usar 4-bit NF4 apenas para geração rápida em GPUs de 16GB (T4).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    seeds = [
        json.loads(line)
        for line in args.seeds.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    done_sft = _load_ids(args.sft_cache)
    done_dpo = _load_ids(args.dpo_cache)

    pending_seeds = [
        s
        for s in seeds
        if (str(s["id"]) not in done_sft)
        or any(f"dpo_mt_{s['id']}_t{t}" not in done_dpo for t in range(1, len(s["turns"]) + 1))
    ]
    print(
        f"Sementes totais={len(seeds)} | SFT em cache={len(done_sft)} | DPO em cache={len(done_dpo)} | Por processar={len(pending_seeds)}",
        flush=True,
    )
    if not pending_seeds:
        print("Todas as caches v1.2 já estão completas!", flush=True)
        return 0

    print(f"A carregar {args.model} na GPU (4bit={args.load_in_4bit})...", flush=True)
    raw_tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    text_tok = getattr(raw_tok, "tokenizer", raw_tok)
    text_tok.padding_side = "left"
    if text_tok.pad_token is None:
        text_tok.pad_token = text_tok.eos_token

    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=False)
    archs = list(getattr(cfg, "architectures", None) or [])
    load_kwargs: dict[str, Any] = {"device_map": "auto"}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16

    if any("ConditionalGeneration" in a or "VL" in a for a in archs):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(args.model, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.eval()

    sft_added = 0
    dpo_added = 0

    for b_start in range(0, len(pending_seeds), args.batch_size):
        chunk = pending_seeds[b_start : b_start + args.batch_size]
        max_turns = max(len(s["turns"]) for s in chunk)
        gen_histories = [[{"role": "system", "content": EVERYDAY_RICH_SYSTEM_PROMPT}] for _ in chunk]
        saved_histories = [[{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}] for _ in chunk]
        seed_ok = [True for _ in chunk]

        for t_idx in range(max_turns):
            active_idxs = [i for i, s in enumerate(chunk) if t_idx < len(s["turns"])]
            if not active_idxs:
                break
            for i in active_idxs:
                u_msg = chunk[i]["turns"][t_idx]
                gen_histories[i].append({"role": "user", "content": u_msg})
                saved_histories[i].append({"role": "user", "content": u_msg})

            # 1) Geração on-policy em batch
            cands = generate_batch(
                model,
                text_tok,
                [gen_histories[i] for i in active_idxs],
                max_new_tokens=args.max_new_tokens,
                temperature=0.35,
            )

            # 2) Identifica quais precisam de reescrita para pt-PT e quais precisam de gémeo pt-BR
            need_pt_fix: list[tuple[int, str, float]] = []
            need_br_twin: list[tuple[int, str]] = []
            cand_by_idx: dict[int, tuple[str, float]] = {}

            for i, cand in zip(active_idxs, cands):
                det = analyze_text(cand)
                cand_by_idx[i] = (cand, det.pt_br_score)
                if len(cand.split()) < 22:
                    continue
                if det.pt_br_score > 0.0:
                    need_pt_fix.append((i, cand, det.pt_br_score))
                else:
                    need_br_twin.append((i, cand))

            pt_fixed_map: dict[int, str] = {}
            if need_pt_fix:
                fix_msgs = [
                    [
                        {"role": "system", "content": MINIMAL_PT_PT_REWRITE_SYSTEM},
                        {"role": "user", "content": txt},
                    ]
                    for _, txt, _ in need_pt_fix
                ]
                fixed_outs = generate_batch(
                    model,
                    text_tok,
                    fix_msgs,
                    max_new_tokens=args.max_new_tokens + 96,
                    temperature=0.0,
                )
                for (i, orig_txt, _), rew in zip(need_pt_fix, fixed_outs):
                    if rew and analyze_text(rew).pt_br_score == 0.0 and _length_diff_ratio(orig_txt, rew) <= 0.38:
                        pt_fixed_map[i] = rew

            br_twin_map: dict[int, tuple[str, float, float]] = {}
            if need_br_twin:
                twin_msgs = [
                    [
                        {"role": "system", "content": MINIMAL_PT_BR_TWIN_SYSTEM},
                        {"role": "user", "content": txt},
                    ]
                    for _, txt in need_br_twin
                ]
                twin_outs = generate_batch(
                    model,
                    text_tok,
                    twin_msgs,
                    max_new_tokens=args.max_new_tokens + 96,
                    temperature=0.0,
                )
                for (i, orig_txt), br_txt in zip(need_br_twin, twin_outs):
                    det_br = analyze_text(br_txt)
                    ld = _length_diff_ratio(orig_txt, br_txt)
                    if br_txt and br_txt != orig_txt and det_br.pt_br_score >= 0.12 and ld <= 0.35:
                        br_twin_map[i] = (br_txt, det_br.pt_br_score, ld)

            # 3) Atualiza históricos SFT e grava pares DPO
            for i in active_idxs:
                seed = chunk[i]
                sid = str(seed["id"])
                domain = str(seed.get("domain", "quotidiano"))
                cand, cand_score = cand_by_idx[i]
                pair_id = f"dpo_mt_{sid}_t{t_idx + 1}"

                chosen_text: str | None = None
                rejected_text: str | None = None
                rej_score = 0.0
                len_diff = 0.0
                mode = ""

                if cand_score == 0.0 and len(cand.split()) >= 22:
                    chosen_text = cand
                    if i in br_twin_map:
                        rejected_text, rej_score, len_diff = br_twin_map[i]
                        mode = "onpolicy_clean_vs_br_twin"
                elif i in pt_fixed_map:
                    chosen_text = pt_fixed_map[i]
                    if cand_score >= 0.08:
                        rejected_text = cand
                        rej_score = cand_score
                        len_diff = _length_diff_ratio(cand, chosen_text)
                        mode = "onpolicy_drift_fix"
                else:
                    seed_ok[i] = False

                if chosen_text and rejected_text and pair_id not in done_dpo:
                    dpo_row = {
                        "id": pair_id,
                        "pillar": "multiturn_onpolicy",
                        "source": "camoes_everyday_pt_qwen35",
                        "license": "apache-2.0",
                        "domain": domain,
                        "mode": mode,
                        "turn_number": t_idx + 1,
                        "prompt": list(saved_histories[i]),
                        "chosen": [{"role": "assistant", "content": chosen_text}],
                        "rejected": [{"role": "assistant", "content": rejected_text}],
                        "chosen_pt_br_score": 0.0,
                        "rejected_pt_br_score": round(rej_score, 4),
                        "length_diff_ratio": round(len_diff, 4),
                    }
                    _append_jsonl(args.dpo_cache, dpo_row)
                    done_dpo.add(pair_id)
                    dpo_added += 1

                asst_turn = chosen_text if chosen_text else cand
                gen_histories[i].append({"role": "assistant", "content": asst_turn})
                saved_histories[i].append({"role": "assistant", "content": asst_turn})

        for i, seed in enumerate(chunk):
            sid = str(seed["id"])
            domain = str(seed.get("domain", "quotidiano"))
            if seed_ok[i] and sid not in done_sft and len(saved_histories[i]) >= 5:
                sft_row = {
                    "id": sid,
                    "messages": saved_histories[i],
                    "source": f"camoes_everyday_pt_qwen35:{domain}",
                    "license": "apache-2.0",
                }
                _append_jsonl(args.sft_cache, sft_row)
                done_sft.add(sid)
                sft_added += 1

        print(
            f"  [batch {b_start + len(chunk)}/{len(pending_seeds)}] +{sft_added} diálogos SFT | +{dpo_added} pares DPO",
            flush=True,
        )

    print(f"Concluído na GPU: SFT total={len(done_sft)} | DPO total={len(done_dpo)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
