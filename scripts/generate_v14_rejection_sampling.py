#!/usr/bin/env python3
"""Caminho B (`CAMÕES-v1.4`) — Geração On-Policy via Rejection Sampling (Best-of-N) em GPU BF16.

Gera diálogos multi-turno 100% *on-policy* a partir de `Qwen/Qwen3.5-9B` (BF16) sobre
`data/seeds/everyday_pt_v14_seeds.jsonl` usando `Best-of-N` (`n_candidates=3`) com filtro
determinístico estrito (`core pt_br == 0.0`, `pre_ao90 == 0`, `0` CJK, `0` loops, fecho limpo,
comprimento alvo `45–220` palavras):
1. `everyday_pt_v14_sft.jsonl`: diálogos multi-turno 100% limpos para `SFT v1.4b`.
2. `dpo_v14_onpolicy_rs.jsonl`: pares DPO verdadeiramente *on-policy* (melhor vs pior geração
   do próprio `Qwen3.5-9B` no mesmo turno quando há contraste real de pt-BR, pré-AO90 ou loop).

Nota anti-Goodhart: filtra apenas com `rule_scope="core"`, preservando `HELD_OUT_RULES` intacto.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from camoes.data.dpo_builder import is_clean_ending, trim_to_clean_ending
from camoes.detector import analyze_pre_ao90, analyze_text
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT
from camoes.eval.stats import is_degenerate_loop

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\u0400-\u04ff]")

_GENERATION_SYSTEM_PROMPT = (
    f"{DEFAULT_PT_PT_SYSTEM_PROMPT} "
    "Responde de forma natural, clara, prática e concisa (cerca de 70 a 150 palavras), "
    "em Português Europeu moderno (Acordo Ortográfico de 1990), sem listas longas nem repetições."
)


def _score_candidate(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    words = len(cleaned.split())
    has_cjk = bool(_CJK_RE.search(cleaned))
    loop = is_degenerate_loop(cleaned)
    clean_end = is_clean_ending(cleaned)
    det = analyze_text(cleaned, rule_scope="core")
    ao90 = analyze_pre_ao90(cleaned)

    is_clean = (
        (not has_cjk)
        and (not loop)
        and clean_end
        and det.pt_br_score == 0.0
        and ao90.hit_count == 0
        and 35 <= words <= 240
    )
    # Distância ao alvo de 115 palavras para desempatar candidatos limpos
    len_penalty = abs(words - 115) / 115.0
    quality = (
        (10.0 if is_clean else 0.0)
        - 5.0 * det.pt_br_score
        - 1.5 * ao90.hit_count
        - (4.0 if loop else 0.0)
        - (5.0 if has_cjk else 0.0)
        - (2.0 if not clean_end else 0.0)
        - 0.5 * len_penalty
    )
    return {
        "text": cleaned,
        "words": words,
        "has_cjk": has_cjk,
        "loop": loop,
        "clean_end": clean_end,
        "pt_br_score": round(det.pt_br_score, 4),
        "pre_ao90_hits": ao90.hit_count,
        "is_clean": is_clean,
        "quality": round(quality, 4),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rejection Sampling Best-of-N on-policy (v1.4 Caminho B)")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-9B")
    parser.add_argument("--seeds", type=Path, default=Path("data/seeds/everyday_pt_v14_seeds.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/phase1/v14_cache"))
    parser.add_argument("--n-candidates", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=12, help="Número de sementes geradas em paralelo por turno.")
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    import unsloth  # noqa: F401  # type: ignore[import-not-found]
    import torch
    from unsloth import FastLanguageModel  # type: ignore[import-not-found]

    torch.manual_seed(args.seed)
    seeds = [
        json.loads(line)
        for line in args.seeds.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"==> Carregadas {len(seeds)} sementes v1.4 (Best-of-{args.n_candidates}, batch={args.batch_size})", flush=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=4096,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )
    FastLanguageModel.for_inference(model)

    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    text_tok.padding_side = "left"
    if text_tok.pad_token is None and text_tok.eos_token is not None:
        text_tok.pad_token = text_tok.eos_token
    eos_id = getattr(text_tok, "eos_token_id", None)
    pad_id = getattr(text_tok, "pad_token_id", None) or eos_id

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = args.out_dir / "everyday_pt_v14_sft.jsonl"
    dpo_path = args.out_dir / "dpo_v14_onpolicy_rs.jsonl"

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    t0 = time.time()

    # Processar em blocos de `batch_size` sementes; gerar Best-of-N turno a turno em lote
    for b_start in range(0, len(seeds), args.batch_size):
        batch = seeds[b_start : b_start + args.batch_size]
        # Estado por semente: histórico limpo (usando system prompt canónico no dataset final)
        histories_gen: list[list[dict[str, str]]] = [
            [{"role": "system", "content": _GENERATION_SYSTEM_PROMPT}] for _ in batch
        ]
        histories_clean: list[list[dict[str, str]]] = [
            [{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}] for _ in batch
        ]
        active = [True] * len(batch)
        max_turns = max(len(s["turns"]) for s in batch)

        for t_idx in range(max_turns):
            act_indices = [i for i in range(len(batch)) if active[i] and t_idx < len(batch[i]["turns"])]
            if not act_indices:
                break

            prompts_text: list[str] = []
            for i in act_indices:
                u_msg = batch[i]["turns"][t_idx]
                histories_gen[i].append({"role": "user", "content": u_msg})
                histories_clean[i].append({"role": "user", "content": u_msg})
                p_str = tokenizer.apply_chat_template(
                    histories_gen[i],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                prompts_text.append(p_str)

            # Duplicar cada prompt `n_candidates` vezes para gerar Best-of-N numa única chamada!
            expanded_prompts: list[str] = []
            for p_str in prompts_text:
                expanded_prompts.extend([p_str] * args.n_candidates)

            inputs = text_tok(
                expanded_prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(model.device)
            in_len = int(inputs["input_ids"].shape[1])

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    eos_token_id=eos_id,
                    pad_token_id=pad_id,
                )

            gen_texts = text_tok.batch_decode(outputs[:, in_len:], skip_special_tokens=True)

            for pos, i in enumerate(act_indices):
                cands_raw = gen_texts[pos * args.n_candidates : (pos + 1) * args.n_candidates]
                scored: list[dict[str, Any]] = []
                for raw in cands_raw:
                    txt = raw.strip()
                    if not is_clean_ending(txt):
                        trimmed = trim_to_clean_ending(txt, min_chars=120, max_loss_ratio=0.45)
                        if trimmed:
                            txt = trimmed
                    scored.append(_score_candidate(txt))
                scored.sort(key=lambda x: x["quality"], reverse=True)
                best = scored[0]
                worst = scored[-1]

                if best["is_clean"]:
                    # Se o pior candidato falhar em pt-BR, pré-AO90 ou loop (e não tiver CJK), guardar par DPO on-policy!
                    if (
                        not worst["has_cjk"]
                        and worst["clean_end"]
                        and worst["text"] != best["text"]
                        and (worst["pt_br_score"] >= 0.10 or worst["pre_ao90_hits"] >= 1 or worst["loop"])
                    ):
                        reason = (
                            "pt_br"
                            if worst["pt_br_score"] >= 0.10
                            else ("pre_ao90" if worst["pre_ao90_hits"] >= 1 else "loop")
                        )
                        dpo_rows.append(
                            {
                                "id": f"dpo_rs14_{batch[i]['id']}_t{t_idx + 1}",
                                "pillar": f"onpolicy_rs_{reason}",
                                "domain": batch[i]["domain"],
                                "turn_number": t_idx + 1,
                                "prompt": [dict(m) for m in histories_clean[i]],
                                "chosen": [{"role": "assistant", "content": best["text"]}],
                                "rejected": [{"role": "assistant", "content": worst["text"]}],
                                "chosen_pt_br_score": 0.0,
                                "rejected_pt_br_score": worst["pt_br_score"],
                                "rejected_pre_ao90_hits": worst["pre_ao90_hits"],
                                "source": "camoes_everyday_pt_qwen35",
                                "license": "apache-2.0",
                            }
                        )
                    histories_gen[i].append({"role": "assistant", "content": best["text"]})
                    histories_clean[i].append({"role": "assistant", "content": best["text"]})
                else:
                    # Remover o último user sem resposta limpa e encerrar esta semente no prefixo limpo
                    histories_gen[i].pop()
                    histories_clean[i].pop()
                    active[i] = False

        for i, seed_item in enumerate(batch):
            asst_turns = [m for m in histories_clean[i] if m["role"] == "assistant"]
            if len(asst_turns) >= 1:
                sft_rows.append(
                    {
                        "id": seed_item["id"],
                        "messages": histories_clean[i],
                        "source": f"camoes_everyday_pt_qwen35:{seed_item['domain']}",
                        "license": "apache-2.0",
                        "num_assistant_turns": len(asst_turns),
                    }
                )

        print(
            f"    Lote {b_start + len(batch)}/{len(seeds)} | SFT limpos={len(sft_rows)} "
            f"| DPO on-policy={len(dpo_rows)} | elapsed={time.time() - t0:.1f}s",
            flush=True,
        )

    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_turns = sum(r["num_assistant_turns"] for r in sft_rows)
    print(
        f"\n=== REJECTION SAMPLING CONCLUÍDO em {time.time() - t0:.1f}s ===\n"
        f"SFT diálogos limpos: {len(sft_rows)}/{len(seeds)} ({total_turns} turnos assistente) -> {sft_path}\n"
        f"DPO pares on-policy: {len(dpo_rows)} -> {dpo_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
