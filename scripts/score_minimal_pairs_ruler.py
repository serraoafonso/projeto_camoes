#!/usr/bin/env python3
"""Avalia modelos e combinações de adaptadores LoRA na régua determinística de pares mínimos (Ciclo 3).

Funcionalidades (Propostas 1, 2 e 4 — `docs/PHASE5_CYCLE3_PLAN.md`):
  1. Carrega o modelo base UMA SÓ VEZ (`Muse-Glimmer-1.5-30B` BF16 texto-só em GPU ou modelo
     causal genérico em CPU/MPS para validação local).
  2. Avalia em memória **sem fundir pesos em disco** qualquer lista de especificações `--spec`:
       - `base` (sem adaptador)
       - `5a=outputs/muse_exp5a_dpo:1.0` (adaptador único)
       - `6a=outputs/muse_exp6a_dpo:1.0`
       - `sum_1_1=outputs/muse_exp5a_dpo:1.0+outputs/muse_exp6a_dpo:1.0` (soma de adaptadores!)
       - `sum_07_07=outputs/muse_exp5a_dpo:0.7+outputs/muse_exp6a_dpo:0.7`
       - `5a_15=outputs/muse_exp5a_dpo:1.5` (escala de adaptador!)
       - `6a_15=outputs/muse_exp6a_dpo:1.5`
     Usa `PeftModel` + `add_weighted_adapter(..., combination_type="linear")` (zero mutação dos
     pesos base, ~0,8 GiB por adaptador em VRAM).
  3. Mede para cada par `(contexto, continuação_certa, continuação_errada)` da régua:
       - `margin_nats = log P(certo | contexto) - log P(errado | contexto)` (em nats)
       - `norm_margin_nats = (log P(certo) / n_tok_c) - (log P(errado) / n_tok_w)`
       - Taxa de acerto (`margin_nats > 0`), mediana e média em nats, fração `< 3,0 nats`,
         desagregação completa por `category` e `origin_audit`.
  4. Verifica automaticamente o critério de refutação da régua (Proposta 1):
       `5a` e `6a` têm de ficar acima de `base` em `pt_br`.
  5. Mede opcionalmente `--injected-pairs` (Proposta 4) no `base`, verificando se `>= 20%`
     dos pares injetados ficam a `< 3,0 nats`.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from muse_utils import (  # noqa: E402
    MUSE_DEFAULT_TRAIN_DATE,
    MUSE_MODEL_ID,
    chunked_muse_lm_head_logp_and_nll,
    get_text_backbone_meta,
    load_text_model_bf16,
    unwrap_text_tokenizer,
)


def parse_adapter_spec(spec_str: str) -> tuple[str, list[tuple[Path, float]]]:
    """Interpreta `--spec` no formato `nome` (`base`) ou `nome=caminho1:peso1+caminho2:peso2`."""
    raw = spec_str.strip()
    if "=" not in raw:
        return raw, []
    name, rhs = raw.split("=", 1)
    name = name.strip()
    if not rhs.strip() or rhs.strip().lower() == "base":
        return name, []
    terms: list[tuple[Path, float]] = []
    for part in rhs.split("+"):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            p_str, w_str = part.rsplit(":", 1)
            weight = float(w_str)
        else:
            p_str, weight = part, 1.0
        terms.append((Path(p_str.strip()), weight))
    return name, terms


def _render_pair_token_sequences(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    max_seq_len: int = 2048,
    fixed_date: str = MUSE_DEFAULT_TRAIN_DATE,
) -> dict[str, Any] | None:
    """Constrói `(correct_ids, correct_labels, wrong_ids, wrong_labels)` mascarando o prefixo comum."""
    tok = unwrap_text_tokenizer(tokenizer)
    prefix_text = str(row.get("context_prefix", ""))
    c_cont = str(row.get("correct_continuation", ""))
    w_cont = str(row.get("wrong_continuation", ""))
    messages_prefix = row.get("messages_prefix")

    if not c_cont or not w_cont or c_cont == w_cont:
        return None

    # Constrói prefixo tokenizado usando chat_template quando houver `messages_prefix`, ou texto simples
    if messages_prefix:
        try:
            prompt_text = tok.apply_chat_template(
                messages_prefix,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="low",
                current_date=fixed_date,
            )
        except Exception:
            try:
                prompt_text = tok.apply_chat_template(messages_prefix, tokenize=False, add_generation_prompt=True)
            except Exception:
                prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in messages_prefix) + "\nassistant: "
        full_prefix = prompt_text + prefix_text
    else:
        full_prefix = prefix_text

    # Tokenizar prefixo + continuações mantendo o comprimento máximo sem cortar o final!
    pref_ids = tok.encode(full_prefix, add_special_tokens=True)
    c_full_ids = tok.encode(full_prefix + c_cont, add_special_tokens=True)
    w_full_ids = tok.encode(full_prefix + w_cont, add_special_tokens=True)

    # Encontrar o maior prefixo comum exato entre c_full_ids e w_full_ids (garante comparação justa no ponto de divergência!)
    lcp = 0
    max_lcp = min(len(c_full_ids), len(w_full_ids), len(pref_ids))
    while lcp < max_lcp and c_full_ids[lcp] == w_full_ids[lcp]:
        lcp += 1
    # Também garantir pelo menos 1 token de contexto antes da divergência
    if lcp == 0 and len(c_full_ids) > 1 and len(w_full_ids) > 1:
        lcp = 1

    # Se exceder max_seq_len, trunca à esquerda o prefixo (preservando sempre a continuação inteira!)
    max_cont = max(len(c_full_ids) - lcp, len(w_full_ids) - lcp)
    if max_cont >= max_seq_len - 4:
        return None
    if lcp + max_cont > max_seq_len:
        keep_pref = max_seq_len - max_cont
        drop = lcp - keep_pref
        c_full_ids = c_full_ids[drop:]
        w_full_ids = w_full_ids[drop:]
        lcp = keep_pref

    c_labels = [-100] * lcp + c_full_ids[lcp:]
    w_labels = [-100] * lcp + w_full_ids[lcp:]
    n_c = sum(1 for x in c_labels if x != -100)
    n_w = sum(1 for x in w_labels if x != -100)
    if n_c < 1 or n_w < 1:
        return None

    return {
        "id": row.get("id", ""),
        "category": row.get("category", "unknown"),
        "subcategory": row.get("subcategory", ""),
        "origin_audit": row.get("origin_audit", ""),
        "correct_ids": c_full_ids,
        "correct_labels": c_labels,
        "wrong_ids": w_full_ids,
        "wrong_labels": w_labels,
        "n_c_tokens": n_c,
        "n_w_tokens": n_w,
    }


def _dpo_row_to_ruler_item(row: dict[str, Any]) -> dict[str, Any] | None:
    """Converte um par DPO `(messages_prompt, chosen, rejected)` (Proposta 4) em item da régua."""
    chosen = str(row.get("chosen", ""))
    rejected = str(row.get("rejected", ""))
    if not chosen or not rejected or chosen == rejected:
        return None
    # Encontra o prefixo comum por caracteres e recua até início de palavra para comparação limpa
    i = 0
    lim = min(len(chosen), len(rejected))
    while i < lim and chosen[i] == rejected[i]:
        i += 1
    while i > 0 and chosen[i - 1].isalnum():
        i -= 1
    # Sufixo comum: manter pequena janela de contexto após o erro (~80 chars) para estabilidade
    j = 0
    rem_c = chosen[i:]
    rem_r = rejected[i:]
    lim_s = min(len(rem_c), len(rem_r))
    while j < lim_s and rem_c[len(rem_c) - 1 - j] == rem_r[len(rem_r) - 1 - j]:
        j += 1
    diff_end_c = len(rem_c) - j
    diff_end_r = len(rem_r) - j
    tail_keep = min(j, 80)
    return {
        "id": row.get("task_id", row.get("id", "")),
        "category": row.get("category", "grammar_injected"),
        "subcategory": row.get("subcategory", ""),
        "origin_audit": row.get("source", "injected"),
        "messages_prefix": row.get("messages_prompt"),
        "context_prefix": chosen[:i],
        "correct_continuation": rem_c[: diff_end_c + tail_keep],
        "wrong_continuation": rem_r[: diff_end_r + tail_keep],
    }


def score_prepared_items(
    model: Any,
    items: list[dict[str, Any]],
    *,
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Calcula margens em nats sobre `items` já tokenizados sem gradiente."""
    meta = get_text_backbone_meta(model)
    backbone = meta["backbone"]
    lm_head = meta["lm_head"]
    dev = meta["device"]
    out_mult = meta["output_multiplier"]
    softcap = meta["final_logit_softcapping"]

    model.eval()
    rows_out: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_audit: dict[str, list[dict[str, Any]]] = defaultdict(list)

    with torch.no_grad():
        for it in items:
            c_ids = torch.tensor([it["correct_ids"]], dtype=torch.long, device=dev)
            c_lbl = torch.tensor([it["correct_labels"]], dtype=torch.long, device=dev)
            w_ids = torch.tensor([it["wrong_ids"]], dtype=torch.long, device=dev)
            w_lbl = torch.tensor([it["wrong_labels"]], dtype=torch.long, device=dev)

            c_out = backbone(input_ids=c_ids, attention_mask=torch.ones_like(c_ids), use_cache=False)
            _, c_logp, _ = chunked_muse_lm_head_logp_and_nll(
                c_out.last_hidden_state,
                lm_head,
                c_lbl,
                output_multiplier=out_mult,
                final_logit_softcapping=softcap,
                chunk_size=chunk_size,
            )
            del c_out

            w_out = backbone(input_ids=w_ids, attention_mask=torch.ones_like(w_ids), use_cache=False)
            _, w_logp, _ = chunked_muse_lm_head_logp_and_nll(
                w_out.last_hidden_state,
                lm_head,
                w_lbl,
                output_multiplier=out_mult,
                final_logit_softcapping=softcap,
                chunk_size=chunk_size,
            )
            del w_out

            lc = float(c_logp.cpu().item())
            lw = float(w_logp.cpu().item())
            margin = lc - lw
            norm_margin = (lc / max(1, it["n_c_tokens"])) - (lw / max(1, it["n_w_tokens"]))
            rec = {
                "id": it["id"],
                "category": it["category"],
                "subcategory": it["subcategory"],
                "origin_audit": it["origin_audit"],
                "logp_correct": round(lc, 4),
                "logp_wrong": round(lw, 4),
                "margin_nats": round(margin, 4),
                "norm_margin_nats": round(norm_margin, 4),
                "correct_preferred": margin > 0.0,
                "norm_correct_preferred": norm_margin > 0.0,
                "under_3_nats": margin < 3.0,
                "n_c_tokens": it["n_c_tokens"],
                "n_w_tokens": it["n_w_tokens"],
            }
            rows_out.append(rec)
            by_cat[it["category"]].append(rec)
            by_audit[it["origin_audit"]].append(rec)
            del c_ids, c_lbl, w_ids, w_lbl

    def _agg(bucket: list[dict[str, Any]]) -> dict[str, Any]:
        if not bucket:
            return {"n": 0}
        ms = [r["margin_nats"] for r in bucket]
        nms = [r["norm_margin_nats"] for r in bucket]
        n = len(bucket)
        hits = sum(1 for r in bucket if r["correct_preferred"])
        norm_hits = sum(1 for r in bucket if r["norm_correct_preferred"])
        u3 = sum(1 for r in bucket if r["under_3_nats"])
        return {
            "n": n,
            "accuracy_pct": round(100.0 * hits / n, 2),
            "norm_accuracy_pct": round(100.0 * norm_hits / n, 2),
            "mean_margin_nats": round(sum(ms) / n, 4),
            "median_margin_nats": round(statistics.median(ms), 4),
            "mean_norm_margin_nats": round(sum(nms) / n, 4),
            "under_3_nats_count": u3,
            "under_3_nats_pct": round(100.0 * u3 / n, 2),
        }

    return {
        "overall": _agg(rows_out),
        "by_category": {k: _agg(v) for k, v in sorted(by_cat.items())},
        "by_origin_audit": {k: _agg(v) for k, v in sorted(by_audit.items())},
        "items": rows_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default=MUSE_MODEL_ID)
    ap.add_argument("--ruler", type=Path, required=True, help="JSONL da régua de pares mínimos (>=300 pares).")
    ap.add_argument(
        "--spec",
        action="append",
        default=[],
        help="Especificação `nome` ou `nome=path1:w1+path2:w2`. Se omitido, avalia apenas `base`.",
    )
    ap.add_argument(
        "--injected-pairs",
        type=Path,
        default=None,
        help="Opcional: JSONL de pares injetados (Proposta 4) a medir no modelo base (fração < 3 nats >= 20%%).",
    )
    ap.add_argument("--injected-limit", type=int, default=500)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--fixed-date", default=MUSE_DEFAULT_TRAIN_DATE)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    raw_specs = args.spec or ["base"]
    parsed_specs = [parse_adapter_spec(s) for s in raw_specs]

    ruler_raw = [json.loads(l) for l in args.ruler.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[INFO] Régua carregada: {len(ruler_raw)} itens de {args.ruler}", flush=True)

    model, tokenizer = load_text_model_bf16(args.model_id, drop_vision=True)

    prepared_ruler = []
    for row in ruler_raw:
        it = _render_pair_token_sequences(
            tokenizer, row, max_seq_len=args.max_seq_len, fixed_date=args.fixed_date
        )
        if it is not None:
            prepared_ruler.append(it)
    if not prepared_ruler:
        raise RuntimeError("Nenhum item válido preparado para a régua!")
    print(f"[INFO] Itens preparados da régua: {len(prepared_ruler)}/{len(ruler_raw)}", flush=True)

    prepared_injected: list[dict[str, Any]] = []
    if args.injected_pairs is not None and args.injected_pairs.exists():
        inj_raw = [
            json.loads(l)
            for l in args.injected_pairs.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ][: args.injected_limit]
        for row in inj_raw:
            conv = _dpo_row_to_ruler_item(row) if "chosen" in row else row
            if conv is None:
                continue
            it = _render_pair_token_sequences(
                tokenizer, conv, max_seq_len=args.max_seq_len, fixed_date=args.fixed_date
            )
            if it is not None:
                prepared_injected.append(it)
        print(f"[INFO] Pares injetados preparados (Proposta 4): {len(prepared_injected)}/{len(inj_raw)}", flush=True)

    # Recolher caminhos únicos de adaptadores LoRA e carregá-los numa única instância PeftModel
    unique_paths: list[Path] = []
    for _, terms in parsed_specs:
        for p, _ in terms:
            if p not in unique_paths:
                unique_paths.append(p)

    path_to_adapter_name: dict[Path, str] = {}
    peft_model: Any = model
    if unique_paths:
        from peft import PeftModel

        for idx, apath in enumerate(unique_paths):
            aname = f"adp_{idx}"
            path_to_adapter_name[apath] = aname
            if idx == 0:
                peft_model = PeftModel.from_pretrained(model, str(apath), adapter_name=aname, is_trainable=False)
            else:
                peft_model.load_adapter(str(apath), adapter_name=aname, is_trainable=False)
            print(f"[ADAPTER] Carregado {aname} <- {apath}", flush=True)

    results: dict[str, Any] = {}
    injected_base_result: dict[str, Any] | None = None

    for spec_name, terms in parsed_specs:
        t0 = time.perf_counter()
        if not terms:
            if unique_paths:
                with peft_model.disable_adapter():
                    res = score_prepared_items(peft_model, prepared_ruler, chunk_size=args.chunk_size)
                    if prepared_injected and injected_base_result is None:
                        injected_base_result = score_prepared_items(
                            peft_model, prepared_injected, chunk_size=args.chunk_size
                        )
            else:
                res = score_prepared_items(peft_model, prepared_ruler, chunk_size=args.chunk_size)
                if prepared_injected and injected_base_result is None:
                    injected_base_result = score_prepared_items(
                        peft_model, prepared_injected, chunk_size=args.chunk_size
                    )
        else:
            if len(terms) == 1 and abs(terms[0][1] - 1.0) < 1e-6:
                aname = path_to_adapter_name[terms[0][0]]
                peft_model.set_adapter(aname)
                res = score_prepared_items(peft_model, prepared_ruler, chunk_size=args.chunk_size)
            else:
                combo_name = f"combo_{spec_name}"
                anames = [path_to_adapter_name[p] for p, _ in terms]
                weights = [w for _, w in terms]
                peft_model.add_weighted_adapter(
                    adapters=anames,
                    weights=weights,
                    adapter_name=combo_name,
                    combination_type="linear",
                )
                peft_model.set_adapter(combo_name)
                res = score_prepared_items(peft_model, prepared_ruler, chunk_size=args.chunk_size)
                try:
                    peft_model.delete_adapter(combo_name)
                except Exception:
                    pass
        elapsed = round(time.perf_counter() - t0, 2)
        res["elapsed_s"] = elapsed
        res["spec"] = [(str(p), w) for p, w in terms]
        results[spec_name] = res
        ov = res["overall"]
        ptbr = res["by_category"].get("pt_br", {})
        gram = res["by_category"].get("grammar", {})
        print(
            f"  [RULER {spec_name:12s}] overall={ov['accuracy_pct']:.2f}% (med={ov['median_margin_nats']:+.3f} nats) | "
            f"pt_br={ptbr.get('accuracy_pct', 'n/a')}% | grammar={gram.get('accuracy_pct', 'n/a')}% ({elapsed}s)",
            flush=True,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Critério de validação da régua (Proposta 1): 5a e 6a acima do base em pt_br
    validation_check: dict[str, Any] = {}
    if "base" in results:
        b_ptbr = results["base"]["by_category"].get("pt_br", {}).get("accuracy_pct")
        for cand in ("5a", "6a"):
            if cand in results and b_ptbr is not None:
                c_ptbr = results[cand]["by_category"].get("pt_br", {}).get("accuracy_pct")
                validation_check[f"{cand}_beats_base_pt_br"] = bool(c_ptbr is not None and c_ptbr > b_ptbr)
        if validation_check:
            validation_check["ruler_validation_passed"] = all(validation_check.values())

    summary_payload: dict[str, Any] = {
        "model_id": args.model_id,
        "ruler_path": str(args.ruler),
        "num_items_scored": len(prepared_ruler),
        "validation_check": validation_check,
        "specs_summary": {
            k: {
                "overall": v["overall"],
                "by_category": v["by_category"],
                "by_origin_audit": v["by_origin_audit"],
                "elapsed_s": v["elapsed_s"],
                "spec": v["spec"],
            }
            for k, v in results.items()
        },
        "injected_pairs_base_check": (
            {
                "overall": injected_base_result["overall"],
                "by_category": injected_base_result["by_category"],
                "proposta4_passed_ge_20pct_under_3nats": bool(
                    injected_base_result["overall"]["under_3_nats_pct"] >= 20.0
                ),
            }
            if injected_base_result is not None
            else None
        ),
        "per_item": {k: v["items"] for k, v in results.items()},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[CONCLUÍDO] Resultados da régua gravados em {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
