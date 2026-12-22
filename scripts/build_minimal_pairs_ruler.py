#!/usr/bin/env python3
"""Monta, verifica e sela a Régua Determinística de Pares Mínimos (`>= 300` pares, Ciclo 3).

Combina os lotes extraídos das auditorias cegas `v01` (`P3B3`) e `v02` (`camoes_eval_60`),
valida 100% dos itens contra os traces reais (substring verbatim + edição única exata),
reconstrói o prefixo real multi-turno `(messages_prefix + context_prefix)` até ao ponto exato
da divergência `(correct_continuation vs wrong_continuation)`, deduplica e sela com SHA-256.

NUNCA entra em treino!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT  # noqa: E402

VALID_CATEGORIES = {"grammar", "pt_br", "tu_voce", "calque_foreign", "corrupted_word", "pre_ao90"}


def build_ruler_item(
    ext: dict[str, Any],
    batch_pair: dict[str, Any],
    *,
    tail_chars: int = 80,
) -> dict[str, Any] | None:
    """Verifica um par extraído contra o turno real e constrói o item completo da régua."""
    cat = str(ext.get("category", "")).strip()
    if cat not in VALID_CATEGORIES:
        return None
    side = str(ext.get("side", "")).strip().upper()
    t_idx = int(ext.get("turn_index", 0))
    turns = batch_pair["turns_a"] if side == "A" else batch_pair["turns_b"]
    if t_idx < 1 or t_idx > len(turns):
        return None
    turn_text = str(turns[t_idx - 1])
    w_sent = str(ext.get("wrong_sentence", ""))
    c_sent = str(ext.get("correct_sentence", ""))
    w_span = str(ext.get("wrong_span", ""))
    c_span = str(ext.get("correct_span", ""))

    if not w_sent or not c_sent or not w_span or not c_span or w_span == c_span:
        return None
    if w_sent not in turn_text:
        return None
    if w_span not in w_sent:
        return None
    if w_sent.replace(w_span, c_span, 1) != c_sent:
        return None

    sent_pos = turn_text.index(w_sent)
    span_in_sent = w_sent.index(w_span)
    abs_span_start = sent_pos + span_in_sent
    abs_span_end = abs_span_start + len(w_span)

    # Recuar prefixo até início de palavra para fronteira limpa de tokenização
    pref_end = abs_span_start
    while pref_end > 0 and turn_text[pref_end - 1].isalnum():
        pref_end -= 1

    # Manter sufixo curto após o erro (~tail_chars até fim da frase) para medir probabilidade contextual completa
    sent_end = sent_pos + len(w_sent)
    after_end = min(len(turn_text), max(sent_end, abs_span_end + tail_chars))

    prefix_in_turn = turn_text[:pref_end]
    lead = turn_text[pref_end:abs_span_start]
    tail = turn_text[abs_span_end:after_end]
    w_cont = lead + w_span + tail
    c_cont = lead + c_span + tail
    if w_cont == c_cont:
        return None

    # Reconstruir mensagens multi-turno anteriores (com system prompt padrão usado na avaliação)
    user_turns = list(batch_pair["user_turns"])
    msgs_prefix: list[dict[str, str]] = [{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}]
    for i in range(t_idx - 1):
        if i < len(user_turns):
            msgs_prefix.append({"role": "user", "content": user_turns[i]})
        if i < len(turns):
            msgs_prefix.append({"role": "assistant", "content": turns[i]})
    if t_idx - 1 < len(user_turns):
        msgs_prefix.append({"role": "user", "content": user_turns[t_idx - 1]})

    return {
        "origin_audit": str(ext.get("origin_audit", "")),
        "origin_pair_id": str(ext.get("origin_pair_id", "")),
        "origin_conv_id": str(batch_pair.get("origin_conv_id", ext.get("origin_conv_id", ""))),
        "origin_model": str(batch_pair["model_a"] if side == "A" else batch_pair["model_b"]),
        "turn_index": t_idx,
        "category": cat,
        "subcategory": str(ext.get("subcategory", "")),
        "annotator_source": str(ext.get("annotator_source", "opus56")),
        "wrong_span": w_span,
        "correct_span": c_span,
        "wrong_sentence": w_sent,
        "correct_sentence": c_sent,
        "messages_prefix": msgs_prefix,
        "context_prefix": prefix_in_turn,
        "correct_continuation": c_cont,
        "wrong_continuation": w_cont,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batches-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/benchmarks/ptpt_minimal_pairs_ruler")
    args = ap.parse_args()

    pairs_map_by_batch = [
        (args.batches_dir / "batch1_v01_p3b3.json", args.batches_dir / "extracted_batch1_v01.jsonl"),
        (args.batches_dir / "batch2_v02_parte1.json", args.batches_dir / "extracted_batch2_v02p1.jsonl"),
        (args.batches_dir / "batch3_v02_parte2.json", args.batches_dir / "extracted_batch3_v02p2.jsonl"),
    ]

    items: list[dict[str, Any]] = []
    seen_dedup: set[tuple[str, str, str, str]] = set()
    invalid_count = 0
    dup_count = 0

    for src_json, ext_jsonl in pairs_map_by_batch:
        if not src_json.exists() or not ext_jsonl.exists():
            print(f"[WARN] Ficheiro em falta: {src_json} / {ext_jsonl}", flush=True)
            continue
        batch_rows = {r["pair_id"]: r for r in json.loads(src_json.read_text(encoding="utf-8"))}
        for line in ext_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            ext = json.loads(line)
            bp = batch_rows.get(ext.get("origin_pair_id", ""))
            if bp is None:
                invalid_count += 1
                continue
            built = build_ruler_item(ext, bp)
            if built is None:
                invalid_count += 1
                continue
            # Deduplicar pela falha exata no mesmo (conv, modelo, wrong_span, correct_span)
            dkey = (
                built["origin_conv_id"],
                built["origin_model"],
                built["wrong_span"].strip().lower(),
                built["correct_span"].strip().lower(),
            )
            if dkey in seen_dedup:
                dup_count += 1
                continue
            seen_dedup.add(dkey)
            built["id"] = f"ruler_{len(items) + 1:04d}"
            items.append(built)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "ruler.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    sha = hashlib.sha256(out_jsonl.read_bytes()).hexdigest()
    (args.out_dir / "SHA256SUMS").write_text(f"{sha}  ruler.jsonl\n", encoding="utf-8")

    manifest = {
        "total_items": len(items),
        "invalid_dropped": invalid_count,
        "duplicates_dropped": dup_count,
        "by_category": dict(Counter(r["category"] for r in items)),
        "by_origin_audit": dict(Counter(r["origin_audit"] for r in items)),
        "by_origin_model": dict(Counter(r["origin_model"] for r in items)),
        "by_annotator_source": dict(Counter(r["annotator_source"] for r in items)),
        "ruler_sha256": sha,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
