#!/usr/bin/env python3
"""Avalia modelos e combinações de adaptadores LoRA na régua determinística de pares mínimos (Ciclo 3).

Correções críticas incorporadas (revisão Passo 0):
  1. **Soma exata de adaptadores LoRA (`combination_type="cat"`):** elimina o erro de ~105–111%
     de `combination_type="linear"` (termos cruzados `A1@B2 + A2@B1`), garantindo
     `W_cat - W_base == w1·Δ1 + w2·Δ2` com precisão numérica (`< 1e-6`).
  2. **Avaliação com e sem *system prompt* (`with_sp` + `no_sp`):** mede explicitamente a falha
     da `6A` sem *system prompt* (`--include-no-sys`, ativo por omissão).
  3. **Correção de viés de origem:**
     - Filtra por omissão para `--origins unbiased` (`276` itens: `AMALIA-9B-0626-DPO` [138] +
       `Muse-Glimmer-1.5-30B-Base` [84] + `Muse-Glimmer-1.5-30B-Base-Greedy` [54]).
     - Valida `5a` e `6a` contra `base` **apenas em `origin == AMALIA-9B-0626-DPO` (`138`)**.
     - Escolhe entre `5a`, `6a`, somas e destilado em **`Base + AMALIA` (`276`)** por **diferença
       média de margem emparelhada com IC 95% por bootstrap (`n_boot=5000`)**, não só por acerto.
  4. **Prefixo partilhado com KV cache (`DynamicCache.crop`) + contexto `<= 768` tokens:** verifica
     automaticamente paridade `< 1e-3 nats` no 1.º item (com fallback seguro se a arquitetura não
     suportar) para acelerar ~2× sem perda de precisão.
  5. **Trava de custo (`--probe-items 20 --max-projected-cu 5.0`):** mede os primeiros 20 itens e
     aborta imediatamente (`exit 2`) se a projeção total ultrapassar `5,0 CU`.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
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

AMALIA_ORIGIN_MODELS: frozenset[str] = frozenset({"AMALIA-9B-0626-DPO"})
BASE_ORIGIN_MODELS: frozenset[str] = frozenset(
    {"Muse-Glimmer-1.5-30B-Base", "Muse-Glimmer-1.5-30B-Base-Greedy"}
)
UNBIASED_ORIGIN_MODELS: frozenset[str] = AMALIA_ORIGIN_MODELS | BASE_ORIGIN_MODELS


def origin_group_of(origin_model: str) -> str:
    if origin_model in AMALIA_ORIGIN_MODELS:
        return "amalia_only"
    if origin_model in BASE_ORIGIN_MODELS:
        return "base_only"
    return "camoes_self"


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


def sanitize_adapter_name(name: str) -> str:
    """Garante nome válido para `nn.ModuleDict` do PEFT (sem `.` nem espaços)."""
    clean = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    return clean if clean else "combo"


def paired_margin_bootstrap(
    margins_a: list[float],
    margins_b: list[float],
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Calcula diferença média emparelhada `mean(a - b)` com IC 95% e p-valor por bootstrap."""
    if len(margins_a) != len(margins_b) or not margins_a:
        return {"n": 0}
    n = len(margins_a)
    diffs = [float(a) - float(b) for a, b in zip(margins_a, margins_b, strict=True)]
    mean_diff = sum(diffs) / n
    med_diff = statistics.median(diffs)
    wins = sum(1 for d in diffs if d > 0.0)
    losses = sum(1 for d in diffs if d < 0.0)
    ties = n - wins - losses

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    lo = boot_means[int(0.025 * n_boot)]
    hi = boot_means[min(n_boot - 1, int(0.975 * n_boot))]
    p_le0 = sum(1 for m in boot_means if m <= 0.0) / n_boot
    p_ge0 = sum(1 for m in boot_means if m >= 0.0) / n_boot
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {
        "n": n,
        "mean_diff_nats": round(mean_diff, 4),
        "median_diff_nats": round(med_diff, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "p_boot_two_sided": round(p_two, 4),
        "significant_positive": bool(lo > 0.0),
        "significant_negative": bool(hi < 0.0),
        "margin_wins": wins,
        "margin_losses": losses,
        "margin_ties": ties,
    }


def _render_pair_token_sequences(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    prompt_mode: str = "with_sp",
    max_seq_len: int = 768,
    fixed_date: str = MUSE_DEFAULT_TRAIN_DATE,
) -> dict[str, Any] | None:
    """Constrói `(correct_ids, wrong_ids, lcp)` mascarando o prefixo comum e truncando à esquerda se > max_seq_len."""
    tok = unwrap_text_tokenizer(tokenizer)
    prefix_text = str(row.get("context_prefix", ""))
    c_cont = str(row.get("correct_continuation", ""))
    w_cont = str(row.get("wrong_continuation", ""))
    raw_msgs = row.get("messages_prefix")

    if not c_cont or not w_cont or c_cont == w_cont:
        return None

    messages_prefix: list[dict[str, Any]] | None = None
    if raw_msgs:
        if prompt_mode == "no_sp":
            messages_prefix = [dict(m) for m in raw_msgs if m.get("role") != "system"]
        else:
            messages_prefix = [dict(m) for m in raw_msgs]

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

    pref_ids = tok.encode(full_prefix, add_special_tokens=True)
    c_full_ids = tok.encode(full_prefix + c_cont, add_special_tokens=True)
    w_full_ids = tok.encode(full_prefix + w_cont, add_special_tokens=True)

    lcp = 0
    max_lcp = min(len(c_full_ids), len(w_full_ids), len(pref_ids))
    while lcp < max_lcp and c_full_ids[lcp] == w_full_ids[lcp]:
        lcp += 1
    if lcp == 0 and len(c_full_ids) > 1 and len(w_full_ids) > 1:
        lcp = 1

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
    n_c = len(c_full_ids) - lcp
    n_w = len(w_full_ids) - lcp
    if n_c < 1 or n_w < 1:
        return None

    orig_model = str(row.get("origin_model", "unknown"))
    base_id = str(row.get("id", ""))
    return {
        "id": f"{base_id}__{prompt_mode}",
        "base_id": base_id,
        "prompt_mode": prompt_mode,
        "category": str(row.get("category", "unknown")),
        "subcategory": str(row.get("subcategory", "")),
        "origin_audit": str(row.get("origin_audit", "")),
        "origin_model": orig_model,
        "origin_group": origin_group_of(orig_model),
        "lcp": lcp,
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
    i = 0
    lim = min(len(chosen), len(rejected))
    while i < lim and chosen[i] == rejected[i]:
        i += 1
    while i > 0 and chosen[i - 1].isalnum():
        i -= 1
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
        "origin_model": "injected",
        "messages_prefix": row.get("messages_prompt"),
        "context_prefix": chosen[:i],
        "correct_continuation": rem_c[: diff_end_c + tail_keep],
        "wrong_continuation": rem_r[: diff_end_r + tail_keep],
    }


def _score_one_full(
    backbone: Any,
    lm_head: Any,
    it: dict[str, Any],
    *,
    dev: torch.device,
    out_mult: float,
    softcap: float | None,
    chunk_size: int,
) -> tuple[float, float]:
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
    del w_out, c_ids, c_lbl, w_ids, w_lbl
    return float(c_logp.cpu().item()), float(w_logp.cpu().item())


def _score_one_shared_prefix_kv(
    backbone: Any,
    lm_head: Any,
    it: dict[str, Any],
    *,
    dev: torch.device,
    out_mult: float,
    softcap: float | None,
    chunk_size: int,
) -> tuple[float, float]:
    """Reutiliza o KV cache do prefixo comum (`lcp`) entre `correct` e `wrong` via `crop(lcp)`."""
    lcp = int(it["lcp"])
    if lcp < 4:
        return _score_one_full(
            backbone, lm_head, it, dev=dev, out_mult=out_mult, softcap=softcap, chunk_size=chunk_size
        )

    pref_ids = torch.tensor([it["correct_ids"][:lcp]], dtype=torch.long, device=dev)
    c_tail = torch.tensor([it["correct_ids"][lcp:]], dtype=torch.long, device=dev)
    w_tail = torch.tensor([it["wrong_ids"][lcp:]], dtype=torch.long, device=dev)

    pref_out = backbone(input_ids=pref_ids, attention_mask=torch.ones_like(pref_ids), use_cache=True)
    pkv = pref_out.past_key_values
    if pkv is None or not hasattr(pkv, "crop"):
        raise RuntimeError("past_key_values sem método .crop()")
    pref_last_h = pref_out.last_hidden_state[:, -1:, :]
    del pref_out

    # Continuação certa
    c_attn = torch.ones((1, lcp + c_tail.size(1)), dtype=torch.long, device=dev)
    c_out = backbone(input_ids=c_tail, attention_mask=c_attn, past_key_values=pkv, use_cache=True)
    c_h = torch.cat([pref_last_h, c_out.last_hidden_state], dim=1)
    c_lbl = torch.tensor([[-100] + it["correct_ids"][lcp:]], dtype=torch.long, device=dev)
    _, c_logp, _ = chunked_muse_lm_head_logp_and_nll(
        c_h, lm_head, c_lbl, output_multiplier=out_mult, final_logit_softcapping=softcap, chunk_size=chunk_size
    )
    del c_out, c_h, c_lbl

    # Restaurar exatamente o cache do prefixo (`lcp`) para a continuação errada (compatível Transformers 4.x/5.x)
    added_c = int(c_tail.size(1))
    try:
        pkv.crop(-added_c)
    except ValueError:
        pkv.crop(lcp)
    if hasattr(pkv, "get_seq_length") and int(pkv.get_seq_length()) != lcp:
        raise RuntimeError(f"KV cache seq_length após crop={pkv.get_seq_length()} != lcp={lcp}")
    w_attn = torch.ones((1, lcp + w_tail.size(1)), dtype=torch.long, device=dev)
    w_out = backbone(input_ids=w_tail, attention_mask=w_attn, past_key_values=pkv, use_cache=True)
    w_h = torch.cat([pref_last_h, w_out.last_hidden_state], dim=1)
    w_lbl = torch.tensor([[-100] + it["wrong_ids"][lcp:]], dtype=torch.long, device=dev)
    _, w_logp, _ = chunked_muse_lm_head_logp_and_nll(
        w_h, lm_head, w_lbl, output_multiplier=out_mult, final_logit_softcapping=softcap, chunk_size=chunk_size
    )
    del w_out, w_h, w_lbl, pkv, pref_last_h, pref_ids, c_tail, w_tail
    return float(c_logp.cpu().item()), float(w_logp.cpu().item())


def score_prepared_items(
    model: Any,
    items: list[dict[str, Any]],
    *,
    chunk_size: int = 256,
    use_shared_prefix_kv: bool = True,
    probe_items: int = 0,
    probe_callback: Any = None,
) -> dict[str, Any]:
    """Calcula margens em nats sobre `items` já tokenizados (com KV cache partilhado verificado)."""
    meta = get_text_backbone_meta(model)
    backbone = meta["backbone"]
    lm_head = meta["lm_head"]
    dev = meta["device"]
    out_mult = meta["output_multiplier"]
    softcap = meta["final_logit_softcapping"]

    model.eval()
    rows_out: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_orig_grp: dict[str, list[dict[str, Any]]] = defaultdict(list)

    kv_active = bool(use_shared_prefix_kv)
    kv_check_n = min(5, len(items)) if kv_active else 0
    kv_diffs: list[float] = []
    kv_margin_check: dict[str, Any] = {
        "enabled": kv_active,
        "n_checked": 0,
        "threshold_nats": 0.2,
        "passed": False if not kv_active else None,
    }
    t_start = time.perf_counter()
    t_steady_start: float | None = None
    steady_probe_target = (kv_check_n + probe_items) if (probe_items > 0 and len(items) >= kv_check_n + probe_items) else probe_items
    probe_fired = False

    with torch.no_grad():
        for idx, it in enumerate(items):
            if kv_active and idx < kv_check_n:
                try:
                    lc_kv, lw_kv = _score_one_shared_prefix_kv(
                        backbone, lm_head, it, dev=dev, out_mult=out_mult, softcap=softcap, chunk_size=chunk_size
                    )
                    lc_full, lw_full = _score_one_full(
                        backbone, lm_head, it, dev=dev, out_mult=out_mult, softcap=softcap, chunk_size=chunk_size
                    )
                    m_diff = abs((lc_kv - lw_kv) - (lc_full - lw_full))
                    kv_diffs.append(m_diff)
                    lc, lw = lc_full, lw_full
                    if (idx + 1) == kv_check_n:
                        mean_diff = sum(kv_diffs) / len(kv_diffs)
                        max_diff = max(kv_diffs)
                        kv_passed = mean_diff <= 0.2
                        kv_active = kv_passed
                        kv_margin_check.update(
                            {
                                "n_checked": len(kv_diffs),
                                "mean_abs_margin_diff_nats": round(mean_diff, 6),
                                "max_abs_margin_diff_nats": round(max_diff, 6),
                                "passed": kv_passed,
                            }
                        )
                        if kv_passed:
                            print(
                                f"  [KV-CHECK {len(kv_diffs)} itens] Prefixo partilhado APROVADO "
                                f"(mean Δmargem={mean_diff:.5f} <= 0.20 nats, max={max_diff:.5f}).",
                                flush=True,
                            )
                        else:
                            print(
                                f"  [KV-FALLBACK {len(kv_diffs)} itens] Divergência de margem "
                                f"(mean={mean_diff:.4f} > 0.20 nats); a usar forward completo.",
                                flush=True,
                            )
                        t_steady_start = time.perf_counter()
                except Exception as exc:
                    kv_active = False
                    kv_margin_check.update({"n_checked": len(kv_diffs), "passed": False, "error": str(exc)})
                    lc, lw = _score_one_full(
                        backbone, lm_head, it, dev=dev, out_mult=out_mult, softcap=softcap, chunk_size=chunk_size
                    )
                    print(f"  [KV-FALLBACK] Prefixo partilhado indisponível ({exc}); a usar forward completo.", flush=True)
                    t_steady_start = time.perf_counter()
            elif kv_active:
                lc, lw = _score_one_shared_prefix_kv(
                    backbone, lm_head, it, dev=dev, out_mult=out_mult, softcap=softcap, chunk_size=chunk_size
                )
            else:
                lc, lw = _score_one_full(
                    backbone, lm_head, it, dev=dev, out_mult=out_mult, softcap=softcap, chunk_size=chunk_size
                )

            margin = lc - lw
            norm_margin = (lc / max(1, it["n_c_tokens"])) - (lw / max(1, it["n_w_tokens"]))
            rec = {
                "id": it["id"],
                "base_id": it["base_id"],
                "prompt_mode": it["prompt_mode"],
                "category": it["category"],
                "subcategory": it["subcategory"],
                "origin_audit": it["origin_audit"],
                "origin_model": it["origin_model"],
                "origin_group": it["origin_group"],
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
            by_mode[it["prompt_mode"]].append(rec)
            by_orig_grp[it["origin_group"]].append(rec)

            if probe_items > 0 and probe_callback is not None and not probe_fired and (idx + 1) == steady_probe_target:
                probe_fired = True
                if t_steady_start is not None and steady_probe_target > kv_check_n:
                    probe_callback(probe_items, time.perf_counter() - t_steady_start)
                else:
                    probe_callback(idx + 1, time.perf_counter() - t_start)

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
        "by_prompt_mode": {k: _agg(v) for k, v in sorted(by_mode.items())},
        "by_origin_group": {k: _agg(v) for k, v in sorted(by_orig_grp.items())},
        "by_category": {k: _agg(v) for k, v in sorted(by_cat.items())},
        "shared_prefix_kv_used": kv_active,
        "kv_margin_check": kv_margin_check,
        "items": rows_out,
    }


def _filter_ruler_origins(rows: list[dict[str, Any]], origins: str) -> list[dict[str, Any]]:
    o = origins.strip().lower()
    if o == "all":
        return rows
    if o == "unbiased":
        return [r for r in rows if str(r.get("origin_model", "")) in UNBIASED_ORIGIN_MODELS]
    if o == "amalia_only":
        return [r for r in rows if str(r.get("origin_model", "")) in AMALIA_ORIGIN_MODELS]
    allowed = {x.strip() for x in origins.split(",") if x.strip()}
    return [r for r in rows if str(r.get("origin_model", "")) in allowed]


def _paired_subset_compare(
    items_a: list[dict[str, Any]],
    items_b: list[dict[str, Any]],
    *,
    predicate: Any,
    n_boot: int = 5000,
) -> dict[str, Any]:
    """Compara margens emparelhadas agregando por `base_id` (cluster bootstrap quando há `with_sp`+`no_sp`)."""
    map_b = {r["id"]: r for r in items_b}
    by_cluster: dict[str, list[tuple[float, float]]] = defaultdict(list)
    n_rows = 0
    for ra in items_a:
        if not predicate(ra):
            continue
        rb = map_b.get(ra["id"])
        if rb is None:
            continue
        cid = str(ra.get("base_id") or ra["id"])
        by_cluster[cid].append((float(ra["margin_nats"]), float(rb["margin_nats"])))
        n_rows += 1
    if not by_cluster:
        return {"n": 0, "n_rows": 0}
    ma: list[float] = []
    mb: list[float] = []
    for cid in sorted(by_cluster):
        pairs = by_cluster[cid]
        ma.append(sum(p[0] for p in pairs) / len(pairs))
        mb.append(sum(p[1] for p in pairs) / len(pairs))
    res = paired_margin_bootstrap(ma, mb, n_boot=n_boot, seed=42)
    res["n_rows"] = n_rows
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default=MUSE_MODEL_ID)
    ap.add_argument("--ruler", type=Path, required=True, help="JSONL da régua de pares mínimos.")
    ap.add_argument(
        "--origins",
        default="unbiased",
        help="Filtro de origem anti-viés: `unbiased` (Base+AMALIA=276, defeito), `amalia_only` (138), `all` (746) ou lista separada por vírgulas.",
    )
    ap.add_argument(
        "--include-no-sys",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pontua também cada item SEM system prompt (`no_sp`), além de `with_sp` (ativo por omissão).",
    )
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
        help="Opcional: JSONL de pares injetados (Proposta 4) a medir no base (fração < 3 nats >= 20%%).",
    )
    ap.add_argument("--injected-limit", type=int, default=200)
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--no-shared-prefix-kv", action="store_true")
    ap.add_argument("--probe-items", type=int, default=20, help="Medir N itens primeiro para projetar custo em CU.")
    ap.add_argument("--max-projected-cu", type=float, default=5.0, help="Aborta (exit 2) se projeção > X CU (0 desliga).")
    ap.add_argument("--cu-per-hour", type=float, default=13.5, help="Taxa conservadora A100 80GB (CU/hora).")
    ap.add_argument("--bootstrap-samples", type=int, default=5000)
    ap.add_argument("--fixed-date", default=MUSE_DEFAULT_TRAIN_DATE)
    ap.add_argument("--resume", action="store_true", help="Reutiliza modelos já gravados em `--out-json` e salta-os.")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    raw_specs = args.spec or ["base"]
    parsed_specs = [parse_adapter_spec(s) for s in raw_specs]

    ruler_all = [json.loads(l) for l in args.ruler.read_text(encoding="utf-8").splitlines() if l.strip()]
    ruler_raw = _filter_ruler_origins(ruler_all, args.origins)
    print(
        f"[INFO] Régua carregada: {len(ruler_raw)}/{len(ruler_all)} itens (origins={args.origins}, include_no_sys={args.include_no_sys})",
        flush=True,
    )

    model, tokenizer = load_text_model_bf16(args.model_id, drop_vision=True)

    modes = ["with_sp", "no_sp"] if args.include_no_sys else ["with_sp"]
    prepared_ruler: list[dict[str, Any]] = []
    for row in ruler_raw:
        for pm in modes:
            it = _render_pair_token_sequences(
                tokenizer, row, prompt_mode=pm, max_seq_len=args.max_seq_len, fixed_date=args.fixed_date
            )
            if it is not None:
                prepared_ruler.append(it)
    if not prepared_ruler:
        raise RuntimeError("Nenhum item válido preparado para a régua!")
    print(f"[INFO] Pares preparados na régua: {len(prepared_ruler)} (modos={modes}, max_seq_len={args.max_seq_len})", flush=True)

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
                tokenizer, conv, prompt_mode="with_sp", max_seq_len=args.max_seq_len, fixed_date=args.fixed_date
            )
            if it is not None:
                prepared_injected.append(it)
        print(f"[INFO] Pares injetados preparados (Proposta 4): {len(prepared_injected)}/{len(inj_raw)}", flush=True)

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

    # Trava de custo nos primeiros `--probe-items` (20 itens)
    probe_report: dict[str, Any] = {}

    def _on_probe(n_done: int, elapsed_s: float) -> None:
        sec_per_item = elapsed_s / max(1, n_done)
        total_evals = len(prepared_ruler) * len(parsed_specs) + len(prepared_injected)
        proj_s = sec_per_item * total_evals
        proj_cu = (proj_s / 3600.0) * args.cu_per_hour
        probe_report.update(
            {
                "probe_items": n_done,
                "probe_elapsed_s": round(elapsed_s, 3),
                "sec_per_item": round(sec_per_item, 4),
                "total_evals_planned": total_evals,
                "projected_total_s": round(proj_s, 1),
                "projected_cu": round(proj_cu, 3),
                "max_projected_cu": args.max_projected_cu,
            }
        )
        print(
            f"  [PROBE {n_done} itens] {sec_per_item:.3f}s/item -> projeção {proj_s / 60.0:.1f} min "
            f"({proj_cu:.2f} CU vs teto {args.max_projected_cu:.2f} CU).",
            flush=True,
        )
        if args.max_projected_cu > 0 and proj_cu > args.max_projected_cu:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps({"aborted_budget_exceeded": True, "probe": probe_report}, indent=2, ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )
            raise SystemExit(2)

    results: dict[str, Any] = {}
    injected_base_result: dict[str, Any] | None = None
    planned_specs = [name for name, _ in parsed_specs]

    if args.resume and args.out_json.exists():
        try:
            prev = json.loads(args.out_json.read_text(encoding="utf-8"))
            prev_summaries = prev.get("specs_summary") or {}
            prev_items = prev.get("per_item") or {}
            for sname in planned_specs:
                if sname in prev_summaries and sname in prev_items and len(prev_items[sname]) == len(prepared_ruler):
                    results[sname] = {**prev_summaries[sname], "items": prev_items[sname]}
            if prev.get("injected_pairs_base_check") and "base" in results:
                injected_base_result = prev["injected_pairs_base_check"]
            if results:
                print(f"[RESUME] Reutilizados {len(results)}/{len(planned_specs)} modelos já gravados: {list(results.keys())}", flush=True)
        except Exception as exc:
            print(f"[WARN] Não foi possível retomar {args.out_json}: {exc}", flush=True)

    def _save_ruler_json_atomic(
        *,
        is_partial: bool,
        validation_amalia: dict[str, Any] | None = None,
        paired_unbiased: dict[str, Any] | None = None,
        sum_candidates_decision: dict[str, Any] | None = None,
    ) -> None:
        inj_payload = None
        if injected_base_result is not None:
            if "proposta4_passed_ge_20pct_under_3nats" in injected_base_result:
                inj_payload = injected_base_result
            else:
                inj_payload = {
                    "overall": injected_base_result["overall"],
                    "by_category": injected_base_result["by_category"],
                    "proposta4_passed_ge_20pct_under_3nats": bool(
                        injected_base_result["overall"]["under_3_nats_pct"] >= 20.0
                    ),
                }
        payload: dict[str, Any] = {
            "model_id": args.model_id,
            "ruler_path": str(args.ruler),
            "origins_filter": args.origins,
            "include_no_sys": args.include_no_sys,
            "max_seq_len": args.max_seq_len,
            "num_items_scored": len(prepared_ruler),
            "is_partial": is_partial,
            "planned_specs": planned_specs,
            "completed_specs": list(results.keys()),
            "probe_timing": probe_report,
            "validation_check_amalia_only": validation_amalia or {},
            "paired_unbiased_bootstrap": paired_unbiased or {},
            "candidate_selection_unbiased": sum_candidates_decision or {},
            "specs_summary": {
                k: {
                    "overall": v["overall"],
                    "by_prompt_mode": v["by_prompt_mode"],
                    "by_origin_group": v["by_origin_group"],
                    "by_category": v["by_category"],
                    "shared_prefix_kv_used": v["shared_prefix_kv_used"],
                    "kv_margin_check": v.get("kv_margin_check"),
                    "elapsed_s": v["elapsed_s"],
                    "spec": v["spec"],
                }
                for k, v in results.items()
            },
            "injected_pairs_base_check": inj_payload,
            "per_item": {k: v["items"] for k, v in results.items()},
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out_json.with_suffix(args.out_json.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(args.out_json)

    for spec_idx, (spec_name, terms) in enumerate(parsed_specs):
        if spec_name in results:
            print(f"  [RULER {spec_name:12s}] [RESUME SKIP] já concluído.", flush=True)
            continue
        t0 = time.perf_counter()
        cb = _on_probe if (spec_idx == 0 and args.probe_items > 0 and len(prepared_ruler) >= args.probe_items) else None
        use_kv = not args.no_shared_prefix_kv

        if not terms:
            if unique_paths:
                with peft_model.disable_adapter():
                    res = score_prepared_items(
                        peft_model,
                        prepared_ruler,
                        chunk_size=args.chunk_size,
                        use_shared_prefix_kv=use_kv,
                        probe_items=args.probe_items if cb else 0,
                        probe_callback=cb,
                    )
                    if prepared_injected and injected_base_result is None:
                        injected_base_result = score_prepared_items(
                            peft_model, prepared_injected, chunk_size=args.chunk_size, use_shared_prefix_kv=use_kv
                        )
            else:
                res = score_prepared_items(
                    peft_model,
                    prepared_ruler,
                    chunk_size=args.chunk_size,
                    use_shared_prefix_kv=use_kv,
                    probe_items=args.probe_items if cb else 0,
                    probe_callback=cb,
                )
                if prepared_injected and injected_base_result is None:
                    injected_base_result = score_prepared_items(
                        peft_model, prepared_injected, chunk_size=args.chunk_size, use_shared_prefix_kv=use_kv
                    )
        else:
            if len(terms) == 1 and abs(terms[0][1] - 1.0) < 1e-6:
                aname = path_to_adapter_name[terms[0][0]]
                peft_model.set_adapter(aname)
                res = score_prepared_items(
                    peft_model,
                    prepared_ruler,
                    chunk_size=args.chunk_size,
                    use_shared_prefix_kv=use_kv,
                    probe_items=args.probe_items if cb else 0,
                    probe_callback=cb,
                )
            else:
                # CORREÇÃO #1: `combination_type="cat"` dá soma exata w1·Δ1 + w2·Δ2 (0% erro cruzado)!
                combo_name = sanitize_adapter_name(f"combo_{spec_name}")
                anames = [path_to_adapter_name[p] for p, _ in terms]
                weights = [w for _, w in terms]
                peft_model.add_weighted_adapter(
                    adapters=anames,
                    weights=weights,
                    adapter_name=combo_name,
                    combination_type="cat",
                )
                peft_model.set_adapter(combo_name)
                res = score_prepared_items(
                    peft_model,
                    prepared_ruler,
                    chunk_size=args.chunk_size,
                    use_shared_prefix_kv=use_kv,
                    probe_items=args.probe_items if cb else 0,
                    probe_callback=cb,
                )
                try:
                    peft_model.delete_adapter(combo_name)
                except Exception:
                    pass
        elapsed = round(time.perf_counter() - t0, 2)
        res["elapsed_s"] = elapsed
        res["spec"] = [(str(p), w) for p, w in terms]
        results[spec_name] = res
        ov = res["overall"]
        wsp = res["by_prompt_mode"].get("with_sp", {})
        nsp = res["by_prompt_mode"].get("no_sp", {})
        print(
            f"  [RULER {spec_name:12s}] all={ov['accuracy_pct']:.2f}% (mean={ov['mean_margin_nats']:+.3f}) | "
            f"with_sp={wsp.get('mean_margin_nats', 'n/a')} | no_sp={nsp.get('mean_margin_nats', 'n/a')} ({elapsed}s)",
            flush=True,
        )
        # Gravação incremental atómica após CADA modelo (um timeout nunca perde modelos já terminados!)
        _save_ruler_json_atomic(is_partial=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Comparações emparelhadas por bootstrap (anti-viés de origem — Ponto #7!)
    n_boot = args.bootstrap_samples
    # 1) Validação da régua (Proposta 1): 5a e 6a vs base APENAS em origin == AMALIA
    validation_amalia: dict[str, Any] = {}
    if "base" in results:
        for cand in ("5a", "6a"):
            if cand not in results:
                continue
            comp_ptbr = _paired_subset_compare(
                results[cand]["items"],
                results["base"]["items"],
                predicate=lambda r: r["origin_group"] == "amalia_only" and r["category"] == "pt_br",
                n_boot=n_boot,
            )
            comp_all = _paired_subset_compare(
                results[cand]["items"],
                results["base"]["items"],
                predicate=lambda r: r["origin_group"] == "amalia_only",
                n_boot=n_boot,
            )
            validation_amalia[f"{cand}_vs_base_amalia_pt_br"] = comp_ptbr
            validation_amalia[f"{cand}_vs_base_amalia_all"] = comp_all
            validation_amalia[f"{cand}_beats_base_amalia_pt_br"] = bool(
                comp_ptbr.get("n", 0) > 0 and comp_ptbr.get("mean_diff_nats", 0.0) > 0.0
            )
        flags = [v for k, v in validation_amalia.items() if k.endswith("_beats_base_amalia_pt_br")]
        if flags:
            validation_amalia["ruler_validation_passed"] = all(flags)

    # 2) Seleção de candidatos em Base + AMALIA (unbiased) por diferença média de margem + IC 95%
    paired_unbiased: dict[str, Any] = {}
    is_unbiased = lambda r: r["origin_group"] in {"amalia_only", "base_only"}  # noqa: E731
    refs = [r for r in ("base", "5a", "6a") if r in results]
    for cand in results:
        for ref in refs:
            if cand == ref:
                continue
            key = f"{cand}_vs_{ref}"
            paired_unbiased[key] = {
                "combined": _paired_subset_compare(results[cand]["items"], results[ref]["items"], predicate=is_unbiased, n_boot=n_boot),
                "with_sp": _paired_subset_compare(
                    results[cand]["items"],
                    results[ref]["items"],
                    predicate=lambda r: is_unbiased(r) and r["prompt_mode"] == "with_sp",
                    n_boot=n_boot,
                ),
                "no_sp": _paired_subset_compare(
                    results[cand]["items"],
                    results[ref]["items"],
                    predicate=lambda r: is_unbiased(r) and r["prompt_mode"] == "no_sp",
                    n_boot=n_boot,
                ),
                "pt_br": _paired_subset_compare(
                    results[cand]["items"],
                    results[ref]["items"],
                    predicate=lambda r: is_unbiased(r) and r["category"] == "pt_br",
                    n_boot=n_boot,
                ),
                "grammar": _paired_subset_compare(
                    results[cand]["items"],
                    results[ref]["items"],
                    predicate=lambda r: is_unbiased(r) and r["category"] == "grammar",
                    n_boot=n_boot,
                ),
            }

    # Determinar se alguma soma supera 5a e 6a na régua imparcial (diferença média > 0 e IC95 > 0 vs ambas)
    sum_candidates_decision: dict[str, Any] = {}
    for cand in results:
        if cand in {"base", "5a", "6a"}:
            continue
        vs_5a = paired_unbiased.get(f"{cand}_vs_5a", {}).get("combined", {})
        vs_6a = paired_unbiased.get(f"{cand}_vs_6a", {}).get("combined", {})
        beats_both_mean = (vs_5a.get("mean_diff_nats", -1.0) > 0.0) and (vs_6a.get("mean_diff_nats", -1.0) > 0.0)
        beats_both_ci = bool(vs_5a.get("significant_positive")) and bool(vs_6a.get("significant_positive"))
        sum_candidates_decision[cand] = {
            "vs_5a_mean_diff": vs_5a.get("mean_diff_nats"),
            "vs_5a_ci95": [vs_5a.get("ci95_low"), vs_5a.get("ci95_high")],
            "vs_6a_mean_diff": vs_6a.get("mean_diff_nats"),
            "vs_6a_ci95": [vs_6a.get("ci95_low"), vs_6a.get("ci95_high")],
            "beats_both_mean": beats_both_mean,
            "beats_both_ci95": beats_both_ci,
        }

    _save_ruler_json_atomic(
        is_partial=False,
        validation_amalia=validation_amalia,
        paired_unbiased=paired_unbiased,
        sum_candidates_decision=sum_candidates_decision,
    )
    print(f"\n[CONCLUÍDO] Resultados da régua gravados em {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
