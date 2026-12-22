#!/usr/bin/env python3
"""Mineração DPO **Proposta 1b** (Reescrita direta v2 + Verificação A/B nas duas ordens linha a linha).

Hipótese pré-registada antes de minerar (Ciclo 2 — Fase 5 `Muse-Glimmer-1.5-30B`):
- A Proposta 1 original (crítico JSON / cobertura >=40% sobre 5A) fica registada como **refutada**.
- A **Proposta 1b** usa outro mecanismo e outro critério:
  1. O Muse Base gera a conversa multi-turno inteira (2–3 turnos, 50% com `DEFAULT_PT_PT_SYSTEM_PROMPT`,
     50% sem). **Qualquer turno pode gerar par, incluindo o 1.º**; os turnos anteriores já corrigidos
     formam o prefixo limpo do turno seguinte.
  2. Em cada turno, reescrita direta v2 (`effort=low`, `temp=0.10`) → verificação linha a linha
     em **ambas as ordens** (A/B e B/A, `effort=medium`, `temp=0.0`). Só ficam as linhas que vencem
     nas duas ordens; as restantes revertem ao original.
  3. Validação estrita no texto remontado: `validate_critic_minimal_edit` (`rule_scope="core"`,
     sem `extra_hints`), filtro de variedade integral pt-PT, lista de bloqueio (`ombro`, `pisca-alerta`,
     `páprica`, `afundos`, `tranvia`, `autinhos`, palavras com maiúscula no meio), e descarte de
     diffs triviais (só maiúsculas/pontuação ou sinónimos neutros).
  4. Diversidade garantida: máximo **2 pares por conversa** e teto de **15 pares por palavra trocada**.
  5. Critério de aceitação da Proposta 1b: **≥ 90% dos pares com `chosen` certo e integralmente
     em pt-PT numa amostra sorteada de 60 pares** (e inspeção inicial de 30 pares após 100 conversas).
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import random
import re
import sys
import threading
import time
import unicodedata
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from camoes.data.minimal_edit_dpo import (  # noqa: E402
    build_direct_rewrite_critic_messages,
    changed_words,
    check_integral_ptpt_variety,
    is_mostly_english,
    validate_critic_minimal_edit,
)
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT  # noqa: E402
from camoes.eval.stats import is_degenerate_loop, is_truncated_turn  # noqa: E402
from generate_muse_data import MuseVLLMGenerator  # noqa: E402
from muse_utils import MUSE_MODEL_ID  # noqa: E402

# Termos bloqueados quando INTRODUZIDOS no `chosen` (ausentes do `original`)
BLOCKED_NEW_TERMS_RE = re.compile(
    r"\b(?:ombro|ombros|pisca-alerta|piscas-alerta|p[aá]prica|afundos?|tranvia|tranvias|autinhos?)\b",
    re.IGNORECASE | re.UNICODE,
)

# Palavra com maiúscula no meio (ex.: "buleS", "casaS") — exceto siglas/marcas comuns
_INTERNAL_UPPER_RE = re.compile(r"\b[a-zà-ÿ]{2,}[A-ZÀ-Ý][a-zA-ZÀ-ÿ]*\b", re.UNICODE)
_ALLOWED_CAMEL_WORDS: frozenset[str] = frozenset(
    {
        "iphone", "ipad", "ipod", "imac", "ios", "macos", "ipados", "watchos", "tvos",
        "macbook", "airpods", "github", "gitlab", "youtube", "whatsapp", "linkedin",
        "tiktok", "chatgpt", "openai", "deepseek", "pytorch", "tensorflow", "javascript",
        "typescript", "postgresql", "mysql", "mongodb", "powerpoint", "onedrive", "icloud",
        "paypal", "mbway", "e-fatura", "ebook", "ebooks", "wifi", "playstation", "xbox",
        "wordpress", "woocommerce", "shopify", "mastercard", "eurotrip", "interrail",
    }
)

# Pares de sinónimos neutros em pt-PT que NÃO representam erro de língua (descartar se for a única troca)
NEUTRAL_SYNONYM_PAIRS: frozenset[frozenset[str]] = frozenset(
    frozenset((a, b))
    for a, b in [
        ("combine", "junte"),
        ("combina", "junta"),
        ("combinar", "juntar"),
        ("misture", "junte"),
        ("mistura", "junta"),
        ("utilize", "use"),
        ("utiliza", "usa"),
        ("utilizar", "usar"),
        ("comece", "inicie"),
        ("começa", "inicia"),
        ("começar", "iniciar"),
        ("verifique", "confirme"),
        ("verifica", "confirma"),
        ("verificar", "confirmar"),
        ("escolha", "selecione"),
        ("escolhe", "seleciona"),
        ("escolher", "selecionar"),
        ("adicione", "acrescente"),
        ("adiciona", "acrescenta"),
        ("adicionar", "acrescentar"),
        ("adicione", "junte"),
        ("adiciona", "junta"),
        ("garanta", "assegure"),
        ("garante", "assegura"),
        ("garantir", "assegurar"),
        ("mantenha", "conserve"),
        ("observe", "note"),
        ("rápido", "veloz"),
        ("importante", "essencial"),
        ("simples", "fácil"),
        ("ajuda", "auxilia"),
        ("ajudar", "auxiliar"),
        ("oferece", "disponibiliza"),
        ("oferecer", "disponibilizar"),
        ("obter", "conseguir"),
        ("encontrar", "descobrir"),
        ("compreender", "entender"),
        ("compreender", "perceber"),
        ("entender", "perceber"),
    ]
)

_WORD_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÿ0-9]+(?:-[A-Za-zÀ-ÿ0-9]+)*", re.UNICODE)


def _norm_alnum(s: str) -> str:
    return re.sub(r"[^a-zà-ÿ0-9]+", "", s.lower())


def check_proposta1b_edit_quality(original: str, chosen: str) -> tuple[bool, str, list[tuple[str, str]]]:
    """Aplica lista de bloqueio, filtro de maiúsculas internas e descarte de diffs triviais/neutros."""
    if original.strip() == chosen.strip():
        return False, "unchanged", []

    # 1. Descartar diffs que só mudam maiúsculas ou pontuação (mas preservar acentos/AO90 como pára->para!)
    if _norm_alnum(original) == _norm_alnum(chosen):
        return False, "trivial_case_or_punct_only", []

    # 2. Lista de bloqueio de termos errados introduzidos no `chosen`
    orig_low = original.lower()
    for m in BLOCKED_NEW_TERMS_RE.finditer(chosen):
        tok = m.group(0).lower()
        if tok not in orig_low:
            return False, f"blocked_new_term:{tok}", []

    # 3. Palavras com maiúscula no meio introduzidas no `chosen` (ex.: `buleS`)
    orig_camel = {m.group(0) for m in _INTERNAL_UPPER_RE.finditer(original)}
    for m in _INTERNAL_UPPER_RE.finditer(chosen):
        w = m.group(0)
        if w not in orig_camel and w.lower() not in _ALLOWED_CAMEL_WORDS:
            return False, f"internal_uppercase:{w}", []

    # 4. Analisar palavras alteradas: descartar se TODAS forem triviais (case) ou sinónimos neutros
    cw = changed_words(original, chosen)
    if not cw:
        return False, "no_word_diff", []

    non_trivial: list[tuple[str, str]] = []
    for a, b in cw:
        al, bl = a.strip().lower(), b.strip().lower()
        if al == bl:
            # Só mudou capitalização (nota: "pára" != "para" porque mantém acento!)
            continue
        if frozenset((al, bl)) in NEUTRAL_SYNONYM_PAIRS:
            continue
        non_trivial.append((a, b))

    if not non_trivial:
        return False, "neutral_synonym_or_case_only", cw

    return True, "ok", cw


def primary_swap_key(cw: list[tuple[str, str]]) -> str | None:
    """Chave canónica para o teto por palavra trocada (ex.: `geladeira->frigorífico`)."""
    meaningful = []
    for a, b in cw:
        al = unicodedata.normalize("NFC", a.strip().lower())
        bl = unicodedata.normalize("NFC", b.strip().lower())
        if al != bl and (al or bl):
            meaningful.append(f"{al}->{bl}")
    if not meaningful:
        return None
    # Usa a troca mais frequente (ou primeira) no par
    return Counter(meaningful).most_common(1)[0][0]


def verify_hunk_dual_order(
    gen: MuseVLLMGenerator,
    orig_hunk: str,
    edit_hunk: str,
    *,
    verify_effort: str = "medium",
) -> tuple[bool, str, str]:
    """Verificação A/B nas duas ordens (`orig` vs `edit` e `edit` vs `orig`); só passa se vencer em ambas."""

    def _ask(a: str, b: str) -> str:
        prompt = (
            "Vais ver duas versões do mesmo trecho, A e B. Diz qual está em português europeu (de Portugal) "
            "mais correto e natural: vocabulário usado em Portugal, gramática, concordância, regência, "
            "grafia do Acordo de 1990 e sentido certo. "
            "Se uma versão troca uma palavra correta por outra errada ou de outro país, essa versão perde. "
            "Responde só com uma palavra: A, B ou IGUAL.\n\n"
            f"[A]\n{a}\n\n[B]\n{b}"
        )
        res = gen.complete(
            [{"role": "user", "content": prompt}],
            reasoning_effort=verify_effort,
            temperature=0.0,
            max_tokens=2500,
        )
        txt = (res.get("content") or "").strip().upper()
        m = re.search(r"\b(A|B|IGUAL)\b", txt)
        return m.group(1) if m else "X"

    o1 = _ask(orig_hunk, edit_hunk)
    if o1 != "B":
        # Curto-circuito: se já perdeu ou empatou na 1.ª ordem, não gasta a 2.ª chamada!
        return False, o1, "SKIP"
    o2 = _ask(edit_hunk, orig_hunk)
    return (o2 == "A"), o1, o2


def apply_dual_order_line_verification(
    gen: MuseVLLMGenerator,
    original: str,
    rewritten: str,
    *,
    verify_effort: str = "medium",
    deadline: float | None = None,
) -> tuple[str, dict[str, Any]]:
    """Verifica cada bloco de linhas editado nas duas ordens EM PARALELO; reverte ao original os que perderem."""
    a_lines = original.split("\n")
    b_lines = rewritten.split("\n")
    opcodes = list(difflib.SequenceMatcher(None, a_lines, b_lines, autojunk=False).get_opcodes())

    # Identificar hunks elegíveis para verificação paralela
    pending_hunks: list[tuple[int, str, str]] = []
    pre_results: dict[int, tuple[bool, dict[str, Any]]] = {}
    for idx, (tag, i1, i2, j1, j2) in enumerate(opcodes):
        if tag == "equal":
            continue
        orig_seg = a_lines[i1:i2]
        edit_seg = b_lines[j1:j2]
        orig_txt = "\n".join(orig_seg).strip()
        edit_txt = "\n".join(edit_seg).strip()
        if not orig_txt or not edit_txt or orig_txt == edit_txt:
            pre_results[idx] = (False, {"kept": False, "reason": "empty_or_structural_hunk"})
            continue
        ok_q, q_reason, _ = check_proposta1b_edit_quality(orig_txt, edit_txt)
        if not ok_q:
            pre_results[idx] = (False, {"kept": False, "reason": f"precheck_{q_reason}"})
            continue
        pending_hunks.append((idx, orig_txt, edit_txt))

    if pending_hunks:
        def _verify_one(entry: tuple[int, str, str]) -> tuple[int, bool, str, str]:
            h_idx, o_txt, e_txt = entry
            if deadline is not None and time.perf_counter() > deadline:
                return h_idx, False, "TIMEOUT", "SKIP"
            keep, o1, o2 = verify_hunk_dual_order(gen, o_txt, e_txt, verify_effort=verify_effort)
            return h_idx, keep, o1, o2

        if len(pending_hunks) == 1:
            h_idx, keep, o1, o2 = _verify_one(pending_hunks[0])
            pre_results[h_idx] = (keep, {"kept": keep, "o1": o1, "o2": o2})
        else:
            with ThreadPoolExecutor(max_workers=min(6, len(pending_hunks))) as vex:
                for h_idx, keep, o1, o2 in vex.map(_verify_one, pending_hunks):
                    pre_results[h_idx] = (keep, {"kept": keep, "o1": o1, "o2": o2})

    out_lines: list[str] = []
    kept_hunks = 0
    reverted_hunks = 0
    hunk_log: list[dict[str, Any]] = []
    for idx, (tag, i1, i2, j1, j2) in enumerate(opcodes):
        if tag == "equal":
            out_lines.extend(a_lines[i1:i2])
            continue
        keep, info = pre_results[idx]
        if keep:
            out_lines.extend(b_lines[j1:j2])
            kept_hunks += 1
        else:
            out_lines.extend(a_lines[i1:i2])
            reverted_hunks += 1
        hunk_log.append(info)

    final_text = "\n".join(out_lines)
    return final_text, {
        "kept_hunks": kept_hunks,
        "reverted_hunks": reverted_hunks,
        "hunks": hunk_log,
    }


def process_conversation_proposta1b(
    gen: MuseVLLMGenerator,
    item: dict[str, Any],
    *,
    rewrite_effort: str = "low",
    verify_effort: str = "medium",
    max_pairs_per_conv: int = 2,
    conv_timeout_s: float = 240.0,
    force_eval_sys: bool = False,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Gera a conversa multi-turno inteira, corrige e verifica qualquer turno (incl. turno 1)."""
    local_stats: Counter[str] = Counter()
    pairs_out: list[dict[str, Any]] = []
    deadline = time.perf_counter() + conv_timeout_s

    user_turns = list(item["user_turns"])
    g_ctx = str(item.get("grounding_context") or "").strip()
    u0 = f"{user_turns[0]}\n\nContexto de referência:\n{g_ctx}" if g_ctx else user_turns[0]
    eff_turns = [u0] + user_turns[1:]
    full_prompt_txt = f"{g_ctx}\n" + "\n".join(user_turns)

    used_eval_sys = True if force_eval_sys else bool(item.get("use_eval_system_prompt", False))
    sys_prefix = [{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}] if used_eval_sys else []
    history_msgs: list[dict[str, Any]] = []

    for t_idx, u_turn in enumerate(eff_turns):
        if len(pairs_out) >= max_pairs_per_conv:
            break
        if time.perf_counter() > deadline:
            local_stats["conv_timeout_4m"] += 1
            break

        target_prompt = sys_prefix + history_msgs + [{"role": "user", "content": u_turn}]
        gen_res = gen.complete(target_prompt, reasoning_effort="low", temperature=0.30, max_tokens=1536)
        orig = (gen_res.get("content") or "").strip()
        if not orig or len(orig) < 40:
            local_stats["turn_empty_or_short"] += 1
            break
        if gen_res["finish_reason"] == "length" or is_truncated_turn(orig) or is_degenerate_loop(orig):
            local_stats["turn_trunc_or_loop"] += 1
            break
        if is_mostly_english(orig):
            local_stats["turn_english"] += 1
            break
        if time.perf_counter() > deadline:
            local_stats["conv_timeout_4m"] += 1
            break

        # Passo 2: Reescrita direta v2 (effort=low)
        rw_msgs = build_direct_rewrite_critic_messages(eff_turns[: t_idx + 1], orig)
        max_rw_toks = min(4096, max(2200, int(len(orig) * 0.85) + 1200))
        rw_res = gen.complete(rw_msgs, reasoning_effort=rewrite_effort, temperature=0.10, max_tokens=max_rw_toks)
        rw_raw = (rw_res.get("content") or "").strip()

        prefix_asst_text = orig
        if not rw_raw or rw_res["finish_reason"] == "length":
            local_stats["rewrite_empty_or_length"] += 1
        elif rw_raw == orig:
            local_stats["turn_clean_no_edit"] += 1
        elif time.perf_counter() > deadline:
            local_stats["conv_timeout_4m"] += 1
            break
        else:
            # Passo 3: Verificação linha a linha nas duas ordens (A/B e B/A) em paralelo
            verified_text, v_info = apply_dual_order_line_verification(
                gen, orig, rw_raw, verify_effort=verify_effort, deadline=deadline
            )
            if v_info["kept_hunks"] == 0 or verified_text == orig:
                local_stats["verify_all_hunks_reverted"] += 1
            else:
                ok_q, q_reason, cw = check_proposta1b_edit_quality(orig, verified_text)
                if not ok_q:
                    local_stats[f"quality_rej_{q_reason.split(':')[0]}"] += 1
                else:
                    chosen, rep = validate_critic_minimal_edit(
                        orig,
                        verified_text,
                        prompt_text=full_prompt_txt,
                        min_similarity=0.84,
                        max_length_delta=0.10,
                        rule_scope="core",
                    )
                    if rep.accepted and not is_truncated_turn(chosen) and not is_degenerate_loop(chosen):
                        pairs_out.append(
                            {
                                "task_id": f"{item['task_id']}_t{t_idx + 1}",
                                "conv_id": item["task_id"],
                                "domain": item.get("domain", ""),
                                "source": item.get("source", ""),
                                "license": item.get("license", ""),
                                "dpo_mode": "proposta1b_dual_verify",
                                "turn_index": t_idx + 1,
                                "total_conv_turns": len(eff_turns),
                                "used_eval_system_prompt": used_eval_sys,
                                "messages_prompt": target_prompt,
                                "chosen": chosen,
                                "rejected": orig,
                                "reason": f"proposta1b:hunks_{v_info['kept_hunks']}_edits_{len(cw)}",
                                "primary_swap": primary_swap_key(cw),
                                "changed_words": cw,
                                "verify_info": v_info,
                                "minimal_edit_report": rep.to_dict(),
                            }
                        )
                        local_stats["pair_accepted"] += 1
                        prefix_asst_text = chosen
                    else:
                        local_stats[f"val_rej_{rep.reasons[0].split(':')[0] if rep.reasons else 'trunc'}"] += 1

        # Só avança para o turno seguinte se o prefixo resultante passar o filtro de variedade integral pt-PT!
        ok_pref, _ = check_integral_ptpt_variety(prefix_asst_text, prompt_text=full_prompt_txt)
        if not ok_pref:
            local_stats["prefix_stopped_ptbr"] += 1
            break
        history_msgs.append({"role": "user", "content": u_turn})
        history_msgs.append({"role": "assistant", "content": prefix_asst_text})

    return pairs_out, local_stats


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default=os.environ.get("OPENROUTER_API_KEY") or "EMPTY")
    ap.add_argument("--model", default=MUSE_MODEL_ID)
    ap.add_argument("--dpo-prompts", type=Path, default=ROOT / "data/phase5/muse_v02/dpo_prompts.jsonl")
    ap.add_argument("--out-path", type=Path, default=ROOT / "data/phase5/muse_v02/dpo_p1b_mined.jsonl")
    ap.add_argument("--summary-path", type=Path, default=ROOT / "data/phase5/muse_v02/dpo_p1b_summary.json")
    ap.add_argument("--concurrency", type=int, default=160)
    ap.add_argument("--rewrite-effort", choices=["low", "medium"], default="low")
    ap.add_argument("--verify-effort", choices=["low", "medium"], default="medium")
    ap.add_argument("--conv-limit", type=int, default=None, help="Limite de conversas multi-turno a processar.")
    ap.add_argument("--target-pairs", type=int, default=500, help="Alvo de pares minerados (para ao atingir).")
    ap.add_argument("--max-minutes", type=float, default=55.0, help="Teto de tempo GPU em minutos.")
    ap.add_argument("--conv-timeout-s", type=float, default=900.0, help="Limite por conversa em segundos (15 min).")
    ap.add_argument("--tail-cutoff", type=int, default=5, help="Termina logo se sobrarem < N conversas sem novas na fila.")
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--max-pairs-per-conv", type=int, default=2)
    ap.add_argument("--max-per-swap", type=int, default=15, help="Teto de pares por palavra trocada.")
    ap.add_argument("--force-eval-sys-prompt", action="store_true", help="Força DEFAULT_PT_PT_SYSTEM_PROMPT em 100% das conversas (95,2% limpas na auditoria QA).")
    ap.add_argument("--extra-done-convs", type=Path, default=None, help="Ficheiro done_convs.txt adicional a saltar (evita repetir conversas já mineradas).")
    args = ap.parse_args()

    from camoes.detector.ptpt_purity import get_ptpt_dictionary

    d_obj = get_ptpt_dictionary(auto_download=True)
    print(f"[INFO] Proposta 1b (DirectRewrite + DualOrderVerify) | hunspell={d_obj is not None}", flush=True)

    all_prompts = _load_jsonl(args.dpo_prompts)
    # Usar APENAS conversas multi-turno (`len(user_turns) >= 2`)
    mt_prompts = [
        r for r in all_prompts
        if r.get("kind") == "mine_minimal_edit" and len(r.get("user_turns") or []) >= 2
    ]
    if args.conv_limit is not None:
        mt_prompts = mt_prompts[: args.conv_limit]

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_jsonl(args.out_path)
    done_convs = {str(r.get("conv_id") or r["task_id"].rsplit("_t", 1)[0]) for r in existing}
    done_log = args.out_path.with_suffix(".done_convs.txt")
    if done_log.exists():
        done_convs.update(line.strip() for line in done_log.read_text(encoding="utf-8").splitlines() if line.strip())
    if args.extra_done_convs is not None and args.extra_done_convs.exists():
        done_convs.update(line.strip() for line in args.extra_done_convs.read_text(encoding="utf-8").splitlines() if line.strip())

    swap_counts: Counter[str] = Counter()
    for r in existing:
        sk = r.get("primary_swap")
        if sk:
            swap_counts[str(sk)] += 1

    pending = [it for it in mt_prompts if str(it["task_id"]) not in done_convs]
    # Baralhar ordem das conversas pendentes para uma paragem antecipada não excluir nenhuma fonte!
    random.Random(args.seed).shuffle(pending)

    print(
        f"=== [Proposta 1b] mt_prompts={len(mt_prompts)}, convs_já_vistas={len(done_convs)}, "
        f"pendentes={len(pending)}, pares_já_guardados={len(existing)}, target={args.target_pairs}, "
        f"max_min={args.max_minutes}, c={args.concurrency}, tail_cutoff={args.tail_cutoff} ===",
        flush=True,
    )

    gen = MuseVLLMGenerator(base_url=args.base_url, model=args.model, api_key=args.api_key, timeout=180.0, max_retries=2)
    t0 = time.perf_counter()
    agg_stats: Counter[str] = Counter()
    total_saved = len(existing)
    kept_new = 0
    convs_processed = 0
    stopped_reason = "completed_pool"

    # Sliding-window executor: mantém exatamente `concurrency` conversas ativas em contínuo (0 caudas entre lotes!)
    ex = ThreadPoolExecutor(max_workers=max(1, args.concurrency))
    in_flight: dict[Any, dict[str, Any]] = {}
    p_iter = iter(pending)
    queue_exhausted = False

    def _refill() -> None:
        nonlocal queue_exhausted
        while not queue_exhausted and len(in_flight) < args.concurrency:
            try:
                it = next(p_iter)
            except StopIteration:
                queue_exhausted = True
                break
            fut = ex.submit(
                process_conversation_proposta1b,
                gen,
                it,
                rewrite_effort=args.rewrite_effort,
                verify_effort=args.verify_effort,
                max_pairs_per_conv=args.max_pairs_per_conv,
                conv_timeout_s=args.conv_timeout_s,
                force_eval_sys=args.force_eval_sys_prompt,
            )
            in_flight[fut] = it

    try:
        with args.out_path.open("a", encoding="utf-8") as fh, done_log.open("a", encoding="utf-8") as dfh:
            _refill()
            while in_flight:
                elapsed_min = (time.perf_counter() - t0) / 60.0
                if total_saved >= args.target_pairs:
                    stopped_reason = f"target_pairs_reached:{total_saved}"
                    break
                if elapsed_min >= args.max_minutes:
                    stopped_reason = f"max_minutes_reached:{elapsed_min:.1f}m"
                    break
                if queue_exhausted and len(in_flight) < args.tail_cutoff:
                    stopped_reason = f"tail_cutoff_remaining:{len(in_flight)}"
                    break

                done_set, _ = wait(in_flight.keys(), timeout=15.0, return_when=FIRST_COMPLETED)
                for fut in done_set:
                    it = in_flight.pop(fut)
                    try:
                        pairs, st = fut.result()
                    except Exception as exc:
                        pairs, st = [], Counter({f"err:{type(exc).__name__}": 1})
                    convs_processed += 1
                    agg_stats.update(st)
                    # Só marca como concluída em done_convs se NÃO abortou por timeout sem gerar pares
                    if pairs or st.get("conv_timeout_4m", 0) == 0:
                        dfh.write(str(it["task_id"]) + "\n")
                        dfh.flush()
                    for rec in pairs:
                        if total_saved >= args.target_pairs:
                            agg_stats["dropped_after_target"] += 1
                            continue
                        sk = rec.get("primary_swap")
                        if sk and swap_counts[str(sk)] >= args.max_per_swap:
                            agg_stats["dropped_swap_cap"] += 1
                            continue
                        if sk:
                            swap_counts[str(sk)] += 1
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        total_saved += 1
                        kept_new += 1

                    if convs_processed % 25 == 0 or total_saved >= args.target_pairs:
                        el = max(0.01, time.perf_counter() - t0)
                        print(
                            f"  [P1b] convs={convs_processed}/{len(pending)} (in_flight={len(in_flight)}, "
                            f"{convs_processed/el:.2f} conv/s, saved={total_saved}/{args.target_pairs}, "
                            f"{el/60:.1f}m) top={agg_stats.most_common(5)}",
                            flush=True,
                        )
                if total_saved < args.target_pairs and ((time.perf_counter() - t0) / 60.0) < args.max_minutes:
                    _refill()
    finally:
        # Não bloquear à espera de eventuais stragglers descartados pelo tail_cutoff / max_minutes!
        ex.shutdown(wait=False, cancel_futures=True)

    summary = {
        "mode": "proposta1b_dual_verify",
        "model": args.model,
        "rewrite_effort": args.rewrite_effort,
        "verify_effort": args.verify_effort,
        "concurrency": args.concurrency,
        "mt_prompts_considered": len(mt_prompts),
        "convs_processed_this_run": convs_processed,
        "kept_new": kept_new,
        "total_saved_pairs": total_saved,
        "target_pairs": args.target_pairs,
        "stopped_reason": stopped_reason,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "top_swaps": swap_counts.most_common(20),
        "stats": dict(agg_stats),
    }
    args.summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[CONCLUÍDO Proposta 1b]:", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    # os._exit(0) se houver threads straggler pendentes de HTTP para libertar o processo de imediato
    if in_flight:
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
