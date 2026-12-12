"""Métricas de qualidade de geração (loops, truncagem) e estatística inferencial do Placar."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

_VALID_ENDINGS = frozenset('.!?)"»:*…`]}')
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def is_truncated_turn(text: str) -> bool:
    """Heurística determinística para detetar turnos cortados a meio da frase."""
    stripped = text.rstrip()
    if not stripped:
        return False
    return stripped[-1] not in _VALID_ENDINGS


def repeated_ngram_ratio(text: str, n: int = 8, min_words: int = 40) -> float:
    """Fração de n-grams repetidos numa resposta (deteta loops degenerados longos)."""
    words = text.split()
    if len(words) < min_words or len(words) < n:
        return 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(v - 1 for v in counts.values() if v > 1)
    return repeated / len(ngrams)


def max_trigram_count(text: str, min_words: int = 18) -> int:
    """Número máximo de repetições do mesmo trigrama num turno."""
    words = _WORD_RE.findall(text.lower())
    if len(words) < min_words:
        return 0
    counts: Counter[tuple[str, str, str]] = Counter(
        (words[i], words[i + 1], words[i + 2]) for i in range(len(words) - 2)
    )
    return max(counts.values()) if counts else 0


def is_degenerate_loop(
    text: str,
    *,
    ngram_n: int = 8,
    ngram_threshold: float = 0.15,
    trigram_threshold: int = 8,
    trigram_min_words: int = 60,
    trigram_min_density: float = 0.04,
    trigram_hard_threshold: int = 12,
) -> bool:
    """True se a resposta entrar em loop repetitivo degenerado.

    Evita falsos positivos em respostas saudáveis (ex.: enumerações curtas como "o pão de..."
    6x em 49 palavras ou sintagma temático repetido 6x num texto de 500 palavras) exigindo
    comprimento e densidade mínimos no fallback de trigramas, ou repetição extrema (>= 12x).
    """
    if repeated_ngram_ratio(text, n=ngram_n) >= ngram_threshold:
        return True
    words = _WORD_RE.findall(text.lower())
    if len(words) >= 18:
        max_tg = max_trigram_count(text)
        if max_tg >= trigram_hard_threshold:
            return True
        if (
            len(words) >= trigram_min_words
            and max_tg >= trigram_threshold
            and (max_tg / len(words)) >= trigram_min_density
        ):
            return True
    return False


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Intervalo de confiança de Wilson a 95% para uma proporção (em percentagem 0–100)."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    low = max(0.0, (center - half) * 100.0)
    high = min(100.0, (center + half) * 100.0)
    return (round(low, 2), round(high, 2))


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Teste exato bilateral de McNemar sobre pares discordantes (b = só A acerta, c = só B acerta)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Soma exata da cauda binomial com p = 0.5
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, round(2.0 * tail, 6))


def _index_binary_traces(traces: list[dict[str, Any]]) -> dict[str, bool]:
    """Indexa traces binários por chave única (desambiguando `category` e IDs duplicados)."""
    out: dict[str, bool] = {}
    seen: Counter[str] = Counter()
    for row in traces:
        if "correct" not in row and "passed" not in row:
            continue
        raw_id = str(row.get("id"))
        cat = row.get("category")
        base_key = f"{cat}:{raw_id}" if cat is not None else raw_id
        occ = seen[base_key]
        seen[base_key] += 1
        key = base_key if occ == 0 else f"{base_key}#{occ}"
        out[key] = bool(row["correct"]) if "correct" in row else bool(row["passed"])
    return out


def compare_binary_traces(
    traces_a: list[dict[str, Any]],
    traces_b: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Compara dois conjuntos de traces binários (`correct` ou `passed`) pelo mesmo item."""
    map_a = _index_binary_traces(traces_a)
    map_b = _index_binary_traces(traces_b)

    common = sorted(set(map_a) & set(map_b))
    if not common:
        return None

    both_ok = sum(1 for k in common if map_a[k] and map_b[k])
    only_a = sum(1 for k in common if map_a[k] and not map_b[k])
    only_b = sum(1 for k in common if not map_a[k] and map_b[k])
    both_fail = sum(1 for k in common if not map_a[k] and not map_b[k])
    n = len(common)
    acc_a = (both_ok + only_a) / n * 100.0
    acc_b = (both_ok + only_b) / n * 100.0
    return {
        "n_paired": n,
        "acc_a_pct": round(acc_a, 2),
        "acc_b_pct": round(acc_b, 2),
        "delta_b_minus_a_pp": round(acc_b - acc_a, 2),
        "ci95_a": wilson_ci_95(both_ok + only_a, n),
        "ci95_b": wilson_ci_95(both_ok + only_b, n),
        "only_a": only_a,
        "only_b": only_b,
        "mcnemar_p": mcnemar_exact_pvalue(only_a, only_b),
    }


def evaluate_dpo_health(
    log_history: list[dict[str, Any]],
    *,
    min_chosen_reward: float = -0.05,
    max_margin: float = 2.2,
) -> dict[str, Any]:
    """Avalia sinais de DPO likelihood displacement / over-optimization no log_history."""
    reward_entries = [
        entry
        for entry in log_history
        if isinstance(entry, dict)
        and ("rewards/chosen" in entry or "rewards/margins" in entry)
    ]
    if not reward_entries:
        return {
            "status": "unknown",
            "alerts": ["Sem métricas rewards/chosen ou rewards/margins no log_history."],
            "final_step": None,
            "final_rewards_chosen": None,
            "final_rewards_rejected": None,
            "final_rewards_margins": None,
            "min_rewards_chosen": None,
            "max_rewards_margins": None,
            "first_negative_chosen_step": None,
            "thresholds": {
                "min_chosen_reward": min_chosen_reward,
                "max_margin": max_margin,
            },
        }

    last = reward_entries[-1]
    chosen_vals = [float(e["rewards/chosen"]) for e in reward_entries if "rewards/chosen" in e]
    margin_vals = [float(e["rewards/margins"]) for e in reward_entries if "rewards/margins" in e]

    final_chosen = float(last["rewards/chosen"]) if "rewards/chosen" in last else None
    final_rejected = float(last["rewards/rejected"]) if "rewards/rejected" in last else None
    final_margin = float(last["rewards/margins"]) if "rewards/margins" in last else None
    min_chosen = min(chosen_vals) if chosen_vals else None
    max_observed_margin = max(margin_vals) if margin_vals else None
    first_neg_step = next(
        (
            int(e.get("step", 0))
            for e in reward_entries
            if "rewards/chosen" in e and float(e["rewards/chosen"]) < 0.0
        ),
        None,
    )

    alerts: list[str] = []
    if final_chosen is not None and final_chosen < min_chosen_reward:
        alerts.append(
            f"ALERTA DPO LIKELIHOOD DISPLACEMENT: final_rewards_chosen={final_chosen:.4f} < {min_chosen_reward:.2f}"
        )
    if final_margin is not None and final_margin > max_margin:
        alerts.append(
            f"ALERTA DPO OVER-OPTIMIZATION: final_rewards_margins={final_margin:.4f} > {max_margin:.2f}"
        )

    return {
        "status": "warning" if alerts else "healthy",
        "alerts": alerts,
        "final_step": int(last.get("step", 0)) if last.get("step") is not None else None,
        "final_rewards_chosen": round(final_chosen, 4) if final_chosen is not None else None,
        "final_rewards_rejected": round(final_rejected, 4) if final_rejected is not None else None,
        "final_rewards_margins": round(final_margin, 4) if final_margin is not None else None,
        "min_rewards_chosen": round(min_chosen, 4) if min_chosen is not None else None,
        "max_rewards_margins": round(max_observed_margin, 4) if max_observed_margin is not None else None,
        "first_negative_chosen_step": first_neg_step,
        "thresholds": {
            "min_chosen_reward": min_chosen_reward,
            "max_margin": max_margin,
        },
    }
