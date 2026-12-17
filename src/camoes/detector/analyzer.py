"""Analisador determinístico de pt-BR (texto simples, multi-turno e recompensa GRPO)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from camoes.detector.rules import CORE_RULES, FULL_EVAL_RULES, HELD_OUT_RULES, NON_GERUND_WORDS

# 0.2.1 (2026-12-12): `synt_ter_existencial` deixou de disparar em posse pt-PT depois de vírgula
# ("O Porto, por exemplo, tem muitos turistas") e em "tem como objetivo/missão" (falsos positivos
# detetados na auditoria de fontes da Fase 4). Todas as outras regras ficam iguais à 0.2.0; ao
# comparar placares, registar sempre a versão do detetor.
DETECTOR_VERSION = "0.2.1"
RuleScope = Literal["core", "held_out", "all"]

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_WORD_RE = re.compile(r"\b[a-záàâãéêíóôõúç]{2,}\b", re.IGNORECASE | re.UNICODE)


@dataclass(frozen=True)
class RuleMatch:
    rule_id: str
    category: str
    matched_text: str
    suggestion_pt_pt: str
    weight: float
    start: int
    end: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DetectionResult:
    is_pt_br: bool
    pt_br_score: float
    pt_pt_reward: float
    weighted_hits: float
    hit_count: int
    word_count: int
    density_per_100_words: float
    category_counts: dict[str, int] = field(default_factory=dict)
    matches: list[RuleMatch] = field(default_factory=list)
    detector_version: str = DETECTOR_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_pt_br": self.is_pt_br,
            "pt_br_score": round(self.pt_br_score, 4),
            "pt_pt_reward": round(self.pt_pt_reward, 4),
            "weighted_hits": round(self.weighted_hits, 4),
            "hit_count": self.hit_count,
            "word_count": self.word_count,
            "density_per_100_words": round(self.density_per_100_words, 4),
            "category_counts": dict(self.category_counts),
            "matches": [m.to_dict() for m in self.matches],
            "detector_version": self.detector_version,
        }


@dataclass
class ConversationDriftResult:
    turn_results: list[DetectionResult]
    mean_pt_br_score: float
    max_pt_br_score: float
    drift_delta: float  # (média turnos finais) - (turno 1)
    first_drift_turn: int | None  # 1-indexed, primeiro turno com is_pt_br=True
    any_pt_br: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_turns": len(self.turn_results),
            "mean_pt_br_score": round(self.mean_pt_br_score, 4),
            "max_pt_br_score": round(self.max_pt_br_score, 4),
            "drift_delta": round(self.drift_delta, 4),
            "first_drift_turn": self.first_drift_turn,
            "any_pt_br": self.any_pt_br,
            "per_turn_scores": [round(r.pt_br_score, 4) for r in self.turn_results],
            "per_turn_hits": [r.hit_count for r in self.turn_results],
            "turns": [r.to_dict() for r in self.turn_results],
        }


def strip_non_prose(text: str, *, strip_thinking: bool = True) -> str:
    """Remove blocos de código, inline code, URLs e (opcionalmente) blocos <think>."""
    cleaned = text
    if strip_thinking:
        cleaned = _THINK_BLOCK_RE.sub(" ", cleaned)
    cleaned = _FENCED_CODE_RE.sub(" ", cleaned)
    cleaned = _INLINE_CODE_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    return cleaned


def _select_rules(rule_scope: RuleScope):
    if rule_scope == "core":
        return CORE_RULES
    if rule_scope == "held_out":
        return HELD_OUT_RULES
    if rule_scope == "all":
        return FULL_EVAL_RULES
    raise ValueError(f"rule_scope inválido: {rule_scope!r} (esperado: 'core', 'held_out' ou 'all')")


def analyze_text(
    text: str,
    *,
    strip_thinking: bool = True,
    threshold: float = 0.15,
    rule_scope: RuleScope = "core",
) -> DetectionResult:
    """Analisa um texto e devolve pontuação determinística de pt-BR.

    A pontuação `pt_br_score` está em [0.0, 1.0]:
    - 0.0 significa nenhuma marca pt-BR detetada (pt-PT limpo).
    - Sobe suavemente com o número ponderado de marcas e respetiva densidade por 100 palavras.
    - `pt_pt_reward = 1.0 - pt_br_score`, diretamente utilizável como recompensa em GRPO.
    - `rule_scope="core"` (por omissão) exclui `HELD_OUT_RULES`, garantindo que filtros de
      treino/DPO e recompensas GRPO nunca otimizam contra o conjunto held-out anti-Goodhart.
    """
    prose = strip_non_prose(text, strip_thinking=strip_thinking)
    words = _WORD_RE.findall(prose)
    word_count = len(words)

    matches: list[RuleMatch] = []
    seen_spans: set[tuple[int, int]] = set()

    for rule in _select_rules(rule_scope):
        for m in rule.pattern.finditer(prose):
            # Filtrar falsos positivos de gerúndio (substantivos/adjetivos em -ando/-endo/-indo/-ondo)
            if rule.category == "gerundio_progressivo" and m.lastindex:
                gerund_word = m.group(m.lastindex).lower()
                if gerund_word in NON_GERUND_WORDS:
                    continue

            span = (m.start(), m.end())
            if span in seen_spans:
                continue
            seen_spans.add(span)

            matches.append(
                RuleMatch(
                    rule_id=rule.rule_id,
                    category=rule.category,
                    matched_text=m.group(0).strip(),
                    suggestion_pt_pt=rule.suggestion_pt_pt,
                    weight=rule.weight,
                    start=m.start(),
                    end=m.end(),
                )
            )

    matches.sort(key=lambda item: item.start)
    weighted_hits = sum(m.weight for m in matches)
    category_counts = dict(Counter(m.category for m in matches))
    density = (weighted_hits / max(word_count, 1)) * 100.0 if word_count > 0 else 0.0

    # Curva suave e interpretável em [0, 1]:
    # Combina sinal absoluto (weighted_hits) e densidade para que 1 ocorrência clara
    # num texto curto ou médio seja sempre visível, sem saturar cedo demais em textos longos.
    if weighted_hits <= 0.0:
        pt_br_score = 0.0
    else:
        effective_signal = 0.55 * weighted_hits + 0.45 * (density / 2.0)
        pt_br_score = 1.0 - math.exp(-0.5 * effective_signal)

    pt_br_score = max(0.0, min(1.0, pt_br_score))
    is_pt_br = pt_br_score >= threshold and weighted_hits >= 0.7

    return DetectionResult(
        is_pt_br=is_pt_br,
        pt_br_score=pt_br_score,
        pt_pt_reward=1.0 - pt_br_score,
        weighted_hits=weighted_hits,
        hit_count=len(matches),
        word_count=word_count,
        density_per_100_words=density,
        category_counts=category_counts,
        matches=matches,
    )


def analyze_conversation(
    assistant_turns: list[str],
    *,
    strip_thinking: bool = True,
    threshold: float = 0.15,
    rule_scope: RuleScope = "core",
) -> ConversationDriftResult:
    """Analisa uma sequência de respostas do assistente para medir drift para pt-BR."""
    if not assistant_turns:
        return ConversationDriftResult(
            turn_results=[],
            mean_pt_br_score=0.0,
            max_pt_br_score=0.0,
            drift_delta=0.0,
            first_drift_turn=None,
            any_pt_br=False,
        )

    results = [
        analyze_text(turn, strip_thinking=strip_thinking, threshold=threshold, rule_scope=rule_scope)
        for turn in assistant_turns
    ]
    scores = [r.pt_br_score for r in results]
    mean_score = sum(scores) / len(scores)
    max_score = max(scores)

    if len(scores) >= 2:
        later_scores = scores[2:] if len(scores) >= 3 else scores[1:]
        drift_delta = (sum(later_scores) / len(later_scores)) - scores[0]
    else:
        drift_delta = 0.0

    first_drift_turn = next((idx + 1 for idx, r in enumerate(results) if r.is_pt_br), None)

    return ConversationDriftResult(
        turn_results=results,
        mean_pt_br_score=mean_score,
        max_pt_br_score=max_score,
        drift_delta=drift_delta,
        first_drift_turn=first_drift_turn,
        any_pt_br=first_drift_turn is not None,
    )


def pt_pt_grpo_reward(completions: list[str], **_: Any) -> list[float]:
    """Função de recompensa verificável compatível com TRL `GRPOTrainer`.

    Devolve uma recompensa em [0.0, 1.0] por resposta:
    - 1.0 = resposta sem marcas pt-BR detetadas.
    - 0.0 = forte drift para pt-BR.
    """
    return [analyze_text(text).pt_pt_reward for text in completions]
