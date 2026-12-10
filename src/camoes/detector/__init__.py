"""Detetor determinístico de pt-BR por regras (custo 0€)."""

from camoes.detector.analyzer import (
    DETECTOR_VERSION,
    ConversationDriftResult,
    DetectionResult,
    RuleMatch,
    RuleScope,
    analyze_conversation,
    analyze_text,
    pt_pt_grpo_reward,
    strip_non_prose,
)

__all__ = [
    "DETECTOR_VERSION",
    "ConversationDriftResult",
    "DetectionResult",
    "RuleMatch",
    "RuleScope",
    "analyze_conversation",
    "analyze_text",
    "pt_pt_grpo_reward",
    "strip_non_prose",
]
