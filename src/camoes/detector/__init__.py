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
from camoes.detector.ao90 import (
    AO90_DETECTOR_VERSION,
    PRE_AO90_RULES,
    ConversationPreAO90Result,
    PreAO90Match,
    PreAO90Result,
    PreAO90Rule,
    analyze_conversation_pre_ao90,
    analyze_pre_ao90,
)
from camoes.detector.ptpt_purity import (
    PURITY_GATE_VERSION,
    PurityReport,
    check_ptpt_purity,
)

__all__ = [
    "AO90_DETECTOR_VERSION",
    "DETECTOR_VERSION",
    "PRE_AO90_RULES",
    "PURITY_GATE_VERSION",
    "ConversationDriftResult",
    "ConversationPreAO90Result",
    "DetectionResult",
    "PreAO90Match",
    "PreAO90Result",
    "PreAO90Rule",
    "PurityReport",
    "RuleMatch",
    "RuleScope",
    "analyze_conversation",
    "analyze_conversation_pre_ao90",
    "analyze_pre_ao90",
    "analyze_text",
    "check_ptpt_purity",
    "pt_pt_grpo_reward",
    "strip_non_prose",
]
