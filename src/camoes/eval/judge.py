"""Módulo opcional de LLM-as-a-Judge para avaliação de fidelidade pt-PT.

Suporta avaliação com um ou dois juízes distintos (exigência do controlo final da Fase 2).
Na Fase 0 pode ser omitido para avaliação 100% determinística a 0€.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from camoes.clients import LLMClient
from camoes.eval.prompts import PT_PT_JUDGE_SYSTEM_PROMPT, PT_PT_JUDGE_USER_TEMPLATE

_JSON_OBJ_RE = re.compile(r"\{[\s\S]*\}")


@dataclass
class JudgeVerdict:
    judge_model: str
    score: float | None
    variety: str
    reason: str
    raw_response: str
    parse_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "judge_model": self.judge_model,
            "score": self.score,
            "variety": self.variety,
            "reason": self.reason,
            "parse_error": self.parse_error,
        }


def judge_pt_pt_conversation(
    judge_client: LLMClient,
    user_turns: list[str],
    assistant_turns: list[str],
) -> JudgeVerdict:
    """Usa um modelo juiz para classificar a fidelidade pt-PT de uma conversa."""
    def _build_transcript(max_turn_chars: int | None = None) -> str:
        lines: list[str] = []
        for idx, (u, a) in enumerate(zip(user_turns, assistant_turns), start=1):
            u_txt = u if max_turn_chars is None or len(u) <= max_turn_chars else (u[:max_turn_chars] + " […]")
            a_txt = a if max_turn_chars is None or len(a) <= max_turn_chars else (a[:max_turn_chars] + " […]")
            lines.append(f"[Turno {idx} — Utilizador]\n{u_txt}")
            lines.append(f"[Turno {idx} — Assistente]\n{a_txt}")
        return "\n\n".join(lines)

    transcript = _build_transcript()
    try:
        resp = judge_client.chat(
            messages=[
                {"role": "system", "content": PT_PT_JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": PT_PT_JUDGE_USER_TEMPLATE.format(transcript=transcript)},
            ],
            temperature=0.0,
            max_tokens=300,
        )
    except RuntimeError as exc:
        if "context size" not in str(exc).lower() and "4096" not in str(exc):
            raise
        # Conversas multi-turno longas (@1024) podem exceder 4096 tokens em juízes locais: aparar proporcionalmente
        per_turn = max(600, 6500 // max(1, len(assistant_turns)))
        transcript = _build_transcript(max_turn_chars=per_turn)
        resp = judge_client.chat(
            messages=[
                {"role": "system", "content": PT_PT_JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": PT_PT_JUDGE_USER_TEMPLATE.format(transcript=transcript)},
            ],
            temperature=0.0,
            max_tokens=300,
        )

    raw = resp.content.strip()
    match = _JSON_OBJ_RE.search(raw)
    if not match:
        return JudgeVerdict(
            judge_model=judge_client.config.model,
            score=None,
            variety="erro",
            reason="",
            raw_response=raw,
            parse_error="JSON não encontrado na resposta do juiz",
        )

    try:
        parsed = json.loads(match.group(0))
        score_val = float(parsed["score"])
        score_val = max(0.0, min(100.0, score_val))
        return JudgeVerdict(
            judge_model=judge_client.config.model,
            score=score_val,
            variety=str(parsed.get("variety", "desconhecido")),
            reason=str(parsed.get("reason", "")),
            raw_response=raw,
        )
    except Exception as exc:  # noqa: BLE001
        return JudgeVerdict(
            judge_model=judge_client.config.model,
            score=None,
            variety="erro",
            reason="",
            raw_response=raw,
            parse_error=str(exc),
        )
