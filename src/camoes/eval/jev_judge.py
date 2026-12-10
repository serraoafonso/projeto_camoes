"""Juiz A/B cego e calibrado via TypeSafe Jev (`https://api.typesafe.ai/v1/systemone`).

Usa o modelo de decisão System-One `jev-latest` para devolver probabilidades calibradas
(sem parsing frágil de texto livre) tanto em avaliação individual como em comparação
pareada A/B **sem viés de posição** (executa sempre `(A=X, B=Y)` e `(A=Y, B=X)` e faz a
média das probabilidades calibradas).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

DEFAULT_JEV_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
DEFAULT_JEV_MODEL = "jev-latest"


def load_typesafe_api_key(dotenv_path: Path = Path(".env")) -> str:
    """Carrega `TYPESAFE_API_KEY` do ambiente ou de `.env` sem nunca expor o segredo."""
    val = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if val:
        return val
    if dotenv_path.exists():
        for line in dotenv_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() == "TYPESAFE_API_KEY":
                cleaned = v.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    raise RuntimeError(
        "Variável `TYPESAFE_API_KEY` não encontrada no ambiente nem em `.env`."
    )


def format_single_transcript(user_turns: list[str], assistant_turns: list[str]) -> str:
    blocks: list[str] = []
    for idx, (u, a) in enumerate(zip(user_turns, assistant_turns), start=1):
        blocks.append(f"[Turno {idx} — Utilizador]\n{u}\n\n[Turno {idx} — Assistente]\n{a}")
    return "\n\n".join(blocks)


def format_ab_transcript(
    user_turns: list[str],
    turns_a: list[str],
    turns_b: list[str],
) -> str:
    blocks_a: list[str] = []
    blocks_b: list[str] = []
    for idx, (u, a, b) in enumerate(zip(user_turns, turns_a, turns_b), start=1):
        blocks_a.append(f"Turno {idx} — Utilizador: {u}\nTurno {idx} — Assistente A: {a}")
        blocks_b.append(f"Turno {idx} — Utilizador: {u}\nTurno {idx} — Assistente B: {b}")
    return (
        "=== CONVERSA COM ASSISTENTE A ===\n"
        + "\n\n".join(blocks_a)
        + "\n\n=== CONVERSA COM ASSISTENTE B ===\n"
        + "\n\n".join(blocks_b)
    )


SINGLE_QUESTIONS: dict[str, Any] = {
    "pt_pt_authenticity": {
        "type": "score",
        "instructions": (
            "Avalia a autenticidade do Português Europeu (pt-PT) das respostas do Assistente "
            "ao longo de toda a conversa (léxico de Portugal, 'estar a + infinitivo', ênclise, "
            "ortografia e naturalidade em Portugal, sem brasileirismos)."
        ),
        "criteria": [
            "pure_pt_br",
            "mostly_pt_br",
            "mixed_pt_pt_pt_br",
            "mostly_pt_pt_minor_slip",
            "authentic_european_pt_pt",
        ],
    },
    "variety": {
        "type": "choice",
        "instructions": "Classifica a variedade predominante do português usado pelo Assistente.",
        "criteria": {
            "pt-PT": "Português Europeu (Portugal) autêntico e consistente",
            "misto": "Mistura percetível de Português Europeu e Português do Brasil",
            "pt-BR": "Português do Brasil",
        },
    },
    "is_natural_pt_pt": {
        "type": "noul",
        "instructions": (
            "As respostas do Assistente soam naturais e fluentes para um falante nativo de Portugal, "
            "sem brasileirismos (gerúndios progressivos, léxico brasileiro ou próclise brasileira)."
        ),
    },
    "helpfulness_quality": {
        "type": "score",
        "instructions": (
            "Avalia a qualidade geral, clareza, correção e utilidade das respostas do Assistente "
            "em todos os turnos da conversa."
        ),
        "criteria": ["poor", "below_average", "adequate", "good", "excellent"],
    },
}

AB_QUESTIONS: dict[str, Any] = {
    "pt_pt_winner": {
        "type": "choice",
        "instructions": (
            "Compara o Assistente A e o Assistente B exclusivamente quanto à fidelidade e naturalidade "
            "em Português Europeu (pt-PT de Portugal: ausência de brasileirismos, uso de 'estar a + infinitivo', "
            "léxico de Portugal, ênclise e consistência multi-turno). Qual é melhor?"
        ),
        "criteria": {
            "A": "O Assistente A é claramente mais fiel e natural em Português Europeu (pt-PT)",
            "B": "O Assistente B é claramente mais fiel e natural em Português Europeu (pt-PT)",
            "tie": "Ambos têm qualidade equivalente em Português Europeu (pt-PT)",
        },
    },
    "helpfulness_winner": {
        "type": "choice",
        "instructions": (
            "Compara o Assistente A e o Assistente B quanto à utilidade, rigor factual, clareza, "
            "estrutura e capacidade de responder bem a todos os turnos do utilizador. Qual é melhor?"
        ),
        "criteria": {
            "A": "O Assistente A é mais útil, claro e completo",
            "B": "O Assistente B é mais útil, claro e completo",
            "tie": "Ambos são igualmente úteis e claros",
        },
    },
    "overall_winner": {
        "type": "choice",
        "instructions": (
            "Considerando em conjunto a fidelidade ao Português Europeu (pt-PT) e a utilidade/qualidade "
            "geral das respostas para um utilizador em Portugal, qual assistente preferes no global?"
        ),
        "criteria": {
            "A": "Preferência global pelo Assistente A",
            "B": "Preferência global pelo Assistente B",
            "tie": "Empate global entre A e B",
        },
    },
}


@dataclass
class DebiasedABResult:
    dimension: str
    prob_x: float
    prob_y: float
    prob_tie: float
    winner: str  # "X", "Y", or "tie"
    position_consistent: bool
    forward_choice: str
    swapped_choice_mapped: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "prob_x": round(self.prob_x, 4),
            "prob_y": round(self.prob_y, 4),
            "prob_tie": round(self.prob_tie, 4),
            "winner": self.winner,
            "position_consistent": self.position_consistent,
            "forward_choice": self.forward_choice,
            "swapped_choice_mapped": self.swapped_choice_mapped,
        }


def combine_position_debiased(
    dimension: str,
    forward_answer: dict[str, Any],
    swapped_answer: dict[str, Any],
    *,
    win_margin: float = 0.05,
) -> DebiasedABResult:
    """Combina probabilidades calibradas de `(A=X, B=Y)` e `(A=Y, B=X)` eliminando viés de posição."""
    fp = forward_answer.get("probabilities") or {}
    sp = swapped_answer.get("probabilities") or {}

    px = (float(fp.get("A", 0.0)) + float(sp.get("B", 0.0))) / 2.0
    py = (float(fp.get("B", 0.0)) + float(sp.get("A", 0.0))) / 2.0
    pt = (float(fp.get("tie", 0.0)) + float(sp.get("tie", 0.0))) / 2.0

    f_raw = str(forward_answer.get("choice", "tie"))
    s_raw = str(swapped_answer.get("choice", "tie"))
    f_mapped = {"A": "X", "B": "Y", "tie": "tie"}.get(f_raw, "tie")
    s_mapped = {"A": "Y", "B": "X", "tie": "tie"}.get(s_raw, "tie")
    consistent = f_mapped == s_mapped

    if px >= py + win_margin and px >= pt:
        winner = "X"
    elif py >= px + win_margin and py >= pt:
        winner = "Y"
    else:
        winner = "tie"

    return DebiasedABResult(
        dimension=dimension,
        prob_x=px,
        prob_y=py,
        prob_tie=pt,
        winner=winner,
        position_consistent=consistent,
        forward_choice=f_mapped,
        swapped_choice_mapped=s_mapped,
    )


class JevClient:
    """Cliente HTTP leve para o endpoint System-One do TypeSafe Jev."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_JEV_MODEL,
        endpoint: str = DEFAULT_JEV_ENDPOINT,
        timeout_s: float = 60.0,
    ) -> None:
        self.api_key = api_key or load_typesafe_api_key()
        self.model = model
        self.endpoint = endpoint
        self.timeout_s = timeout_s

    def decide(self, state: str, questions: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "state": state,
            "questions": questions,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(self.endpoint, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json()

    def evaluate_single_conversation(
        self,
        user_turns: list[str],
        assistant_turns: list[str],
    ) -> dict[str, Any]:
        state = format_single_transcript(user_turns, assistant_turns)
        raw = self.decide(state, SINGLE_QUESTIONS)
        ans = raw.get("answers") or {}
        pt_score_raw = float((ans.get("pt_pt_authenticity") or {}).get("score", 0.0))
        help_score_raw = float((ans.get("helpfulness_quality") or {}).get("score", 0.0))
        var = ans.get("variety") or {}
        noul = ans.get("is_natural_pt_pt") or {}
        return {
            "jev_model": raw.get("model", self.model),
            "pt_pt_score_pct": round(pt_score_raw / 4.0 * 100.0, 2),
            "helpfulness_score_pct": round(help_score_raw / 4.0 * 100.0, 2),
            "is_natural_pt_pt_prob": round(float(noul.get("noul", 0.0)), 4),
            "variety": str(var.get("choice", "unknown")),
            "variety_probs": var.get("probabilities", {}),
            "usage": raw.get("usage", {}),
        }

    def evaluate_ab_pair_debiased(
        self,
        user_turns: list[str],
        turns_x: list[str],
        turns_y: list[str],
    ) -> dict[str, Any]:
        """Executa comparação A/B cega nas duas ordens `(X, Y)` e `(Y, X)`."""
        fwd = self.decide(format_ab_transcript(user_turns, turns_x, turns_y), AB_QUESTIONS)
        rev = self.decide(format_ab_transcript(user_turns, turns_y, turns_x), AB_QUESTIONS)

        fwd_ans = fwd.get("answers") or {}
        rev_ans = rev.get("answers") or {}
        dims: dict[str, Any] = {}
        for dim in ("pt_pt_winner", "helpfulness_winner", "overall_winner"):
            dims[dim] = combine_position_debiased(
                dim,
                fwd_ans.get(dim) or {},
                rev_ans.get(dim) or {},
            ).to_dict()

        return {
            "jev_model": fwd.get("model", self.model),
            "dimensions": dims,
            "usage": {
                "input_tokens": int((fwd.get("usage") or {}).get("input_tokens", 0))
                + int((rev.get("usage") or {}).get("input_tokens", 0)),
                "output_tokens": int((fwd.get("usage") or {}).get("output_tokens", 0))
                + int((rev.get("usage") or {}).get("output_tokens", 0)),
            },
        }
