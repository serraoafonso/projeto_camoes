"""Detetor determinístico de regressão ortográfica pré-AO90 em Português Europeu.

Deteta consoantes mudas (`c`/`p`) e acentos diferenciais compostos (`pára-...`)
eliminados pelo Acordo Ortográfico de 1990 (AO90) em Portugal, mantendo estritamente
0 falsos positivos em formas AO90 válidas em pt-PT (`humidade`, `húmido`, `facto`,
`contacto`, `pacto`, `tacto`, `intacto`, `compacto`, `secção`, `ficção`, `convicção`,
`característica`, `técnico`, `pneu`, `adaptar`, `capturar`, `opção`, etc.) e em
marcas/termos técnicos (`Electrolux`, `project`, código e blocos `<think>`).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from camoes.detector.analyzer import strip_non_prose

AO90_DETECTOR_VERSION = "0.2.0"


@dataclass(frozen=True)
class PreAO90Rule:
    rule_id: str
    family: str
    pattern: re.Pattern[str]
    suggestion_ao90: str
    description: str


@dataclass(frozen=True)
class PreAO90Match:
    rule_id: str
    family: str
    matched_text: str
    suggestion_ao90: str
    start: int
    end: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PreAO90Result:
    has_pre_ao90: bool
    hit_count: int
    family_counts: dict[str, int] = field(default_factory=dict)
    matches: list[PreAO90Match] = field(default_factory=list)
    detector_version: str = AO90_DETECTOR_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_pre_ao90": self.has_pre_ao90,
            "hit_count": self.hit_count,
            "family_counts": dict(self.family_counts),
            "matches": [m.to_dict() for m in self.matches],
            "detector_version": self.detector_version,
        }


@dataclass
class ConversationPreAO90Result:
    turn_results: list[PreAO90Result]
    total_hits: int
    any_pre_ao90: bool
    family_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_turns": len(self.turn_results),
            "total_hits": self.total_hits,
            "any_pre_ao90": self.any_pre_ao90,
            "per_turn_hits": [r.hit_count for r in self.turn_results],
            "family_counts": dict(self.family_counts),
            "turns": [r.to_dict() for r in self.turn_results],
        }


_PRE_AO90_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "ao90_objecto",
        "objecto",
        r"\bobject(?:os?|iv[oa]s?|ivamente|ividade|ar|a|am|ou|ei|ado|ada|ando)\b",
        "objeto / objetivo",
    ),
    (
        "ao90_directo",
        "directo",
        r"\b(?:in)?direct(?:[oa]s?|amente|or(?:es|a|as)?|oria|órios?|riz(?:es)?|ivas?)\b"
        r"|\bdirecç(?:ão|ões)\b",
        "direto / direção / diretor",
    ),
    (
        "ao90_actuar_actual",
        "actuar_actual",
        r"\bactu(?:ar|a|am|ou|ei|ando|ação|ações|al|ais|almente|alizar|aliza|alizam|alizou|"
        r"alizado|alizada|alizados|alizadas|alização|alizações)\b",
        "atuar / atual",
    ),
    (
        "ao90_activo",
        "activo",
        r"\b(?:in|pro|inter|re)?activ(?:[oa]s?|amente|idades?|ar|a|am|ou|ado|ada|ados|adas|ação|ações)\b",
        "ativo / atividade / ativar",
    ),
    (
        "ao90_actor",
        "actor",
        r"\bact(?:or(?:es)?|riz(?:es)?)\b",
        "ator / atriz",
    ),
    (
        "ao90_accao",
        "accao",
        r"\b(?:acç|reacç|interacç|atracç|transacç|fracç|tracç|extracç|contracç|"
        r"abstracç|infracç|redacç|satisfacç|insatisfacç|coacç)(?:ão|ões)\b",
        "ação / reação / atração",
    ),
    (
        "ao90_electrico",
        "electrico",
        r"\bel[eé]ctr(?:ic[oa]s?|icidade|icistas?|ónic[oa]s?|ônic[oa]s?|ónica|ônica|"
        r"odoméstic[oa]s?|omagnétic[oa]s?|ões|ão|ocutar|ificar|ificação|olític[oa]s?|ólitos?)\b",
        "elétrico / eletrónico / eletricidade",
    ),
    (
        "ao90_correcto",
        "correcto",
        r"\b(?:in)?correct(?:[oa]s?|amente|or(?:es|a|as)?|iv[oa]s?)\b|\bcorrecç(?:ão|ões)\b",
        "correto / correção",
    ),
    (
        "ao90_projecto",
        "projecto",
        r"\bproject(?:os?|ar|a|am|ou|ei|ado|ada|ados|adas|ando|or(?:es)?|istas?)\b"
        r"|\bprojecç(?:ão|ões)\b",
        "projeto / projetar / projeção",
    ),
    (
        "ao90_optimo",
        "optimo",
        r"\b[oó]ptim(?:[oa]s?|iz(?:ar|a|am|ou|ado|ada|ados|adas|ando|ação|ações)|ism[oa]s?|istas?)\b",
        "ótimo / otimizar",
    ),
    (
        "ao90_exacto",
        "exacto",
        r"\b(?:in)?exact(?:[oa]s?|amente|idão)\b",
        "exato / exatamente",
    ),
    (
        "ao90_adoptar",
        "adoptar",
        r"\badopt(?:ar|a|am|ou|ei|ado|ada|ados|adas|ando|iv[oa]s?)\b|\badopç(?:ão|ões)\b",
        "adotar / adoção",
    ),
    (
        "ao90_baptizar",
        "baptizar",
        r"\bbapti(?:z(?:ar|a|am|ou|ado|ada|ados|adas|ando)|smo|smal|smais|stérios?)\b",
        "batizar / batismo",
    ),
    (
        "ao90_coleccao",
        "coleccao",
        r"\bcolecç(?:ão|ões)\b"
        r"|\bcoleccion(?:ar|a|am|ou|ador(?:es|a|as)?|áv(?:el|eis))\b"
        r"|\bcolect(?:iv[oa]s?|ivamente|ividades?|ar|a|or(?:es)?)\b",
        "coleção / coletivo",
    ),
    (
        "ao90_seleccao",
        "seleccao",
        r"\bselecç(?:ão|ões)\b"
        r"|\bseleccion(?:ar|a|am|ou|ado|ada|ados|adas|ador(?:es|a|as)?)\b"
        r"|\bselect(?:iv[oa]s?|ivamente|or(?:es)?)\b",
        "seleção / selecionar / seletivo",
    ),
    (
        "ao90_proteccao",
        "proteccao",
        r"\b(?:des)?protecç(?:ão|ões)\b|\bprotector(?:es|a|as)?\b",
        "proteção / protetor",
    ),
    (
        "ao90_espectaculo",
        "espectaculo",
        r"\bespect(?:áculos?|acular(?:es)?|ador(?:es|a|as)?)\b|\btelespectador(?:es|a|as)?\b",
        "espetáculo / espetacular / espetador",
    ),
    (
        "ao90_factura",
        "factura",
        r"\bfactur(?:as?|ar|a|am|ou|ado|ada|ados|adas|ando|ação|ações)\b",
        "fatura / faturação",
    ),
    (
        "ao90_sector",
        "sector",
        r"\bsector(?:es|ial|iais)?\b",
        "setor / setorial",
    ),
    (
        "ao90_tecto",
        "tecto",
        r"\b(?:sub)?tectos?\b",
        "teto",
    ),
    (
        "ao90_arquitectura",
        "arquitectura",
        r"\barquitect(?:uras?|os?|as?|ónic[oa]s?|ônic[oa]s?)\b",
        "arquitetura / arquiteto",
    ),
    (
        "ao90_desinfectar",
        "desinfectar",
        r"\b(?:des)?infect(?:ar|a|am|ou|ado|ada|ados|adas|ando|antes?)\b"
        r"|\b(?:des)?infecç(?:ão|ões)\b|\binfeccios[oa]s?\b",
        "desinfetar / infetar / infeção",
    ),
    (
        "ao90_afectar",
        "afectar",
        r"\bafect(?:ar|a|am|ou|ado|ada|ados|adas|ando|ação|os?|iv[oa]s?|uos[oa]s?)\b",
        "afetar / afeto",
    ),
    (
        "ao90_efectivo",
        "efectivo",
        r"\befect(?:iv[oa]s?|ivamente|uar|ua|uam|uou|uado|uada|uados|uadas|uando)\b",
        "efetivo / efetuar",
    ),
    (
        "ao90_inspeccao",
        "inspeccao",
        r"\binspecç(?:ão|ões)\b"
        r"|\binspeccion(?:ar|a|am|ou|ado|ada|ados|adas|ando)\b"
        r"|\binspector(?:es|a|as)?\b",
        "inspeção / inspecionar / inspetor",
    ),
    (
        "ao90_excepcao",
        "excepcao",
        r"\bexcepç(?:ão|ões)\b|\bexcept(?:o|uar|uando)\b"
        r"|\bexcepcional(?:mente|idades?)?\b|\bexcepcionais\b",
        "exceção / exceto / excecional",
    ),
    (
        "ao90_detectar",
        "detectar",
        r"\bdetect(?:ar|a|am|ou|ado|ada|ados|adas|ando|or(?:es)?|áv(?:el|eis))\b"
        r"|\bdetecç(?:ão|ões)\b",
        "detetar / deteção / detetor",
    ),
    (
        "ao90_nocturno",
        "nocturno",
        r"\bnocturn[oa]s?\b",
        "noturno",
    ),
    (
        "ao90_lectivo",
        "lectivo",
        r"\blectiv[oa]s?\b",
        "letivo",
    ),
    (
        "ao90_tractor",
        "tractor",
        r"\btractor(?:es)?\b",
        "trator",
    ),
    (
        "ao90_extractor",
        "extractor",
        r"\bextract(?:or(?:es)?|os?)\b",
        "extrator / extrato",
    ),
    (
        "ao90_factor",
        "factor",
        r"\bfactor(?:es|ial|iais)?\b",
        "fator / fatores",
    ),
    (
        "ao90_aspecto",
        "aspecto",
        r"\baspectos?\b",
        "aspeto / aspetos",
    ),
    (
        "ao90_insecto",
        "insecto",
        r"\binsect(?:os?|icidas?|ívor[oa]s?)\b",
        "inseto / inseticida",
    ),
    (
        "ao90_didactico",
        "didactico",
        r"\bdidáctic[oa]s?\b",
        "didático",
    ),
    (
        "ao90_distincto",
        "distincto",
        r"\b(?:in)?distinct(?:[oa]s?|amente)\b",
        "distinto",
    ),
    (
        "ao90_fluctuar",
        "fluctuar",
        r"\bfluctu(?:ar|a|am|ou|ando|ação|ações|antes?)\b",
        "flutuar / flutuação",
    ),
    (
        "ao90_egipto",
        "egipto",
        r"\begipto\b",
        "Egito",
    ),
    (
        "ao90_para_composto",
        "para_composto",
        r"\bpára-(?:brisas|choques|quedas|quedistas?|raios|sol|sóis|lamas?|ventos?)\b",
        "para-brisas / para-choques (sem acento no AO90)",
    ),
    (
        "ao90_accionar",
        "accionar",
        r"\b(?:re)?accion(?:ar|a|am|as|ou|ei|ado|ada|ados|adas|ando|amento|amentos|istas?|ári[oa]s?)\b",
        "acionar / acionamento / acionista",
    ),
    (
        "ao90_recepcao",
        "recepcao",
        r"\b(?:recepç|concepç|percepç|decepç|excepç|intercepç|contracepç)(?:ão|ões)\b"
        r"|\b(?:recepcion|decepcion|excepcion|concepcion)(?:ar|a|am|ou|ado|ada|ados|adas|ando|istas?|al|ais|almente)\b",
        "receção / conceção / perceção / deceção",
    ),
    (
        "ao90_rectificar",
        "rectificar",
        r"\brectific(?:ar|a|am|ou|ei|ado|ada|ados|adas|ando|ação|ações|ativ[oa]s?)\b",
        "retificar / retificação",
    ),
    (
        "ao90_leccionar",
        "leccionar",
        r"\bleccion(?:ar|a|am|ou|ei|ado|ada|ados|adas|ando|ação)\b",
        "lecionar",
    ),
    (
        "ao90_fraccionar",
        "fraccionar",
        r"\bfraccion(?:ar|a|am|ou|ei|ado|ada|ados|adas|ando|amento|amentos)\b",
        "fracionar / fracionamento",
    ),
    (
        "ao90_acento_diferencial",
        "acento_diferencial",
        r"\b(?:pára(?!-)|pêras?|pêlos?|pólos?)\b",
        "para / pera / pelo / polo (acento diferencial eliminado no AO90)",
    ),
)

PRE_AO90_RULES: tuple[PreAO90Rule, ...] = tuple(
    PreAO90Rule(
        rule_id=rid,
        family=fam,
        pattern=re.compile(pat, re.IGNORECASE | re.UNICODE),
        suggestion_ao90=sug,
        description=f"Grafia pré-AO90 eliminada em Português Europeu moderno (AO90: {sug}).",
    )
    for rid, fam, pat, sug in _PRE_AO90_SPECS
)


def analyze_pre_ao90(text: str, *, strip_thinking: bool = True) -> PreAO90Result:
    """Analisa um texto e devolve ocorrências determinísticas de grafia pré-AO90."""
    prose = strip_non_prose(text, strip_thinking=strip_thinking)
    matches: list[PreAO90Match] = []
    seen_spans: set[tuple[int, int]] = set()

    for rule in PRE_AO90_RULES:
        for m in rule.pattern.finditer(prose):
            span = (m.start(), m.end())
            if span in seen_spans:
                continue
            seen_spans.add(span)
            matches.append(
                PreAO90Match(
                    rule_id=rule.rule_id,
                    family=rule.family,
                    matched_text=m.group(0),
                    suggestion_ao90=rule.suggestion_ao90,
                    start=m.start(),
                    end=m.end(),
                )
            )

    matches.sort(key=lambda item: item.start)
    family_counts = dict(Counter(m.family for m in matches))
    return PreAO90Result(
        has_pre_ao90=bool(matches),
        hit_count=len(matches),
        family_counts=family_counts,
        matches=matches,
    )


def analyze_conversation_pre_ao90(
    assistant_turns: list[str],
    *,
    strip_thinking: bool = True,
) -> ConversationPreAO90Result:
    """Analisa uma sequência de respostas do assistente para regressão ortográfica pré-AO90."""
    turn_results = [analyze_pre_ao90(turn, strip_thinking=strip_thinking) for turn in assistant_turns]
    total_hits = sum(r.hit_count for r in turn_results)
    fam_counter: Counter[str] = Counter()
    for r in turn_results:
        fam_counter.update(r.family_counts)
    return ConversationPreAO90Result(
        turn_results=turn_results,
        total_hits=total_hits,
        any_pre_ao90=total_hits > 0,
        family_counts=dict(fam_counter),
    )
