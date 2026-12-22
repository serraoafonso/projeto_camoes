"""DPO de edição mínima *on-policy* (Fase 5 — `Muse-Glimmer-1.5-30B`).

Ideia: em vez de contrastar duas respostas independentes (que diferem em estilo, estrutura e
comprimento, e por isso empurram o DPO para atalhos como "mais curto ganha"), o par DPO é
construído a partir de **uma única resposta do próprio modelo**:

1. O modelo responde ao prompt (distribuição natural, sem system prompt) → `rejected`.
2. O porteiro determinístico (`analyze_text` pt-BR + `analyze_pre_ao90` + `check_ptpt_purity`)
   assinala as falhas concretas, cada uma com o equivalente pt-PT sugerido.
3. O próprio modelo reescreve a resposta com **edição mínima**, corrigindo só as falhas
   assinaladas (ver `build_rewrite_messages`) → candidato a `chosen`.
4. `validate_minimal_edit` só aceita o par se o `chosen` ficou puro, não introduziu falhas novas,
   manteve estrutura/comprimento e é quase idêntico ao original (`difflib`).

O resultado são pares que diferem apenas nos tokens errados: o gradiente DPO concentra-se
exatamente nas escolhas lexicais/ortográficas, com margem naturalmente controlada (lição da
`v1.3`: *DPO over-optimization*). Os dados são 100% gerados pelo modelo base (licença limpa).
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from camoes.detector.analyzer import analyze_text, strip_non_prose
from camoes.detector.ao90 import analyze_pre_ao90
from camoes.detector.ptpt_purity import check_ptpt_purity

MINIMAL_EDIT_VERSION = "0.4.0"

# Léxico pt-BR / espanholismos / pré-AO90 de hifenização frequentes no `Muse-Glimmer-1.5` que o
# detetor `rules.py` ou `ao90.py` ainda não cobre (verificados na auditoria cega de 60 pares).
# Usado só como *dica* de reescrita; nunca altera as métricas oficiais do placar.
EXTRA_LEXICAL_HINTS: dict[str, str] = {
    # Casa, construção e limpeza (pt-BR -> pt-PT)
    "porcelanato": "grés porcelânico",
    "porcelanatos": "grés porcelânicos",
    "rejunte": "betume das juntas / junta",
    "rejuntes": "betume das juntas / juntas",
    "coifa": "exaustor",
    "coifas": "exaustores",
    "duto": "conduta",
    "dutos": "condutas",
    "contrapiso": "betonilha / base de pavimento",
    "contrapisos": "betonilhas / bases de pavimento",
    "gaxeta": "vedante",
    "gaxetas": "vedantes",
    "encimeira": "bancada",
    "encimeiras": "bancadas",
    # Gastronomia e quotidiano (pt-BR -> pt-PT)
    "aboborinha": "courgette / curgete",
    "aboborinhas": "courgettes / curgetes",
    "muçarela": "mozzarella",
    "embutido": "enchido",
    "embutidos": "enchidos",
    "pirulito": "chupa-chupa",
    "pirulitos": "chupa-chupas",
    "picolé": "gelado de pauzinho",
    "picolés": "gelados de pauzinho",
    "caqui": "dióspiro",
    "caquis": "dióspiros",
    "fraldinha": "vazia / aba",
    "costelinha": "entrecosto / costeleta",
    "costelinhas": "costeletas",
    # Transportes, automóvel e serviços (pt-BR / ES -> pt-PT)
    "baldeação": "transbordo",
    "baldeações": "transbordos",
    "autopeças": "peças automóvel",
    "bagageiro": "bagageira",
    "embrague": "embraiagem",
    "bocina": "buzina",
    "tranvia": "elétrico",
    "tranvias": "elétricos",
    "bonde": "elétrico",
    "bondes": "elétricos",
    # Família, desporto e sociedade (pt-BR -> pt-PT)
    "babá": "ama",
    "babás": "amas",
    "meio-campista": "médio",
    "meio-campistas": "médios",
    "boliche": "bowling",
    "patinação": "patinagem",
    "acúmulo": "acumulação",
    "acúmulos": "acumulações",
    "maciez": "macieza / suavidade",
    # Ortografia e hifenização pré-AO90 (AO90 rigoroso; mantém hífen antes de h/i como anti-humidade)
    "jardim-de-infância": "jardim de infância (sem hífen no AO90)",
    "jardins-de-infância": "jardins de infância (sem hífen no AO90)",
    "fim-de-semana": "fim de semana (sem hífen no AO90)",
    "fins-de-semana": "fins de semana (sem hífen no AO90)",
    "dia-a-dia": "dia a dia (sem hífen no AO90)",
    "pão-de-ló": "pão de ló (sem hífen no AO90)",
    "não-político": "não político (sem hífen no AO90)",
    "não-políticos": "não políticos (sem hífen no AO90)",
    "anti-bolor": "antibolor (sem hífen no AO90)",
    "anti-calcário": "anticalcário (sem hífen no AO90)",
    "anti-gordura": "antigordura (sem hífen no AO90)",
    "anti-manchas": "antimanchas (sem hífen no AO90)",
    "anti-envelhecimento": "antienvelhecimento (sem hífen no AO90)",
    "anti-derrapante": "antiderrapante (sem hífen no AO90)",
    "anti-mofo": "antimofo (sem hífen no AO90)",
    "geléia": "geleia (AO90)",
    "geléias": "geleias (AO90)",
    "idéia": "ideia (AO90)",
    "idéias": "ideias (AO90)",
    "européia": "europeia (AO90)",
    "européias": "europeias (AO90)",
    "heróico": "heroico (AO90)",
    "heróica": "heroica (AO90)",
    "assembléia": "assembleia (AO90)",
    "estréia": "estreia (AO90)",
    "platéia": "plateia (AO90)",
}

# Regras contextuais (0 falsos positivos em pt-PT): só disparam com padrão inequívoco de pt-BR.
_CONTEXTUAL_HINTS: tuple[tuple[re.Pattern[str], re.Pattern[str] | None, str], ...] = (
    (
        re.compile(r"\b(?:com|para|de|a|em)\s+você\b", re.IGNORECASE | re.UNICODE),
        None,
        "usar 'consigo'/'contigo', 'para si'/'para ti', 'de si'/'de ti' (nunca 'com/para você' em pt-PT)",
    ),
    (
        re.compile(r"\bvasos?\s+sanitários?\b", re.IGNORECASE | re.UNICODE),
        None,
        "sanita / sanitas",
    ),
    (
        re.compile(r"\bleite\s+integral\b", re.IGNORECASE | re.UNICODE),
        None,
        "leite gordo",
    ),
    (
        re.compile(r"\bsob\s+demanda\b", re.IGNORECASE | re.UNICODE),
        None,
        "a pedido / consoante a procura",
    ),
    (
        re.compile(r"\b(?:papel\s+de\s+bolha|plástico\s+bolha)\b", re.IGNORECASE | re.UNICODE),
        None,
        "plástico de bolhas",
    ),
    (
        re.compile(r"\bpapel\s+carbono\b", re.IGNORECASE | re.UNICODE),
        None,
        "papel químico",
    ),
    (
        re.compile(r"\bbalas?\s+duras?\b", re.IGNORECASE | re.UNICODE),
        None,
        "rebuçados",
    ),
    (
        re.compile(r"\bsumos?\s+de\s+caixinha\b", re.IGNORECASE | re.UNICODE),
        None,
        "sumos de pacote",
    ),
    (
        re.compile(r"\bna\s+Espanha\b", re.UNICODE),
        None,
        "em Espanha",
    ),
    (
        re.compile(r"\bbox\b", re.IGNORECASE | re.UNICODE),
        re.compile(r"\b(?:duche|chuveiro|banheira|casa\s+de\s+banho|banheiro|vidro|azulej|calc[áa]ri|bolor|mofo)\b", re.IGNORECASE | re.UNICODE),
        "cabine de duche / resguardo de duche",
    ),
    (
        re.compile(r"\bcâmbio\b", re.IGNORECASE | re.UNICODE),
        re.compile(r"\b(?:carro|automóvel|volante|embraiagem|mudanças|marcha|condu[çz]|motor|pedal)\b", re.IGNORECASE | re.UNICODE),
        "caixa de velocidades / mudanças",
    ),
    (
        re.compile(r"\bpisos?\b", re.IGNORECASE | re.UNICODE),
        re.compile(r"\b(?:azulej|mármore|cerâmic|madeira|flutuante|laminado|vinílico|betão|grés|porcelanat|lavar\s+o\s+chão|esfregona)\b", re.IGNORECASE | re.UNICODE),
        "pavimento / chão",
    ),
)

_HEADER_RE = re.compile(r"^\s{0,3}#{1,6}\s", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s", re.MULTILINE)
_BOLD_RE = re.compile(r"\*\*[^*\n]+\*\*")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ]+(?:-[A-Za-zÀ-ÿ]+)*")


@dataclass(frozen=True)
class EditFlag:
    """Uma falha concreta a corrigir, com o equivalente pt-PT sugerido."""

    kind: str  # pt_br | pre_ao90 | spanish | english | gender | lexical_hint
    text: str
    suggestion: str


@dataclass
class MinimalEditReport:
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    similarity: float = 0.0
    length_ratio: float = 0.0
    flags_before: int = 0
    flags_after: int = 0
    new_oov: list[str] = field(default_factory=list)
    version: str = MINIMAL_EDIT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def collect_flags(
    text: str,
    *,
    prompt_text: str = "",
    rule_scope: str = "all",
    include_extra_hints: bool = True,
) -> list[EditFlag]:
    """Lista deduplicada de falhas pt-PT corrigíveis numa resposta (ignora código e raciocínio)."""
    flags: list[EditFlag] = []
    seen: set[tuple[str, str]] = set()

    def _add(kind: str, matched: str, suggestion: str) -> None:
        key = (kind, matched.strip().lower())
        if not key[1] or key in seen:
            return
        seen.add(key)
        flags.append(EditFlag(kind=kind, text=matched.strip(), suggestion=suggestion.strip()))

    for m in analyze_text(text, rule_scope=rule_scope).matches:
        _add("pt_br", m.matched_text, m.suggestion_pt_pt)
    for m in analyze_pre_ao90(text).matches:
        _add("pre_ao90", m.matched_text, m.suggestion_ao90)

    rep = check_ptpt_purity(text, prompt_text=prompt_text, rule_scope=rule_scope, check_oov=False)
    prose_raw_for_en = strip_non_prose(text)
    for w in rep.spanish_hits:
        _add("spanish", w, "substituir pelo termo corrente em Portugal")
    for w in rep.english_hits:
        # Evitar traduzir títulos próprios capitalizados (ex.: "The Protectors", "New York Times")
        if re.search(rf"(?<![.!?]\s)\b{re.escape(w)}\b", prose_raw_for_en) and any(
            tok[0].isupper() for tok in w.split() if tok
        ):
            continue
        _add("english", w, "traduzir para português europeu (exceto termos técnicos consagrados)")
    for w in rep.gender_hits:
        _add("gender", w, "corrigir o género/concordância")

    if include_extra_hints:
        prompt_lower = (prompt_text or "").lower()
        prose_raw = strip_non_prose(text)
        prose = prose_raw.lower()
        for word, sug in EXTRA_LEXICAL_HINTS.items():
            if word in prompt_lower:
                continue
            if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", prose):
                _add("lexical_hint", word, sug)

        for pattern, ctx_re, sug in _CONTEXTUAL_HINTS:
            if ctx_re is not None and not ctx_re.search(prose_raw):
                continue
            for m in pattern.finditer(prose_raw):
                matched = m.group(0).strip()
                if matched.lower() in prompt_lower:
                    continue
                _add("lexical_hint", matched, sug)
    return flags


def build_rewrite_messages(original: str, flags: list[EditFlag]) -> list[dict[str, str]]:
    """Mensagens para o próprio modelo reescrever `original` com edição mínima.

    O pedido é deliberadamente restritivo: corrigir só as falhas listadas (e ajustar a
    concordância à volta), mantendo tudo o resto carácter a carácter.
    """
    lines = []
    for f in flags:
        lines.append(f"- «{f.text}» ({f.kind}) → {f.suggestion}")
    issues = "\n".join(lines)
    system = (
        "És um revisor de Português Europeu (pt-PT, Acordo Ortográfico de 1990). "
        "Recebes um texto e uma lista de problemas concretos. Devolves o texto corrigido "
        "com EDIÇÃO MÍNIMA: corriges apenas os problemas listados (e a concordância de "
        "artigos/adjetivos que dependa deles); não mudas mais nada — nem estrutura, nem "
        "Markdown, nem listas, nem ordem, nem conteúdo, nem tom, nem comprimento. "
        "Se uma sugestão não fizer sentido no contexto, escolhe o termo pt-PT mais natural. "
        "Responde apenas com o texto corrigido, sem comentários, sem aspas à volta."
    )
    user = f"Problemas a corrigir:\n{issues}\n\nTexto:\n<<<\n{original}\n>>>"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _strip_wrappers(text: str) -> str:
    t = text.strip()
    if t.startswith("<<<"):
        t = t[3:]
    if t.endswith(">>>"):
        t = t[:-3]
    return t.strip()


def _structure_signature(text: str) -> tuple[int, int, int, int]:
    return (
        len(_HEADER_RE.findall(text)),
        len(_BULLET_RE.findall(text)),
        len(_BOLD_RE.findall(text)),
        text.count("```"),
    )


def validate_minimal_edit(
    original: str,
    rewritten: str,
    *,
    prompt_text: str = "",
    min_similarity: float = 0.90,
    max_length_delta: float = 0.08,
    rule_scope: str = "all",
    include_extra_hints: bool = True,
    check_integral_variety: bool = False,
) -> tuple[str, MinimalEditReport]:
    """Valida uma reescrita de edição mínima. Devolve `(chosen_normalizado, relatório)`."""
    chosen = _strip_wrappers(rewritten)
    flags_before = collect_flags(
        original, prompt_text=prompt_text, rule_scope=rule_scope, include_extra_hints=include_extra_hints
    )
    flags_after = collect_flags(
        chosen, prompt_text=prompt_text, rule_scope=rule_scope, include_extra_hints=include_extra_hints
    )

    sim = difflib.SequenceMatcher(None, original, chosen, autojunk=False).ratio()
    length_ratio = len(chosen) / max(1, len(original))

    reasons: list[str] = []
    if not flags_before:
        reasons.append("nothing_to_fix")
    if flags_after:
        reasons.append(f"still_flagged:{len(flags_after)}")
    if chosen == original:
        reasons.append("unchanged")
    if sim < min_similarity:
        reasons.append(f"low_similarity:{sim:.3f}")
    if abs(length_ratio - 1.0) > max_length_delta:
        reasons.append(f"length_drift:{length_ratio:.3f}")
    if _structure_signature(original) != _structure_signature(chosen):
        reasons.append("structure_changed")

    if check_integral_variety:
        ok_var, var_markers = check_integral_ptpt_variety(chosen, prompt_text=prompt_text)
        if not ok_var:
            reasons.append(f"integral_ptbr:{'+'.join(var_markers[:4])}")

    # Não pode introduzir palavras fora do dicionário pt-PT que não existiam no original.
    rep_o = check_ptpt_purity(original, prompt_text=prompt_text, rule_scope=rule_scope, check_oov=True, max_oov=10_000)
    rep_c = check_ptpt_purity(chosen, prompt_text=prompt_text, rule_scope=rule_scope, check_oov=True, max_oov=10_000)
    orig_oov = {w.lower() for w in rep_o.oov_words}
    new_oov = sorted({w for w in (x.lower() for x in rep_c.oov_words) if w not in orig_oov})
    if new_oov:
        reasons.append(f"new_oov:{len(new_oov)}")
    if rep_c.cjk_hits > rep_o.cjk_hits:
        reasons.append("new_foreign_script")

    report = MinimalEditReport(
        accepted=not reasons,
        reasons=reasons,
        similarity=round(sim, 4),
        length_ratio=round(length_ratio, 4),
        flags_before=len(flags_before),
        flags_after=len(flags_after),
        new_oov=new_oov,
    )
    return chosen, report


# ---------------------------------------------------------------------------
# Filtro de variedade integral pt-PT vs pt-BR (Ciclo 2 — docs/PHASE5_V01_BLIND_AUDIT.md §5, §10)
# ---------------------------------------------------------------------------
# Instituições/expressões exclusivamente brasileiras: bastam 1 ocorrência (fora do prompt) para rejeitar.
_HARD_BR_INSTITUTIONS_RE = re.compile(
    r"\b(?:CPF|CNPJ|DETRAN|PROCON|FGTS|IRPF|IBGE|CNH|boleto\s+banc[aá]rio|Pix|SUS|INSS|IPTU|holerite|"
    r"todo\s+mundo|galera|irado)\b",
    re.IGNORECASE | re.UNICODE,
)

_EN_STOPWORDS_RE = re.compile(
    r"\b(?:the|and|that|this|with|from|your|have|will|would|could|should|about|which|there|their|they|these|those|can't|don't|won't)\b",
    re.IGNORECASE,
)


def is_mostly_english(text: str) -> bool:
    """Deteta respostas em inglês para impedir corrupção para «portinglês» na edição mínima."""
    prose = strip_non_prose(text, strip_thinking=True)
    words = _WORD_RE.findall(prose)
    if len(words) < 12:
        return False
    en_hits = len(_EN_STOPWORDS_RE.findall(prose))
    return (en_hits / len(words)) >= 0.06 or en_hits >= 6

# Marcas lexicais/morfossintáticas de pt-BR (incluindo as que o detetor `core` não cobre):
# rejeita-se o `chosen` se acumular >= 2 marcas distintas fora do prompt.
_INTEGRAL_PTBR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("voce", re.compile(r"\bvoc[eê]s?\b", re.IGNORECASE | re.UNICODE)),
    ("gerenciar", re.compile(r"\bgerenci(?:ar|a|am|ando|amento|e|es|ei)\b", re.IGNORECASE | re.UNICODE)),
    ("porcentagem", re.compile(r"\bporcentagen?s?\b", re.IGNORECASE | re.UNICODE)),
    ("estoque", re.compile(r"\bestoques?\b", re.IGNORECASE | re.UNICODE)),
    ("horario_de_pico", re.compile(r"\bhor[aá]rios?\s+de\s+pico\b|\bhora\s+de\s+pico\b", re.IGNORECASE | re.UNICODE)),
    ("parada_transporte", re.compile(r"\b(?:na|da|uma|pela)\s+parada\b|\bparada\s+de\s+(?:[oô]nibus|autocarro|metr[oô]|comboio|trem)\b", re.IGNORECASE | re.UNICODE)),
    ("cadastrar", re.compile(r"\bcadastr(?:ar|o|os|ado|ados|ada|adas|e|ando|amento)\b", re.IGNORECASE | re.UNICODE)),
    ("bonus_br", re.compile(r"\bb[oô]nus\b", re.IGNORECASE | re.UNICODE)),
    ("frete", re.compile(r"\bfretes?\b", re.IGNORECASE | re.UNICODE)),
    ("treinamento", re.compile(r"\btreinamentos?\b", re.IGNORECASE | re.UNICODE)),
    ("aplicativo", re.compile(r"\baplicativos?\b", re.IGNORECASE | re.UNICODE)),
    ("usuario", re.compile(r"\busu[aá]rios?\b", re.IGNORECASE | re.UNICODE)),
    ("celular", re.compile(r"\bcelulares?\b", re.IGNORECASE | re.UNICODE)),
    ("tela_ecra", re.compile(r"\b(?:na|da|a)\s+tela\b|\btela\s+(?:do|de|t[aá]til|sens[ií]vel)\b", re.IGNORECASE | re.UNICODE)),
    ("planejar", re.compile(r"\bplanej(?:ar|e|a|am|ando|amento)\b", re.IGNORECASE | re.UNICODE)),
    ("compartilhar", re.compile(r"\bcompartilh(?:ar|e|a|am|ando|amento)\b", re.IGNORECASE | re.UNICODE)),
    ("parcelar", re.compile(r"\bparcel(?:ar|e|a|am|ando|amento)\b", re.IGNORECASE | re.UNICODE)),
    ("aluguel", re.compile(r"\balugu[eé]i?s?\b|\baluguel\b", re.IGNORECASE | re.UNICODE)),
    ("sindico", re.compile(r"\bs[ií]ndic[oa]s?\b", re.IGNORECASE | re.UNICODE)),
    ("praticidade", re.compile(r"\bpraticidade\b", re.IGNORECASE | re.UNICODE)),
    ("confiavel", re.compile(r"\bconfi[aá]ve(?:l|is)\b", re.IGNORECASE | re.UNICODE)),
    ("acessar", re.compile(r"\bacess(?:ar|e|a|am|ando)\b", re.IGNORECASE | re.UNICODE)),
    ("geladeira", re.compile(r"\bgeladeiras?\b", re.IGNORECASE | re.UNICODE)),
    ("banheiro", re.compile(r"\bbanheiros?\b", re.IGNORECASE | re.UNICODE)),
    ("onibus", re.compile(r"\b[oô]nibus\b", re.IGNORECASE | re.UNICODE)),
    ("metro_br", re.compile(r"\bmetr[oô]s?\b", re.IGNORECASE | re.UNICODE)),
    ("cafe_da_manha", re.compile(r"\bcaf[eé]\s+da\s+manh[aã]\b", re.IGNORECASE | re.UNICODE)),
    ("suco", re.compile(r"\bsucos?\b", re.IGNORECASE | re.UNICODE)),
    ("sorvete", re.compile(r"\bsorvetes?\b", re.IGNORECASE | re.UNICODE)),
    ("abobrinha", re.compile(r"\babobrinhas?\b", re.IGNORECASE | re.UNICODE)),
    ("berinjela", re.compile(r"\bberinjelas?\b", re.IGNORECASE | re.UNICODE)),
    ("agua_sanitaria", re.compile(r"\b[aá]gua\s+sanit[aá]ria\b", re.IGNORECASE | re.UNICODE)),
    ("reparo_br", re.compile(r"\breparos?\b", re.IGNORECASE | re.UNICODE)),
    ("ponto_de_onibus", re.compile(r"\bpontos?\s+de\s+(?:[oô]nibus|autocarro)\b", re.IGNORECASE | re.UNICODE)),
    ("gerundio_prog", re.compile(r"\b(?:estou|est[aá]|est[aã]o|estamos|estava|estavam|estar)\s+[a-zà-ÿ]{3,}(?:ando|endo|indo)\b", re.IGNORECASE | re.UNICODE)),
    ("proclise_inicio", re.compile(r"(?:^|[.!?]\s+)(?:Me|Te|Se|Nos|Lhe|Lhes)\s+[a-záéíóúâêôãõç]{3,}\b", re.UNICODE)),
    ("para_com_voce", re.compile(r"\b(?:para|com|de)\s+voc[eê]\b", re.IGNORECASE | re.UNICODE)),
    ("procure_por", re.compile(r"\bprocur(?:e|a|ar)\s+por\b", re.IGNORECASE | re.UNICODE)),
    ("beneficia_se_br", re.compile(r"\bse\s+benefici(?:a|am)\b", re.IGNORECASE | re.UNICODE)),
    ("acrescimos_br", re.compile(r"\bacr[eé]scimos\b", re.IGNORECASE | re.UNICODE)),
    ("refrigerador", re.compile(r"\brefrigerador(?:es)?\b", re.IGNORECASE | re.UNICODE)),
    ("encanador", re.compile(r"\bencanador(?:es)?\b", re.IGNORECASE | re.UNICODE)),
    ("pedestre", re.compile(r"\bpedestres?\b", re.IGNORECASE | re.UNICODE)),
    ("grama_relva", re.compile(r"\bgrama\b", re.IGNORECASE | re.UNICODE)),
    ("calca_sing_br", re.compile(r"\b(?:a|uma|sua|minha)\s+cal[cç]a\b", re.IGNORECASE | re.UNICODE)),
    ("porcelanato", re.compile(r"\bporcelanatos?\b", re.IGNORECASE | re.UNICODE)),
    ("rejunte", re.compile(r"\brejuntes?\b", re.IGNORECASE | re.UNICODE)),
    ("coifa", re.compile(r"\bcoifas?\b", re.IGNORECASE | re.UNICODE)),
    ("isopor", re.compile(r"\bisopor\b", re.IGNORECASE | re.UNICODE)),
    ("papelao", re.compile(r"\bpapel[aã]o\b", re.IGNORECASE | re.UNICODE)),
    ("plastico_bolha", re.compile(r"\b(?:pl[aá]stico|papel\s+de)\s+bolha\b", re.IGNORECASE | re.UNICODE)),
    ("baba_ama", re.compile(r"\bbab[aá]s?\b", re.IGNORECASE | re.UNICODE)),
    ("baldeacao", re.compile(r"\bbaldea[cç](?:[aã]o|[oõ]es)\b", re.IGNORECASE | re.UNICODE)),
    ("porta_malas", re.compile(r"\bporta-malas\b|\bbagageiro\b", re.IGNORECASE | re.UNICODE)),
    ("acostamento", re.compile(r"\bacostamento\b", re.IGNORECASE | re.UNICODE)),
    ("travesseiro", re.compile(r"\btravesseiros?\b", re.IGNORECASE | re.UNICODE)),
    ("bueiro", re.compile(r"\bbueiros?\b", re.IGNORECASE | re.UNICODE)),
    ("brecho", re.compile(r"\bbrech[oó]s?\b", re.IGNORECASE | re.UNICODE)),
    ("vitrine", re.compile(r"\bvitrines?\b", re.IGNORECASE | re.UNICODE)),
    ("pra_br", re.compile(r"\bpra\s+(?:o|a|os|as|voc[eê]|mim|ele|ela|isso|fazer|ir|ter|ver|ser)\b", re.IGNORECASE | re.UNICODE)),
    ("bacana", re.compile(r"\bbacana\b", re.IGNORECASE | re.UNICODE)),
    ("a_gente_br", re.compile(r"\ba\s+gente\s+(?:vai|pode|tem|faz|precisa|usa|fica|consegue)\b", re.IGNORECASE | re.UNICODE)),
)


def check_integral_ptpt_variety(text: str, *, prompt_text: str = "") -> tuple[bool, list[str]]:
    """Rejeita respostas em pt-BR remendado (mesmo quando passam o detetor `core`).

    Devolve `(is_clean_ptpt, markers_found)`:
    - Rejeita de imediato com >= 1 instituição/termo exclusivamente brasileiro (CPF, CNPJ, Pix, etc.)
      ausente do prompt.
    - Rejeita se encontrar >= 2 marcas distintas de pt-BR ausentes do prompt (ex.: `você` +
      `gerenciar`, `porcentagem`, `estoque`, `horários de pico`, `parada`, etc.).
    """
    prose = strip_non_prose(text, strip_thinking=True)
    prompt_l = (prompt_text or "").lower()
    markers: list[str] = []

    for m in _HARD_BR_INSTITUTIONS_RE.finditer(prose):
        tok = m.group(0)
        if tok.lower() not in prompt_l:
            markers.append(f"br_inst:{tok}")
    if markers:
        return False, sorted(set(markers))

    for name, pat in _INTEGRAL_PTBR_PATTERNS:
        m = pat.search(prose)
        if not m:
            continue
        matched_l = m.group(0).lower()
        # Ignorar se o termo exato veio do prompt (exceto 'você', que não justifica responder em pt-BR integral)
        if name != "voce" and matched_l in prompt_l:
            continue
        # "grama" é válido em pt-PT quando é unidade de massa (ex.: "100 gramas", "uma grama" não, "um grama")
        if name == "grama_relva" and re.search(r"\b(?:\d+|um|meio|cada)\s+grama\b", prose, re.IGNORECASE):
            continue
        markers.append(name)

    return len(markers) < 2, markers


# ---------------------------------------------------------------------------
# Crítico LLM (Proposta 1 — docs/PHASE5_V01_BLIND_AUDIT.md §9–10)
# ---------------------------------------------------------------------------
def build_llm_critic_messages(
    user_turns: list[str] | str,
    original: str,
) -> list[dict[str, str]]:
    """Constrói o prompt para o próprio Muse (`effort=high`) ler, diagnosticar e corrigir com edição mínima."""
    if isinstance(user_turns, str):
        context_block = user_turns.strip()
    else:
        context_block = "\n".join(f"Turno {i+1} (utilizador): {u}" for i, u in enumerate(user_turns))

    system = (
        "És um revisor editorial nativo de Português Europeu (pt-PT, Acordo Ortográfico de 1990), "
        "extremamente rigoroso e preciso.\n"
        "Vais ler uma resposta de assistente ao pedido de um utilizador e fazer duas coisas:\n"
        "1. Detetar TODAS as falhas concretas de língua em pt-PT (AO90):\n"
        "   - Gramática e sintaxe pt-PT: colocação pronominal (próclise/ênclise/mesóclise), regência verbal "
        "(ex.: «precisa de», «gostar de», «esquecer-se de»), conjugação correta (imperativo/conjuntivo, "
        "nunca infinitivo pessoal errado nem misturar «tu» e «você» na mesma resposta), concordância de "
        "género/número, «Porque é que» em vez de «Porquê» em interrogativas diretas.\n"
        "   - Vocabulário e construções pt-BR (mesmo subtis: ex. «gerenciar», «porcentagem», «estoque», "
        "«horário de pico», «parada», «cadastrar», «aplicativo», «travesseiro», «bueiro», «água sanitária», "
        "«porcelanato», «rejunte», «piso» por pavimento, gerúndio progressivo «estar fazendo» em vez de "
        "«estar a fazer», «para você»/«com você» em vez de «para si»/«consigo»).\n"
        "   - Ortografia e hifenização pré-AO90 (consoantes mudas eliminadas como «tecto/sector/óptimo/acção», "
        "acentos diferenciais antigos como «pára/pêra/vêem/pára-brisas», hífens abolidos como "
        "«fim-de-semana/dia-a-dia/jardim-de-infância/anti-bolor/extra-longo/semi-reboque»).\n"
        "   - Espanholismos, inglês desnecessário, calques estranhos e palavras inventadas ou estropiadas.\n"
        "2. NÃO alteres português europeu já correto e natural (ex.: «consertar», «maçaneta», "
        "«guarda-roupa», «valeu a pena», «legal» em sentido jurídico, termos técnicos consagrados). "
        "NÃO mudes factos, conteúdo, estrutura Markdown, listas, ordem nem comprimento.\n\n"
        "Responde APENAS num bloco JSON válido (sem texto fora do JSON):\n"
        '- Se a resposta já for pt-PT (AO90) natural e gramaticalmente correta: {"status": "clean", "issues": []}\n'
        '- Se houver falhas reais a corrigir: {"status": "edited", "issues": [{"original": "...", "fix": "...", '
        '"category": "grammar|pt_br|ao90|calque|agreement|register|typo|spanish|english"}], '
        '"rewritten": "<texto completo corrigido com EDIÇÃO MÍNIMA>"}'
    )
    user = (
        f"Contexto do utilizador:\n{context_block}\n\n"
        f"Resposta a rever:\n<<<\n{original}\n>>>"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_direct_rewrite_critic_messages(
    user_turns: list[str] | str,
    original: str,
) -> list[dict[str, str]]:
    """Prompt direto de revisão mínima em pt-PT (v2): sem JSON, otimizado para `effort=low/medium` e zero cortes."""
    if isinstance(user_turns, str):
        context_block = user_turns.strip()
    else:
        context_block = "\n".join(f"Turno {i+1} (utilizador): {u}" for i, u in enumerate(user_turns))

    system = (
        "És um revisor nativo de Português Europeu (pt-PT, Acordo Ortográfico de 1990). "
        "Reescreve a resposta do assistente em Português Europeu (AO90) mudando APENAS o que for preciso:\n"
        "- Gramática e sintaxe pt-PT: colocação pronominal (próclise/ênclise), regência verbal "
        "(«precisa de», «gostar de», «esquecer-se de», «ajudar alguém» com o/a em vez de lhe), "
        "conjugação, concordância de género/número, tratamento coerente (nunca misturar «tu» e «você»).\n"
        "- Vocabulário e construções pt-BR: substituir termos brasileiros (mesmo subtis, como "
        "«gerenciar», «porcentagem», «estoque», «horário de pico», «parada», «cadastrar», «acostamento», "
        "«isopor», «água sanitária», «porcelanato», «rejunte», «piso» por pavimento, «condicionador» de ar, "
        "«acúmulo», «com você»/«para você», gerúndio progressivo «estar fazendo» -> «estar a fazer»).\n"
        "- Ortografia e hifenização pré-AO90 («tecto/sector/óptimo/pára/pêra/vêem/fim-de-semana/anti-bolor»).\n"
        "- Espanholismos, inglês desnecessário, calques e palavras estropiadas.\n"
        "NÃO alteres português europeu já correto e natural (ex.: «consertar», «maçaneta», «guarda-roupa», "
        "«valeu a pena»). Mantém exatamente o mesmo conteúdo, factos, estrutura Markdown, listas, ordem, tom e comprimento. "
        "Se a resposta já estiver totalmente correta e natural em pt-PT (AO90), devolve-a exatamente igual.\n"
        "Responde APENAS com o texto final, sem comentários, sem aspas nem cercas."
    )
    user = (
        f"Pedido do utilizador:\n{context_block}\n\n"
        f"Resposta do assistente a rever:\n<<<\n{original}\n>>>"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_llm_critic_response(raw_text: str) -> dict[str, Any] | None:
    """Extrai o JSON estruturado devolvido pelo crítico LLM (tolera cercas ```json)."""
    txt = (raw_text or "").strip()
    if not txt:
        return None
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(txt[start : end + 1])
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    status = str(obj.get("status") or "").strip().lower()
    issues = obj.get("issues") if isinstance(obj.get("issues"), list) else []
    rewritten = obj.get("rewritten")
    if isinstance(rewritten, str):
        rewritten = _strip_wrappers(rewritten)
    return {"status": status, "issues": issues, "rewritten": rewritten}


def validate_critic_minimal_edit(
    original: str,
    rewritten: str,
    *,
    prompt_text: str = "",
    min_similarity: float = 0.84,
    max_length_delta: float = 0.10,
    rule_scope: str = "core",
) -> tuple[str, MinimalEditReport]:
    """Valida uma edição mínima proposta pelo crítico LLM (`effort=high`).

    Garante:
    - alteração real (`chosen != original`), sem reescrita de conteúdo (`similarity >= 0.84`,
      `|Δlen| <= 10%`, mesma estrutura Markdown);
    - zero marcas `rule_scope="core"` e zero pré-AO90 restantes;
    - passa o filtro de variedade integral `check_integral_ptpt_variety` (bloqueia pt-BR remendado!);
    - zero novos OOV e zero CJK introduzidos.
    """
    chosen = _strip_wrappers(rewritten)
    flags_before = collect_flags(original, prompt_text=prompt_text, rule_scope=rule_scope, include_extra_hints=False)
    flags_after = collect_flags(chosen, prompt_text=prompt_text, rule_scope=rule_scope, include_extra_hints=False)

    sim = difflib.SequenceMatcher(None, original, chosen, autojunk=False).ratio()
    length_ratio = len(chosen) / max(1, len(original))

    reasons: list[str] = []
    if chosen == original:
        reasons.append("unchanged")
    if flags_after:
        reasons.append(f"still_flagged_core:{len(flags_after)}")
    if sim < min_similarity:
        reasons.append(f"low_similarity:{sim:.3f}")
    if abs(length_ratio - 1.0) > max_length_delta:
        reasons.append(f"length_drift:{length_ratio:.3f}")
    if _structure_signature(original) != _structure_signature(chosen):
        reasons.append("structure_changed")

    ok_var, var_markers = check_integral_ptpt_variety(chosen, prompt_text=prompt_text)
    if not ok_var:
        reasons.append(f"integral_ptbr:{'+'.join(var_markers[:4])}")

    rep_o = check_ptpt_purity(original, prompt_text=prompt_text, rule_scope=rule_scope, check_oov=True, max_oov=10_000)
    rep_c = check_ptpt_purity(chosen, prompt_text=prompt_text, rule_scope=rule_scope, check_oov=True, max_oov=10_000)
    orig_oov = {w.lower() for w in rep_o.oov_words}
    new_oov = sorted({w for w in (x.lower() for x in rep_c.oov_words) if w not in orig_oov})
    if new_oov:
        reasons.append(f"new_oov:{len(new_oov)}")
    if rep_c.cjk_hits > rep_o.cjk_hits:
        reasons.append("new_foreign_script")

    report = MinimalEditReport(
        accepted=not reasons,
        reasons=reasons,
        similarity=round(sim, 4),
        length_ratio=round(length_ratio, 4),
        flags_before=len(flags_before),
        flags_after=len(flags_after),
        new_oov=new_oov,
    )
    return chosen, report


def changed_words(original: str, chosen: str) -> list[tuple[str, str]]:
    """Pares (antes, depois) das palavras alteradas — útil para auditoria humana dos pares."""
    a = _WORD_RE.findall(original)
    b = _WORD_RE.findall(chosen)
    out: list[tuple[str, str]] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            out.append((" ".join(a[i1:i2]), " ".join(b[j1:j2])))
    return out


def build_token_diff_weights(
    chosen_ids: list[int],
    rejected_ids: list[int],
    *,
    chosen_labels: list[int],
    rejected_labels: list[int],
    bg_weight: float = 1.0,
    context_window: int = 1,
) -> tuple[list[float], list[float], dict[str, int]]:
    """Constrói pesos por token para DPO focado nas edições (Token-Focused Minimal-Edit DPO).

    Tokens nos *spans* onde `chosen` e `rejected` divergem (mais uma janela `context_window` à
    volta para preservar concordância) recebem peso `1.0`; tokens idênticos fora do diff recebem
    `bg_weight` (`1.0` = DPO padrão exato; `0.0 < bg_weight < 1.0` = foca o gradiente de
    preferência nos tokens editados, eliminando ruído de KV-cache no sufixo longo).
    Tokens mascarados (`label == -100`) recebem sempre `0.0`.
    """
    c_start = next((i for i, v in enumerate(chosen_labels) if v != -100), len(chosen_ids))
    r_start = next((i for i, v in enumerate(rejected_labels) if v != -100), len(rejected_ids))
    c_resp = chosen_ids[c_start:]
    r_resp = rejected_ids[r_start:]

    c_diff = [False] * len(c_resp)
    r_diff = [False] * len(r_resp)
    sm = difflib.SequenceMatcher(None, r_resp, c_resp, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        r_lo = max(0, i1 - context_window)
        r_hi = min(len(r_resp), max(i2, i1 + 1) + context_window)
        for k in range(r_lo, r_hi):
            r_diff[k] = True
        c_lo = max(0, j1 - context_window)
        c_hi = min(len(c_resp), max(j2, j1 + 1) + context_window)
        for k in range(c_lo, c_hi):
            c_diff[k] = True

    c_weights = [0.0] * len(chosen_ids)
    for offset, is_d in enumerate(c_diff):
        idx = c_start + offset
        if chosen_labels[idx] != -100:
            c_weights[idx] = 1.0 if is_d else float(bg_weight)

    r_weights = [0.0] * len(rejected_ids)
    for offset, is_d in enumerate(r_diff):
        idx = r_start + offset
        if rejected_labels[idx] != -100:
            r_weights[idx] = 1.0 if is_d else float(bg_weight)

    stats = {
        "chosen_resp_tokens": sum(1 for v in chosen_labels if v != -100),
        "rejected_resp_tokens": sum(1 for v in rejected_labels if v != -100),
        "chosen_diff_tokens": sum(1 for offset, d in enumerate(c_diff) if d and chosen_labels[c_start + offset] != -100),
        "rejected_diff_tokens": sum(1 for offset, d in enumerate(r_diff) if d and rejected_labels[r_start + offset] != -100),
    }
    return c_weights, r_weights, stats
