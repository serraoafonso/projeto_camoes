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
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from camoes.detector.analyzer import analyze_text, strip_non_prose
from camoes.detector.ao90 import analyze_pre_ao90
from camoes.detector.ptpt_purity import check_ptpt_purity

MINIMAL_EDIT_VERSION = "0.3.0"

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
    "maçaneta": "puxador",
    "maçanetas": "puxadores",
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


def collect_flags(text: str, *, prompt_text: str = "") -> list[EditFlag]:
    """Lista deduplicada de falhas pt-PT corrigíveis numa resposta (ignora código e raciocínio)."""
    flags: list[EditFlag] = []
    seen: set[tuple[str, str]] = set()

    def _add(kind: str, matched: str, suggestion: str) -> None:
        key = (kind, matched.strip().lower())
        if not key[1] or key in seen:
            return
        seen.add(key)
        flags.append(EditFlag(kind=kind, text=matched.strip(), suggestion=suggestion.strip()))

    for m in analyze_text(text, rule_scope="all").matches:
        _add("pt_br", m.matched_text, m.suggestion_pt_pt)
    for m in analyze_pre_ao90(text).matches:
        _add("pre_ao90", m.matched_text, m.suggestion_ao90)

    rep = check_ptpt_purity(text, prompt_text=prompt_text, rule_scope="all", check_oov=False)
    for w in rep.spanish_hits:
        _add("spanish", w, "substituir pelo termo corrente em Portugal")
    for w in rep.english_hits:
        _add("english", w, "traduzir para português europeu (exceto termos técnicos consagrados)")
    for w in rep.gender_hits:
        _add("gender", w, "corrigir o género/concordância")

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
) -> tuple[str, MinimalEditReport]:
    """Valida uma reescrita de edição mínima. Devolve `(chosen_normalizado, relatório)`."""
    chosen = _strip_wrappers(rewritten)
    flags_before = collect_flags(original, prompt_text=prompt_text)
    flags_after = collect_flags(chosen, prompt_text=prompt_text)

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

    # Não pode introduzir palavras fora do dicionário pt-PT que não existiam no original.
    rep_o = check_ptpt_purity(original, prompt_text=prompt_text, check_oov=True, max_oov=10_000)
    rep_c = check_ptpt_purity(chosen, prompt_text=prompt_text, check_oov=True, max_oov=10_000)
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
