"""Motor reutilizável de recolha, limpeza, proveniência e controlo de qualidade (Fase 4).

Este módulo é puro (sem chamadas de rede) e testável offline. Define o esquema canónico de
registos recolhidos para o `CAMÕES-35B` (`Qwen/Qwen4-35B-A3B`) e impõe os invariantes de
qualidade e proveniência legal do projeto:

1. **Proveniência obrigatória por linha:** `source`, `license`, `tier` (`A` ou `B` — bloqueia
   programaticamente `C`, `P` e `E`), `pillar`, `role`, `domain`, `retrieved_at`.
2. **Medição determinística de qualidade em todos os registos:** contagem de palavras, detetor
   pt-BR (`core` e `all`), regressão ortográfica pré-AO90 (`ao90.py`) e filtro leve de idioma
   português (rejeita linhas residuais em italiano/francês/inglês detetadas em corpora OPUS/web).
3. **Deduplicação e proteção básica de PII:** deduplicação por impressão digital normalizada e
   deteção de emails, telemóveis PT, IBAN e NIF em pedidos de utilizadores reais.
4. **Respeito pelo conteúdo metalinguístico:** fontes como `amalia-llm/ptpt-linguistics-if` ou
   pares ortográficos `TigreGotico/desacordo_ortografico` podem declarar `skip_variety_gate=True`
   para não serem mutiladas pelos filtros automáticos.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from camoes.data.source_registry import classify_license, normalize_license
from camoes.detector import analyze_pre_ao90, analyze_text

ALLOWED_COLLECTION_TIERS: frozenset[str] = frozenset({"A", "B"})

PILLARS: dict[str, str] = {
    "portugal_knowledge": "Conhecimento enciclopédico estruturado sobre Portugal (Wikidata CC0)",
    "portugal_culture_heritage": "Cultura, património, geografia, museus, turismo e narrativa pt-PT",
    "portuguese_language_ao90": "Língua portuguesa europeia, linguística humana, ortografia AO90 e léxico",
    "portugal_institutions_law": "Legislação oficial portuguesa, jurisprudência STJ e administração pública",
    "portugal_parliament_civic": "Debates da Assembleia da República, cidadania e discurso cívico pt-PT",
    "ptpt_web_grounding": "Documentos web/PDF educativos e temáticos de Portugal em pt-PT limpo (AO90)",
    "ptpt_authentic_prompts": "Pedidos reais e perguntas autênticas de utilizadores em pt-PT",
    "portugal_everyday_seeds": "Sementes multi-turno curadas sobre Portugal, regiões, língua e quotidiano",
    "technical_replay_prompts": "Cenários de replay técnico (ferramentas, matemática, código, IF multi-turno — Regra 2)",
    "safety_ptpt_seeds": "Sementes calibradas de segurança e pedidos benignos limítrofes em pt-PT (Bloco G)",
}

_PT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "ao", "aos", "as", "com", "como", "da", "das", "de", "do", "dos", "e", "em", "entre",
        "foi", "mais", "na", "nas", "no", "nos", "não", "o", "os", "ou", "para", "pela", "pelo",
        "por", "que", "se", "sem", "ser", "seu", "sua", "são", "também", "tem", "um", "uma", "é",
    }
)

_NON_PT_MARKERS: frozenset[str] = frozenset(
    {
        "the", "and", "with", "from", "this", "that", "which", "were", "have",  # en
        "degli", "della", "delle", "dello", "nella", "nelle", "questo", "sono", "anche",  # it
        "les", "des", "dans", "avec", "pour", "sont", "cette", "nous", "vous", "parmi",  # fr
        "der", "die", "und", "mit", "für", "nicht", "sind", "auch", "werden",  # de
        "los", "las", "del", "pero", "donde", "también", "según", "hacia", "sobre",  # es (strict subset below)
    }
)
_STRICT_NON_PT: frozenset[str] = frozenset(
    {
        "the", "and", "with", "which", "were", "have", "their", "would",
        "degli", "della", "delle", "dello", "nella", "nelle", "questo", "questa", "anche", "all'esterno",
        "dans", "avec", "pour", "cette", "nous", "vous", "parmi", "ainsi", "être",
        "und", "nicht", "sind", "auch", "werden", "durch", "über",
        "pero", "donde", "también", "según", "hacia", "ciudad", "españa", "había", "está",
    }
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IBAN_PT_RE = re.compile(r"\bPT50[\s-]?(?:\d[\s-]?){21}\b", re.I)
_PHONE_PT_RE = re.compile(r"(?<!\d)(?:\+351[\s.-]?|00351[\s.-]?)?(?:9[1236]\d|2\d{2})[\s.-]?\d{3}[\s.-]?\d{3}(?!\d)")
_NIF_RE = re.compile(r"\b(?:nif|contribuinte)\s*[:#-]?\s*\d{9}\b", re.I)
_URL_RE = re.compile(r"https?://\S+")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ']+")


def clean_text(text: Any) -> str:
    """Normaliza texto UTF-8 (NFC), remove caracteres de controlo e espaços supérfluos."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = s.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    s = _CTRL_RE.sub("", s)
    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in s.split("\n")]
    s = "\n".join(lines)
    s = _MULTI_NEWLINE_RE.sub("\n\n", s)
    return s.strip()


def looks_portuguese(text: str, *, min_words: int = 6) -> bool:
    """Heurística leve para garantir que o texto é português e rejeitar ruído EN/IT/FR/DE/ES."""
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if len(words) < min_words:
        return False
    pt_hits = sum(1 for w in words if w in _PT_STOPWORDS)
    foreign_hits = sum(1 for w in words if w in _STRICT_NON_PT)
    # Exigir presença mínima de palavras funcionais portuguesas e predominância clara sobre outras línguas
    if pt_hits == 0:
        return False
    if foreign_hits >= 2 and foreign_hits >= pt_hits:
        return False
    if len(words) >= 15 and (pt_hits / len(words)) < 0.08:
        return False
    return True


def detect_and_scrub_pii(text: str) -> tuple[str, list[str]]:
    """Deteta e mascara PII comum em pedidos reais (email, telefone PT, IBAN PT, NIF)."""
    found: list[str] = []
    out = text
    if _EMAIL_RE.search(out):
        found.append("email")
        out = _EMAIL_RE.sub("[EMAIL]", out)
    if _IBAN_PT_RE.search(out):
        found.append("iban_pt")
        out = _IBAN_PT_RE.sub("[IBAN]", out)
    if _NIF_RE.search(out):
        found.append("nif_pt")
        out = _NIF_RE.sub("NIF [REDACTED]", out)
    if _PHONE_PT_RE.search(out):
        found.append("phone_pt")
        out = _PHONE_PT_RE.sub("[TELEFONE]", out)
    return out, found


def text_fingerprint(text: str) -> str:
    """Impressão digital normalizada para deduplicação exata e quase-exata."""
    norm = re.sub(r"[^a-z0-9à-öø-ÿ]+", " ", unicodedata.normalize("NFC", text).lower()).strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def score_quality(text: str) -> dict[str, Any]:
    """Mede qualidade determinística (pt-BR core/all + pré-AO90 + comprimento) num texto."""
    core = analyze_text(text, rule_scope="core")
    full = analyze_text(text, rule_scope="all")
    ao90 = analyze_pre_ao90(text)
    wc = core.word_count
    ao90_per_1k = round(1000.0 * ao90.hit_count / wc, 3) if wc else 0.0
    return {
        "word_count": wc,
        "char_count": len(text),
        "pt_br_core": bool(core.is_pt_br),
        "pt_br_all": bool(full.is_pt_br),
        "pt_br_hits": int(full.hit_count),
        "pre_ao90_hits": int(ao90.hit_count),
        "pre_ao90_per_1k": ao90_per_1k,
        "is_clean_ptpt": not full.is_pt_br and full.hit_count == 0,
        "is_clean_ao90": ao90.hit_count == 0,
    }


@dataclass
class CollectedRecord:
    """Registo canónico recolhido para o corpus da Fase 4."""

    id: str
    pillar: str
    role: str
    domain: str
    text: str
    source: str
    license: str
    tier: str
    retrieved_at: str
    title: str = ""
    prompt: str = ""
    response: str = ""
    turns: list[dict[str, str]] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)
    url: str = ""
    meta_linguistic: bool = False
    quality: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Omitir campos opcionais vazios para manter os JSONL compactos e legíveis
        for opt in ("title", "prompt", "response", "url"):
            if not d[opt]:
                d.pop(opt)
        if not d["turns"]:
            d.pop("turns")
        if not d["facts"]:
            d.pop("facts")
        if not d["meta_linguistic"]:
            d.pop("meta_linguistic")
        return d


def make_record(
    *,
    pillar: str,
    role: str,
    domain: str,
    text: str,
    source: str,
    license_id: str,
    tier: str,
    title: str = "",
    prompt: str = "",
    response: str = "",
    turns: list[dict[str, str]] | None = None,
    facts: dict[str, Any] | None = None,
    url: str = "",
    meta_linguistic: bool = False,
    retrieved_at: str | None = None,
    id_seed: str | None = None,
) -> CollectedRecord:
    """Cria um `CollectedRecord` validando tier, pilar, licença e métricas de qualidade."""
    if pillar not in PILLARS:
        raise ValueError(f"Pilar inválido: {pillar!r}. Esperado um de {sorted(PILLARS)}")
    tier_u = tier.strip().upper()
    if tier_u not in ALLOWED_COLLECTION_TIERS:
        raise ValueError(
            f"Tier {tier_u!r} proibido na recolha de treino ({source}); apenas A ou B são permitidos."
        )
    norm_lic = normalize_license(license_id)
    lic_class = classify_license(norm_lic)
    if lic_class == "blocked":
        raise ValueError(f"Licença bloqueada ({norm_lic!r}) na fonte {source!r}.")
    if tier_u == "A" and lic_class != "allowed":
        raise ValueError(f"Fonte Tier A {source!r} exige licença permissiva limpa, obteve {norm_lic!r}.")

    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError(f"Registo vazio na fonte {source!r}.")

    slug = re.sub(r"[^a-z0-9]+", "_", source.lower()).strip("_")[:36]
    h_in = f"{pillar}|{source}|{id_seed or cleaned[:400]}"
    rec_id = f"{pillar[:4]}_{slug}_{hashlib.sha1(h_in.encode('utf-8')).hexdigest()[:12]}"
    ts = retrieved_at or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    qual = score_quality(cleaned)

    return CollectedRecord(
        id=rec_id,
        pillar=pillar,
        role=role,
        domain=domain,
        text=cleaned,
        source=source,
        license=norm_lic,
        tier=tier_u,
        retrieved_at=ts,
        title=clean_text(title),
        prompt=clean_text(prompt),
        response=clean_text(response),
        turns=turns or [],
        facts=facts or {},
        url=url.strip(),
        meta_linguistic=meta_linguistic,
        quality=qual,
    )


def deduplicate_records(records: Iterable[CollectedRecord | dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Deduplica registos por impressão digital normalizada do texto principal."""
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    dropped = 0
    for rec in records:
        d = rec.to_dict() if isinstance(rec, CollectedRecord) else dict(rec)
        fp = text_fingerprint(d.get("text", ""))
        if not fp or fp in seen:
            dropped += 1
            continue
        seen.add(fp)
        kept.append(d)
    return kept, dropped


def write_jsonl(path: str | Path, records: Iterable[CollectedRecord | dict[str, Any]]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with p.open("w", encoding="utf-8") as fh:
        for rec in records:
            d = rec.to_dict() if isinstance(rec, CollectedRecord) else rec
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    out: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def summarize_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Calcula estatísticas agregadas de qualidade, licenças, domínios e fontes."""
    by_pillar: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    by_license: Counter[str] = Counter()
    by_tier: Counter[str] = Counter()
    by_domain: Counter[str] = Counter()
    by_role: Counter[str] = Counter()

    n = 0
    total_words = 0
    pt_br_core_n = 0
    pt_br_all_n = 0
    pre_ao90_rows = 0
    pre_ao90_hits = 0
    meta_n = 0

    for r in records:
        n += 1
        by_pillar[r.get("pillar", "unknown")] += 1
        by_source[r.get("source", "unknown")] += 1
        by_license[r.get("license", "unknown")] += 1
        by_tier[r.get("tier", "?")] += 1
        by_domain[r.get("domain", "unknown")] += 1
        by_role[r.get("role", "unknown")] += 1
        q = r.get("quality") or {}
        total_words += int(q.get("word_count", 0))
        if r.get("meta_linguistic"):
            meta_n += 1
            continue
        if q.get("pt_br_core"):
            pt_br_core_n += 1
        if q.get("pt_br_all"):
            pt_br_all_n += 1
        hits = int(q.get("pre_ao90_hits", 0))
        if hits > 0:
            pre_ao90_rows += 1
            pre_ao90_hits += hits

    non_meta = max(1, n - meta_n)
    return {
        "total_records": n,
        "meta_linguistic_records": meta_n,
        "total_words": total_words,
        "mean_words_per_record": round(total_words / max(1, n), 1),
        "pt_br_core_pct": round(100.0 * pt_br_core_n / non_meta, 2),
        "pt_br_all_pct": round(100.0 * pt_br_all_n / non_meta, 2),
        "pre_ao90_rows_pct": round(100.0 * pre_ao90_rows / non_meta, 2),
        "pre_ao90_hits": pre_ao90_hits,
        "pre_ao90_per_1k_words": round(1000.0 * pre_ao90_hits / max(1, total_words), 3),
        "by_pillar": dict(by_pillar.most_common()),
        "by_source": dict(by_source.most_common()),
        "by_license": dict(by_license.most_common()),
        "by_tier": dict(by_tier.most_common()),
        "by_role": dict(by_role.most_common()),
        "by_domain": dict(by_domain.most_common()),
    }
