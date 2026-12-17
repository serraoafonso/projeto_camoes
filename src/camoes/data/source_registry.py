"""Registo versionado de fontes candidatas de dados (Fase 4 — `CAMÕES-35B`, `Qwen/Qwen4-35B-A3B`).

Este módulo é puro (sem rede) e testável offline. Faz três coisas:

1. Carrega o registo YAML de fontes (`configs/data/phase4_35b_sources.yaml`) com o nível de
   aprovação de cada fonte (`A` aprovado, `B` revisão, `P` pendente, `C` excluído, `E` só avaliação).
2. Classifica licenças segundo a política `Apache-2.0` limpa do projeto e compara os metadados
   atuais do Hugging Face Hub com o que está registado (deteta, p. ex., quando uma fonte
   pendente ganha licença — foi assim que `amalia-llm/ptpt-linguistics-if` passou a `A` em
   2026-12-14 — ou quando uma licença registada muda ou desaparece).
3. Calcula uma *sonda de qualidade* determinística sobre linhas de amostra de cada fonte:
   taxa de pt-BR (detetor `core` e `all`), grafia pré-AO90 por 1000 palavras, comprimento das
   respostas e repetição de perguntas dentro da mesma conversa.

A sonda é uma medição de dados, nunca um alvo de otimização (anti-Goodhart): serve para decidir
que fontes entram como *prompts*, *grounding* ou respostas-alvo, e não substitui juízes LLM nem a
leitura humana cega (Regra de Ouro 3).
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from camoes.detector import analyze_pre_ao90, analyze_text, strip_non_prose

TIERS: dict[str, str] = {
    "A": "aprovado (licença permissiva verificada + gerador limpo)",
    "B": "revisão (permissivo mas com ressalvas de proveniência/variedade/uso)",
    "P": "pendente (sem licença declarada — aguardar confirmação dos autores)",
    "C": "excluído (licença incompatível, gerador com termos restritivos ou variedade errada)",
    "E": "só avaliação (benchmark — nunca treinar; entra na descontaminação)",
}

ALLOWED_LICENSES: frozenset[str] = frozenset(
    {"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0", "cc0-1.0", "public-domain"}
)
"""Licenças compatíveis com a release `Apache-2.0` sem condições adicionais (além de atribuição)."""

REVIEW_LICENSES: frozenset[str] = frozenset({"odc-by", "openmdw-1.1", "other", "cc-by-3.0"})
"""Licenças permissivas ou personalizadas que exigem leitura caso a caso antes de treinar."""

BLOCKED_LICENSE_PREFIXES: tuple[str, ...] = (
    "cc-by-sa",
    "cc-by-nc",
    "cc-by-nd",
    "gpl",
    "agpl",
    "lgpl",
    "gemma",
    "llama",
    "openrail",
    "unknown",
)

ASSISTANT_ROLES: frozenset[str] = frozenset({"assistant", "gpt", "bot", "model", "chatbot"})
USER_ROLES: frozenset[str] = frozenset({"user", "human", "prompter"})
CHAT_LIST_KEYS: tuple[str, ...] = ("messages", "conversations", "conversation", "dialogue")


def normalize_license(raw: Any) -> str:
    """Normaliza uma licença (string, lista ou `None`) para minúsculas SPDX-like."""
    if raw is None:
        return ""
    if isinstance(raw, (list, tuple)):
        parts = sorted({normalize_license(item) for item in raw if item})
        return ",".join(p for p in parts if p)
    text = str(raw).strip().lower().replace("_", "-")
    if text.startswith("license:"):
        text = text[len("license:") :]
    return text


def classify_license(raw: Any) -> str:
    """Classifica uma licença em `allowed`, `review`, `blocked` ou `missing`.

    Licenças compostas (p. ex. `"apache-2.0,cc-by-sa-4.0"`) assumem a classe mais restritiva,
    porque o dataset mistura linhas com termos diferentes e exige filtro linha a linha.
    """
    norm = normalize_license(raw)
    if not norm:
        return "missing"
    parts = [p.strip() for p in norm.split(",") if p.strip()]
    classes = []
    for part in parts:
        if any(part.startswith(prefix) for prefix in BLOCKED_LICENSE_PREFIXES):
            classes.append("blocked")
        elif part in ALLOWED_LICENSES:
            classes.append("allowed")
        else:
            classes.append("review")
    for level in ("blocked", "review", "allowed"):
        if level in classes:
            return level
    return "missing"


@dataclass(frozen=True)
class ProbeSpec:
    """Como extrair texto de uma linha de amostra (`datasets-server` do HF Hub)."""

    config: str = "default"
    split: str = "train"
    format: str = "chat"  # chat | fields | text
    user_field: str | None = None
    assistant_field: str | None = None
    text_field: str | None = None
    where: str | None = None  # filtro SQL-like do endpoint /filter (ex.: WildChat por país)
    data_file: str | None = None  # ficheiro JSONL do repo para fallback quando o datasets-server falha


@dataclass(frozen=True)
class DataSource:
    id: str
    kind: str
    tier: str
    expected_license: str
    variety: str
    roles: tuple[str, ...]
    generator: str = ""
    notes: str = ""
    url: str = ""
    probe: ProbeSpec | None = None

    @property
    def is_hf(self) -> bool:
        return self.kind in {"hf_dataset", "hf_model"}


@dataclass
class SourceRegistry:
    version: int
    audited_at: str
    target_model: str
    sources: list[DataSource] = field(default_factory=list)

    def by_tier(self, tier: str) -> list[DataSource]:
        return [s for s in self.sources if s.tier == tier]

    def get(self, source_id: str) -> DataSource:
        for s in self.sources:
            if s.id == source_id:
                return s
        raise KeyError(source_id)


def _parse_source(raw: dict[str, Any]) -> DataSource:
    tier = str(raw.get("tier", "")).upper()
    if tier not in TIERS:
        raise ValueError(f"Fonte {raw.get('id')!r} com tier inválido: {tier!r}")
    probe_raw = raw.get("probe")
    probe = ProbeSpec(**probe_raw) if isinstance(probe_raw, dict) else None
    roles = raw.get("roles") or []
    if isinstance(roles, str):
        roles = [roles]
    return DataSource(
        id=str(raw["id"]),
        kind=str(raw.get("kind", "hf_dataset")),
        tier=tier,
        expected_license=normalize_license(raw.get("expected_license")),
        variety=str(raw.get("variety", "unknown")),
        roles=tuple(str(r) for r in roles),
        generator=str(raw.get("generator", "") or ""),
        notes=str(raw.get("notes", "") or "").strip(),
        url=str(raw.get("url", "") or ""),
        probe=probe,
    )


def load_source_registry(path: str | Path) -> SourceRegistry:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    sources = [_parse_source(item) for item in data.get("sources", [])]
    ids = [s.id for s in sources]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"Fontes duplicadas no registo: {duplicates}")
    for s in sources:
        if s.tier == "A" and classify_license(s.expected_license) != "allowed":
            raise ValueError(
                f"Fonte {s.id} está no tier A mas a licença registada "
                f"({s.expected_license!r}) não é permissiva sem ressalvas."
            )
    return SourceRegistry(
        version=int(data.get("version", 1)),
        audited_at=str(data.get("audited_at", "")),
        target_model=str(data.get("target_model", "")),
        sources=sources,
    )


# ---------------------------------------------------------------------------
# Auditoria de metadados do Hub
# ---------------------------------------------------------------------------


@dataclass
class HubFinding:
    source_id: str
    tier: str
    expected_license: str
    hub_license: str
    hub_license_class: str
    gated: Any
    last_modified: str
    status: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def hub_license_from_info(info: dict[str, Any]) -> str:
    """Extrai a licença declarada a partir do JSON de `/api/datasets/<id>` ou `/api/models/<id>`."""
    tags = [t for t in info.get("tags", []) or [] if str(t).startswith("license:")]
    if tags:
        return normalize_license(tags)
    card = info.get("cardData") or {}
    return normalize_license(card.get("license"))


def evaluate_hub_metadata(source: DataSource, info: dict[str, Any] | None) -> HubFinding:
    """Compara o registo com os metadados atuais do Hub e devolve um estado acionável."""
    if info is None:
        return HubFinding(
            source.id, source.tier, source.expected_license, "", "missing", None, "",
            "unreachable", "Não foi possível obter metadados do Hub (removido, privado ou rede).",
        )
    hub_lic = hub_license_from_info(info)
    hub_class = classify_license(hub_lic)
    gated = info.get("gated")
    last_mod = str(info.get("lastModified", "") or "")

    if source.tier == "P":
        if hub_class == "allowed":
            status, msg = "license_now_available", (
                f"Fonte pendente ganhou licença permissiva ({hub_lic}). Rever cartão e promover a A/B."
            )
        elif hub_class in {"review", "blocked"}:
            status, msg = "license_now_declared", (
                f"Fonte pendente declarou licença {hub_lic!r} ({hub_class}). Rever compatibilidade."
            )
        else:
            status, msg = "still_pending", "Continua sem licença declarada no Hub."
    elif hub_lic != source.expected_license:
        if not hub_lic:
            status, msg = "license_removed", (
                f"Registo diz {source.expected_license!r} mas o Hub já não declara licença."
            )
        else:
            status, msg = "license_changed", (
                f"Licença no Hub ({hub_lic!r}) difere do registo ({source.expected_license!r})."
            )
    elif source.tier == "A" and hub_class != "allowed":
        status, msg = "policy_violation", f"Tier A com licença {hub_lic!r} ({hub_class})."
    else:
        status, msg = "ok", "Metadados coerentes com o registo."

    if gated not in (False, None) and status == "ok":
        status, msg = "gated", f"Dataset com acesso condicionado ({gated}); confirmar termos."
    return HubFinding(
        source.id, source.tier, source.expected_license, hub_lic, hub_class, gated, last_mod,
        status, msg,
    )


# ---------------------------------------------------------------------------
# Extração de texto e sonda de qualidade
# ---------------------------------------------------------------------------


def _turn_role_and_content(turn: Any) -> tuple[str, str]:
    if not isinstance(turn, dict):
        return "", ""
    role = str(turn.get("role") or turn.get("from") or turn.get("speaker") or "").strip().lower()
    content = turn.get("content", turn.get("value", turn.get("text", "")))
    if isinstance(content, list):  # conteúdo multimodal: juntar só as partes de texto
        content = " ".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    return role, str(content or "")


def split_row_turns(row: dict[str, Any], spec: ProbeSpec) -> tuple[list[str], list[str]]:
    """Devolve `(user_turns, assistant_turns)` de uma linha segundo o `ProbeSpec`.

    No formato `text` (documentos de *grounding*), o texto é tratado como "assistente" para efeitos
    de medição de variedade/ortografia, e não há turnos de utilizador.
    """
    if spec.format == "text":
        key = spec.text_field or "text"
        return [], [str(row.get(key) or "")]
    if spec.format == "fields":
        users = [str(row.get(spec.user_field) or "")] if spec.user_field else []
        assistants = [str(row.get(spec.assistant_field) or "")] if spec.assistant_field else []
        return users, assistants
    if spec.format != "chat":
        raise ValueError(f"Formato de sonda desconhecido: {spec.format!r}")

    turns: list[Any] = []
    for key in CHAT_LIST_KEYS:
        if isinstance(row.get(key), list):
            turns = row[key]
            break
    users: list[str] = []
    assistants: list[str] = []
    for turn in turns:
        role, content = _turn_role_and_content(turn)
        if role in ASSISTANT_ROLES:
            assistants.append(content)
        elif role in USER_ROLES:
            users.append(content)
    return users, assistants


@dataclass
class ProbeStats:
    rows: int
    rows_with_assistant_text: int
    assistant_turns: int
    total_words: int
    pt_br_rows_core_pct: float
    pt_br_rows_all_pct: float
    pt_br_any_hit_rows_pct: float
    pt_br_turns_core_pct: float
    mean_pt_br_score_core: float
    pre_ao90_hits: int
    pre_ao90_per_1k_words: float
    pre_ao90_rows_pct: float
    median_assistant_words: float
    short_answer_turns_pct: float
    repeated_user_turn_rows_pct: float
    rows_with_user_text: int
    user_pt_br_rows_all_pct: float
    user_pt_br_any_hit_rows_pct: float
    top_pt_br_categories: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def probe_rows(
    rows: list[dict[str, Any]],
    spec: ProbeSpec,
    *,
    short_answer_words: int = 5,
) -> ProbeStats:
    """Calcula estatísticas determinísticas de variedade, ortografia e forma das respostas."""
    n_rows = len(rows)
    rows_with_text = 0
    assistant_turns = 0
    total_words = 0
    pt_br_rows_core = 0
    pt_br_rows_all = 0
    pt_br_any_rows = 0
    pt_br_turns_core = 0
    user_rows = 0
    user_pt_br_rows = 0
    user_any_rows = 0
    score_sum = 0.0
    ao90_hits = 0
    ao90_rows = 0
    lengths: list[int] = []
    short_turns = 0
    repeated_rows = 0
    categories: dict[str, int] = {}

    for row in rows:
        users, assistants = split_row_turns(row, spec)
        assistants = [a for a in assistants if a and a.strip()]
        norm_users = [" ".join(u.lower().split()) for u in users if u and u.strip()]
        if len(norm_users) != len(set(norm_users)):
            repeated_rows += 1
        if norm_users:
            # Pedidos do utilizador medidos à parte: decidem se a fonte serve como `prompts`
            # mesmo quando as respostas originais (ex.: GPT-4 no WildChat) estão em pt-BR.
            user_rows += 1
            user_results = [analyze_text(u, rule_scope="all") for u in users if u and u.strip()]
            user_pt_br_rows += int(any(r.is_pt_br for r in user_results))
            user_any_rows += int(any(r.hit_count > 0 for r in user_results))
        if not assistants:
            continue
        rows_with_text += 1
        row_core = False
        row_all = False
        row_any = False
        row_ao90 = 0
        for text in assistants:
            assistant_turns += 1
            core = analyze_text(text, rule_scope="core")
            full = analyze_text(text, rule_scope="all")
            ao90 = analyze_pre_ao90(text)
            words = core.word_count
            total_words += words
            lengths.append(len(strip_non_prose(text).split()))
            if lengths[-1] < short_answer_words:
                short_turns += 1
            score_sum += core.pt_br_score
            if core.is_pt_br:
                pt_br_turns_core += 1
                row_core = True
            if full.is_pt_br:
                row_all = True
            if full.hit_count > 0:
                row_any = True
            for cat, count in full.category_counts.items():
                categories[cat] = categories.get(cat, 0) + count
            row_ao90 += ao90.hit_count
        pt_br_rows_core += int(row_core)
        pt_br_rows_all += int(row_all)
        pt_br_any_rows += int(row_any)
        ao90_hits += row_ao90
        ao90_rows += int(row_ao90 > 0)

    def pct(num: int, den: int) -> float:
        return round(100.0 * num / den, 2) if den else 0.0

    top = dict(sorted(categories.items(), key=lambda kv: (-kv[1], kv[0]))[:6])
    return ProbeStats(
        rows=n_rows,
        rows_with_assistant_text=rows_with_text,
        assistant_turns=assistant_turns,
        total_words=total_words,
        pt_br_rows_core_pct=pct(pt_br_rows_core, rows_with_text),
        pt_br_rows_all_pct=pct(pt_br_rows_all, rows_with_text),
        pt_br_any_hit_rows_pct=pct(pt_br_any_rows, rows_with_text),
        pt_br_turns_core_pct=pct(pt_br_turns_core, assistant_turns),
        mean_pt_br_score_core=round(score_sum / assistant_turns, 4) if assistant_turns else 0.0,
        pre_ao90_hits=ao90_hits,
        pre_ao90_per_1k_words=round(1000.0 * ao90_hits / total_words, 3) if total_words else 0.0,
        pre_ao90_rows_pct=pct(ao90_rows, rows_with_text),
        median_assistant_words=float(statistics.median(lengths)) if lengths else 0.0,
        short_answer_turns_pct=pct(short_turns, assistant_turns),
        repeated_user_turn_rows_pct=pct(repeated_rows, n_rows),
        rows_with_user_text=user_rows,
        user_pt_br_rows_all_pct=pct(user_pt_br_rows, user_rows),
        user_pt_br_any_hit_rows_pct=pct(user_any_rows, user_rows),
        top_pt_br_categories=top,
    )


def probe_verdict(stats: ProbeStats, *, roles: tuple[str, ...] = ()) -> str:
    """Veredito qualitativo e conservador para orientar o uso da fonte.

    - `limpo`: < 5% linhas pt-BR (all) e < 0,5 hits pré-AO90 / 1k palavras.
    - `pt-BR dominante`: > 40% linhas classificadas pt-BR (all) **ou** > 50% linhas com pelo menos
      uma marca pt-BR — o detetor é conservador (limiar + peso mínimo), por isso a taxa de
      "qualquer marca" complementa a classificação binária. Usar no máximo como prompts traduzidos.
    - `pré-AO90`: > 2 hits / 1k palavras — nunca como resposta-alvo sem ortogonalização AO90.
    - `respostas telegráficas`: > 30% turnos curtos — usar como factos/prompts, regenerar respostas.
    """
    if stats.rows_with_assistant_text == 0:
        return "sem texto"
    flags: list[str] = []
    if stats.pt_br_rows_all_pct > 40.0 or stats.pt_br_any_hit_rows_pct > 50.0:
        flags.append("pt-BR dominante")
    elif stats.pt_br_rows_all_pct >= 5.0:
        flags.append("pt-BR residual")
    if stats.pre_ao90_per_1k_words > 2.0:
        flags.append("pré-AO90")
    elif stats.pre_ao90_per_1k_words >= 0.5:
        flags.append("pré-AO90 residual")
    if stats.short_answer_turns_pct > 30.0 and "grounding" not in roles:
        flags.append("respostas telegráficas")
    if stats.repeated_user_turn_rows_pct > 20.0:
        flags.append("perguntas repetidas")
    return ", ".join(flags) if flags else "limpo"
