#!/usr/bin/env python3
"""Gerador determinístico de pares DPO por injeção controlada de erros gramaticais e de registo (Proposta 4, Ciclo 3).

Em vez de pedir a um crítico que encontre erros (31% cobertura na Proposta 1), parte de respostas
*on-policy* já limpas em Português Europeu (AO90) e injeta 1 erro cirúrgico, realista e inequivocamente
errado em pt-PT nas categorias que dominam ~59% das falhas reais da auditoria (`docs/PHASE5_V02_BLIND_AUDIT.md`):
  1. `gender_agreement` — concordância de género artigo/determinante + substantivo inequívoco
  2. `imperative_neg` — imperativo negativo no presente do indicativo («Não fazes», «Não usas», «Não tomas»)
  3. `clitic_proclisis` — violação de próclise obrigatória após atrator («que encontra-se», «não preocupa-se»)
  4. `regencia` — queda/troca de preposição obrigatória («precisas fazer», «lembra-te que», «chegar em casa»)
  5. `subjunctive_mood` — indicativo após conjunção que exige conjuntivo («caso queres», «embora é», «para que podes»)
  6. `tu_voce_mix` — quebra de tratamento num texto estritamente coerente («tu» único ou formal único)
  7. `por_que_interrogative` — erro ortográfico/sintático de «Porque é que» → «Porquê que» / «Por que»

Proteções anti-ruído e anti-contaminação:
  - Só aceita respostas-base 100% limpas nos detetores (`pt-BR all == 0`, `pre-AO90 == 0`, `ptpt_purity` sem
    CJK/espanhol/inglês/género, sem mistura prévia tu/você, sem truncagem e sem blocos de código dominantes).
  - Descontaminação estrita de 13-grams e 8-grams contra `P3B3`, `camoes_eval_60`, `camoes_eval_100` e a régua.
  - Nunca injeta dentro de blocos de código, aspas literais ou URLs.
  - Exporta automaticamente uma amostra estratificada de 100 pares (`qa_sample_100.json`) para leitura
    integral por agentes Neon High (exigência do plano: >= 95/100 certos na resposta inteira!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camoes.detector import analyze_pre_ao90, analyze_text  # noqa: E402
from camoes.detector.ptpt_purity import check_ptpt_purity  # noqa: E402
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT  # noqa: E402

# ---------------------------------------------------------------------------
# Regras cirúrgicas de injeção de erros gramaticais inequívocos em pt-PT
# Cada regra: (regex_pattern, replacement_fn_or_str, label)
# ---------------------------------------------------------------------------

_MASC_NOUNS = (
    "bloqueio|reembolso|simulador|contrato|documento|processo|sistema|problema|serviço|pedido|prazo|"
    "pagamento|cartão|registo|resultado|custo|risco|efeito|impacto|cuidado|tempo|passo|contacto|"
    "conselho|exemplo|ponto|modelo|programa|plano|banco|texto|livro|filme|carro|telemóvel|acesso|"
    "apoio|controlo|equilíbrio|tratamento|aumento|desconto|orçamento|arrendamento|condomínio|"
    "certificado|imposto|salário|rendimento|mercado|produto|equipamento|aparelho|problema|assunto"
)
_FEM_NOUNS = (
    "solução|decisão|opção|informação|situação|questão|condição|proteção|atenção|explicação|"
    "alteração|redução|avaliação|garantia|fatura|conta|morada|reclamação|empresa|escola|família|"
    "saúde|casa|cidade|água|energia|temperatura|segurança|qualidade|quantidade|velocidade|diferença|"
    "vantagem|desvantagem|dificuldade|possibilidade|necessidade|importância|experiência|receita|"
    "mistura|limpeza|cozinha|janela|porta|parede|estrada|viagem|consulta|declaração|inscrição|"
    "transferência|reserva|encomenda|entrega|mensagem|resposta|pergunta|lista|regra|medida|taxa"
)

_MASC_TO_FEM_DET = {"o": "a", "um": "uma", "este": "esta", "esse": "essa", "aquele": "aquela", "do": "da", "no": "na", "ao": "à"}
_FEM_TO_MASC_DET = {"a": "o", "uma": "um", "esta": "este", "essa": "esse", "aquela": "aquele", "da": "do", "na": "no", "à": "ao"}


def _preserve_case(orig: str, repl: str) -> str:
    if orig.isupper():
        return repl.upper()
    if orig[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def _make_gender_masc_err(m: re.Match[str]) -> str:
    det, noun = m.group(1), m.group(2)
    return f"{_preserve_case(det, _MASC_TO_FEM_DET[det.lower()])} {noun}"


def _make_gender_fem_err(m: re.Match[str]) -> str:
    det, noun = m.group(1), m.group(2)
    return f"{_preserve_case(det, _FEM_TO_MASC_DET[det.lower()])} {noun}"


INJECTION_RULES: dict[str, list[tuple[re.Pattern[str], Any, str]]] = {
    "gender_agreement": [
        (re.compile(rf"\b(o|um|este|esse|aquele|do|no|ao)\s+({_MASC_NOUNS})\b", re.IGNORECASE), _make_gender_masc_err, "masc_as_fem"),
        (re.compile(rf"\b(a|uma|esta|essa|aquela|da|na|à)\s+({_FEM_NOUNS})\b", re.IGNORECASE), _make_gender_fem_err, "fem_as_masc"),
    ],
    "imperative_neg": [
        (re.compile(r"\b(não)\s+(uses)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'usas')}", "nao_uses"),
        (re.compile(r"\b(não)\s+(faças)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'fazes')}", "nao_facas"),
        (re.compile(r"\b(não)\s+(deixes)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'deixas')}", "nao_deixes"),
        (re.compile(r"\b(não)\s+(te\s+esqueças)\b", re.IGNORECASE), lambda m: f"{m.group(1)} te esqueces", "nao_te_esquecas"),
        (re.compile(r"\b(não)\s+(tomes)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'tomas')}", "nao_tomes"),
        (re.compile(r"\b(não)\s+(forces)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'forças')}", "nao_forces"),
        (re.compile(r"\b(não)\s+(compres)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'compras')}", "nao_compres"),
        (re.compile(r"\b(não)\s+(digas)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'dizes')}", "nao_digas"),
        (re.compile(r"\b(não)\s+(coloques)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'colocas')}", "nao_coloques"),
        (re.compile(r"\b(não)\s+(mistures)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'misturas')}", "nao_mistures"),
        (re.compile(r"\b(não)\s+(apliques)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'aplicas')}", "nao_apliques"),
        (re.compile(r"\b(não)\s+(tentes)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'tentas')}", "nao_tentes"),
        (re.compile(r"\b(não)\s+(percas)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'perdes')}", "nao_percas"),
        (re.compile(r"\b(não)\s+(ponhas)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'pões')}", "nao_ponhas"),
        (re.compile(r"\b(não)\s+(escolhas)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'escolhes')}", "nao_escolhas"),
        (re.compile(r"\b(não)\s+(ignores)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'ignoras')}", "nao_ignores"),
        (re.compile(r"\b(não)\s+(laves)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'lavas')}", "nao_laves"),
        (re.compile(r"\b(não)\s+(assines)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'assinas')}", "nao_assines"),
        (re.compile(r"\b(não)\s+(hesites)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'hesitas')}", "nao_hesites"),
        (re.compile(r"\b(não)\s+(encha)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'enche')}", "nao_encha"),
        (re.compile(r"\b(não)\s+(use)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'usa')}", "nao_use"),
        (re.compile(r"\b(não)\s+(deixe)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'deixa')}", "nao_deixe"),
        (re.compile(r"\b(não)\s+(faça)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'faz')}", "nao_faca"),
        (re.compile(r"\b(não)\s+(coloque)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {_preserve_case(m.group(2), 'coloca')}", "nao_coloque"),
    ],
    "clitic_proclisis": [
        (
            re.compile(
                r"\b(que|não|nunca|também|já|onde|quando|porque|se)\s+(se|te|me|lhe|nos)\s+"
                r"(encontra|trata|pode|deve|torna|chama|aplica|mantém|permite|preocupe|preocupes|esqueça|esqueças|"
                r"sente|sentes|sentires|consegue|usa|faz|verifica|adapta|refere|mostra|liga|destaca|recomenda|ajuda)\b",
                re.IGNORECASE,
            ),
            lambda m: f"{m.group(1)} {m.group(3)}-{m.group(2).lower()}",
            "proclisis_to_enclisis",
        ),
    ],
    "regencia": [
        (re.compile(r"\b(precisas|precisa|precisam|precisamos)\s+de\s+(fazer|ter|ir|ver|usar|verificar|confirmar|levar|pagar|pedir|enviar|saber|esperar|mudar|escolher|manter|evitar|tratar|ligar|garantir|apresentar|contactar|resolver|preparar|comprar|guardar)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {m.group(2)}", "drop_de_precisar"),
        (re.compile(r"\b(lembra-te|lembre-se|certifica-te|certifique-se|assegura-te|assegure-se)\s+de\s+que\b", re.IGNORECASE), lambda m: f"{m.group(1)} que", "drop_de_que"),
        (re.compile(r"\b(trata-se)\s+de\s+(um|uma|o|a)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {m.group(2)}", "drop_de_trata_se"),
        (re.compile(r"\b(consiste)\s+em\s+([a-záéíóúâêôãõç]+)\b", re.IGNORECASE), lambda m: f"{m.group(1)} de {m.group(2)}", "consiste_de"),
        (re.compile(r"\b(chegar|chegas|chega)\s+a\s+(casa|Portugal|Lisboa|tempo)\b", re.IGNORECASE), lambda m: f"{m.group(1)} em {m.group(2)}", "chegar_em"),
        (re.compile(r"\b(ajudar-te|ajudá-lo|ajudá-la|ajuda-te)\s+a\s+(encontrar|escolher|resolver|perceber|preparar|organizar|decidir|evitar|melhorar|planear)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {m.group(2)}", "drop_a_ajudar"),
        (re.compile(r"\b(começar|começa|comece|continuar|continua|continue)\s+a\s+(usar|fazer|sentir|notar|ver|trabalhar|treinar|poupar|aplicar|cozinhar)\b", re.IGNORECASE), lambda m: f"{m.group(1)} {m.group(2)}", "drop_a_comecar"),
    ],
    "subjunctive_mood": [
        (re.compile(r"\b(caso|embora|mesmo que|ainda que|para que|antes que)\s+(seja)\b", re.IGNORECASE), lambda m: f"{m.group(1)} é", "subj_seja_e"),
        (re.compile(r"\b(caso|embora|mesmo que|ainda que|para que)\s+(tenha)\b", re.IGNORECASE), lambda m: f"{m.group(1)} tem", "subj_tenha_tem"),
        (re.compile(r"\b(caso|embora|mesmo que|ainda que|para que)\s+(tenhas)\b", re.IGNORECASE), lambda m: f"{m.group(1)} tens", "subj_tenhas_tens"),
        (re.compile(r"\b(caso|para que|antes que)\s+(possa)\b", re.IGNORECASE), lambda m: f"{m.group(1)} pode", "subj_possa_pode"),
        (re.compile(r"\b(caso|para que|antes que)\s+(possas)\b", re.IGNORECASE), lambda m: f"{m.group(1)} podes", "subj_possas_podes"),
        (re.compile(r"\b(caso)\s+(queiras)\b", re.IGNORECASE), lambda m: f"{m.group(1)} queres", "caso_queiras"),
        (re.compile(r"\b(caso)\s+(queira)\b", re.IGNORECASE), lambda m: f"{m.group(1)} quer", "caso_queira"),
        (re.compile(r"\b(caso)\s+(precises)\b", re.IGNORECASE), lambda m: f"{m.group(1)} precisas", "caso_precises"),
        (re.compile(r"\b(caso)\s+(precise)\b", re.IGNORECASE), lambda m: f"{m.group(1)} precisa", "caso_precise"),
        # NOTA (QA v1, 100 pares): `se fores/quiseres/tiveres/puderes -> se vais/queres/tens/podes` foram REMOVIDAS
        # porque `se + presente do indicativo` é gramatical em condicionais factuais/de intenção em pt-PT (0/12
        # aprovadas no QA integral) e `fores` (ser vs ir) gera homografia disparatada («se vais cliente»).
        (re.compile(r"\b(evitar|impedir|garantir)\s+que\s+(a\s+água|o\s+calor|a\s+humidade|o\s+problema|o\s+ar|a\s+massa)\s+(entre|saia|passe|fique|seque|queime|estrague|aumente)\b", re.IGNORECASE),
         lambda m: f"{m.group(1)} que {m.group(2)} " + {"entre": "entra", "saia": "sai", "passe": "passa", "fique": "fica", "seque": "seca", "queime": "queima", "estrague": "estraga", "aumente": "aumenta"}[m.group(3).lower()],
         "que_indicative"),
    ],
    "por_que_interrogative": [
        (re.compile(r"\b(Porque é que)\b"), "Porquê que", "porque_e_que_to_porque_que"),
        (re.compile(r"\b(porque é que)\b"), "porquê que", "porque_e_que_lower"),
        (re.compile(r"([?.!:\n]\s*)(Porque)\s+(é|funciona|acontece|deves|deve|importa|vale|convém)\b"), lambda m: f"{m.group(1)}Porquê {m.group(3)}", "porque_header_to_porque_accent"),
    ],
}

# Regras exclusivas de mistura de tratamento (só aplicam quando o texto inteiro é estritamente 1 registo!)
_TU_MARKERS = re.compile(r"\b(podes|deves|tens|queres|precisas|estás|vais|teu|tua|teus|tuas|contigo|diz-me|experimenta|verifica|confirma)\b", re.IGNORECASE)
_FORMAL_MARKERS = re.compile(r"\b(verifique|confirme|evite|escolha|tente|procure|mantenha|experimente|consigo|diga-me|envie|consulte|aplique|utilize)\b", re.IGNORECASE)

_TU_TO_FORMAL_SWAPS = [
    (re.compile(r"\b(podes)\b"), "pode", "tu_podes_to_pode"),
    (re.compile(r"\b(deves)\b"), "deve", "tu_deves_to_deve"),
    (re.compile(r"\b(precisas)\b"), "precisa", "tu_precisas_to_precisa"),
    (re.compile(r"\b(queres)\b"), "quer", "tu_queres_to_quer"),
    (re.compile(r"\b(Experimenta)\b"), "Experimente", "tu_exp_to_formal"),
    (re.compile(r"\b(Verifica)\b"), "Verifique", "tu_ver_to_formal"),
    (re.compile(r"\b(Confirma)\b"), "Confirme", "tu_conf_to_formal"),
    (re.compile(r"\b(Evita)\b"), "Evite", "tu_evita_to_formal"),
    (re.compile(r"\b(Escolhe)\b"), "Escolha", "tu_esc_to_formal"),
    (re.compile(r"\b(Tenta)\b"), "Tente", "tu_tenta_to_formal"),
    (re.compile(r"\b(Procura)\b"), "Procure", "tu_proc_to_formal"),
]

_FORMAL_TO_TU_SWAPS = [
    (re.compile(r"\b(Verifique)\b"), "Verifica", "formal_ver_to_tu"),
    (re.compile(r"\b(Confirme)\b"), "Confirma", "formal_conf_to_tu"),
    (re.compile(r"\b(Evite)\b"), "Evita", "formal_evita_to_tu"),
    (re.compile(r"\b(Escolha)\b"), "Escolhe", "formal_esc_to_tu"),
    (re.compile(r"\b(Tente)\b"), "Tenta", "formal_tenta_to_tu"),
    (re.compile(r"\b(Procure)\b"), "Procura", "formal_proc_to_tu"),
    (re.compile(r"\b(Experimente)\b"), "Experimenta", "formal_exp_to_tu"),
    (re.compile(r"\b(Utilize)\b"), "Utiliza", "formal_util_to_tu"),
    (re.compile(r"\b(Consulte)\b"), "Consulta", "formal_cons_to_tu"),
]

_SUBTLE_DIRTY_RE = re.compile(
    r"\b(você|vocês|Por que |por que |pára|pêra|pólo|tecto|facto\b.*\bactos|actividade|acção|óptimo|ótimo|batedores|nuptialidade|opióides|abobrinha|bandagem|canudo|panturrilha|carboidrato|celular|ônibus|goleiro|isopor|geladeira|café da manhã|suco|trem\b|banheiro|acostamento|borrachudo|soltinho|direitinho|lixeira|bagunça|prezado|prezada)\b",
    re.IGNORECASE,
)


def _norm_words(text: str) -> list[str]:
    return re.findall(r"[a-zà-öø-ÿ0-9]+", text.lower())


def _extract_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    ws = _norm_words(text)
    if len(ws) < n:
        return set()
    return {tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)}


def _load_benchmark_ngrams(paths: list[Path]) -> tuple[set[tuple[str, ...]], set[tuple[str, ...]]]:
    ng8: set[tuple[str, ...]] = set()
    ng13: set[tuple[str, ...]] = set()
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            texts: list[str] = []
            for k in ("user_turns", "conversation", "assistant_turns"):
                if isinstance(obj.get(k), list):
                    texts.extend(str(x) for x in obj[k])
            for k in ("wrong_sentence", "correct_sentence", "context_prefix", "prompt", "question"):
                if isinstance(obj.get(k), str):
                    texts.append(obj[k])
            blob = " ".join(texts)
            ng8 |= _extract_ngrams(blob, 8)
            ng13 |= _extract_ngrams(blob, 13)
    return ng8, ng13


def is_response_spotless_ptpt(text: str) -> tuple[bool, str]:
    """Filtro estrito para garantir que o texto `chosen` inteiro está limpo antes de injetar erro."""
    s = text.strip()
    if len(s) < 220 or len(s) > 2600:
        return False, "length"
    if "```" in s or "http://" in s or "https://" in s:
        return False, "code_or_url"
    if s[-1] not in ".!?:»\"')":
        return False, "possible_truncation"
    if _SUBTLE_DIRTY_RE.search(s):
        return False, "subtle_dirty_marker"
    if analyze_text(s, rule_scope="all").matches:
        return False, "ptbr_detector"
    if analyze_pre_ao90(s).matches:
        return False, "pre_ao90"
    pur = check_ptpt_purity(s, rule_scope="all", check_oov=True, max_oov=0, allow_foreign_scripts=False)
    if not pur.is_pure:
        return False, f"purity:{','.join(pur.reasons[:2])}"
    # Rejeitar mistura prévia de tratamento tu/formal
    n_tu = len(_TU_MARKERS.findall(s))
    n_fo = len(_FORMAL_MARKERS.findall(s))
    if n_tu > 0 and n_fo > 0:
        return False, "mixed_register_source"
    return True, "ok"


def _split_code_and_quotes_safe_spans(text: str) -> list[tuple[int, int]]:
    """Devolve intervalos fora de aspas literais `«...»` e `\"...\"` para nunca corromper citações."""
    blocked = [False] * len(text)
    for pat in (re.compile(r"«[^»]{1,200}»"), re.compile(r'"[^"\n]{1,200}"'), re.compile(r"`[^`\n]{1,200}`")):
        for m in pat.finditer(text):
            for i in range(m.start(), m.end()):
                blocked[i] = True
    spans: list[tuple[int, int]] = []
    start = None
    for i, b in enumerate(blocked):
        if not b and start is None:
            start = i
        elif b and start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(text)))
    return spans


def _is_in_safe_spans(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(s <= start and end <= e for s, e in spans)


def find_candidate_injections(text: str) -> list[dict[str, Any]]:
    """Encontra todas as injeções gramaticais válidas num texto `chosen` limpo."""
    safe_spans = _split_code_and_quotes_safe_spans(text)
    cands: list[dict[str, Any]] = []

    for cat, rules in INJECTION_RULES.items():
        for pat, repl, subcat in rules:
            for m in pat.finditer(text):
                if not _is_in_safe_spans(m.start(), m.end(), safe_spans):
                    continue
                orig = m.group(0)
                new_span = repl(m) if callable(repl) else repl
                if new_span == orig:
                    continue
                rejected = text[: m.start()] + new_span + text[m.end() :]
                cands.append(
                    {
                        "category": cat,
                        "subcategory": subcat,
                        "orig_span": orig,
                        "injected_span": new_span,
                        "rejected": rejected,
                    }
                )

    # Categoria especial: tu_voce_mix (só em textos estritamente monorregisto com >= 3 marcadores!)
    n_tu = len(_TU_MARKERS.findall(text))
    n_fo = len(_FORMAL_MARKERS.findall(text))
    if n_tu >= 3 and n_fo == 0:
        for pat, repl_str, subcat in _TU_TO_FORMAL_SWAPS:
            for m in pat.finditer(text):
                if not _is_in_safe_spans(m.start(), m.end(), safe_spans):
                    continue
                if m.start() < int(0.15 * len(text)):
                    continue  # Injetar depois do registo já estar estabelecido!
                orig = m.group(0)
                rejected = text[: m.start()] + repl_str + text[m.end() :]
                cands.append(
                    {
                        "category": "tu_voce_mix",
                        "subcategory": subcat,
                        "orig_span": orig,
                        "injected_span": repl_str,
                        "rejected": rejected,
                    }
                )
    elif n_fo >= 3 and n_tu == 0:
        for pat, repl_str, subcat in _FORMAL_TO_TU_SWAPS:
            for m in pat.finditer(text):
                if not _is_in_safe_spans(m.start(), m.end(), safe_spans):
                    continue
                if m.start() < int(0.15 * len(text)):
                    continue
                orig = m.group(0)
                rejected = text[: m.start()] + repl_str + text[m.end() :]
                cands.append(
                    {
                        "category": "tu_voce_mix",
                        "subcategory": subcat,
                        "orig_span": orig,
                        "injected_span": repl_str,
                        "rejected": rejected,
                    }
                )
    return cands


def _load_clean_source_records(sources: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for path in sources:
        if not path.exists():
            continue
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "chosen" in row and "messages_prompt" in row:
                if row.get("source") in {"camoes/natural_pt_dpo_catalog", "camoes/phase4_audited_minimal_ao90"}:
                    continue  # Preferir respostas conversacionais on-policy ricas
                prompt_msgs = list(row["messages_prompt"])
                resp = str(row["chosen"]).strip()
                conv_id = str(row.get("conv_id") or row.get("task_id") or f"{path.stem}_{idx}")
                src = str(row.get("source") or path.stem)
            elif "messages" in row:
                msgs = list(row["messages"])
                if not msgs or msgs[-1].get("role") != "assistant":
                    continue
                if msgs[-1].get("tool_calls") or row.get("tools"):
                    continue
                prompt_msgs = msgs[:-1]
                resp = str(msgs[-1].get("content", "")).strip()
                conv_id = str(row.get("task_id") or f"{path.stem}_{idx}")
                src = str(row.get("source") or path.stem)
            else:
                continue

            if not prompt_msgs or not resp:
                continue
            h = hashlib.sha256(resp.encode("utf-8")).hexdigest()[:16]
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            records.append(
                {
                    "conv_id": conv_id,
                    "source": src,
                    "source_file": path.name,
                    "messages_prompt": prompt_msgs,
                    "chosen": resp,
                }
            )
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--sources",
        type=Path,
        nargs="+",
        default=[
            ROOT / "data/phase5/muse_v02_verified/dpo_train.jsonl",
            ROOT / "data/phase5/muse_v02_verified/dpo_val.jsonl",
            ROOT / "data/phase5/muse_v01/sft_train_clean.jsonl",
        ],
    )
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/phase5/cycle3_injected_grammar")
    ap.add_argument("--target-pairs", type=int, default=600)
    ap.add_argument("--max-per-conv", type=int, default=2)
    ap.add_argument("--max-per-swap", type=int, default=20)
    ap.add_argument("--nosys-ratio", type=float, default=0.45)
    ap.add_argument("--qa-sample-size", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    bench_paths = [
        ROOT / "data/benchmarks/camoes_eval_60/conversations.jsonl",
        ROOT / "data/benchmarks/camoes_eval_100/conversations.jsonl",
        ROOT / "data/benchmarks/ptpt_minimal_pairs_ruler/ruler.jsonl",
    ]
    ng8_bench, ng13_bench = _load_benchmark_ngrams(bench_paths)

    raw_recs = _load_clean_source_records(args.sources)
    rng.shuffle(raw_recs)
    print(f"[INFO] Registos-fonte únicos carregados: {len(raw_recs)}", flush=True)

    rejection_reasons: Counter[str] = Counter()
    clean_recs: list[dict[str, Any]] = []
    for r in raw_recs:
        blob = " ".join(str(m.get("content", "")) for m in r["messages_prompt"]) + " " + r["chosen"]
        if ng13_bench and (_extract_ngrams(blob, 13) & ng13_bench):
            rejection_reasons["decontam_13gram"] += 1
            continue
        if ng8_bench and (_extract_ngrams(blob, 8) & ng8_bench):
            rejection_reasons["decontam_8gram"] += 1
            continue
        ok, reason = is_response_spotless_ptpt(r["chosen"])
        if not ok:
            rejection_reasons[reason] += 1
            continue
        clean_recs.append(r)

    print(f"[INFO] Respostas 100% limpas elegíveis: {len(clean_recs)} (rejeitadas: {dict(rejection_reasons.most_common(8))})", flush=True)

    # Recolher todos os candidatos por categoria e selecionar de forma equilibrada
    by_cat_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in clean_recs:
        cands = find_candidate_injections(r["chosen"])
        if not cands:
            continue
        rng.shuffle(cands)
        seen_cats_in_rec: set[str] = set()
        for c in cands:
            # No máximo 1 candidato por categoria na mesma resposta para maximizar variedade
            if c["category"] in seen_cats_in_rec:
                continue
            seen_cats_in_rec.add(c["category"])
            by_cat_pool[c["category"]].append({**r, **c})

    print(f"[INFO] Pool de candidatos por categoria: { {k: len(v) for k, v in sorted(by_cat_pool.items())} }", flush=True)

    # Seleção round-robin por categoria respeitando tetos por conversa e por troca
    for k in by_cat_pool:
        rng.shuffle(by_cat_pool[k])

    selected: list[dict[str, Any]] = []
    conv_counts: Counter[str] = Counter()
    swap_counts: Counter[str] = Counter()
    cat_order = sorted(by_cat_pool.keys())
    cursors = {k: 0 for k in cat_order}

    made_progress = True
    while len(selected) < args.target_pairs and made_progress:
        made_progress = False
        for cat in cat_order:
            if len(selected) >= args.target_pairs:
                break
            pool = by_cat_pool[cat]
            while cursors[cat] < len(pool):
                cand = pool[cursors[cat]]
                cursors[cat] += 1
                cid = cand["conv_id"]
                swap_key = f"{cat}:{cand['orig_span'].lower()}->{cand['injected_span'].lower()}"
                if conv_counts[cid] >= args.max_per_conv:
                    continue
                if swap_counts[swap_key] >= args.max_per_swap:
                    continue
                conv_counts[cid] += 1
                swap_counts[swap_key] += 1
                # Decidir sistematicamente se inclui ou retira system prompt (~45% sem SP / ~55% com SP por conv_id)
                strip_sys = (int(hashlib.md5(cid.encode()).hexdigest()[:8], 16) % 1000) < int(args.nosys_ratio * 1000)
                body_msgs = [dict(m) for m in cand["messages_prompt"] if m.get("role") != "system"]
                if strip_sys:
                    p_msgs = body_msgs if body_msgs else list(cand["messages_prompt"])
                else:
                    orig_sys = next((m for m in cand["messages_prompt"] if m.get("role") == "system"), None)
                    sys_msg = dict(orig_sys) if orig_sys is not None else {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}
                    p_msgs = [sys_msg] + body_msgs
                tid = f"c3_gram_{len(selected) + 1:04d}_{cat}"
                selected.append(
                    {
                        "task_id": tid,
                        "conv_id": cid,
                        "source": cand["source"],
                        "source_file": cand["source_file"],
                        "dpo_mode": "injected_grammar_error",
                        "category": cat,
                        "subcategory": cand["subcategory"],
                        "orig_span": cand["orig_span"],
                        "injected_span": cand["injected_span"],
                        "has_system_prompt": p_msgs[0].get("role") == "system",
                        "messages_prompt": p_msgs,
                        "chosen": cand["chosen"],
                        "rejected": cand["rejected"],
                        "reason": f"injected:{cat}:{cand['subcategory']} ({cand['orig_span']} -> {cand['injected_span']})",
                    }
                )
                made_progress = True
                break

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = args.out_dir / "injected_grammar_pairs.jsonl"
    with pairs_path.open("w", encoding="utf-8") as fh:
        for row in selected:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Amostra estratificada de 100 pares para leitura integral Neon High (B.5)
    by_cat_sel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        by_cat_sel[row["category"]].append(row)
    for k in by_cat_sel:
        rng.shuffle(by_cat_sel[k])
    qa_sample: list[dict[str, Any]] = []
    qa_cursors = {k: 0 for k in sorted(by_cat_sel)}
    qa_prog = True
    while len(qa_sample) < min(args.qa_sample_size, len(selected)) and qa_prog:
        qa_prog = False
        for k in sorted(by_cat_sel):
            if len(qa_sample) >= args.qa_sample_size:
                break
            if qa_cursors[k] < len(by_cat_sel[k]):
                qa_sample.append(by_cat_sel[k][qa_cursors[k]])
                qa_cursors[k] += 1
                qa_prog = True

    qa_path = args.out_dir / "qa_sample_100.json"
    qa_path.write_text(json.dumps(qa_sample, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "seed": args.seed,
        "total_clean_source_responses": len(clean_recs),
        "total_pairs_generated": len(selected),
        "qa_sample_size": len(qa_sample),
        "by_category": dict(Counter(r["category"] for r in selected)),
        "qa_sample_by_category": dict(Counter(r["category"] for r in qa_sample)),
        "has_system_prompt_counts": dict(Counter(str(r["has_system_prompt"]) for r in selected)),
        "source_rejection_counts": dict(rejection_reasons),
        "pairs_sha256": hashlib.sha256(pairs_path.read_bytes()).hexdigest(),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
