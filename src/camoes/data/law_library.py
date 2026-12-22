"""Biblioteca de legislação portuguesa: temas A/B e pesquisa BM25 (Ciclo 4).

Os artigos vêm de `scripts/build_cycle4_library.py`. Cada artigo pertence a um tema; os temas são
sorteados, por área, em dois grupos:
- **A**: pode entrar em treino (o professor vê os textos, o aluno não);
- **B**: nunca entra em treino; serve para medir se o modelo generaliza e para o modo biblioteca.
"""

from __future__ import annotations

import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LIBRARY = ROOT / "data/phase5/cycle4/biblioteca/artigos.jsonl"
SPLIT_SEED = 20261222

# Temas dentro de códigos grandes: (nid ou nome do código, primeiro artigo, último artigo, tema)
_TEMAS_POR_INTERVALO: list[tuple[int | str, int, int, str]] = [
    (1047, 24, 32, "igualdade e assédio no trabalho"),
    (1047, 33, 65, "parentalidade no trabalho"),
    (1047, 89, 96, "trabalhador-estudante"),
    (1047, 106, 129, "início do contrato e período experimental"),
    (1047, 139, 149, "contrato a termo"),
    (1047, 165, 171, "teletrabalho"),
    (1047, 197, 236, "horário, descanso e trabalho suplementar"),
    (1047, 237, 257, "férias e faltas"),
    (1047, 258, 280, "salário e subsídios"),
    (1047, 323, 337, "salários em atraso e créditos do trabalhador"),
    (1047, 338, 403, "despedimento e saída do emprego"),
    (775, 122, 133, "menores e emancipação"),
    (775, 309, 327, "prescrição de dívidas"),
    (775, 874, 922, "compra e venda e defeitos"),
    (775, 1022, 1113, "arrendamento"),
    (775, 1207, 1230, "obras e empreitada"),
    (775, 1346, 1375, "relações de vizinhança"),
    (775, 1414, 1438, "condomínio"),
    (775, 1577, 1795, "casamento e divórcio"),
    (775, 1874, 2020, "filhos e alimentos"),
    (775, 2024, 2210, "heranças e testamentos"),
    (682, 96, 116, "registo de nascimento"),
    (682, 117, 160, "registo de casamento"),
    (682, 187, 274, "registo de óbito e divórcio na conservatória"),
    ("Código do IRS", 1, 56, "IRS: rendimentos e recibos verdes"),
    ("Código do IRS", 57, 77, "IRS: entrega, taxas e prazos"),
    ("Código do IRS", 78, 89, "IRS: deduções"),
    ("Código do IRS", 90, 200, "IRS: retenção, pagamento e obrigações"),
]
# Diplomas que tratam do mesmo assunto ficam no mesmo tema (e, por isso, no mesmo grupo).
_TEMAS_POR_DIPLOMA: dict[int, str] = {
    691: "arrendamento", 725: "condomínio", 3144: "cuidador informal", 3510: "cuidador informal",
    1136: "trabalhador-estudante", 837: "contratos e cláusulas abusivas", 1067: "contratos e cláusulas abusivas",
    347: "animais de companhia", 3093: "animais de companhia", 1310: "animais de companhia",
    3471: "compra e venda e defeitos",
}


def theme_of(article: dict[str, Any]) -> str:
    number = int(re.match(r"\d+", article["artigo"]).group())
    for key, first, last, theme in _TEMAS_POR_INTERVALO:
        if (article.get("nid") == key or article["lei"] == key) and first <= number <= last:
            return theme
    return _TEMAS_POR_DIPLOMA.get(article.get("nid") or -1, article["lei"])


def split_themes(articles: Iterable[dict[str, Any]], *, seed: int = SPLIT_SEED) -> dict[str, str]:
    """Sorteia os temas em A (treino) e B (reserva), metade por área."""
    area_of: dict[str, str] = {}
    for article in articles:
        area_of.setdefault(theme_of(article), article["area"])
    by_area: dict[str, list[str]] = defaultdict(list)
    for theme, area in area_of.items():
        by_area[area].append(theme)
    rng, split, turn = random.Random(seed), {}, 0
    for area in sorted(by_area):
        themes = sorted(by_area[area])
        rng.shuffle(themes)
        for theme in themes:
            split[theme] = "AB"[turn % 2]
            turn += 1
    return split


def load_library(path: Path = DEFAULT_LIBRARY) -> list[dict[str, Any]]:
    articles = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    split = split_themes(articles)
    for article in articles:
        article["tema"] = theme_of(article)
        article["grupo"] = split[article["tema"]]
    return articles


def _tokens(text: str) -> list[str]:
    plain = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return [word[:6] for word in re.findall(r"[a-z]{3,}|\d+", plain)]


class LawIndex:
    """BM25 simples, sem dependências; a epígrafe e o nome da lei contam a triplicar."""

    def __init__(self, articles: list[dict[str, Any]], *, k1: float = 1.2, b: float = 0.6) -> None:
        self.articles, self.k1, self.b = articles, k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths: list[int] = []
        for index, article in enumerate(articles):
            head = f"{article['epigrafe']} {article['lei']} {article.get('tema', '')} "
            counts = Counter(_tokens(head * 3 + article["texto"][:6000]))
            self.lengths.append(sum(counts.values()))
            for token, count in counts.items():
                self.postings[token].append((index, count))
        self.mean = sum(self.lengths) / max(1, len(self.lengths))

    def search(self, queries: str | list[str], k: int = 6) -> list[dict[str, Any]]:
        """Funde os resultados de várias consultas por posição (reciprocal rank fusion)."""
        fused: Counter[int] = Counter()
        for query in [queries] if isinstance(queries, str) else queries:
            scores: Counter[int] = Counter()
            for token in set(_tokens(query)):
                posting = self.postings.get(token, [])
                if not posting:
                    continue
                idf = math.log(1 + (len(self.articles) - len(posting) + 0.5) / (len(posting) + 0.5))
                for index, count in posting:
                    norm = self.k1 * (1 - self.b + self.b * self.lengths[index] / self.mean)
                    scores[index] += idf * count * (self.k1 + 1) / (count + norm)
            for rank, (index, _) in enumerate(scores.most_common(30)):
                fused[index] += 1.0 / (10 + rank)
        return [self.articles[index] for index, _ in fused.most_common(k)]


def format_passages(articles: Iterable[dict[str, Any]], *, max_chars: int = 2600, total_chars: int = 11000) -> str:
    blocks, used = [], 0
    for article in articles:
        text = article["texto"]
        if len(text) > max_chars:
            text = text[:max_chars].rsplit("\n", 1)[0] + "\n(…)"
        block = f"[{article['lei']}, artigo {article['artigo']}.º — {article['epigrafe']}]\n{text}"
        if used + len(block) > total_chars and blocks:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)
