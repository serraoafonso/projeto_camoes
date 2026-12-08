"""Extratores determinísticos de respostas para MCQ, PT-C e Matemática."""

from __future__ import annotations

import re
from fractions import Fraction

_EXPLICIT_MCQ_PATTERNS = (
    re.compile(
        r"(?:resposta(?:\s+final|\s+correta)?|opção(?:\s+correta)?|alternativa(?:\s+correta)?|letra)"
        r"\s*(?:é|:|\-)?\s*[\*\(\[]*\s*([A-E])\b",
        re.IGNORECASE,
    ),
    re.compile(r"\\boxed\{\s*([A-E])\s*\}", re.IGNORECASE),
    re.compile(r"^\s*[\*\(\[]*\s*([A-E])\s*[\*\)\]\.\-:]?(?:\s|$)", re.MULTILINE),
)


def extract_mcq_letter(response_text: str, valid_letters: str = "ABCDE") -> str | None:
    """Extrai a letra escolhida (A–E) de uma resposta MCQ, tolerando formatação variada."""
    text = response_text.strip()
    if not text:
        return None

    valid_set = set(valid_letters.upper())

    # 1. Caso trivial: resposta curta contendo apenas a letra
    clean_short = re.sub(r"[\*\.\)\(\[\]:\s]", "", text).upper()
    if len(clean_short) == 1 and clean_short in valid_set:
        return clean_short

    # 2. Padrões explícitos ("Resposta: B", "\boxed{C}", linha a começar por "A)")
    for pat in _EXPLICIT_MCQ_PATTERNS:
        matches = pat.findall(text)
        for match in reversed(matches):
            letter = match.upper()
            if letter in valid_set:
                return letter

    # 3. Última letra isolada em maiúscula na última linha
    last_line = text.splitlines()[-1].strip()
    standalone = re.findall(r"\b([A-E])\b", last_line)
    for letter in reversed(standalone):
        if letter in valid_set:
            return letter

    return None


def _extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    if depth == 0:
        return text[start : pos - 1].strip()
    return None


def extract_math_answer(response_text: str) -> str | None:
    """Extrai a resposta final de problemas matemáticos (`\\boxed{...}` ou `Resposta: ...`)."""
    text = response_text.strip()
    if not text:
        return None

    boxed = _extract_last_boxed(text)
    if boxed is not None:
        return boxed

    patterns = (
        re.compile(
            r"(?:resposta(?:\s+final)?|resultado(?:\s+final)?|solução)\s*(?:é|:|=)\s*\$?([^\n\$]+)\$?",
            re.IGNORECASE,
        ),
    )
    for pat in patterns:
        matches = pat.findall(text)
        if matches:
            return matches[-1].strip().rstrip(".")

    # Último número ou expressão curta na última linha
    last_line = text.splitlines()[-1].strip().rstrip(".")
    if len(last_line) <= 40:
        return last_line
    nums = re.findall(r"-?\d+(?:[.,/]\d+)?", last_line)
    return nums[-1] if nums else None


def normalize_math_string(val: str) -> str:
    s = val.strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace(" ", "").rstrip(".")
    # Converter vírgula decimal portuguesa (ex: "4,5") para ponto quando não há parênteses de coordenadas
    if "," in s and "(" not in s and "[" not in s and re.fullmatch(r"-?\d+,\d+", s):
        s = s.replace(",", ".")
    return s


def _try_parse_number(expr: str) -> Fraction | float | None:
    s = normalize_math_string(expr)
    frac_match = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if frac_match:
        sign = -1 if frac_match.group(1) == "-" else 1
        num = int(frac_match.group(2))
        den = int(frac_match.group(3))
        if den != 0:
            return Fraction(sign * num, den)
    if re.fullmatch(r"-?\d+/\d+", s):
        num_s, den_s = s.split("/")
        if int(den_s) != 0:
            return Fraction(int(num_s), int(den_s))
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        try:
            return Fraction(s)
        except ValueError:
            return float(s)
    return None


def math_answers_equivalent(predicted: str | None, expected: str) -> bool:
    """Compara respostas matemáticas por normalização exata ou equivalência numérica."""
    if predicted is None:
        return False
    norm_pred = normalize_math_string(predicted)
    norm_exp = normalize_math_string(expected)
    if norm_pred == norm_exp:
        return True

    num_pred = _try_parse_number(norm_pred)
    num_exp = _try_parse_number(norm_exp)
    if num_pred is not None and num_exp is not None:
        return abs(float(num_pred) - float(num_exp)) < 1e-6

    return False
