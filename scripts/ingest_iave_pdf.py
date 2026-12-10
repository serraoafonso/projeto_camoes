#!/usr/bin/env python3
"""Ingestão e validação de Exames Nacionais oficiais do IAVE (2024–2026) a partir de PDF.

Extrai itens de escolha múltipla (A–D) do PDF do enunciado, cruza com as soluções
oficiais do PDF dos Critérios de Classificação e gera JSONL validado em
`data/benchmarks/iave_2024_2026/`.

Uso:
    python scripts/ingest_iave_pdf.py \
      --exam-pdf data/raw/iave/EX-Fil714-F1-2025-V1.pdf \
      --criteria-pdf data/raw/iave/EX-Fil714-F1-2025-CC.pdf \
      --year 2025 --phase "1.ª Fase" --subject "Filosofia" \
      --source-url "https://provas.iave.pt/" \
      --output data/benchmarks/iave_2024_2026/filosofia_2025_f1.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

_LETTER_TO_IDX = {"A": 0, "B": 1, "C": 2, "D": 3}

# Cabeçalhos e rodapés repetitivos dos PDFs IAVE
_PAGE_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:Prova\s+\d+[^\n]*Página\s+\d+\s*/\s*\d+|VERSÃO\s+[12]|Página\s+em\s+branco|FIM\s+DA\s+PROVA)\s*(?=\n|$)",
    re.IGNORECASE,
)

# Padrão típico dos enunciados IAVE: 1. ... (A) ... (B) ... (C) ... (D) ...
_MCQ_BLOCK_RE = re.compile(
    r"(?:^|\n)\s*(\d+(?:\.\d+){0,2})\.\s+([\s\S]*?)\n\s*\(A\)\s*([\s\S]*?)\n\s*\(B\)\s*([\s\S]*?)"
    r"\n\s*\(C\)\s*([\s\S]*?)\n\s*\(D\)\s*([\s\S]*?)(?=\n\s*(?:\d+(?:\.\d+){0,2}\.\s+|GRUPO\b|FIM\b|COTAÇÕES\b)|\Z)",
    re.MULTILINE,
)

# Blocos pai (ex.: "5. Leia o texto seguinte. ...") usados por subitens 5.1., 5.2.
_PARENT_CTX_RE = re.compile(
    r"(?:^|\n)\s*(\d+)\.\s+([\s\S]*?)(?=\n\s*\1\.1\.\s+)",
    re.MULTILINE,
)

# Formato tabela CC: "01. (B) (C) 11" ou "05.1. (D) (A) 11"
_CC_TABLE_ROW_RE = re.compile(
    r"(?:^|\n)\s*0*(\d+(?:\.\d+){0,2})\.\s*\(([A-D])\)\s*\([A-D]\)\s*\d+",
    re.MULTILINE,
)

# Formato inline CC (FQA/outros): "1.1. ... pontos \n Versão 1 – (C)"
_CC_INLINE_V1_RE = re.compile(
    r"(?:^|\n)\s*0*(\d+(?:\.\d+){0,2})\.\s*\.{3,}[^\n]*\n\s*Versão\s+1\s*[–-]\s*\(([A-D])\)",
    re.MULTILINE,
)

# Padrão legado nos Critérios de Classificação IAVE: "1. ... (B)" ou "1.1. ... B"
_CRITERIA_ANS_RE = re.compile(
    r"(?:^|\n)\s*0*(\d+(?:\.\d+){0,2})\.?\s*(?:[^\n]{0,40}?)\(?([A-D])\)?(?:\s|$|\.)",
    re.MULTILINE,
)

# Referências a elementos visuais/externos ou glifos corrompidos
_VISUAL_OR_BROKEN_RE = re.compile(
    r"(?:/g\d+|\b(?:figura|figuras|gráfico|gráficos|quadro|quadros|tabela|tabelas|"
    r"esquema|esquemas|mapa|mapas|imagem|imagens|fotografia|ilustração|diagrama|"
    r"desenho|reta\s+numérica|plano\s+cartesiano|representação\s+gráfica|"
    r"texto\s+seguinte|excerto\s+seguinte|poema\s+seguinte|documento\s+\d+)\b)",
    re.IGNORECASE,
)


def _norm_qnum(qnum: str) -> str:
    return ".".join(str(int(part)) for part in qnum.strip().split(".") if part.isdigit())


def _clean_exam_text(text: str) -> str:
    cleaned = _PAGE_HEADER_RE.sub("\n", text)
    # Normaliza quebras artificiais dentro de números de item e letras de opção
    cleaned = re.sub(r"\n\s*\(([A-D])\)\s*\n\s*", r"\n(\1) ", cleaned)
    cleaned = re.sub(r"(?:^|\n)\s*(\d+(?:\.\d+){0,2})\.\s*\n\s*", r"\n\1. ", cleaned)
    return cleaned


def extract_pdf_text(pdf_path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def parse_criteria_answers(criteria_text: str, *, strict_v1: bool = False) -> dict[str, int]:
    answers: dict[str, int] = {}
    # 1. Tabela explícita Versão 1 / Versão 2 (Filosofia, Economia, Português)
    for match in _CC_TABLE_ROW_RE.finditer(criteria_text):
        qnum = _norm_qnum(match.group(1))
        letter = match.group(2).upper()
        if qnum and qnum not in answers and letter in _LETTER_TO_IDX:
            answers[qnum] = _LETTER_TO_IDX[letter]
    # 2. Blocos inline "Versão 1 – (C)" (FQA)
    for match in _CC_INLINE_V1_RE.finditer(criteria_text):
        qnum = _norm_qnum(match.group(1))
        letter = match.group(2).upper()
        if qnum and qnum not in answers and letter in _LETTER_TO_IDX:
            answers[qnum] = _LETTER_TO_IDX[letter]
    # 3. Fallback legado apenas quando strict_v1=False (ex.: testes simples de 1 versão)
    if not answers and not strict_v1:
        for match in _CRITERIA_ANS_RE.finditer(criteria_text):
            qnum = _norm_qnum(match.group(1))
            letter = match.group(2).upper()
            if qnum and qnum not in answers and letter in _LETTER_TO_IDX:
                answers[qnum] = _LETTER_TO_IDX[letter]
    return answers


def _is_self_contained_text_mcq(question: str, choices: list[str]) -> bool:
    joined = question + " " + " ".join(choices)
    if len(question) < 25 or len(question) > 3500:
        return False
    if any(len(c) < 2 or len(c) > 700 for c in choices):
        return False
    # Rejeita se ainda sobrar glifo partido
    if "/g" in joined and re.search(r"/g\d+", joined):
        return False
    # Rejeita referências a elementos visuais ausentes
    if re.search(
        r"\b(?:figura\s*\d*|gráfico\s*\d*|quadro\s*\d*|tabela\s*\d*|esquema\s*\d*|"
        r"mapa\s*\d*|imagem|fotografia|ilustração|diagrama|planisfério|cartograma|"
        r"na\s+figura|no\s+gráfico|no\s+quadro|na\s+tabela|no\s+esquema)\b",
        joined,
        re.IGNORECASE,
    ):
        return False
    # Se mencionar texto/parágrafo/linhas/autor/poema externo, exige texto efetivamente incluído (>= 500 chars)
    if re.search(
        r"\b(?:do\s+texto|no\s+texto|pelo\s+texto|ao\s+texto|do\s+poema|no\s+poema|excerto|"
        r"parágrafo|linhas?\s+\d+|opinião\s+do\s+autor|segundo\s+o\s+autor|o\s+autor\b|"
        r"versos?\s+\d+|estrofe)\b",
        question,
        re.IGNORECASE,
    ):
        if len(question) < 500:
            return False
    return True


def parse_exam_mcq(
    exam_text: str,
    criteria_answers: dict[str, int],
    *,
    year: int,
    phase: str,
    subject: str,
    source_url: str,
    text_only: bool = False,
) -> list[dict[str, Any]]:
    if year < 2024:
        raise ValueError(
            f"Ano inválido ({year}): o benchmark limpo IAVE só aceita exames >= 2024 "
            "(fora da janela 2006–2023 do AMALIA)."
        )

    cleaned_text = _clean_exam_text(exam_text)
    parent_contexts: dict[str, str] = {}
    for m in _PARENT_CTX_RE.finditer(cleaned_text):
        pnum = _norm_qnum(m.group(1))
        ptxt = " ".join(m.group(2).split())
        # Só guarda contextos de texto genuínos (não perguntas com opções)
        if 80 <= len(ptxt) <= 2600 and "(A)" not in ptxt:
            parent_contexts[pnum] = ptxt

    slug = re.sub(r"[^a-z0-9]+", "_", subject.lower()).strip("_")
    phase_slug = "f1" if "1" in phase else ("f2" if "2" in phase else "ee")
    items: list[dict[str, Any]] = []
    seen_qnums: set[str] = set()

    for match in _MCQ_BLOCK_RE.finditer(cleaned_text):
        qnum = _norm_qnum(match.group(1))
        if not qnum or qnum in seen_qnums:
            continue
        question = " ".join(match.group(2).split())
        # Se for subitem (ex.: 5.1, 5.2), anexa contexto do item pai (ex.: 5.)
        if "." in qnum:
            parent_key = qnum.split(".")[0]
            if parent_key in parent_contexts:
                question = f"{parent_contexts[parent_key]}\n\n{question}"
        choices = [" ".join(match.group(i).split()) for i in range(3, 7)]
        ans_idx = criteria_answers.get(qnum)
        if ans_idx is None:
            continue
        if text_only and not _is_self_contained_text_mcq(question, choices):
            continue
        seen_qnums.add(qnum)
        items.append(
            {
                "id": f"iave_{year}_{phase_slug}_{slug}_{qnum.replace('.', '_')}",
                "year": year,
                "phase": phase,
                "subject": subject,
                "question_number": qnum,
                "question": question,
                "choices": choices,
                "answer": ans_idx,
                "source_url": source_url,
            }
        )
    return items


def validate_iave_jsonl(path: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    count = 0
    seen_ids: set[str] = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        count += 1
        row = json.loads(raw)
        for req in ("id", "year", "phase", "subject", "question", "choices", "answer"):
            if req not in row:
                errors.append(f"Linha {line_no}: campo obrigatório em falta '{req}'")
        if row.get("id") in seen_ids:
            errors.append(f"Linha {line_no}: id duplicado '{row.get('id')}'")
        seen_ids.add(str(row.get("id")))
        if int(row.get("year", 0)) < 2024:
            errors.append(f"Linha {line_no}: ano {row.get('year')} < 2024 (risco de contaminação)")
        choices = row.get("choices", [])
        ans = row.get("answer")
        if not isinstance(choices, list) or len(choices) < 2:
            errors.append(f"Linha {line_no}: choices inválido")
        elif not isinstance(ans, int) or not (0 <= ans < len(choices)):
            errors.append(f"Linha {line_no}: answer fora do intervalo (0..{len(choices) - 1})")
    return count, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Extrair e validar exames oficiais IAVE (2024–2026).")
    parser.add_argument("--exam-pdf", type=Path, help="PDF oficial do enunciado IAVE.")
    parser.add_argument("--criteria-pdf", type=Path, help="PDF oficial dos Critérios de Classificação.")
    parser.add_argument("--year", type=int, help="Ano do exame (2024, 2025 ou 2026).")
    parser.add_argument("--phase", default="1.ª Fase")
    parser.add_argument("--subject", help="Disciplina (ex.: Filosofia, Português, Matemática A).")
    parser.add_argument("--source-url", default="https://provas.iave.pt/")
    parser.add_argument("--output", type=Path, help="Ficheiro JSONL de destino.")
    parser.add_argument("--text-only", action="store_true", help="Filtrar itens dependentes de gráficos/figuras/tabelas.")
    parser.add_argument("--batch-fontes", type=Path, help="Ficheiro fontes.csv com pares V1/CC para ingestão em lote.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/benchmarks/iave_2024_2026"))
    parser.add_argument("--validate-only", type=Path, help="Validar um ficheiro JSONL já existente.")
    args = parser.parse_args()

    if args.validate_only:
        count, errs = validate_iave_jsonl(args.validate_only)
        if errs:
            print(f"ERROS ({len(errs)}) em {args.validate_only}:")
            for err in errs:
                print(f"  - {err}")
            return 1
        print(f"OK: {count} itens válidos em {args.validate_only}.")
        return 0

    if args.batch_fontes:
        raw_dir = args.batch_fontes.parent
        rows = list(csv.DictReader(args.batch_fontes.open(encoding="utf-8")))
        pairs: dict[tuple[str, str, str], dict[str, dict[str, str]]] = {}
        for r in rows:
            key = (r["ano"].strip(), r["fase"].strip(), r["disciplina"].strip())
            if "Critérios" in r["tipo"]:
                pairs.setdefault(key, {})["cc"] = r
            else:
                pairs.setdefault(key, {})["v1"] = r

        args.output_dir.mkdir(parents=True, exist_ok=True)
        total_items = 0
        for (year_s, phase, subject), d in sorted(pairs.items()):
            if "v1" not in d or "cc" not in d:
                continue
            v1_path = raw_dir / d["v1"]["ficheiro"].strip()
            cc_path = raw_dir / d["cc"]["ficheiro"].strip()
            if not (v1_path.exists() and cc_path.exists()):
                continue
            exam_text = extract_pdf_text(v1_path)
            crit_text = extract_pdf_text(cc_path)
            answers = parse_criteria_answers(crit_text, strict_v1=True)
            clean_subject = re.sub(r"\s*\(\d+\)\s*$", "", subject).strip()
            items = parse_exam_mcq(
                exam_text,
                answers,
                year=int(year_s),
                phase=phase,
                subject=clean_subject,
                source_url=d["v1"]["url_oficial"].strip(),
                text_only=args.text_only,
            )
            if not items:
                continue
            slug = re.sub(r"[^a-z0-9]+", "_", clean_subject.lower()).strip("_")
            phase_slug = "f1" if "1" in phase else ("f2" if "2" in phase else "ee")
            out_path = args.output_dir / f"{slug}_{year_s}_{phase_slug}.jsonl"
            with out_path.open("w", encoding="utf-8") as fh:
                for item in items:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            count, errs = validate_iave_jsonl(out_path)
            if errs:
                print(f"ERROS em {out_path}: {errs}")
                return 1
            total_items += count
            print(f"  OK {out_path.name}: {count} itens válidos ({clean_subject} {year_s} {phase})")
        print(f"Total ingerido em {args.output_dir}: {total_items} itens oficiais IAVE (2025–2026).")
        return 0

    if not (args.exam_pdf and args.criteria_pdf and args.year and args.subject and args.output):
        parser.error("Fornece --exam-pdf, --criteria-pdf, --year, --subject e --output (ou --batch-fontes / --validate-only).")

    exam_text = extract_pdf_text(args.exam_pdf)
    crit_text = extract_pdf_text(args.criteria_pdf)
    answers = parse_criteria_answers(crit_text)
    items = parse_exam_mcq(
        exam_text,
        answers,
        year=args.year,
        phase=args.phase,
        subject=args.subject,
        source_url=args.source_url,
        text_only=args.text_only,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    count, errs = validate_iave_jsonl(args.output)
    print(f"Extraídos {count} itens de escolha múltipla -> {args.output}")
    if errs:
        print("Avisos de validação:", errs)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
