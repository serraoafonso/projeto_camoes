#!/usr/bin/env python3
"""Segunda correção de matemática (`math_500_pt`) tolerante apenas a diferenças de formato.

Aplica exatamente a mesma regra normalizada a todos os modelos comparados (ex.: `0,35625` vs `.35625`,
`180` vs `180^\\circ`, `\\frac{4}{3}` vs `\\frac43`, `este` vs `\\text{east}`, `10080` vs `10,\\!080`),
**sem alterar nem substituir o placar oficial** produzido por `camoes.eval.extractors`
(`normalize_math_string` / `math_answers_equivalent` mantêm-se intactos para compatibilidade histórica).

Uso típico:
    python3 scripts/regrade_math_format.py \\
      --trace base=results/cycle3_confirm/base_math/traces_math_500_pt.jsonl \\
      --trace v03=results/cycle3_confirm/novo_math/traces_math_500_pt.jsonl \\
      --trace amalia=results/cycle3_confirm/amalia_math/traces_math_500_pt.jsonl \\
      --compare v03:base --compare v03:amalia
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

# Equivalências literais pt-PT <-> en em respostas curtas do `math-500-ptpt`
PT_LITERAL_EQUIV: dict[str, str] = {
    "east": "este",
    "west": "oeste",
    "north": "norte",
    "south": "sul",
    "even": "par",
    "odd": "ímpar",
    "neither": "nenhum",
    "monday": "segunda-feira",
}


def normalize_format_variants(text: Any) -> set[str]:
    """Gera formas canónicas equivalentes ignorando apenas diferenças de notação/formatação."""
    t = str(text or "")
    for old, new in (
        ("\\!", ""),
        ("\\,", ""),
        ("\\ ", ""),
        ("\\$", ""),
        ("$", ""),
        ("\\left", ""),
        ("\\right", ""),
        ("dfrac", "frac"),
        ("tfrac", "frac"),
        ("\\%", ""),
        ("%", ""),
    ):
        t = t.replace(old, new)

    # Remover símbolos de grau, comandos de texto LaTeX e espaços
    t = re.sub(r"\^\{?\\circ\}?|°", "", t)
    t = re.sub(r"\\(text|mathrm|mbox|textbf)\{([^}]*)\}", r"\2", t)
    t = re.sub(r"\s+", "", t)

    # Normalizar frações e raízes abreviadas (`\frac43` -> `\frac{4}{3}`, `\sqrt2` -> `\sqrt{2}`)
    t = re.sub(r"\\frac(\w)(\w)", r"\\frac{\1}{\2}", t)
    t = re.sub(r"\\frac(\w)\{", r"\\frac{\1}{", t)
    t = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", t)

    # Separador de milhares (`10,080` ou `10.080` -> `10080`), exceto decimais `0,xxx`
    if re.fullmatch(r"-?\d{1,3}([.,]\d{3})+", t) and not re.fullmatch(r"-?0[.,]\d+", t):
        t_thousands = re.sub(r"[.,]", "", t)
    else:
        t_thousands = None

    # Vírgula decimal portuguesa (`0,35625` ou `4{,}5`) -> ponto decimal
    if re.fullmatch(r"-?\d*\{?,\}?\d+", t):
        t = re.sub(r"(?<![\d,(\[])(\d*)\{?,\}?(\d+)$", r"\1.\2", t)

    # `.35625` -> `0.35625`, `x=5` -> `5`, `+\infty` -> `\infty`
    t = re.sub(r"(?<!\d)\.(\d)", r"0.\1", t)
    t = re.sub(r"^[a-z]=", "", t)
    t = t.replace("+\\infty", "\\infty").rstrip(".").lower()
    return {t} | ({t_thousands} if t_thousands else set())


def parse_numeric_value(token: str) -> float | None:
    """Converte frações inteiras LaTeX ou decimais simples para `float` (para comparação numérica exata)."""
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(\d+)\}", token)
    if m:
        den = int(m[3])
        if den == 0:
            return None
        return (-1 if m[1] else 1) * int(m[2]) / den
    try:
        v = float(token)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def math_format_tolerant_equivalent(expected: Any, predicted: Any) -> bool:
    """Devolve `True` se `predicted` diferir de `expected` apenas por convenção de formato."""
    if not str(expected or "").strip() or not str(predicted or "").strip():
        return False
    exp_set = normalize_format_variants(expected)
    pred_set = normalize_format_variants(predicted)
    exp_set |= {PT_LITERAL_EQUIV[x] for x in list(exp_set) if x in PT_LITERAL_EQUIV}

    if exp_set & pred_set:
        return True

    # Equivalência numérica exata (ex.: `0,5` vs `\frac{1}{2}`)
    exp_vals = [v for v in (parse_numeric_value(x) for x in exp_set) if v is not None]
    pred_vals = [v for v in (parse_numeric_value(x) for x in pred_set) if v is not None]
    if any(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) for a in exp_vals for b in pred_vals):
        return True

    # Forma expandida de `\pm` (ex.: `1-\sqrt{19},1+\sqrt{19}` vs `1\pm\sqrt{19}`)
    if any("\\pm" in x for x in exp_set):
        x = next(x for x in exp_set if "\\pm" in x)
        if any(
            set(y.split(",")) == {x.replace("\\pm", "+"), x.replace("\\pm", "-")}
            for y in pred_set
        ):
            return True

    # Soma simples com parcelas noutra ordem (`a+b` vs `b+a`, sem sinal `-`)
    for a in exp_set:
        for b in pred_set:
            if a.count("+") == b.count("+") == 1 and "-" not in (a + b):
                if sorted(a.split("+")) == sorted(b.split("+")):
                    return True
    return False


def regrade_traces(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Recorrige uma lista de traces JSONL mantendo a correção oficial intacta."""
    scores: dict[str, bool] = {}
    recovered: list[dict[str, Any]] = []
    official_ok = 0
    for r in rows:
        item_id = str(r["id"])
        is_off = bool(r.get("correct"))
        if is_off:
            official_ok += 1
        is_tol = is_off or math_format_tolerant_equivalent(r.get("expected"), r.get("predicted"))
        scores[item_id] = is_tol
        if not is_off and is_tol:
            recovered.append(
                {
                    "id": item_id,
                    "expected": r.get("expected"),
                    "predicted": r.get("predicted"),
                }
            )
    n = len(rows)
    tol_ok = sum(scores.values())
    return {
        "n": n,
        "official_correct": official_ok,
        "official_pct": round(100.0 * official_ok / max(1, n), 2),
        "format_tolerant_correct": tol_ok,
        "format_tolerant_pct": round(100.0 * tol_ok / max(1, n), 2),
        "recovered_count": len(recovered),
        "recovered_pairs": recovered,
        "scores_by_id": scores,
    }


def paired_mcnemar(scores_a: dict[str, bool], scores_b: dict[str, bool]) -> dict[str, Any]:
    """Calcula McNemar exato emparelhado entre dois mapas `id -> bool`."""
    common = sorted(set(scores_a) & set(scores_b))
    n = len(common)
    gains = sum(1 for i in common if scores_a[i] and not scores_b[i])
    losses = sum(1 for i in common if scores_b[i] and not scores_a[i])
    m = gains + losses
    p_val = min(1.0, 2.0 * sum(math.comb(m, k) for k in range(min(gains, losses) + 1)) / (2**m)) if m else 1.0
    diff = (gains - losses) / max(1, n)
    se = math.sqrt(max(0.0, m / max(1, n) - diff * diff)) / math.sqrt(max(1, n))
    return {
        "n": n,
        "gains": gains,
        "losses": losses,
        "diff_pp": round(100.0 * diff, 2),
        "ci95_pp": [round(100.0 * (diff - 1.96 * se), 2), round(100.0 * (diff + 1.96 * se), 2)],
        "p_mcnemar_exact": round(p_val, 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--trace",
        action="append",
        required=True,
        help="Par `nome=caminho/para/traces_math_500_pt.jsonl` (repetível).",
    )
    ap.add_argument(
        "--compare",
        action="append",
        default=[],
        help="Comparação emparelhada `nome_a:nome_b` (repetível).",
    )
    ap.add_argument("--out-json", type=Path, default=None, help="Opcional: grava o resumo em JSON.")
    args = ap.parse_args()

    results: dict[str, dict[str, Any]] = {}
    for spec in args.trace:
        if "=" not in spec:
            raise ValueError(f"Formato inválido em --trace (esperado nome=caminho): {spec!r}")
        name, path_s = spec.split("=", 1)
        path = Path(path_s.strip())
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        res = regrade_traces(rows)
        results[name.strip()] = res
        print(
            f"{name.strip():10s} oficial {res['official_correct']}/{res['n']} ({res['official_pct']:.1f}%) | "
            f"só-formato-corrigido {res['format_tolerant_correct']}/{res['n']} ({res['format_tolerant_pct']:.1f}%) | "
            f"recuperados {res['recovered_count']}"
        )

    comparisons: dict[str, Any] = {}
    for cmp_spec in args.compare:
        if ":" not in cmp_spec:
            raise ValueError(f"Formato inválido em --compare (esperado a:b): {cmp_spec!r}")
        a, b = [x.strip() for x in cmp_spec.split(":", 1)]
        stat = paired_mcnemar(results[a]["scores_by_id"], results[b]["scores_by_id"])
        comparisons[f"{a}_vs_{b}"] = stat
        print(
            f"{a} vs {b}: +{stat['gains']}/-{stat['losses']} | "
            f"dif {stat['diff_pp']:+.2f} pp IC95 [{stat['ci95_pp'][0]:+.2f}; {stat['ci95_pp'][1]:+.2f}] | "
            f"p={stat['p_mcnemar_exact']:.4g}"
        )

    if args.out_json is not None:
        payload = {
            "models": {k: {kk: vv for kk, vv in v.items() if kk != "scores_by_id"} for k, v in results.items()},
            "comparisons": comparisons,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
