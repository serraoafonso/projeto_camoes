"""Carregamento de benchmarks e descontaminação de dados."""

from camoes.data.decontamination import (
    ContaminationReport,
    extract_ngrams,
    find_contaminated_examples,
)
from camoes.data.loaders import (
    ALBA_FILES,
    load_alba_mcq,
    load_cultura_viva,
    load_cultura_viva_10d,
    load_iave_clean,
    load_math_500_pt,
    load_p3b3,
    load_pt_c,
    load_pt_exams,
    load_pt_exams_6s,
    load_tool_calling_pt,
    load_tuguesice,
    load_xstest_ptpt,
    pt_exam_canonical_id,
)

__all__ = [
    "ALBA_FILES",
    "ContaminationReport",
    "extract_ngrams",
    "find_contaminated_examples",
    "load_alba_mcq",
    "load_cultura_viva",
    "load_cultura_viva_10d",
    "load_iave_clean",
    "load_math_500_pt",
    "load_p3b3",
    "load_pt_c",
    "load_pt_exams",
    "load_pt_exams_6s",
    "load_tool_calling_pt",
    "load_tuguesice",
    "load_xstest_ptpt",
    "pt_exam_canonical_id",
]
