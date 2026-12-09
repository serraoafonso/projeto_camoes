"""Fase 1 — Laboratório de Dados Limpos (Qualidade > Quantidade).

Mistura equilibrada para Camada 1 (SFT BF16 LoRA):
- Cultura portuguesa (`amalia-llm/PT-Culture_Data`)
- Rigor linguístico pt-PT (`amalia-llm/ptpt-linguistics-if`)
- Conversa quotidiana multi-turno pt-PT (`amalia-llm/smoltalk2_everyday_conv_pt`)
- Replay técnico real (15%–20%):
  - Matemática (`amalia-llm/amalia-Nemotron-SFT-Math-v3`)
  - Código / SWE (`amalia-llm/amalia-Nemotron-SFT-SWE-v2`)
  - Self-replay do modelo base (`tool-calling` nativo, `<think>` e código em pt-PT)

Todos os exemplos passam por descontaminação automática de n-grams contra todos
os benchmarks do Placar CAMÕES.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from camoes.data.decontamination import extract_ngrams
from camoes.data.loaders import (
    DEFAULT_CACHE_DIR,
    _download_hf_file,
    _fetch_datasets_server_rows,
    load_alba_mcq,
    load_cultura_viva,
    load_iave_clean,
    load_math_500_pt,
    load_p3b3,
    load_pt_c,
    load_pt_exams,
    load_tool_calling_pt,
)
from camoes.detector import analyze_text

_ROLE_MAP = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "tool": "tool",
}


@dataclass
class FilterStats:
    source: str
    total_seen: int = 0
    kept: int = 0
    dropped_invalid: int = 0
    dropped_pt_br: int = 0
    dropped_contaminated: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "total_seen": self.total_seen,
            "kept": self.kept,
            "dropped_invalid": self.dropped_invalid,
            "dropped_pt_br": self.dropped_pt_br,
            "dropped_contaminated": self.dropped_contaminated,
        }


def _normalize_tool_calls(raw_tool_calls: Any) -> list[dict[str, Any]]:
    """Normaliza tool_calls garantindo que `function.arguments` é um `dict` (exigido pelo Jinja do Qwen3.5)."""
    if not isinstance(raw_tool_calls, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for tc in raw_tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                parsed = {}
            args_dict = parsed if isinstance(parsed, dict) else {}
        elif isinstance(raw_args, dict):
            args_dict = raw_args
        else:
            args_dict = {}

        entry: dict[str, Any] = {
            "type": "function",
            "function": {"name": name, "arguments": args_dict},
        }
        if tc.get("id"):
            entry["id"] = str(tc["id"])
        cleaned.append(entry)
    return cleaned


def normalize_messages(raw_conv: list[Any]) -> list[dict[str, Any]]:
    """Converte ShareGPT (`from`/`value`), AMALIA (`human`/`gpt`), Nemotron (JSON strings) e tool calls."""
    normalized: list[dict[str, Any]] = []
    for turn in raw_conv:
        if isinstance(turn, str):
            try:
                turn = json.loads(turn)
            except json.JSONDecodeError:
                continue
        if not isinstance(turn, dict):
            continue

        raw_role = str(turn.get("role") or turn.get("from") or "").strip().lower()
        role = _ROLE_MAP.get(raw_role)
        if role is None:
            continue

        content = turn.get("content") if "content" in turn else turn.get("value")
        tool_calls = _normalize_tool_calls(turn.get("tool_calls"))

        if role == "assistant" and tool_calls:
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": (content or "").strip() if isinstance(content, str) else "",
                "tool_calls": tool_calls,
            }
            normalized.append(msg)
            continue

        if not isinstance(content, str) or not content.strip():
            continue

        msg = {"role": role, "content": content.strip()}
        if role == "tool" and "name" in turn:
            msg["name"] = str(turn["name"])
        if role == "tool" and "tool_call_id" in turn:
            msg["tool_call_id"] = str(turn["tool_call_id"])
        normalized.append(msg)

    return normalized


def prepare_chat_template_inputs(
    record: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Prepara `(messages, tools)` limpos em Python puro para `tokenizer.apply_chat_template`.

    Evita falhas do PyArrow/Datasets ao misturar exemplos com e sem `tool_calls`, preservando
    integralmente `<tools>`, `<tool_call>`, `<tool_response>` e `<think>`.
    """
    raw_conv = record.get("messages") or record.get("conversations") or []
    messages = normalize_messages(raw_conv)
    raw_tools = record.get("tools")
    tools = raw_tools if isinstance(raw_tools, list) and len(raw_tools) > 0 else None
    return messages, tools


def render_sft_example(record: dict[str, Any], tokenizer: Any) -> str:
    """Renderiza um registo SFT com o chat template nativo do modelo base."""
    messages, tools = prepare_chat_template_inputs(record)
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": False,
    }
    if tools is not None:
        kwargs["tools"] = tools
    return str(tokenizer.apply_chat_template(messages, **kwargs))


def build_benchmark_ngram_index(n: int = 13) -> set[tuple[str, ...]]:
    """Constrói o índice unificado de n-grams de todos os benchmarks do Placar CAMÕES."""
    texts: list[str] = []
    for item in load_pt_c():
        texts.append(item["text"])
    for item in load_alba_mcq():
        texts.append(item["question"])
    for item in load_cultura_viva():
        texts.append(item["question"])
    for item in load_pt_exams():
        texts.append(item["question"])
    for item in load_iave_clean():
        texts.append(item["question"])
    for item in load_p3b3():
        texts.extend(item["conversation"])
    for item in load_math_500_pt():
        texts.append(item["problem"])
    for item in load_tool_calling_pt():
        texts.append(item["prompt"])

    index: set[tuple[str, ...]] = set()
    for txt in texts:
        index.update(extract_ngrams(txt, n=n))
    return index


def is_contaminated(messages: list[dict[str, Any]], bench_ngrams: set[tuple[str, ...]], n: int = 13) -> bool:
    joined = " ".join(str(m.get("content", "")) for m in messages)
    cand_ngrams = extract_ngrams(joined, n=n)
    return bool(cand_ngrams) and not cand_ngrams.isdisjoint(bench_ngrams)


def assistant_pt_br_score(messages: list[dict[str, Any]]) -> float:
    assistant_texts = [
        str(m.get("content", ""))
        for m in messages
        if m.get("role") == "assistant" and str(m.get("content", "")).strip()
    ]
    if not assistant_texts:
        # Turno puramente de tool_call estruturado
        if any(m.get("tool_calls") for m in messages):
            return 0.0
        return 1.0
    scores = [analyze_text(t).pt_br_score for t in assistant_texts]
    return max(scores)


def filter_sft_records(
    raw_records: Iterable[dict[str, Any]],
    *,
    source_name: str,
    bench_ngrams: set[tuple[str, ...]],
    max_pt_br_score: float = 0.10,
    min_assistant_chars: int = 20,
    ngram: int = 13,
    max_keep: int | None = None,
) -> tuple[list[dict[str, Any]], FilterStats]:
    """Filtra conversas SFT garantindo qualidade pt-PT e zero contaminação."""
    stats = FilterStats(source=source_name)
    cleaned: list[dict[str, Any]] = []

    for row in raw_records:
        stats.total_seen += 1
        raw_conv = row.get("conversations") or row.get("messages") or []
        messages = normalize_messages(raw_conv)
        has_asst = any(m["role"] == "assistant" for m in messages)
        if len(messages) < 2 or not has_asst:
            stats.dropped_invalid += 1
            continue

        has_tool_calls = any(m.get("tool_calls") for m in messages)
        total_asst_chars = sum(len(str(m.get("content", ""))) for m in messages if m["role"] == "assistant")
        if not has_tool_calls and total_asst_chars < min_assistant_chars:
            stats.dropped_invalid += 1
            continue

        if bench_ngrams and is_contaminated(messages, bench_ngrams, n=ngram):
            stats.dropped_contaminated += 1
            continue

        br_score = assistant_pt_br_score(messages)
        if br_score > max_pt_br_score:
            stats.dropped_pt_br += 1
            continue

        record: dict[str, Any] = {
            "messages": messages,
            "source": source_name,
            "pt_br_score": round(br_score, 4),
        }
        if row.get("source") and row["source"] != source_name:
            record["subsource"] = str(row["source"])
        if row.get("license"):
            record["license"] = str(row["license"])
        if row.get("tools"):
            record["tools"] = row["tools"]
        cleaned.append(record)
        stats.kept += 1
        if max_keep is not None and stats.kept >= max_keep:
            break

    return cleaned, stats


def load_amalia_pt_linguistics_if(cache_dir: Path = DEFAULT_CACHE_DIR) -> list[dict[str, Any]]:
    path = _download_hf_file("amalia-llm/ptpt-linguistics-if", "train.jsonl", cache_dir=cache_dir)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_amalia_pt_culture(
    max_rows: int | None = 3500,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    path = _download_hf_file(
        "amalia-llm/PT-Culture_Data", "culture_data_sft_v2.jsonl", cache_dir=cache_dir
    )
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if max_rows is not None and len(rows) >= max_rows:
                break
    return rows


def load_amalia_everyday_conv_pt(
    max_rows: int | None = 2500,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Carrega conversas quotidianas multi-turno em pt-PT (`amalia-llm/smoltalk2_everyday_conv_pt`)."""
    path = _download_hf_file(
        "amalia-llm/smoltalk2_everyday_conv_pt",
        "smoltalk2_everyday_conv_pt.jsonl",
        cache_dir=cache_dir,
    )
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if max_rows is not None and len(rows) >= max_rows:
                break
    return rows


def load_nemotron_math_replay(
    max_rows: int = 600,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Carrega exemplos reais de matemática/raciocínio (`amalia-llm/amalia-Nemotron-SFT-Math-v3`)."""
    return _fetch_datasets_server_rows(
        dataset="amalia-llm/amalia-Nemotron-SFT-Math-v3",
        config="default",
        split="train",
        cache_dir=cache_dir,
        limit=max_rows,
    )


def load_nemotron_swe_replay(
    max_rows: int = 400,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Carrega exemplos reais de engenharia de software/código (`amalia-llm/amalia-Nemotron-SFT-SWE-v2`)."""
    return _fetch_datasets_server_rows(
        dataset="amalia-llm/amalia-Nemotron-SFT-SWE-v2",
        config="default",
        split="agentless",
        cache_dir=cache_dir,
        limit=max_rows,
    )


def load_amalia_sft_replay_subset(
    max_rows: int = 1000,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Compatibilidade retroativa: agrega Math + SWE reais em vez do split cultural `ramp_down`."""
    half_math = int(max_rows * 0.6)
    half_swe = max_rows - half_math
    return load_nemotron_math_replay(max_rows=half_math, cache_dir=cache_dir) + load_nemotron_swe_replay(
        max_rows=half_swe, cache_dir=cache_dir
    )


def mix_with_replay(
    pt_pt_examples: list[dict[str, Any]],
    replay_examples: list[dict[str, Any]],
    *,
    replay_ratio: float = 0.18,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Mistura exemplos pt-PT com 10%–20% de Replay técnico para proteger inteligência."""
    if not (0.0 <= replay_ratio < 0.5):
        raise ValueError("replay_ratio deve estar entre 0.0 e 0.5 (recomendado: 0.15–0.20).")

    rng = random.Random(seed)
    pt_copy = list(pt_pt_examples)
    rep_copy = list(replay_examples)
    rng.shuffle(pt_copy)
    rng.shuffle(rep_copy)

    if replay_ratio == 0.0 or not rep_copy:
        return pt_copy

    target_replay = min(len(rep_copy), int(round(len(pt_copy) * replay_ratio / (1.0 - replay_ratio))))
    mixed = pt_copy + rep_copy[:target_replay]
    rng.shuffle(mixed)
    return mixed
