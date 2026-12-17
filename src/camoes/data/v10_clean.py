"""Carregadores e auditoria de proveniência 100% Apache-2.0 / permissiva para o `CAMÕES-v1.0` (Fase 3).

Política legal do `CAMÕES-v1.0` (Opção 1 — zero zonas cinzentas):
- Modelo base: `Qwen/Qwen3.5-9B` (`apache-2.0`).
- Cultura e multi-turno pt-PT: `amalia-llm/PT-Culture_Data` (`apache-2.0`, v1 + v2 estratificado).
- Conversas quotidianas pt-PT e self-replay (tool-calling, código, `<think>`): gerados localmente
  pelo próprio `Qwen/Qwen3.5-9B` (`apache-2.0`) + pares contrastivos originais do projeto (`apache-2.0`).
- Replay de Matemática: `open-r1/OpenR1-Math-220k` (`apache-2.0`, gerado com DeepSeek-R1 MIT).
- Replay de Código / SWE: `nvidia/Nemotron-SFT-SWE-v2` (upstream NVIDIA, filtrado linha a linha por
  licenças permissivas explícitas: `apache-2.0`, `mit`, `bsd-2-clause`, `bsd-3-clause`, `cc-by-4.0`).
- Excluídos por omissão:
  * `amalia-llm/amalia-Nemotron-SFT-Math-v3` (continha linhas `cc-by-sa-4.0`);
  * `amalia-llm/smoltalk2_everyday_conv_pt` (gerado com Gemma 3 / termos Google);
  * `amalia-llm/ptpt-linguistics-if` — licença `Apache-2.0` confirmada pela equipa AMALIA em
    2026-12-14 (e já declarada no cartão do Hub). Mantém-se fora por omissão apenas para
    reproduzir exatamente as releases `v1.0`–`v1.4` (treinadas sem ele); entra com opt-in
    explícito (`allow_confirmed_linguistics_if=True`), só como alvo SFT e nunca em DPO.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

from camoes.data.loaders import DEFAULT_CACHE_DIR, _download_hf_file

ALLOWED_PERMISSIVE_LICENSES: frozenset[str] = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd-2-clause",
        "bsd-3-clause",
        "cc-by-4.0",
    }
)

BLOCKED_V10_SOURCES: frozenset[str] = frozenset(
    {
        "amalia-llm/smoltalk2_everyday_conv_pt",
        "amalia-llm/amalia-Nemotron-SFT-Math-v3",
        "amalia-llm/amalia-Nemotron-SFT-SWE-v2",
    }
)

V10_SOURCE_METADATA: dict[str, dict[str, str]] = {
    "amalia-llm/PT-Culture_Data": {
        "license": "apache-2.0",
        "attribution": "AMALIA Project (amalia-llm/PT-Culture_Data, PROPOR 2026)",
        "upstream_repo": "https://huggingface.co/datasets/amalia-llm/PT-Culture_Data",
    },
    "open-r1/OpenR1-Math-220k": {
        "license": "apache-2.0",
        "attribution": "Hugging Face Open-R1 (open-r1/OpenR1-Math-220k, DeepSeek-R1 traces)",
        "upstream_repo": "https://huggingface.co/datasets/open-r1/OpenR1-Math-220k",
    },
    "nvidia/Nemotron-SFT-SWE-v2": {
        "license": "cc-by-4.0/apache-2.0/mit/bsd",
        "attribution": "NVIDIA Corporation (nvidia/Nemotron-SFT-SWE-v2, per-row permissive filter)",
        "upstream_repo": "https://huggingface.co/datasets/nvidia/Nemotron-SFT-SWE-v2",
    },
    "camoes_self_replay_qwen35": {
        "license": "apache-2.0",
        "attribution": "Projeto CAMÕES — self-replay gerado localmente por Qwen/Qwen3.5-9B (Apache-2.0)",
        "upstream_repo": "https://huggingface.co/Qwen/Qwen3.5-9B",
    },
    "camoes_everyday_pt_qwen35": {
        "license": "apache-2.0",
        "attribution": "Projeto CAMÕES — diálogos pt-PT gerados localmente por Qwen/Qwen3.5-9B (Apache-2.0)",
        "upstream_repo": "https://huggingface.co/Qwen/Qwen3.5-9B",
    },
    "camoes_discriminative_pt": {
        "license": "apache-2.0",
        "attribution": "Projeto CAMÕES — catálogo contrastivo original pt-PT vs pt-BR (Apache-2.0)",
        "upstream_repo": "https://github.com/serraoafonso/projeto_camoes",
    },
    "camoes_concise_pt": {
        "license": "apache-2.0",
        "attribution": "Projeto CAMÕES — catálogo original de diálogos curtos e concisão seletiva em pt-PT (Apache-2.0)",
        "upstream_repo": "https://github.com/serraoafonso/projeto_camoes",
    },
}


def normalize_license(raw: str | None) -> str:
    if not raw:
        return ""
    return raw.strip().lower().replace("_", "-")


def assert_v10_record_compliant(
    record: dict[str, Any],
    *,
    allow_confirmed_linguistics_if: bool = False,
) -> None:
    """Valida que um registo SFT/DPO cumpre rigorosamente a política Apache-2.0/permissiva da v1.0."""
    src = str(record.get("source") or "").strip()
    if src in BLOCKED_V10_SOURCES:
        raise ValueError(f"Fonte bloqueada na política v1.0 limpa: {src}")
    if src == "amalia-llm/ptpt-linguistics-if" and not allow_confirmed_linguistics_if:
        raise ValueError(
            "amalia-llm/ptpt-linguistics-if está excluído por omissão na linha v1.x (reprodutibilidade); "
            "licença Apache-2.0 confirmada em 2026-12-14 — usar allow_confirmed_linguistics_if=True para incluir."
        )
    lic = normalize_license(str(record.get("license") or ""))
    if lic not in ALLOWED_PERMISSIVE_LICENSES:
        raise ValueError(
            f"Licença '{lic or 'MISSING'}' não permitida na v1.0 (fonte={src}). "
            f"Permitidas: {sorted(ALLOWED_PERMISSIVE_LICENSES)}"
        )


def _conversation_char_length(conv: list[dict[str, Any]]) -> int:
    total = 0
    for msg in conv:
        if isinstance(msg, dict):
            total += len(str(msg.get("content") or msg.get("value") or ""))
    return total


def _assistant_turn_lengths(conv: list[dict[str, Any]]) -> list[int]:
    lengths: list[int] = []
    for idx, msg in enumerate(conv):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or msg.get("from") or "").strip().lower()
        is_asst = role in {"assistant", "gpt", "model"} or (not role and idx % 2 == 1)
        if is_asst:
            lengths.append(len(str(msg.get("content") or msg.get("value") or "")))
    return lengths


def load_pt_culture_stratified(
    *,
    n_single_turn: int = 800,
    n_multiturn: int = 450,
    include_v1_proverbs: bool = True,
    n_proverbs: int = 120,
    max_chars: int = 5500,
    seed: int = 42,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    exclude_task_types: tuple[str, ...] = (),
    preferred_task_types: tuple[str, ...] | None = None,
    min_assistant_chars: int = 0,
    min_multiturn_avg_chars: int = 0,
) -> list[dict[str, Any]]:
    """Carrega `amalia-llm/PT-Culture_Data` (Apache-2.0) estratificado por domínio cultural e multi-turno.

    Amostra equilibradamente todas as 9 categorias de `v2` (`Festivals`, `Holidays`, `Gastronomy`,
    `Geography`, `Heritage`, `Sports`, `Personalities`, `Literature`, `Audiovisual`), separando
    exemplos de turno único e diálogos `MultiTurn`, mais provérbios portugueses de `v1`.

    Os parâmetros opcionais (`exclude_task_types`, `preferred_task_types`, `min_assistant_chars`,
    `min_multiturn_avg_chars`) permitem na `v1.1` privilegiar respostas desenvolvidas (`QA_Long`,
    `Cultural_Context`, `Comparison`) em detrimento de `QA_Short` / `Verification`, mantendo
    retrocompatibilidade total com a `v1.0` quando omitidos.
    """
    rng = random.Random(seed)
    v2_path = _download_hf_file(
        "amalia-llm/PT-Culture_Data",
        "culture_data_sft_v2.jsonl",
        cache_dir=cache_dir,
    )

    excluded = {t.strip() for t in exclude_task_types if t.strip()}
    preferred = {t.strip() for t in preferred_task_types} if preferred_task_types else None

    single_preferred_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    single_fallback_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    multi_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

    with v2_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            conv = row.get("conversations") or row.get("messages") or []
            if len(conv) < 2 or _conversation_char_length(conv) > max_chars:
                continue
            cat = str(row.get("category") or "Other")
            task = str(row.get("_task_type") or "")
            is_mt = task == "MultiTurn" or len(conv) >= 4
            if not is_mt and task in excluded:
                continue

            asst_lens = _assistant_turn_lengths(conv)
            if not asst_lens:
                continue
            avg_asst = sum(asst_lens) / len(asst_lens)

            row["license"] = "apache-2.0"
            row["source"] = f"PT-Culture_Data:v2:{cat}:{'MultiTurn' if is_mt else task or 'Single'}"
            if is_mt:
                if min_multiturn_avg_chars > 0 and avg_asst < min_multiturn_avg_chars:
                    continue
                multi_by_cat[cat].append(row)
            else:
                if min_assistant_chars > 0 and avg_asst < min_assistant_chars:
                    continue
                if preferred is None or task in preferred:
                    single_preferred_by_cat[cat].append(row)
                else:
                    single_fallback_by_cat[cat].append(row)

    def _stratified_sample(buckets: dict[str, list[dict[str, Any]]], target: int) -> list[dict[str, Any]]:
        if target <= 0 or not buckets:
            return []
        cats = sorted(buckets.keys())
        for c in cats:
            rng.shuffle(buckets[c])
        picked: list[dict[str, Any]] = []
        # Distribuição equitativa em rondas (round-robin) para não sobre-representar só Personalities
        idx_map = {c: 0 for c in cats}
        while len(picked) < target:
            progressed = False
            for c in cats:
                if len(picked) >= target:
                    break
                i = idx_map[c]
                if i < len(buckets[c]):
                    picked.append(buckets[c][i])
                    idx_map[c] = i + 1
                    progressed = True
            if not progressed:
                break
        return picked

    single_target = max(n_single_turn - (n_proverbs if include_v1_proverbs else 0), 0)
    selected = _stratified_sample(single_preferred_by_cat, single_target)
    if len(selected) < single_target and single_fallback_by_cat:
        selected.extend(_stratified_sample(single_fallback_by_cat, single_target - len(selected)))
    selected.extend(_stratified_sample(multi_by_cat, n_multiturn))

    if include_v1_proverbs and n_proverbs > 0:
        v1_path = _download_hf_file(
            "amalia-llm/PT-Culture_Data",
            "culture_data_sft.jsonl",
            cache_dir=cache_dir,
        )
        proverbs: list[dict[str, Any]] = []
        with v1_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                cat = str(row.get("category") or "").lower()
                if "proverb" not in cat:
                    continue
                conv = row.get("conversations") or row.get("messages") or []
                if len(conv) < 2 or _conversation_char_length(conv) > max_chars:
                    continue
                row["license"] = "apache-2.0"
                row["source"] = "PT-Culture_Data:v1:Proverbs"
                proverbs.append(row)
        rng.shuffle(proverbs)
        selected.extend(proverbs[:n_proverbs])

    rng.shuffle(selected)
    return selected


def load_openr1_math_apache2(
    *,
    max_rows: int = 260,
    max_chars: int = 5800,
    max_scan: int = 3500,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Carrega exemplos verificados de `open-r1/OpenR1-Math-220k` (`apache-2.0`).

    Seleciona apenas soluções verificadas (`correctness_count >= 1`) com bloco `<think>...</think>`
    fechado e resposta final visível dentro de `max_chars`, garantindo zero truncagem em SFT.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"openr1_math_v10_max{max_chars}.jsonl"

    kept: list[dict[str, Any]] = []
    if cache_path.exists():
        kept = [
            json.loads(line)
            for line in cache_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(kept) >= max_rows:
            return kept[:max_rows]

    seen_uuids = {str(r.get("uuid") or "") for r in kept}
    offset = 0
    page_size = 100
    with httpx.Client(timeout=45.0) as client:
        while len(kept) < max_rows and offset < max_scan:
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=open-r1/OpenR1-Math-220k&config=default&split=train"
                f"&offset={offset}&length={page_size}"
            )
            resp = client.get(url)
            resp.raise_for_status()
            batch = [item["row"] for item in resp.json().get("rows", [])]
            if not batch:
                break
            offset += len(batch)

            for row in batch:
                uid = str(row.get("uuid") or "")
                if uid and uid in seen_uuids:
                    continue
                if int(row.get("correctness_count") or 0) < 1:
                    continue
                msgs = row.get("messages") or []
                if len(msgs) != 2:
                    continue
                user_txt = str(msgs[0].get("content") or "").strip()
                asst_txt = str(msgs[1].get("content") or "").strip()
                if not user_txt or not asst_txt:
                    continue
                if "<think>" not in asst_txt or "</think>" not in asst_txt:
                    continue
                after_think = asst_txt.split("</think>", 1)[1].strip()
                if len(after_think) < 15:
                    continue
                if len(user_txt) + len(asst_txt) > max_chars:
                    continue

                item = {
                    "uuid": uid,
                    "messages": [
                        {"role": "user", "content": user_txt},
                        {"role": "assistant", "content": asst_txt},
                    ],
                    "source": f"open-r1/OpenR1-Math-220k:{row.get('problem_type') or 'Math'}",
                    "license": "apache-2.0",
                }
                kept.append(item)
                if uid:
                    seen_uuids.add(uid)
                if len(kept) >= max_rows:
                    break

    with cache_path.open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return kept[:max_rows]


def load_nemotron_swe_permissive(
    *,
    max_rows: int = 200,
    max_chars: int = 5800,
    max_scan: int = 6000,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Faz stream do upstream `nvidia/Nemotron-SFT-SWE-v2` (`agentless.jsonl`) filtrando por licença.

    Garante verificação linha a linha do campo `license` contra `ALLOWED_PERMISSIVE_LICENSES`
    (`apache-2.0`, `mit`, `bsd-2-clause`, `bsd-3-clause`, `cc-by-4.0`) e limite de comprimento
    para caber integralmente em `max_seq_length=2048`.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"nemotron_swe_v2_v10_max{max_chars}.jsonl"

    kept: list[dict[str, Any]] = []
    if cache_path.exists():
        kept = [
            json.loads(line)
            for line in cache_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(kept) >= max_rows:
            return kept[:max_rows]

    seen_uuids = {str(r.get("uuid") or "") for r in kept}
    url = "https://huggingface.co/datasets/nvidia/Nemotron-SFT-SWE-v2/resolve/main/data/agentless.jsonl"
    scanned = 0
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.strip():
                continue
            scanned += 1
            if scanned > max_scan:
                break
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            lic = normalize_license(str(row.get("license") or ""))
            if lic not in ALLOWED_PERMISSIVE_LICENSES:
                continue
            uid = str(row.get("uuid") or "")
            if uid and uid in seen_uuids:
                continue
            msgs = row.get("messages") or []
            if len(msgs) < 2:
                continue
            if _conversation_char_length(msgs) > max_chars:
                continue
            # Evitar respostas demasiado curtas ou vazias
            asst_chars = sum(
                len(str(m.get("content") or ""))
                for m in msgs
                if isinstance(m, dict) and m.get("role") == "assistant"
            )
            if asst_chars < 60:
                continue

            item = {
                "uuid": uid,
                "messages": msgs,
                "source": "nvidia/Nemotron-SFT-SWE-v2:agentless",
                "license": lic,
            }
            kept.append(item)
            if uid:
                seen_uuids.add(uid)
            if len(kept) >= max_rows:
                break

    with cache_path.open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return kept[:max_rows]
