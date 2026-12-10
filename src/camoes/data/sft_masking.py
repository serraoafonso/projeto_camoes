"""Máscara determinística de loss apenas nas respostas do assistente e metadados de reprodutibilidade.

Evita calcular loss SFT sobre system prompts, esquemas XML/JSON de ferramentas, mensagens
do utilizador e blocos `<tool_response>` (que no template do Qwen3.5 são envolvidos por
`<|im_start|>user\n<tool_response>...<|im_end|>`).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
from pathlib import Path
from typing import Any

IGNORE_INDEX = -100


def find_subsequence_positions(seq: list[int], subseq: list[int]) -> list[int]:
    """Devolve todos os índices iniciais onde `subseq` ocorre em `seq` (sem sobreposição)."""
    if not subseq or len(subseq) > len(seq):
        return []
    m = len(subseq)
    positions: list[int] = []
    i = 0
    limit = len(seq) - m + 1
    while i < limit:
        if seq[i : i + m] == subseq:
            positions.append(i)
            i += m
        else:
            i += 1
    return positions


def mask_assistant_only_labels(
    input_ids: list[int],
    assistant_header_ids: list[int],
    im_end_ids: list[int],
    *,
    mask_truncated_turn: bool = True,
) -> tuple[list[int], int]:
    """Constrói `labels` com `-100` fora das respostas do assistente.

    - Mascara `<|im_start|>system...`, `<|im_start|>user...`, `<tool_response>` e o próprio
      cabeçalho `<|im_start|>assistant\n`.
    - Mantém ativos (não mascarados) o corpo da resposta do assistente **e** o marcador final
      `<|im_end|>` para que o modelo aprenda exatamente onde parar (reduzindo loops/over-generation).
    - Quando `mask_truncated_turn=True` (por omissão), um turno de assistente truncado por
      `max_length` (sem `<|im_end|>`) é mantido a `-100` para não ensinar o modelo a continuar
      a gerar sem emitir token de paragem.
    - Devolve `(labels, num_unmasked_tokens)`.
    """
    n = len(input_ids)
    labels = [IGNORE_INDEX] * n
    if not assistant_header_ids or not im_end_ids:
        return labels, 0

    header_len = len(assistant_header_ids)
    end_len = len(im_end_ids)
    starts = find_subsequence_positions(input_ids, assistant_header_ids)
    unmasked = 0

    for h_start in starts:
        content_start = h_start + header_len
        if content_start >= n:
            continue

        # Procurar o próximo `<|im_end|>` que fecha este turno do assistente
        end_pos = -1
        for j in range(content_start, n - end_len + 1):
            if input_ids[j : j + end_len] == im_end_ids:
                end_pos = j + end_len
                break

        if end_pos == -1:
            if mask_truncated_turn:
                continue
            stop = n
        else:
            stop = end_pos

        for idx in range(content_start, stop):
            if labels[idx] == IGNORE_INDEX:
                labels[idx] = input_ids[idx]
                unmasked += 1

    return labels, unmasked


def count_truncated_assistant_turns(
    input_ids: list[int],
    assistant_header_ids: list[int],
    im_end_ids: list[int],
) -> int:
    """Conta turnos de assistente cuja sequência termina sem o respetivo `<|im_end|>`."""
    n = len(input_ids)
    if not assistant_header_ids or not im_end_ids:
        return 0
    header_len = len(assistant_header_ids)
    end_len = len(im_end_ids)
    truncated = 0
    for h_start in find_subsequence_positions(input_ids, assistant_header_ids):
        content_start = h_start + header_len
        if content_start >= n:
            truncated += 1
            continue
        found = any(
            input_ids[j : j + end_len] == im_end_ids
            for j in range(content_start, n - end_len + 1)
        )
        if not found:
            truncated += 1
    return truncated


class AssistantOnlyDataCollator:
    """DataCollator que preserva `labels` pré-mascarados e faz padding com `-100`.

    Evita o comportamento do `DataCollatorForLanguageModeling` default do TRL, que pode
    sobrescrever `labels` com cópias de `input_ids` quando `completion_only_loss=False`.
    """

    def __init__(self, pad_token_id: int, label_pad_token_id: int = IGNORE_INDEX) -> None:
        self.pad_token_id = int(pad_token_id)
        self.label_pad_token_id = int(label_pad_token_id)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for feat in features:
            ids = list(feat["input_ids"])
            mask = list(feat.get("attention_mask") or ([1] * len(ids)))
            lbls = list(feat["labels"])
            pad_n = max_len - len(ids)
            batch_input_ids.append(ids + [self.pad_token_id] * pad_n)
            batch_attention_mask.append(mask + [0] * pad_n)
            batch_labels.append(lbls + [self.label_pad_token_id] * pad_n)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def compute_file_sha256(path: Path) -> str | None:
    """Calcula SHA-256 de um ficheiro local para rastreabilidade (Regra 4)."""
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_repro_metadata(dataset_path: Path | None = None) -> dict[str, Any]:
    """Recolhe commit Git, versões de bibliotecas ML e SHA-256 do dataset."""
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:  # noqa: BLE001
        git_commit = "unknown"

    pkg_versions: dict[str, str | None] = {}
    for pkg in ("torch", "transformers", "trl", "peft", "unsloth", "datasets", "accelerate"):
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = None

    return {
        "git_commit": git_commit,
        "python_version": platform.python_version(),
        "packages": pkg_versions,
        "dataset_sha256": compute_file_sha256(dataset_path) if dataset_path is not None else None,
    }
