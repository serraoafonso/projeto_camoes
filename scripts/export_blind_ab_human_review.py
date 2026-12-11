#!/usr/bin/env python3
"""Regra de Ouro 3 — Exportador de Revisão Humana Cega A/B (Projeto CAMÕES).

Gera um pacote cego A/B comparando o modelo candidato (ex.: CAMÕES-v1.1-BF16) contra
os modelos de referência (Qwen3.5-9B Base e AMALIA-9B-0626-DPO), com:
- Posição A/B baralhada aleatoriamente (50/50 por confronto) e ordem baralhada;
- Layout intercalado turno a turno para leitura justa e rápida;
- Página HTML autónoma offline (`blind_ab_review.html`) com gravação automática no
  browser (`localStorage`) e exportação direta para CSV;
- Versão Markdown (`blind_ab_conversations.md`) + CSV (`human_ab_sheet.csv`);
- Chave selada (`answer_key.json`) separada para desocultação posterior via
  `scripts/score_blind_ab_human_review.py`.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
from pathlib import Path
from typing import Any


def _load_p3b3_by_id(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rows[str(obj["id"])] = obj
    return rows


def build_blind_ab_pairs(
    candidate_label: str,
    candidate_traces: dict[str, dict[str, Any]],
    opponents: list[tuple[str, dict[str, dict[str, Any]]]],
    *,
    pairs_per_opponent: int = 18,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Constrói pares cegos A/B balanceados em posição e baralhados."""
    rng = random.Random(seed)
    common_ids = sorted(
        set(candidate_traces.keys()).intersection(*(set(tr.keys()) for _, tr in opponents)),
        key=lambda x: (int(x[1:]) if x.startswith("p") and x[1:].isdigit() else 9999, x),
    )

    # Disjuntar os IDs entre oponentes sempre que possível para maximizar cobertura temática
    shuffled_ids = list(common_ids)
    rng.shuffle(shuffled_ids)

    raw_pairs: list[dict[str, Any]] = []
    cursor = 0
    for opp_label, opp_traces in opponents:
        n = min(pairs_per_opponent, len(common_ids))
        chosen_ids: list[str] = []
        while len(chosen_ids) < n:
            if cursor >= len(shuffled_ids):
                rng.shuffle(shuffled_ids)
                cursor = 0
            cid = shuffled_ids[cursor]
            cursor += 1
            if cid not in chosen_ids:
                chosen_ids.append(cid)

        # Balancear exatamente 50/50 posição A vs B
        candidate_is_a_flags = [True] * (n // 2) + [False] * (n - n // 2)
        rng.shuffle(candidate_is_a_flags)

        for cid, cand_is_a in zip(chosen_ids, candidate_is_a_flags):
            cand_row = candidate_traces[cid]
            opp_row = opp_traces[cid]
            user_turns = cand_row.get("user_turns") or opp_row.get("user_turns") or []
            if cand_is_a:
                model_a, turns_a = candidate_label, cand_row.get("assistant_turns") or []
                model_b, turns_b = opp_label, opp_row.get("assistant_turns") or []
            else:
                model_a, turns_a = opp_label, opp_row.get("assistant_turns") or []
                model_b, turns_b = candidate_label, cand_row.get("assistant_turns") or []

            raw_pairs.append(
                {
                    "item_id": cid,
                    "matchup": f"{candidate_label} vs {opp_label}",
                    "candidate_label": candidate_label,
                    "opponent_label": opp_label,
                    "model_a": model_a,
                    "model_b": model_b,
                    "user_turns": user_turns,
                    "turns_a": turns_a,
                    "turns_b": turns_b,
                }
            )

    rng.shuffle(raw_pairs)

    blind_items: list[dict[str, Any]] = []
    answer_key: list[dict[str, Any]] = []
    for idx, pair in enumerate(raw_pairs, start=1):
        pair_id = f"pair_{idx:02d}"
        blind_items.append(
            {
                "pair_id": pair_id,
                "user_turns": pair["user_turns"],
                "turns_a": pair["turns_a"],
                "turns_b": pair["turns_b"],
            }
        )
        answer_key.append(
            {
                "pair_id": pair_id,
                "item_id": pair["item_id"],
                "matchup": pair["matchup"],
                "candidate_label": pair["candidate_label"],
                "opponent_label": pair["opponent_label"],
                "model_a": pair["model_a"],
                "model_b": pair["model_b"],
            }
        )
    return blind_items, answer_key


def _render_html(blind_items: list[dict[str, Any]], title: str) -> str:
    payload_json = json.dumps(blind_items, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="pt-PT">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-alt: #162032;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --a-bg: #172554;
    --b-bg: #1e1b4b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  header {{
    position: sticky;
    top: 0;
    z-index: 20;
    background: rgba(15, 23, 42, 0.96);
    border-bottom: 1px solid var(--border);
    padding: 14px 24px;
    backdrop-filter: blur(8px);
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    justify-content: space-between;
  }}
  header h1 {{ margin: 0; font-size: 18px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  input[type="text"] {{
    background: var(--panel);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 7px 10px;
    border-radius: 8px;
    font-size: 14px;
  }}
  button {{
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 8px 14px;
    border-radius: 8px;
    cursor: pointer;
    font-weight: 600;
    font-size: 13px;
  }}
  button.primary {{ background: #0284c7; border-color: #38bdf8; color: #fff; }}
  button.primary:hover {{ background: #0369a1; }}
  button.active-a {{ background: #2563eb; border-color: #60a5fa; color: #fff; }}
  button.active-tie {{ background: #d97706; border-color: #fbbf24; color: #fff; }}
  button.active-b {{ background: #7c3aed; border-color: #a78bfa; color: #fff; }}
  .progress {{
    font-size: 13px;
    color: var(--accent);
    font-weight: 600;
  }}
  main {{
    max-width: 1200px;
    margin: 20px auto 80px;
    padding: 0 20px;
  }}
  .instructions {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 24px;
    font-size: 14px;
  }}
  .instructions ul {{ margin: 8px 0 0 18px; padding: 0; }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 24px;
  }}
  .card.done {{ border-color: #16a34a; }}
  .card-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 8px;
  }}
  .badge {{
    font-size: 12px;
    padding: 3px 9px;
    border-radius: 999px;
    background: #334155;
    color: var(--muted);
  }}
  .badge.done {{ background: #14532d; color: #86efac; }}
  .turn {{
    margin-bottom: 14px;
    padding: 12px;
    background: var(--panel-alt);
    border-radius: 10px;
    border: 1px solid #263244;
  }}
  .user-msg {{
    font-weight: 600;
    color: #f8fafc;
    margin-bottom: 10px;
    white-space: pre-wrap;
  }}
  .cols {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }}
  @media (max-width: 820px) {{
    .cols {{ grid-template-columns: 1fr; }}
  }}
  .resp {{
    border-radius: 8px;
    padding: 12px;
    white-space: pre-wrap;
    font-size: 14px;
    border: 1px solid var(--border);
  }}
  .resp-a {{ background: var(--a-bg); border-color: #1d4ed8; }}
  .resp-b {{ background: var(--b-bg); border-color: #6d28d9; }}
  .resp-title {{
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 6px;
    color: #93c5fd;
  }}
  .resp-b .resp-title {{ color: #c4b5fd; }}
  .vote-bar {{
    margin-top: 14px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 12px;
    align-items: center;
  }}
  .vote-group {{ display: flex; flex-direction: column; gap: 6px; }}
  .vote-group label {{ font-size: 12px; color: var(--muted); font-weight: 600; }}
  .btn-row {{ display: flex; gap: 6px; }}
  .btn-row button {{ flex: 1; }}
  .note-input {{ width: 100%; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>{html.escape(title)}</h1>
    <div class="progress" id="progressText">0 / {len(blind_items)} pares avaliados</div>
  </div>
  <div class="controls">
    <input type="text" id="reviewerName" placeholder="Nome do revisor (ex.: Afonso)" />
    <button onclick="filterPending()" id="filterBtn">Mostrar só por avaliar</button>
    <button class="primary" onclick="downloadCSV()">Descarregar CSV preenchido</button>
  </div>
</header>

<main>
  <div class="instructions">
    <strong>Instruções de Revisão Cega (Regra de Ouro 3 — Projeto CAMÕES):</strong>
    <ul>
      <li>Os modelos <strong>A</strong> e <strong>B</strong> estão totalmente anonimizados e baralhados em cada par.</li>
      <li><strong>1) Fidelidade pt-PT:</strong> qual soa mais genuinamente a Português Europeu (vocabulário, pronomes/clíticos, construção "estar a + infinitivo", sem brasileirismos)?</li>
      <li><strong>2) Preferência Global:</strong> qual preferirias como teu assistente em Portugal (naturalidade + utilidade + correção factual; penaliza respostas cortadas a meio ou alucinações, <em>não</em> favoreças só por ser mais longa)?</li>
      <li>O progresso fica guardado automaticamente neste browser. No fim, clica em <strong>Descarregar CSV preenchido</strong> e guarda-o como <code>results/human_review_v11_ab/human_ab_verdicts.csv</code>.</li>
    </ul>
  </div>
  <div id="cards"></div>
</main>

<script>
const ITEMS = {payload_json};
const STORAGE_KEY = "camoes_v11_blind_ab_review_v1";
let state = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{{"reviewer":"","votes":{{}}}}');
let onlyPending = false;

function saveState() {{
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  updateProgress();
}}

function escapeHtml(s) {{
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}}

function isDone(pid) {{
  const v = state.votes[pid] || {{}};
  return Boolean(v.pt_pt && v.overall);
}}

function updateProgress() {{
  const done = ITEMS.filter(it => isDone(it.pair_id)).length;
  document.getElementById("progressText").textContent = `${{done}} / ${{ITEMS.length}} pares avaliados`;
}}

function setVote(pid, field, val) {{
  state.votes[pid] = state.votes[pid] || {{}};
  state.votes[pid][field] = val;
  saveState();
  renderCards();
}}

function setNote(pid, val) {{
  state.votes[pid] = state.votes[pid] || {{}};
  state.votes[pid].notes = val;
  saveState();
}}

function filterPending() {{
  onlyPending = !onlyPending;
  document.getElementById("filterBtn").textContent = onlyPending ? "Mostrar todos" : "Mostrar só por avaliar";
  renderCards();
}}

function renderCards() {{
  const container = document.getElementById("cards");
  const htmlParts = [];
  ITEMS.forEach((item, idx) => {{
    const done = isDone(item.pair_id);
    if (onlyPending && done) return;
    const v = state.votes[item.pair_id] || {{}};
    let turnsHtml = "";
    const nTurns = Math.max(item.user_turns.length, item.turns_a.length, item.turns_b.length);
    for (let t = 0; t < nTurns; t++) {{
      const u = item.user_turns[t] || "";
      const a = item.turns_a[t] || "";
      const b = item.turns_b[t] || "";
      turnsHtml += `
        <div class="turn">
          <div class="user-msg">Turno ${{t + 1}} — Utilizador: ${{escapeHtml(u)}}</div>
          <div class="cols">
            <div class="resp resp-a">
              <div class="resp-title">Assistente A</div>
              ${{escapeHtml(a)}}
            </div>
            <div class="resp resp-b">
              <div class="resp-title">Assistente B</div>
              ${{escapeHtml(b)}}
            </div>
          </div>
        </div>`;
    }}
    htmlParts.push(`
      <section class="card ${{done ? "done" : ""}}" id="card_${{item.pair_id}}">
        <div class="card-head">
          <strong>Par #${{idx + 1}} (${{item.pair_id}})</strong>
          <span class="badge ${{done ? "done" : ""}}">${{done ? "Avaliado" : "Por avaliar"}}</span>
        </div>
        ${{turnsHtml}}
        <div class="vote-bar">
          <div class="vote-group">
            <label>1. Fidelidade pt-PT (qual soa mais português europeu?)</label>
            <div class="btn-row">
              <button class="${{v.pt_pt === "A" ? "active-a" : ""}}" onclick="setVote('${{item.pair_id}}','pt_pt','A')">A</button>
              <button class="${{v.pt_pt === "TIE" ? "active-tie" : ""}}" onclick="setVote('${{item.pair_id}}','pt_pt','TIE')">Empate</button>
              <button class="${{v.pt_pt === "B" ? "active-b" : ""}}" onclick="setVote('${{item.pair_id}}','pt_pt','B')">B</button>
            </div>
          </div>
          <div class="vote-group">
            <label>2. Preferência Global (qual preferirias usar?)</label>
            <div class="btn-row">
              <button class="${{v.overall === "A" ? "active-a" : ""}}" onclick="setVote('${{item.pair_id}}','overall','A')">A</button>
              <button class="${{v.overall === "TIE" ? "active-tie" : ""}}" onclick="setVote('${{item.pair_id}}','overall','TIE')">Empate</button>
              <button class="${{v.overall === "B" ? "active-b" : ""}}" onclick="setVote('${{item.pair_id}}','overall','B')">B</button>
            </div>
          </div>
          <div class="vote-group">
            <label>Notas rápidas (opcional — ex.: "A usou sorvete", "B cortou frase")</label>
            <input class="note-input" type="text" value="${{escapeHtml(v.notes || "")}}" oninput="setNote('${{item.pair_id}}', this.value)" placeholder="Observações..." />
          </div>
        </div>
      </section>
    `);
  }});
  container.innerHTML = htmlParts.join("");
  updateProgress();
}}

function csvCell(val) {{
  const s = String(val ?? "");
  return '"' + s.replaceAll('"', '""') + '"';
}}

function downloadCSV() {{
  const reviewer = document.getElementById("reviewerName").value.trim() || "revisor";
  const rows = [["pair_id", "revisor_nome", "pt_pt_winner", "overall_winner", "notas"]];
  ITEMS.forEach(item => {{
    const v = state.votes[item.pair_id] || {{}};
    rows.push([item.pair_id, reviewer, v.pt_pt || "", v.overall || "", v.notes || ""]);
  }});
  const csv = rows.map(r => r.map(csvCell).join(",")).join("\\n") + "\\n";
  const blob = new Blob([csv], {{ type: "text/csv;charset=utf-8;" }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "human_ab_verdicts.csv";
  a.click();
  URL.revokeObjectURL(url);
}}

const revInput = document.getElementById("reviewerName");
revInput.value = state.reviewer || "";
revInput.addEventListener("input", e => {{
  state.reviewer = e.target.value;
  saveState();
}});
renderCards();
</script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Exportar pacote cego A/B humano (Regra 3)")
    parser.add_argument(
        "--candidate-label",
        type=str,
        default="CAMÕES-v1.1-BF16",
    )
    parser.add_argument(
        "--candidate-trace",
        type=Path,
        default=Path("results/camoes_v11_final_bf16_eval/traces/p3b3.jsonl"),
    )
    parser.add_argument(
        "--base-label",
        type=str,
        default="Qwen3.5-9B-Base-BF16",
    )
    parser.add_argument(
        "--base-trace",
        type=Path,
        default=Path("results/qwen35_9b_base_bf16_eval/traces/p3b3.jsonl"),
    )
    parser.add_argument(
        "--amalia-label",
        type=str,
        default="AMALIA-9B-0626-DPO-BF16",
    )
    parser.add_argument(
        "--amalia-trace",
        type=Path,
        default=Path("results/amalia_9b_0626_dpo_bf16_eval/traces/p3b3.jsonl"),
    )
    parser.add_argument("--pairs-per-opponent", type=int, default=18)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=Path("results/human_review_v11_ab"))
    args = parser.parse_args()

    cand = _load_p3b3_by_id(args.candidate_trace)
    base = _load_p3b3_by_id(args.base_trace)
    amalia = _load_p3b3_by_id(args.amalia_trace)

    blind_items, answer_key = build_blind_ab_pairs(
        args.candidate_label,
        cand,
        [(args.base_label, base), (args.amalia_label, amalia)],
        pairs_per_opponent=args.pairs_per_opponent,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    html_path = args.output_dir / "blind_ab_review.html"
    md_path = args.output_dir / "blind_ab_conversations.md"
    csv_path = args.output_dir / "human_ab_sheet.csv"
    key_path = args.output_dir / "answer_key.json"

    html_path.write_text(
        _render_html(blind_items, f"Revisão Humana Cega A/B — Projeto CAMÕES ({args.candidate_label})"),
        encoding="utf-8",
    )

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_id", "revisor_nome", "pt_pt_winner", "overall_winner", "notas"])
        for it in blind_items:
            w.writerow([it["pair_id"], "", "", "", ""])

    md_lines = [
        "# Revisão Humana Cega A/B — Projeto CAMÕES",
        "",
        f"Total de pares cegos: **{len(blind_items)}** (modelos A/B anonimizados e baralhados).",
        "Para uma experiência mais rápida, abre `blind_ab_review.html` no browser; em alternativa, preenche `human_ab_sheet.csv` com `A`, `B` ou `TIE`.",
        "",
    ]
    for idx, it in enumerate(blind_items, start=1):
        md_lines.append(f"## Par {idx:02d} (`{it['pair_id']}`)")
        md_lines.append("")
        n_turns = max(len(it["user_turns"]), len(it["turns_a"]), len(it["turns_b"]))
        for t in range(n_turns):
            u = it["user_turns"][t] if t < len(it["user_turns"]) else ""
            a = it["turns_a"][t] if t < len(it["turns_a"]) else ""
            b = it["turns_b"][t] if t < len(it["turns_b"]) else ""
            md_lines.append(f"### Turno {t + 1} — Utilizador")
            md_lines.append(u)
            md_lines.append("")
            md_lines.append(f"**Assistente A:**\n{a}")
            md_lines.append("")
            md_lines.append(f"**Assistente B:**\n{b}")
            md_lines.append("")
        md_lines.append("---")
        md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    key_path.write_text(
        json.dumps(
            {
                "seed": args.seed,
                "candidate_label": args.candidate_label,
                "pairs_per_opponent": args.pairs_per_opponent,
                "total_pairs": len(answer_key),
                "pairs": answer_key,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Exportados {len(blind_items)} pares cegos A/B em {args.output_dir}:")
    print(f"  - HTML interativo: {html_path}")
    print(f"  - Markdown:        {md_path}")
    print(f"  - CSV modelo:      {csv_path}")
    print(f"  - Chave selada:    {key_path} (NÃO abrir antes de concluir a revisão!)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
