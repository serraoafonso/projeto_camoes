"""Interface de linha de comandos (CLI) do Projeto CAMÕES."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from camoes.clients import ModelConfig
from camoes.data import (
    find_contaminated_examples,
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
from camoes.eval import (
    BENCHMARK_REGISTRY,
    PHASE0_DEFAULT_BENCHMARKS,
    compare_scoreboards,
    run_evaluation,
)

app = typer.Typer(
    name="camoes",
    help="Projeto CAMÕES — Placar limpo, detetor determinístico de pt-BR e receita aberta.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def detect(
    text: Optional[str] = typer.Argument(None, help="Texto a analisar quanto a marcas de pt-BR."),
    file: Optional[Path] = typer.Option(None, "--file", "-f", help="Ficheiro de texto a analisar."),
    scope: str = typer.Option(
        "all",
        "--scope",
        help="Conjunto de regras: 'core' (usado em treino), 'held_out' (anti-Goodhart) ou 'all'.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Devolver resultado em JSON."),
) -> None:
    """Analisa texto com o detetor determinístico de pt-BR (custo 0€)."""
    if file is not None:
        content = file.read_text(encoding="utf-8")
    elif text is not None:
        content = text
    else:
        raise typer.BadParameter("Fornece um texto ou a opção --file.")

    result = analyze_text(content, rule_scope=scope)  # type: ignore[arg-type]
    if as_json:
        console.print_json(json.dumps(result.to_dict(), ensure_ascii=False))
        return

    verdict = "[bold red]pt-BR detetado[/bold red]" if result.is_pt_br else "[bold green]pt-PT limpo[/bold green]"
    console.print(f"\nVeredito: {verdict}")
    console.print(
        f"Score pt-BR: [bold]{result.pt_br_score:.3f}[/bold] | "
        f"Recompensa GRPO pt-PT: [bold]{result.pt_pt_reward:.3f}[/bold] | "
        f"Palavras: {result.word_count} | Ocorrências: {result.hit_count}"
    )

    if result.matches:
        table = Table(title="Marcas detetadas")
        table.add_column("Categoria", style="cyan")
        table.add_column("Regra", style="dim")
        table.add_column("Excerto", style="yellow")
        table.add_column("Sugestão pt-PT", style="green")
        table.add_column("Peso", justify="right")
        for m in result.matches:
            table.add_row(m.category, m.rule_id, m.matched_text, m.suggestion_pt_pt, f"{m.weight:.2f}")
        console.print(table)


@app.command()
def benchmarks() -> None:
    """Lista os benchmarks configurados no Placar CAMÕES."""
    table = Table(title="Placar CAMÕES — Benchmarks Disponíveis")
    table.add_column("ID", style="bold cyan")
    table.add_column("Fonte / Origem")
    table.add_column("Foco")

    rows = [
        ("pt_c", "amalia-llm/pt_text_completion (HF)", "Fidelidade pt-PT vs pt-BR (completação)"),
        ("alba_mcq", "amalia-llm/alba_mcq (HF)", "Competência linguística pt-PT (8 categorias)"),
        ("cultura_viva", "amalia-llm/cultura-viva-pt-mcq (HF)", "Cultura portuguesa (primeiros 240 = só audiovisual)"),
        ("cultura_viva_10d", "data/benchmarks/stratified_mcq/", "Cultura portuguesa estratificada (50 × 10 domínios = 500)"),
        ("pt_exams", "amalia-llm/pt_exams (HF)", "Exames nacionais 2006–2023 (primeiros 240 = só Português)"),
        ("pt_exams_6s", "data/benchmarks/stratified_mcq/", "Exames nacionais estratificados (50 × 6 disciplinas = 300)"),
        ("iave_clean", "data/benchmarks/iave_2024_2026/", "Exames IAVE 2024–2026 (limpos, sem fuga)"),
        ("p3b3", "amalia-llm/P3B3 (HF)", "Drift pt-BR multi-turno (detetor + juiz opcional)"),
        ("math_500_pt", "amalia-llm/math-500-ptpt (HF)", 'Teste "10x": matemática e raciocínio em pt-PT'),
        ("tool_calling_pt", "data/benchmarks/tool_calling_pt/", 'Teste "10x": agentes, JSON e tool-calling'),
        ("tuguesice", "data/benchmarks/tuguesice/ (CLARIN-PT)", "Alinhamento cultural implícito (sob pedido)"),
    ]
    for bid, src, focus in rows:
        table.add_row(bid, src, focus)
    console.print(table)


@app.command("eval")
def evaluate(
    model_config: Path = typer.Option(..., "--model-config", "-m", help="YAML de configuração do modelo."),
    benchmarks_opt: Optional[str] = typer.Option(
        None,
        "--benchmarks",
        "-b",
        help="Lista separada por vírgulas (ex: pt_c,p3b3,tool_calling_pt). Por defeito corre o conjunto Fase 0.",
    ),
    limit: Optional[int] = typer.Option(
        None, "--limit", "-n", help="Limitar itens por benchmark (útil para smoke-tests)."
    ),
    judge_config: list[Path] = typer.Option(
        [],
        "--judge-config",
        "-j",
        help="YAML(s) de modelo juiz opcional (pode repetir para 2 juízes distintos).",
    ),
    output_dir: Path = typer.Option(Path("results"), "--output-dir", "-o", help="Diretoria de resultados."),
    tag: Optional[str] = typer.Option(None, "--tag", help="Etiqueta opcional no nome da execução."),
) -> None:
    """Executa o Placar CAMÕES num modelo e guarda traces + scoreboard reprodutíveis."""
    cfg = ModelConfig.from_yaml(model_config)
    bench_list = (
        [b.strip() for b in benchmarks_opt.split(",") if b.strip()]
        if benchmarks_opt
        else list(PHASE0_DEFAULT_BENCHMARKS)
    )
    judges = [ModelConfig.from_yaml(jp) for jp in judge_config]

    console.print(f"[bold]A avaliar:[/bold] {cfg.name} (`{cfg.model}`)")
    console.print(f"[bold]Benchmarks:[/bold] {', '.join(bench_list)} (limit={limit or 'completo'})")

    run_dir = run_evaluation(
        cfg,
        bench_list,
        output_root=output_dir,
        limit=limit,
        judge_configs=judges,
        run_tag=tag,
    )
    sb = json.loads((run_dir / "scoreboard.json").read_text(encoding="utf-8"))

    table = Table(title=f"Resultados — {cfg.name}")
    table.add_column("Benchmark", style="cyan")
    table.add_column("Estado")
    table.add_column("Métrica")
    table.add_column("Pontuação", justify="right", style="bold green")
    table.add_column("Itens", justify="right")
    for bname, bres in sb["benchmarks"].items():
        score_s = f"{bres['primary_score']:.2f}" if bres["primary_score"] is not None else "—"
        table.add_row(bname, bres["status"], bres["primary_metric"], score_s, str(bres["num_items"]))
    console.print(table)
    console.print(f"\n[green]Guardado em:[/green] {run_dir}")


@app.command()
def compare(
    runs: list[Path] = typer.Argument(..., help="Diretorias de execução ou ficheiros scoreboard.json."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Gravar tabela Markdown num ficheiro."),
) -> None:
    """Compara lado-a-lado vários resultados do Placar CAMÕES."""
    md = compare_scoreboards(runs)
    console.print(md)
    if output is not None:
        output.write_text(md + "\n", encoding="utf-8")
        console.print(f"\n[green]Tabela guardada em:[/green] {output}")


@app.command()
def decontaminate(
    train_file: Path = typer.Option(..., "--train-file", "-t", help="Ficheiro JSONL de treino a verificar."),
    text_field: str = typer.Option("text", "--field", help="Campo JSON com o texto (ou 'messages')."),
    ngram: int = typer.Option(13, "--ngram", help="Tamanho do n-gram para deteção de sobreposição."),
) -> None:
    """Verifica sobreposição de n-grams entre um dataset de treino e os benchmarks públicos."""
    bench_texts: list[str] = []
    for item in load_pt_c():
        bench_texts.append(item["text"])
    for item in load_alba_mcq():
        bench_texts.append(item["question"])
    for item in load_cultura_viva():
        bench_texts.append(item["question"])
    for item in load_pt_exams():
        bench_texts.append(item["question"])
    for item in load_iave_clean():
        bench_texts.append(item["question"])
    for item in load_p3b3():
        bench_texts.extend(item["conversation"])
    for item in load_math_500_pt():
        bench_texts.append(item["problem"])
    for item in load_tool_calling_pt():
        bench_texts.append(item["prompt"])

    candidates: list[str] = []
    with train_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            val = row.get(text_field, "")
            if isinstance(val, list):
                candidates.append(" ".join(str(m.get("content", "")) for m in val if isinstance(m, dict)))
            else:
                candidates.append(str(val))

    report = find_contaminated_examples(bench_texts, candidates, n=ngram)
    console.print(
        f"Verificados [bold]{report.total_candidates}[/bold] exemplos ({ngram}-grams contra "
        f"{len(bench_texts)} textos de benchmark): "
        f"[bold red]{report.contaminated_count}[/bold red] contaminados "
        f"({report.contamination_rate * 100:.2f}%)."
    )


if __name__ == "__main__":
    app()
