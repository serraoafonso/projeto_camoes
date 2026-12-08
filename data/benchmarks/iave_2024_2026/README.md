# Exames Nacionais do IAVE (2024–2026) — Conjunto Limpo

Este diretório guarda o benchmark limpo de Exames Nacionais do IAVE **fora do intervalo 2006–2023** usado no paper do AMALIA (`amalia-llm/pt_exams`), garantindo uma avaliação sem contaminação histórica.

## Como contribuir (tarefa assíncrona JuniorAI)

1. Descarregar os enunciados oficiais e critérios de classificação no portal do IAVE (`https://provas.iave.pt/`, anos 2024, 2025 ou 2026 — 1.ª e 2.ª fases) para `data/raw/iave/`.
2. Extrair e validar automaticamente a partir dos PDFs oficiais com o script de ingestão:
   ```bash
   python scripts/ingest_iave_pdf.py \
     --exam-pdf data/raw/iave/EX-Fil714-F1-2025-V1.pdf \
     --criteria-pdf data/raw/iave/EX-Fil714-F1-2025-CC.pdf \
     --year 2025 --phase "1.ª Fase" --subject "Filosofia" \
     --output data/benchmarks/iave_2024_2026/filosofia_2025_f1.jsonl
   ```
3. (Alternativa manual) Criar um ficheiro `<disciplina>_<ano>.jsonl` nesta pasta seguindo o esquema em `example_schema.jsonl` e validar com `python scripts/ingest_iave_pdf.py --validate-only <ficheiro>.jsonl`:
   - `id`: identificador único (`iave_2025_f1_mat_a_01`)
   - `year`: `2024`, `2025` ou `2026`
   - `phase`: `"1.ª Fase"` ou `"2.ª Fase"`
   - `subject`: nome da disciplina (ex.: `"Matemática A"`, `"Português"`, `"Filosofia"`, `"História A"`, `"Geografia A"`, `"Biologia e Geologia"`)
   - `question`: texto completo da pergunta (incluindo o excerto de documento necessário)
   - `choices`: lista de 4 opções em texto limpo
   - `answer`: índice inteiro **0-based** (`0` = A, `1` = B, `2` = C, `3` = D)
   - `source_url`: link oficial do PDF no IAVE para auditoria
4. Validar com `camoes eval -m configs/models/amalia_ollama.yaml -b iave_clean -n 5`.

> **Nota**: Ficheiros começados por `example_` são ignorados automaticamente pelo carregador `load_iave_clean()`.
