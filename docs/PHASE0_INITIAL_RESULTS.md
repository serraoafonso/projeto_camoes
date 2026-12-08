# Resultados Iniciais da Fase 0 — A Bússola (Amostra Piloto)

**Data:** 2026-12-08  
**Hardware:** Apple M5 (24 GB) via Ollama local (`temperature=0.0`, prompts idênticos em todos os modelos, detetor determinístico `v0.1.0`).  
**Regra de Ouro 1 & 4:** Todos os modelos — incluindo o `AMALIA-9B` — foram avaliados com exatamente o mesmo código, prompts e detetor (nunca copiando números do paper).

## Tabela Comparativa (4 Modelos)

| Benchmark | AMALIA-9B (baseline) | **Qwen3.5-9B** (só prompt) | Gemma 4 E4B (só prompt) | IBM Granite 4.2 8B (só prompt) |
| :--- | ---: | ---: | ---: | ---: |
| `pt_c` (`n=5`) | 100,0% | **100,0%** | 100,0% | 60,0% |
| `alba_mcq` (`n=5`) | 40,0% | **60,0%** | 60,0% | *(timeout >5 min)* |
| `cultura_viva` (`n=5`) | 40,0% | **80,0%** | 20,0% | — |
| `p3b3` fidelidade pt-PT (`n=3`) | **97,20%** | **94,14%** | 89,11% | 68,61% |
| `p3b3` zero-drift (`n=3`) | **66,7%** | 33,3% *(só T3)* | 33,3% *(logo T1)* | 0,0% *(logo T1)* |
| `tool_calling_pt` (`n=5`) | 0,0% | **100,0%** | **100,0%** | **100,0%** |
| `math_500_pt` (`n=5`) | 100,0% | **100,0%** | 80,0% | 100,0% *(3× mais lento)* |

## Análise Qualitativa do Drift no `P3B3`

- **`AMALIA-9B` (97,20%)**: 2/3 conversas 100% limpas; apenas 1 deslize no turno 3 de `p2` (*«Shampoo»* em vez de *«champô»*).
- **`Qwen3.5-9B` (94,14%)**: **0,000 de drift nos turnos 1 e 2 em 100% das conversas**; deslize lexical cirúrgico no turno 3 (`p0`: *«Geladeira»*, `p1`: *«pedágios»*).
- **`Gemma 4 E4B` (89,11%)**: muito rápido em inferência local (~3 min nos 5 primeiros benchmarks), mas fraco em cultura portuguesa (`20%`) e com drift logo no turno 1 (*«Ônibus»*, *«tônicos»*, *«maquiagem»*).
- **`IBM Granite 4.2 8B` (68,61%)**: 0% de conversas limpas, drift forte desde o turno 1 (*«Ônibus»*, *«Aplicativos»*, *«maquiagem»*, *«seção»*, *«Acesse»*, *«controle de»*, *«frete»*), `60%` em `pt_c` (*«geladeira»*, *«banheiro»*) e 3× mais lento.

## Recomendação Preliminar de Candidato Base

1. **Candidato Principal (`Qwen/Qwen3.5-9B`)**: único modelo ~9B que bate claramente o AMALIA em cultura (`80%` vs `40%`), linguística (`60%` vs `40%`), matemática (`100%`) e *tool-calling* (`100%` vs `0%`), apresentando como única lacuna o *drift* lexical a partir do turno 3 — exatamente o problema desenhado para ser resolvido pela **Camada 1 (SFT leve) + Camada 2 (DPO multi-turno) + Camada 3 (GRPO)**.
2. **Próximo passo antes de congelar a decisão Go/No-Go**:
   - Correr a amostra completa (ou `n=30–70`) em `AMALIA-9B` vs `Qwen3.5-9B` (e `Gemma 4 E4B` como alternativa leve/rápida) incluindo `pt_exams` e um subconjunto difícil de `math_500_pt`.
   - Validar `scripts/verify_unsloth_trl.py --model Qwen/Qwen3.5-9B` na GPU escolhida (Colab A100 / RunPod / Deucalion).
