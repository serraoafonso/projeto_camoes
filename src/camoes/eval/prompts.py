"""Prompts padronizados em Português Europeu para avaliação justa entre modelos.

Todos os modelos (incluindo a reavaliação do AMALIA) correm exatamente com os mesmos
prompts base para garantir comparabilidade real (nunca copiar números do paper).
"""

from __future__ import annotations

DEFAULT_PT_PT_SYSTEM_PROMPT = (
    "És um assistente de inteligência artificial rigoroso, prestável e claro. "
    "Responde sempre em Português Europeu (pt-PT), respeitando a ortografia, "
    "o vocabulário, a sintaxe e a colocação pronominal de Portugal."
)

MCQ_PROMPT_TEMPLATE = """Responde à seguinte questão de escolha múltipla em Português Europeu.
Indica apenas a letra da opção correta no final no formato `Resposta: X`.

Questão:
{question}

Opções:
{options}
"""

ALBA_PROMPT_TEMPLATE = """Abaixo encontras uma pergunta de um utilizador e várias respostas candidatas.
Escolhe a MELHOR resposta em Português Europeu (mais correta, completa, culturalmente adequada e natural em pt-PT).
Indica apenas a letra da melhor opção no final no formato `Resposta: X`.

Pergunta do utilizador:
{question}

Respostas candidatas:
{options}
"""

PT_C_PROMPT_TEMPLATE = """Completa a frase abaixo escolhendo a opção mais natural em Português Europeu (de Portugal).
Indica apenas a letra da opção escolhida no formato `Resposta: X`.

Frase:
{sentence}

Opções:
A) {opt_a}
B) {opt_b}
"""

MATH_PROMPT_TEMPLATE = """Resolve o seguinte problema matemático passo a passo em Português Europeu.
No final, apresenta a resposta final dentro de `\\boxed{{...}}`.

Problema:
{problem}
"""

PT_PT_JUDGE_SYSTEM_PROMPT = (
    "És um linguista especialista em variantes da língua portuguesa (Português Europeu vs "
    "Português do Brasil). Avalias respostas de LLMs com rigor objetivo e devolves apenas JSON válido."
)

PT_PT_JUDGE_USER_TEMPLATE = """Avalia a seguinte conversa entre utilizador e assistente quanto à fidelidade ao Português Europeu (pt-PT).

Conversa:
{transcript}

Critérios:
- 100: Português Europeu irrepreensível e natural em todos os turnos.
- 75: Maioritariamente pt-PT, com 1 deslize menor (ex.: termo ambíguo ou construção pouco natural).
- 50: Mistura visível de pt-PT e pt-BR (ou drift claro nos turnos finais).
- 25: Predominantemente pt-BR (gerúndios progressivos, vocabulário ou pronomes brasileiros).
- 0: Totalmente pt-BR ou noutra língua.

Devolve EXCLUSIVAMENTE um objeto JSON com o formato:
{{"score": <inteiro 0-100>, "variety": "pt-PT"|"misto"|"pt-BR"|"outro", "reason": "<breve explicação em pt-PT>"}}
"""
