"""Construtor de pares DPO (Camada 2) de alta precisão linguística para o Projeto CAMÕES.

Responsabilidades:
1. Pré-renderização determinística de exemplos DPO (`prompt`, `chosen`, `rejected`) com o
   `chat_template` nativo do modelo base (`enable_thinking=False`), garantindo que
   `prompt + chosen` e `prompt + rejected` coincidem byte a byte com o template real.
2. Construção de pares contrastivos discriminativos (pt-PT vs pt-BR) cobrindo ênclise,
   concordância verbal de 2.ª pessoa (`tu`), aspeto progressivo (`estar a + infinitivo`),
   pragmática/coloquialismos e léxico quotidiano — filtrados automaticamente contra
   qualquer sobreposição com `pt_c` e `alba_mcq`.
3. Reescrita mínima bidirecional (`pt-PT -> pt-BR` para gémeos negativos e `pt-BR -> pt-PT`
   para correção de drift on-policy) usando exclusivamente modelos open-weight locais.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from camoes.clients import LLMClient
from camoes.detector import analyze_text
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT

MINIMAL_PT_PT_REWRITE_SYSTEM = (
    "És um revisor linguístico rigoroso de Português Europeu (pt-PT). "
    "Adapta o texto seguinte de Português do Brasil para Português Europeu com REESCRITA MÍNIMA: "
    "mantém exatamente o mesmo significado, estrutura, formatação e número aproximado de palavras. "
    "Corrige gerúndios progressivos para 'estar a + infinitivo', vocabulário brasileiro para "
    "vocabulário de Portugal, ortografia (AO90 pt-PT) e colocação pronominal (ênclise/próclise pt-PT). "
    "Devolve APENAS o texto adaptado, sem explicações nem comentários."
)

MINIMAL_PT_BR_TWIN_SYSTEM = (
    "És um linguista comparativo de variantes do português. "
    "Adapta o texto seguinte de Português Europeu para Português do Brasil coloquial/padrão "
    "com REESCRITA MÍNIMA: mantém exatamente o mesmo significado, estrutura, formatação e "
    "número aproximado de palavras. "
    "Substitui construções 'estar a + infinitivo' por gerúndio ('estou fazendo'), "
    "tratamento 'tu' por 'você' (quando natural no Brasil), vocabulário de Portugal por "
    "equivalentes comuns no Brasil (ex.: telemóvel->celular, autocarro->ônibus, comboio->trem, "
    "frigorífico->geladeira, casa de banho->banheiro, pequeno-almoço->café da manhã, "
    "utilizador->usuário, ecrã->tela, sumo->suco, camisola->suéter, sapatilhas->tênis, "
    "fatura->nota fiscal, registo->cadastro, aplicação->aplicativo) e próclise brasileira. "
    "Devolve APENAS o texto adaptado, sem explicações nem comentários."
)


def render_dpo_example(
    row: dict[str, Any],
    tokenizer: Any,
    *,
    enable_thinking: bool = False,
) -> dict[str, str]:
    """Renderiza um registo DPO em strings exatas `(prompt, chosen, rejected)` para `DPOTrainer`.

    Evita que o `DPOTrainer` volte a aplicar `chat_template` com defaults incompatíveis
    (ex.: `enable_thinking=True` no `Qwen3.5-9B`, que injetaria `<think>\\n` sem fecho).
    """
    prompt_val = row["prompt"]
    chosen_val = row["chosen"]
    rejected_val = row["rejected"]

    if isinstance(prompt_val, str) and isinstance(chosen_val, str) and isinstance(rejected_val, str):
        return {"prompt": prompt_val, "chosen": chosen_val, "rejected": rejected_val}

    prompt_msgs = list(prompt_val)
    chosen_msgs = (
        list(chosen_val)
        if isinstance(chosen_val, list)
        else [{"role": "assistant", "content": str(chosen_val)}]
    )
    rejected_msgs = (
        list(rejected_val)
        if isinstance(rejected_val, list)
        else [{"role": "assistant", "content": str(rejected_val)}]
    )

    tpl_kwargs: dict[str, Any] = {
        "tokenize": False,
        "enable_thinking": enable_thinking,
    }
    try:
        prompt_str = tokenizer.apply_chat_template(
            prompt_msgs,
            add_generation_prompt=True,
            **tpl_kwargs,
        )
        full_chosen = tokenizer.apply_chat_template(
            prompt_msgs + chosen_msgs,
            add_generation_prompt=False,
            **tpl_kwargs,
        )
        full_rejected = tokenizer.apply_chat_template(
            prompt_msgs + rejected_msgs,
            add_generation_prompt=False,
            **tpl_kwargs,
        )
    except TypeError:
        # Fallback para tokenizers cujo chat_template não aceita `enable_thinking`
        prompt_str = tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
        full_chosen = tokenizer.apply_chat_template(
            prompt_msgs + chosen_msgs,
            tokenize=False,
            add_generation_prompt=False,
        )
        full_rejected = tokenizer.apply_chat_template(
            prompt_msgs + rejected_msgs,
            tokenize=False,
            add_generation_prompt=False,
        )

    if not full_chosen.startswith(prompt_str):
        raise ValueError("Template DPO inconsistente: `full_chosen` não começa por `prompt`.")
    if not full_rejected.startswith(prompt_str):
        raise ValueError("Template DPO inconsistente: `full_rejected` não começa por `prompt`.")

    chosen_suffix = full_chosen[len(prompt_str) :]
    rejected_suffix = full_rejected[len(prompt_str) :]
    if not chosen_suffix.strip() or not rejected_suffix.strip():
        raise ValueError("Sufixo `chosen` ou `rejected` vazio após renderização.")
    if chosen_suffix == rejected_suffix:
        raise ValueError("`chosen` e `rejected` idênticos após renderização.")

    return {
        "prompt": prompt_str,
        "chosen": chosen_suffix,
        "rejected": rejected_suffix,
    }


def _length_diff_ratio(a: str, b: str) -> float:
    return abs(len(a) - len(b)) / max(len(a), len(b), 1)


def generate_minimal_pt_rewrite(
    client: LLMClient,
    pt_br_text: str,
    *,
    max_length_ratio_diff: float = 0.28,
) -> tuple[str, float, float] | None:
    """Reescreve um texto contaminado por pt-BR para pt-PT limpo (`pt_br_score == 0.0`)."""
    max_tok = max(int(len(pt_br_text.split()) * 1.9) + 96, 256)
    resp = client.chat(
        messages=[
            {"role": "system", "content": MINIMAL_PT_PT_REWRITE_SYSTEM},
            {"role": "user", "content": pt_br_text},
        ],
        temperature=0.0,
        max_tokens=min(max_tok, 1024),
    )
    rewritten = resp.content.strip()
    if not rewritten or rewritten == pt_br_text.strip():
        return None
    det = analyze_text(rewritten)
    len_diff = _length_diff_ratio(pt_br_text, rewritten)
    if det.pt_br_score > 0.0 or len_diff > max_length_ratio_diff:
        return None
    return rewritten, det.pt_br_score, len_diff


def generate_minimal_br_twin(
    client: LLMClient,
    pt_pt_text: str,
    *,
    min_pt_br_score: float = 0.12,
    max_length_ratio_diff: float = 0.28,
) -> tuple[str, float, float] | None:
    """Gera um gémeo mínimo em pt-BR a partir de uma resposta de referência em pt-PT."""
    max_tok = max(int(len(pt_pt_text.split()) * 1.9) + 96, 256)
    resp = client.chat(
        messages=[
            {"role": "system", "content": MINIMAL_PT_BR_TWIN_SYSTEM},
            {"role": "user", "content": pt_pt_text},
        ],
        temperature=0.0,
        max_tokens=min(max_tok, 1024),
    )
    br_text = resp.content.strip()
    if not br_text or br_text == pt_pt_text.strip():
        return None
    det = analyze_text(br_text)
    len_diff = _length_diff_ratio(pt_pt_text, br_text)
    if det.pt_br_score < min_pt_br_score or len_diff > max_length_ratio_diff:
        return None
    return br_text, det.pt_br_score, len_diff


# ---------------------------------------------------------------------------
# Catálogo curado de pares contrastivos discriminativos (pt-PT vs pt-BR)
# Cada entrada é filtrada automaticamente contra `pt_c` e `alba_mcq` antes de uso.
# Formato: (id, categoria, termo_pt, termo_br, frase_pt, frase_br, motivo_curto_pt)
# ---------------------------------------------------------------------------
CONTRASTIVE_LINGUISTIC_CATALOG: list[tuple[str, str, str, str, str, str, str]] = [
    # --- 1. Colocação pronominal (ênclise vs próclise inicial / pronome reto) ---
    (
        "clit_01",
        "enclise",
        "Dá-me",
        "Me dá",
        "Dá-me o relatório assim que terminares a revisão.",
        "Me dá o relatório assim que você terminar a revisão.",
        "em Português Europeu não se inicia a frase com pronome átono, usando-se ênclise e a forma verbal de segunda pessoa.",
    ),
    (
        "clit_02",
        "enclise",
        "Disse-te",
        "Te disse",
        "Disse-te ontem que a reunião foi adiada para quinta-feira.",
        "Te disse ontem que a reunião foi adiada para quinta-feira.",
        "em Português Europeu usa-se ênclise em início de oração afirmativa.",
    ),
    (
        "clit_03",
        "enclise",
        "Enviei-lhe",
        "Lhe enviei",
        "Enviei-lhe os documentos necessários antes do meio-dia.",
        "Lhe enviei os documentos necessários antes do meio-dia.",
        "em Português Europeu o pronome átono coloca-se em ênclise no início da frase.",
    ),
    (
        "clit_04",
        "enclise",
        "Viu-o",
        "Viu ele",
        "A Maria encontrou o João à entrada e viu-o muito animado.",
        "A Maria encontrou o João na entrada e viu ele muito animado.",
        "em Português Europeu o complemento direto pronominaliza-se com o pronome átono em ênclise, e não com o pronome sujeito.",
    ),
    (
        "clit_05",
        "enclise",
        "Chama-me",
        "Me chama",
        "Chama-me quando chegares à estação de comboios.",
        "Me chama quando você chegar na estação de trem.",
        "em Português Europeu usa-se ênclise no imperativo afirmativo e a preposição correta com o verbo chegar.",
    ),
    (
        "clit_06",
        "enclise",
        "Fala-se",
        "Se fala",
        "Fala-se muito sobre energias renováveis nesta conferência.",
        "Se fala muito sobre energias renováveis nessa conferência.",
        "em Português Europeu não se coloca o pronome se em início absoluto de frase.",
    ),
    (
        "clit_07",
        "enclise",
        "Encontrei-a",
        "Encontrei ela",
        "Encontrei-a na biblioteca a preparar a apresentação final.",
        "Encontrei ela na biblioteca preparando a apresentação final.",
        "em Português Europeu utiliza-se o pronome átono em ênclise e a perífrase com preposição e infinitivo.",
    ),
    (
        "clit_08",
        "enclise",
        "Passa-me",
        "Me passa",
        "Passa-me o sal e o azeite, por favor.",
        "Me passa o sal e o azeite, por favor.",
        "em Português Europeu o pronome átono surge em ênclise no início da frase.",
    ),
    # --- 2. Concordância de 2.ª pessoa (`tu`) e preposições ---
    (
        "tu_01",
        "concordancia_tu",
        "Tu fizeste",
        "Tu fez",
        "Tu fizeste um excelente trabalho na preparação do projeto.",
        "Tu fez um excelente trabalho na preparação do projeto.",
        "em Português Europeu o pronome tu exige concordância verbal rigorosa na segunda pessoa do singular.",
    ),
    (
        "tu_02",
        "concordancia_tu",
        "Tu foste",
        "Tu foi",
        "Tu foste à biblioteca municipal levantar o livro encomendado?",
        "Tu foi na biblioteca municipal retirar o livro encomendado?",
        "em Português Europeu conjuga-se o verbo na segunda pessoa do singular e usa-se a preposição a com o verbo ir.",
    ),
    (
        "tu_03",
        "concordancia_tu",
        "Tu trouxeste",
        "Tu trouxe",
        "Tu trouxeste o guarda-chuva antes de saíres de casa?",
        "Tu trouxe o guarda-chuva antes de sair de casa?",
        "em Português Europeu mantém-se a concordância verbal de segunda pessoa com tu.",
    ),
    (
        "tu_04",
        "concordancia_tu",
        "Tu viste",
        "Tu viu",
        "Tu viste onde deixei as chaves do apartamento?",
        "Tu viu onde eu deixei as chaves do apartamento?",
        "em Português Europeu o pretérito perfeito com tu exige a forma verbal da segunda pessoa do singular.",
    ),
    (
        "tu_05",
        "concordancia_tu",
        "chegar a casa",
        "chegar em casa",
        "Assim que chegar a casa, preparo o jantar para todos.",
        "Assim que eu chegar em casa, preparo o jantar pra todo mundo.",
        "em Português Europeu o verbo chegar rege a preposição a e evita-se a redução oral da preposição para.",
    ),
    (
        "tu_06",
        "concordancia_tu",
        "ir ao médico",
        "ir no médico",
        "Preciso de ir ao médico amanhã de manhã cedo.",
        "Preciso ir no médico amanhã de manhã cedo.",
        "em Português Europeu usa-se a regência verbal com preposição de e a preposição a com o verbo ir.",
    ),
    (
        "tu_07",
        "concordancia_tu",
        "Tu disseste",
        "Tu disse",
        "Tu disseste que vinhas connosco ao concerto no sábado.",
        "Tu disse que vinha com a gente no show no sábado.",
        "em Português Europeu respeita-se a concordância de tu e prefere-se a forma pronominal connosco.",
    ),
    (
        "tu_08",
        "concordancia_tu",
        "Tu sabes",
        "Tu sabe",
        "Tu sabes a que horas fecha a farmácia da praça?",
        "Tu sabe que horas fecha a farmácia da praça?",
        "em Português Europeu o pronome tu concorda sempre na segunda pessoa do singular.",
    ),
    # --- 3. Aspeto progressivo (`estar a + infinitivo` vs gerúndio) ---
    (
        "prog_01",
        "progressivo",
        "Estou a rever",
        "Estou revisando",
        "Estou a rever as contas do mês antes de pagar a renda.",
        "Estou revisando as contas do mês antes de pagar o aluguel.",
        "em Português Europeu exprime-se o aspeto progressivo com estar a seguido de infinitivo.",
    ),
    (
        "prog_02",
        "progressivo",
        "Estávamos a organizar",
        "Estávamos organizando",
        "Estávamos a organizar os ficheiros da equipa na pasta partilhada.",
        "Estávamos organizando os arquivos do time na pasta compartilhada.",
        "em Português Europeu usa-se estar a mais infinitivo e o léxico informático habitual em Portugal.",
    ),
    (
        "prog_03",
        "progressivo",
        "Continuo a estudar",
        "Continuo estudando",
        "Continuo a estudar para a prova de história contemporânea.",
        "Continuo estudando para a prova de história contemporânea.",
        "em Português Europeu a perífrase aspetual constrói-se com a preposição a seguida de infinitivo.",
    ),
    (
        "prog_04",
        "progressivo",
        "Ando a procurar",
        "Ando procurando",
        "Ando a procurar um apartamento mobilado perto da estação.",
        "Ando procurando um apartamento mobiliado perto da estação.",
        "em Português Europeu a construção progressiva com andar utiliza a preposição a e infinitivo.",
    ),
    (
        "prog_05",
        "progressivo",
        "Eles estão a preparar",
        "Eles estão preparando",
        "Eles estão a preparar o pequeno-almoço na cozinha.",
        "Eles estão preparando o café da manhã na cozinha.",
        "em Português Europeu emprega-se estar a mais infinitivo e a expressão tradicional da primeira refeição.",
    ),
    (
        "prog_06",
        "progressivo",
        "Fiquei a pensar",
        "Fiquei pensando",
        "Fiquei a pensar na tua proposta durante toda a tarde.",
        "Fiquei pensando na sua proposta durante toda a tarde.",
        "em Português Europeu usa-se ficar a mais infinitivo em vez do gerúndio.",
    ),
    # --- 4. Pragmática e coloquialismos subtis (pt-PT vs pt-BR) ---
    (
        "prag_01",
        "pragmatica",
        "Estava distraído",
        "Eu tava com a cabeça nas nuvens",
        "Peço desculpa, estava distraído e não ouvi a pergunta.",
        "Desculpa, eu tava distraído e não escutei a pergunta, viu?",
        "em Português Europeu evita-se a forma reduzida oral e a interjeição final típicas do registo brasileiro.",
    ),
    (
        "prag_02",
        "pragmatica",
        "para nós",
        "pra gente",
        "Deixaram uma mensagem importante para nós na receção.",
        "Deixaram um recado importante pra gente na recepção.",
        "em Português Europeu prefere-se para nós em vez da redução coloquial brasileira e respeita-se a grafia europeia.",
    ),
    (
        "prag_03",
        "pragmatica",
        "Não faz mal",
        "Imagina, beleza",
        "Não faz mal nenhum, tratamos disso amanhã com calma.",
        "Imagina, beleza, a gente resolve isso amanhã de boa.",
        "a formulação natural em Português Europeu dispensa marcadores coloquiais exclusivamente brasileiros.",
    ),
    (
        "prag_04",
        "pragmatica",
        "Muito obrigado",
        "Valeu demais, cara",
        "Muito obrigado pela ajuda rápida, ficou impecável!",
        "Valeu demais, cara, ficou show de bola!",
        "a expressão de agradecimento e apreciação segue o registo idiomático de Portugal.",
    ),
    (
        "prag_05",
        "pragmatica",
        "não é?",
        "né?",
        "Este percurso junto ao rio é muito agradável, não é?",
        "Esse caminho perto do rio é bem gostoso, né?",
        "em Português Europeu usa-se a pergunta confirmatória completa em vez da forma reduzida brasileira.",
    ),
    (
        "prag_06",
        "pragmatica",
        "Estou a perceber",
        "Tô entendendo",
        "Estou a perceber exatamente o problema que descreveste.",
        "Tô entendendo certinho o problema que você falou.",
        "em Português Europeu usa-se a forma verbal completa com aspeto progressivo em a mais infinitivo.",
    ),
    (
        "prag_07",
        "pragmatica",
        "Deixa estar",
        "Deixa pra lá",
        "Deixa estar, eu próprio passo na loja no regresso do trabalho.",
        "Deixa pra lá, eu mesmo passo na loja na volta do serviço.",
        "a locução idiomática e o registo lexical correspondem ao Português Europeu corrente.",
    ),
    (
        "prag_08",
        "pragmatica",
        "Pois claro",
        "Com certeza, legal",
        "Pois claro, conta comigo para a reunião de segunda-feira.",
        "Beleza, pode contar comigo pra reunião de segunda-feira.",
        "em Português Europeu usam-se marcadores de concordância próprios da variedade europeia.",
    ),
    # --- 5. Léxico quotidiano, tecnologia, transportes, casa e serviços ---
    (
        "lex_01",
        "lexico",
        "frigorífico",
        "geladeira",
        "Guarda o leite e os iogurtes no frigorífico logo que chegues.",
        "Guarda o leite e os iogurtes na geladeira assim que chegar.",
        "em Português Europeu usa-se a designação europeia do eletrodoméstico de refrigeração.",
    ),
    (
        "lex_02",
        "lexico",
        "casa de banho",
        "banheiro",
        "A casa de banho fica ao fundo do corredor, à direita.",
        "O banheiro fica no fundo do corredor, à direita.",
        "em Português Europeu diz-se sempre casa de banho para essa divisão.",
    ),
    (
        "lex_03",
        "lexico",
        "autocarro",
        "ônibus",
        "Apanhei o autocarro das oito para evitar o trânsito no centro.",
        "Peguei o ônibus das oito para evitar o trânsito no centro.",
        "em Português Europeu usa-se o verbo apanhar e o substantivo próprio dos transportes coletivos rodoviários em Portugal.",
    ),
    (
        "lex_04",
        "lexico",
        "comboio",
        "trem",
        "O comboio para o Porto parte da estação de Santa Apolónia às dez.",
        "O trem para o Porto sai da estação de Santa Apolônia às dez.",
        "em Português Europeu utiliza-se a designação europeia do transporte ferroviário e a grafia com acento agudo.",
    ),
    (
        "lex_05",
        "lexico",
        "telemóvel",
        "celular",
        "Deixei o telemóvel em silêncio durante toda a conferência.",
        "Deixei o celular no silencioso durante toda a conferência.",
        "em Português Europeu designa-se o telefone móvel por telemóvel.",
    ),
    (
        "lex_06",
        "lexico",
        "ecrã",
        "tela",
        "O brilho do ecrã estava demasiado alto para ler à noite.",
        "O brilho da tela estava alto demais para ler à noite.",
        "em Português Europeu usa-se ecrã para designar a superfície de visualização.",
    ),
    (
        "lex_07",
        "lexico",
        "utilizador",
        "usuário",
        "Cada utilizador deve definir uma palavra-passe segura no primeiro acesso.",
        "Cada usuário deve definir uma senha segura no primeiro acesso.",
        "em Português Europeu técnico empregam-se utilizador e palavra-passe.",
    ),
    (
        "lex_08",
        "lexico",
        "registo",
        "cadastro",
        "Conclui o teu registo na plataforma antes de sexta-feira.",
        "Conclua o seu cadastro na plataforma antes de sexta-feira.",
        "em Português Europeu utiliza-se registo em vez do equivalente brasileiro.",
    ),
    (
        "lex_09",
        "lexico",
        "sumo",
        "suco",
        "Quero um sumo de laranja natural sem gelo, por favor.",
        "Quero um suco de laranja natural sem gelo, por favor.",
        "em Português Europeu pede-se sumo de fruta.",
    ),
    (
        "lex_10",
        "lexico",
        "pequeno-almoço",
        "café da manhã",
        "O pequeno-almoço no hotel é servido entre as sete e as dez.",
        "O café da manhã no hotel é servido entre as sete e as dez.",
        "em Português Europeu a primeira refeição do dia chama-se pequeno-almoço.",
    ),
    (
        "lex_11",
        "lexico",
        "sapatilhas",
        "tênis",
        "Comprei umas sapatilhas novas para correr no parque.",
        "Comprei um tênis novo para correr no parque.",
        "em Português Europeu o calçado desportivo designa-se habitualmente por sapatilhas ou ténis com acento agudo.",
    ),
    (
        "lex_12",
        "lexico",
        "camisola",
        "suéter",
        "Leva uma camisola de lã porque à noite costuma arrefecer.",
        "Leva um suéter de lã porque à noite costuma esfriar.",
        "em Português Europeu utiliza-se camisola e o verbo arrefecer.",
    ),
    (
        "lex_13",
        "lexico",
        "carta de condução",
        "carteira de motorista",
        "Renovei a carta de condução através do portal online.",
        "Renovei a carteira de motorista pelo portal online.",
        "em Portugal o documento de habilitação legal para conduzir chama-se carta de condução.",
    ),
    (
        "lex_14",
        "lexico",
        "portagem",
        "pedágio",
        "O valor da portagem na autoestrada é cobrado automaticamente pela Via Verde.",
        "O valor do pedágio na rodovia é cobrado automaticamente.",
        "em Português Europeu usam-se portagem e autoestrada.",
    ),
    (
        "lex_15",
        "lexico",
        "morada",
        "endereço",
        "Confirma se a tua morada e o código postal estão corretos na encomenda.",
        "Confirma se o seu endereço e o CEP estão corretos no pedido.",
        "em Portugal utilizam-se morada e código postal.",
    ),
    (
        "lex_16",
        "lexico",
        "passadeira",
        "faixa de pedestres",
        "Os condutores devem abrandar sempre junto à passadeira.",
        "Os motoristas devem reduzir sempre perto da faixa de pedestres.",
        "em Português Europeu diz-se condutores e passadeira.",
    ),
    (
        "lex_17",
        "lexico",
        "rotunda",
        "rotatória",
        "Na próxima rotunda, segue na terceira saída em direção ao centro.",
        "Na próxima rotatória, pegue a terceira saída em direção ao centro.",
        "em Português Europeu usa-se rotunda para a praça giratória rodoviária.",
    ),
    (
        "lex_18",
        "lexico",
        "multibanco",
        "caixa eletrônico",
        "Preciso de passar num multibanco para levantar dinheiro.",
        "Preciso passar em um caixa eletrônico para sacar dinheiro.",
        "em Portugal diz-se multibanco e levantar dinheiro.",
    ),
    (
        "lex_19",
        "lexico",
        "constipado",
        "resfriado",
        "Fiquei em casa porque estou muito constipado desde ontem.",
        "Fiquei em casa porque estou muito resfriado desde ontem.",
        "em Português Europeu estar constipado refere-se à constipação nasal/respiratória.",
    ),
    (
        "lex_20",
        "lexico",
        "empregado de mesa",
        "garçom",
        "O empregado de mesa trouxe a ementa e sugeriu o peixe grelhado.",
        "O garçom trouxe o cardápio e sugeriu o peixe grelhado.",
        "em Português Europeu usam-se empregado de mesa e ementa.",
    ),
    (
        "lex_21",
        "lexico",
        "guarda-redes",
        "goleiro",
        "O guarda-redes fez uma defesa decisiva nos minutos finais.",
        "O goleiro fez uma defesa decisiva nos minutos finais.",
        "no futebol em Portugal diz-se guarda-redes.",
    ),
    (
        "lex_22",
        "lexico",
        "golo",
        "gol",
        "A equipa marcou o segundo golo logo no início da segunda parte.",
        "O time marcou o segundo gol logo no início do segundo tempo.",
        "em Português Europeu desportivo usam-se equipa, golo e segunda parte.",
    ),
    (
        "lex_23",
        "lexico",
        "bilhete",
        "ingresso",
        "Já reservei dois bilhetes para o espetáculo no teatro municipal.",
        "Já reservei dois ingressos para o show no teatro municipal.",
        "em Português Europeu utilizam-se bilhetes e espetáculo.",
    ),
    (
        "lex_24",
        "lexico",
        "rato",
        "mouse",
        "O rato sem fios ficou sem pilha a meio da apresentação.",
        "O mouse sem fio ficou sem pilha no meio da apresentação.",
        "em Português Europeu o periférico de computador chama-se rato.",
    ),
    (
        "lex_25",
        "lexico",
        "ficheiro",
        "arquivo",
        "Descarreguei o ficheiro em PDF e guardei-o na pasta do projeto.",
        "Baixei o arquivo em PDF e salvei na pasta do projeto.",
        "em Português Europeu informático usam-se descarregar, ficheiro e guardar com ênclise.",
    ),
    (
        "lex_26",
        "lexico",
        "aplicação",
        "aplicativo",
        "A nova versão da aplicação já está disponível para atualização.",
        "A nova versão do aplicativo já está disponível para atualização.",
        "em Português Europeu utiliza-se aplicação móvel.",
    ),
    (
        "lex_27",
        "lexico",
        "bagageira",
        "porta-malas",
        "Colocámos as mochilas todas na bagageira antes de sair.",
        "Colocamos as mochilas todas no porta-malas antes de sair.",
        "em Português Europeu usa-se bagageira e a acentuação da primeira pessoa do plural do pretérito perfeito.",
    ),
    (
        "lex_28",
        "lexico",
        "estores",
        "persianas",
        "Baixa os estores da sala para não entrar tanto sol à tarde.",
        "Abaixa as persianas da sala para não entrar tanto sol à tarde.",
        "em Portugal designam-se habitualmente por estores.",
    ),
    (
        "lex_29",
        "lexico",
        "candeeiro",
        "luminária",
        "Acende o candeeiro da secretária para leres com boa luz.",
        "Acende a luminária da escrivaninha para ler com boa luz.",
        "em Português Europeu utilizam-se candeeiro e secretária.",
    ),
    (
        "lex_30",
        "lexico",
        "fazer anos",
        "fazer aniversário",
        "A minha irmã faz anos no próximo domingo e vamos almoçar fora.",
        "A minha irmã faz aniversário no próximo domingo e a gente vai almoçar fora.",
        "em Português Europeu é muito natural dizer fazer anos e usar o verbo na primeira pessoa do plural.",
    ),
    (
        "lex_31",
        "lexico",
        "alojamento",
        "hospedagem",
        "Reservámos um alojamento local perto do centro histórico de Évora.",
        "Reservamos uma hospedagem perto do centro histórico de Évora.",
        "em Portugal usa-se alojamento e distingue-se o pretérito perfeito com acento agudo.",
    ),
    (
        "lex_32",
        "lexico",
        "talão",
        "cupom fiscal",
        "Guarda o talão da loja caso precises de trocar o casaco.",
        "Guarda o cupom fiscal da loja caso você precise trocar a jaqueta.",
        "em Português Europeu utilizam-se talão e casaco.",
    ),
    (
        "lex_33",
        "lexico",
        "penso rápido",
        "band-aid",
        "Tens um penso rápido na caixa de primeiros socorros?",
        "Você tem um band-aid na caixa de primeiros socorros?",
        "em Português Europeu diz-se penso rápido e usa-se a segunda pessoa do singular.",
    ),
    (
        "lex_34",
        "lexico",
        "apontamentos",
        "anotações",
        "Partilhei os meus apontamentos da aula de estatística com os colegas.",
        "Compartilhei as minhas anotações da aula de estatística com a galera.",
        "em Português Europeu académico usam-se partilhar, apontamentos e colegas.",
    ),
]


def _normalize_term(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def build_discriminative_pairs(
    *,
    pt_c_items: list[dict[str, Any]] | None = None,
    alba_items: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Constrói pares DPO discriminativos (pt-PT vs pt-BR), filtrando qualquer sobreposição.

    Devolve `(pairs, skipped_ids)`.
    """
    forbidden_terms: set[str] = set()
    for item in pt_c_items or []:
        for key in ("pt-pt", "pt-br"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                forbidden_terms.add(_normalize_term(val))

    alba_blob_parts: list[str] = []
    for item in alba_items or []:
        alba_blob_parts.append(str(item.get("question", "")))
        for ch in item.get("choices") or []:
            alba_blob_parts.append(str(ch))
    alba_blob = _normalize_term(" ".join(alba_blob_parts))

    pairs: list[dict[str, Any]] = []
    skipped_ids: list[str] = []

    for cid, cat, term_pt, term_br, sent_pt, sent_br, reason in CONTRASTIVE_LINGUISTIC_CATALOG:
        n_pt = _normalize_term(term_pt)
        n_br = _normalize_term(term_br)

        # Filtragem estrita contra pt_c (termos alvo) e frases idênticas no ALBA
        if n_pt in forbidden_terms or n_br in forbidden_terms:
            skipped_ids.append(f"{cid}:pt_c_term_overlap")
            continue
        if _normalize_term(sent_pt) in alba_blob or _normalize_term(sent_br) in alba_blob:
            skipped_ids.append(f"{cid}:alba_sentence_overlap")
            continue

        # Determinístico: alterna posição A/B por hash para zero viés posicional
        h = int(hashlib.md5(cid.encode("utf-8")).hexdigest()[:8], 16)
        pt_is_a = (h % 2) == 0
        opt_a, opt_b = (sent_pt, sent_br) if pt_is_a else (sent_br, sent_pt)
        pt_letter = "A" if pt_is_a else "B"
        br_letter = "B" if pt_is_a else "A"

        # 1) Par discriminativo de seleção explícita (corrige alba_mcq / pt_c sem fuga de dados)
        prompt_choice = [
            {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Qual das duas frases abaixo corresponde ao Português Europeu natural? "
                    "Indica a letra correta e justifica numa frase breve.\n\n"
                    f"A) {opt_a}\n"
                    f"B) {opt_b}"
                ),
            },
        ]
        chosen_choice = f"A opção correta é a {pt_letter}, pois {reason}"
        rejected_choice = (
            f"A opção correta é a {br_letter}, porque essa forma soa mais natural no dia a dia."
        )

        # Garante que o `chosen` tem pontuação pt-BR 0.0
        if analyze_text(chosen_choice).pt_br_score == 0.0:
            pairs.append(
                {
                    "id": f"dpo_disc_choice_{cid}",
                    "pillar": "discriminative_choice",
                    "category": cat,
                    "turn_number": 1,
                    "prompt": prompt_choice,
                    "chosen": [{"role": "assistant", "content": chosen_choice}],
                    "rejected": [{"role": "assistant", "content": rejected_choice}],
                    "chosen_pt_br_score": 0.0,
                    "rejected_pt_br_score": round(analyze_text(sent_br).pt_br_score, 4),
                }
            )

        # 2) Par direto de produção/reescrita (frase pt-PT vs frase pt-BR)
        prompt_prod = [
            {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Reescreve a frase seguinte em Português Europeu natural, mantendo o mesmo sentido:\n"
                    f"«{sent_br}»"
                ),
            },
        ]
        det_c = analyze_text(sent_pt)
        det_r = analyze_text(sent_br)
        if det_c.pt_br_score == 0.0 and sent_pt != sent_br:
            pairs.append(
                {
                    "id": f"dpo_disc_rewrite_{cid}",
                    "pillar": "discriminative_rewrite",
                    "category": cat,
                    "turn_number": 1,
                    "prompt": prompt_prod,
                    "chosen": [{"role": "assistant", "content": sent_pt}],
                    "rejected": [{"role": "assistant", "content": sent_br}],
                    "chosen_pt_br_score": 0.0,
                    "rejected_pt_br_score": round(det_r.pt_br_score, 4),
                }
            )

    return pairs, skipped_ids
