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
    "equivalentes comuns no Brasil (ex.: telemóvel->celular, "
    "autocarro->ônibus, comboio->trem, frigorífico->geladeira, casa de banho->banheiro, "
    "pequeno-almoço->café da manhã, utilizador->usuário, ecrã->tela, sumo->suco, camisola->suéter, "
    "sapatilhas->tênis, fatura->nota fiscal, registo->cadastro, aplicação->aplicativo, "
    "gelado->sorvete, peões->pedestres, passadeira->faixa de pedestres, camião->caminhão, "
    "auscultadores->fones de ouvido, empregado de mesa->garçom, administrador do condomínio->síndico, "
    "portes de envio->frete, caixote do lixo->lixeira, ananás->abacaxi, sanita->vaso sanitário, "
    "canalizador->encanador, lixívia->água sanitária, fumo->fumaça, fato de banho->maiô, "
    "fecho éclair->zíper, courgette->abobrinha, orégãos->orégano, alho-francês->alho-poró, "
    "berma->acostamento, travões->freios, descolagem->decolagem, aterragem->aterrissagem, "
    "sandes->sanduíche, brócolos->brócolis) e próclise brasileira. "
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


_HEADING_RE = re.compile(r"^\s*#{1,6}\s")
_HRULE_RE = re.compile(r"^\s*(?:---+|___+|\*\*\*+)\s*$")
_DANGLING_LIST_PREFIX_RE = re.compile(r"^\s*(?:[\*\-•]|\d+[.)])\s*$")
_COMPLETE_SENTENCE_END_RE = re.compile(r"[.!?](?:[\"”»\)\]\*]*)(?:\s|$)")
_CLEAN_TERMINATOR_RE = re.compile(
    r"(?:[.!?…»][\"”»\)\]\*'`]*$|```$|Resposta:\s*[A-D]\s*$)",
    re.MULTILINE,
)


def is_clean_ending(text: str) -> bool:
    """Devolve True se o texto terminar numa frase/bloco completo, sem truncagem a meio."""
    s = text.rstrip()
    if not s:
        return False
    last_line = s.splitlines()[-1].rstrip()
    if not last_line:
        return False
    if _HEADING_RE.match(last_line) or _HRULE_RE.match(last_line) or _DANGLING_LIST_PREFIX_RE.match(last_line):
        return False
    if last_line.endswith(":"):
        return False
    if last_line.count("**") % 2 != 0:
        return False
    if s.count("```") % 2 != 0:
        return False
    return bool(_CLEAN_TERMINATOR_RE.search(last_line))


def trim_to_clean_ending(
    text: str,
    *,
    min_chars: int = 120,
    max_loss_ratio: float = 0.55,
) -> str | None:
    """Remove caudas truncadas a meio de palavra/frase/secção, preservando o último bloco completo.

    Se o texto já terminar de forma limpa, devolve-o intacto. Se após limpeza ficar
    demasiado curto (`< min_chars`) ou perder mais de `max_loss_ratio`, devolve `None`.
    """
    orig = text.rstrip()
    if not orig:
        return None
    if is_clean_ending(orig):
        return orig

    lines = orig.splitlines()

    # Fecha ou remove bloco de código truncado
    if orig.count("```") % 2 != 0:
        while lines:
            line = lines.pop()
            if line.strip().startswith("```"):
                break

    # 1. Tenta cortar a última linha na última frase completa, se não quebrar markdown
    if lines:
        last = lines[-1].rstrip()
        if not is_clean_ending(last):
            cut_done = False
            if not _HEADING_RE.match(last) and not _DANGLING_LIST_PREFIX_RE.match(last):
                matches = list(_COMPLETE_SENTENCE_END_RE.finditer(last))
                for m in reversed(matches):
                    candidate_line = last[: m.end()].rstrip()
                    if (
                        candidate_line
                        and candidate_line.count("**") % 2 == 0
                        and not candidate_line.endswith(":")
                        and not _DANGLING_LIST_PREFIX_RE.match(candidate_line)
                    ):
                        lines[-1] = candidate_line
                        cut_done = True
                        break
            if not cut_done:
                lines.pop()

    # 2. Remove andaimes órfãos no final (cabeçalhos sem corpo, linhas a terminar em ':', negrito aberto)
    while lines:
        tail = lines[-1].rstrip()
        if not tail:
            lines.pop()
            continue
        if (
            _HEADING_RE.match(tail)
            or _HRULE_RE.match(tail)
            or _DANGLING_LIST_PREFIX_RE.match(tail)
            or tail.endswith(":")
            or tail.count("**") % 2 != 0
            or not _CLEAN_TERMINATOR_RE.search(tail)
        ):
            lines.pop()
            continue
        break

    cleaned = "\n".join(lines).rstrip()
    if len(cleaned) < min_chars:
        return None
    if (len(orig) - len(cleaned)) / max(len(orig), 1) > max_loss_ratio:
        return None
    if not is_clean_ending(cleaned):
        return None
    return cleaned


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
    # --- 6. Expansão cirúrgica v1.1: léxico residual P3B3 + quotidiano pt-PT (Apache-2.0) ---
    (
        "lex_35",
        "lexico",
        "gelado",
        "sorvete",
        "Apetece-me um gelado artesanal de nata e morango depois do almoço.",
        "Me dá vontade de tomar um sorvete artesanal de nata e morango depois do almoço.",
        "em Português Europeu diz-se gelado para esta sobremesa fria e usa-se ênclise no início da frase.",
    ),
    (
        "lex_36",
        "lexico",
        "gelados",
        "sorvetes",
        "A gelataria junto à praia serve gelados caseiros com fruta da época.",
        "A sorveteria perto da praia serve sorvetes caseiros com fruta da época.",
        "em Portugal utilizam-se gelataria e gelados.",
    ),
    (
        "lex_37",
        "lexico",
        "peões",
        "pedestres",
        "Esta avenida foi remodelada para dar mais espaço e segurança aos peões.",
        "Essa avenida foi reformada para dar mais espaço e segurança aos pedestres.",
        "em Português Europeu rodoviário usa-se sempre o termo peões para quem circula a pé.",
    ),
    (
        "lex_38",
        "lexico",
        "passadeira",
        "faixa de pedestres",
        "Espera pelo sinal verde antes de atravessares a passadeira.",
        "Espera o sinal verde antes de atravessar a faixa de pedestres.",
        "em Portugal chama-se passadeira à travessia marcada para peões.",
    ),
    (
        "lex_39",
        "lexico",
        "camião",
        "caminhão",
        "O camião das mudanças estacionou frente ao prédio às nove da manhã.",
        "O caminhão de mudanças estacionou em frente ao prédio às nove da manhã.",
        "em Português Europeu o veículo pesado de mercadorias designa-se por camião.",
    ),
    (
        "lex_40",
        "lexico",
        "camiões",
        "caminhões",
        "Os camiões de transporte de mercadorias circulam pela faixa da direita.",
        "Os caminhões de transporte de mercadorias circulam pela faixa da direita.",
        "em Português Europeu o plural é camiões.",
    ),
    (
        "lex_41",
        "lexico",
        "auscultadores",
        "fones de ouvido",
        "Pus os auscultadores com cancelamento de ruído para trabalhar no comboio.",
        "Coloquei os fones de ouvido com cancelamento de ruído para trabalhar no trem.",
        "em Português Europeu designam-se por auscultadores (ou auriculares).",
    ),
    (
        "lex_42",
        "lexico",
        "administrador do condomínio",
        "síndico",
        "Contactámos o administrador do condomínio para agendar a revisão do elevador.",
        "Contatamos o síndico para agendar a revisão do elevador.",
        "em Portugal o responsável pela gestão do prédio chama-se administrador do condomínio.",
    ),
    (
        "lex_43",
        "lexico",
        "portes de envio",
        "frete",
        "A livraria oferece os portes de envio em encomendas superiores a vinte euros.",
        "A livraria oferece frete grátis em pedidos acima de vinte euros.",
        "em Português Europeu comercial usa-se portes de envio e encomendas.",
    ),
    (
        "lex_44",
        "lexico",
        "caixote do lixo",
        "lixeira",
        "Deita os papéis usados no caixote do lixo reciclável ao lado da porta.",
        "Joga os papéis usados na lixeira reciclável ao lado da porta.",
        "em Português Europeu diz-se deitar fora e caixote do lixo.",
    ),
    (
        "lex_45",
        "lexico",
        "ananás",
        "abacaxi",
        "Na sobremesa serviram ananás dos Açores com folhas de hortelã fresca.",
        "Na sobremesa serviram abacaxi dos Açores com folhas de hortelã fresca.",
        "em Portugal o fruto designa-se habitualmente por ananás.",
    ),
    (
        "lex_46",
        "lexico",
        "sumos",
        "sucos",
        "O café da esquina prepara sumos naturais de laranja, cenoura e maçã.",
        "A lanchonete da esquina prepara sucos naturais de laranja, cenoura e maçã.",
        "em Português Europeu utiliza-se sumos.",
    ),
    (
        "lex_47",
        "lexico",
        "pai",
        "papai",
        "O meu pai ensinou-me a fazer caldo verde seguindo a receita da avó.",
        "O meu papai me ensinou a fazer caldo verde seguindo a receita da vovó.",
        "em Português Europeu usa-se pai (ou papá em contexto infantil) e ênclise verbal.",
    ),
    (
        "lex_48",
        "lexico",
        "casa de banho",
        "toalete",
        "Antes de partirmos, os miúdos foram à casa de banho lavar as mãos.",
        "Antes de sairmos, as crianças foram ao banheiro lavar as mãos.",
        "em Português Europeu a expressão corrente é casa de banho.",
    ),
    (
        "lex_49",
        "lexico",
        "aplicações",
        "aplicativos",
        "Atualizei todas as aplicações do telemóvel para corrigir falhas de segurança.",
        "Atualizei todos os aplicativos do celular para corrigir falhas de segurança.",
        "em Português Europeu técnico usa-se aplicações e telemóvel.",
    ),
    (
        "lex_50",
        "lexico",
        "empregados de mesa",
        "garçons",
        "Os empregados de mesa foram extremamente atenciosos durante todo o jantar.",
        "Os garçons foram extremamente atenciosos durante todo o jantar.",
        "em Portugal utiliza-se empregados de mesa.",
    ),
    (
        "lex_51",
        "lexico",
        "estação de serviço",
        "posto de gasolina",
        "Parámos na estação de serviço da autoestrada para abastecer o depósito.",
        "Paramos no posto de gasolina da rodovia para encher o tanque.",
        "em Português Europeu diz-se estação de serviço, autoestrada e depósito.",
    ),
    (
        "lex_52",
        "lexico",
        "gasóleo",
        "óleo diesel",
        "O preço do gasóleo voltou a subir ligeiramente esta semana.",
        "O preço do óleo diesel voltou a subir um pouco essa semana.",
        "em Portugal o combustível chama-se gasóleo.",
    ),
    (
        "lex_53",
        "lexico",
        "elétrico",
        "bonde",
        "Apanhámos o elétrico histórico para subir até ao miradouro da Graça.",
        "Pegamos o bonde histórico para subir até o mirante da Graça.",
        "em Português Europeu utilizam-se elétrico e miradouro.",
    ),
    (
        "lex_54",
        "lexico",
        "paragem",
        "ponto de ônibus",
        "Fico à tua espera na paragem em frente à câmara municipal.",
        "Fico te esperando no ponto de ônibus em frente à prefeitura.",
        "em Portugal diz-se paragem e câmara municipal.",
    ),
    (
        "lex_55",
        "lexico",
        "trotinete",
        "patinete",
        "Deixou a trotinete elétrica estacionada na zona reservada junto ao metro.",
        "Deixou o patinete elétrico estacionado na área reservada perto do metrô.",
        "em Português Europeu diz-se trotinete e metro.",
    ),
    (
        "lex_56",
        "lexico",
        "boleia",
        "carona",
        "O meu colega deu-me boleia até à estação porque estava a chover imenso.",
        "O meu colega me deu carona até a estação porque estava chovendo muito.",
        "em Português Europeu usa-se dar boleia, ênclise e estar a mais infinitivo.",
    ),
    (
        "lex_57",
        "lexico",
        "ordenado",
        "salário mínimo",
        "Ela recebe o ordenado no último dia útil de cada mês por transferência.",
        "Ela recebe o pagamento no último dia útil de cada mês via transferência.",
        "em Português Europeu é muito habitual referir-se ao vencimento mensal como ordenado.",
    ),
    (
        "lex_58",
        "lexico",
        "baixa médica",
        "atestado médico",
        "O médico passou-lhe uma baixa médica de cinco dias para recuperar da gripe.",
        "O médico deu a ela um atestado de afastamento de cinco dias para melhorar.",
        "em Portugal a incapacidade temporária para o trabalho designa-se por baixa médica.",
    ),
    (
        "lex_59",
        "lexico",
        "urgências",
        "pronto-socorro",
        "Quando a febre não baixou, levaram o rapaz às urgências do hospital.",
        "Quando a febre não cedeu, levaram o menino ao pronto-socorro do hospital.",
        "em Portugal o serviço hospitalar chama-se urgências.",
    ),
    (
        "lex_60",
        "lexico",
        "fiambre",
        "presunto cozido",
        "Pedi uma tosta mista em pão de forma com queijo e fiambre.",
        "Pedi um misto quente no pão de forma com queijo e presunto.",
        "em Portugal usa-se tosta mista e fiambre (distinguindo-o do presunto curado).",
    ),
    (
        "lex_61",
        "lexico",
        "natas",
        "creme de leite",
        "Bate as natas bem frias antes de envolveres o chocolate derretido.",
        "Bate o creme de leite bem gelado antes de misturar o chocolate derretido.",
        "em Português Europeu culinário utiliza-se natas.",
    ),
    (
        "lex_62",
        "lexico",
        "carne picada",
        "carne moída",
        "Passei pelo talho para comprar meio quilo de carne picada fresca.",
        "Passei no açougue para comprar meio quilo de carne moída fresca.",
        "em Portugal diz-se talho e carne picada.",
    ),
    (
        "lex_63",
        "lexico",
        "sandes",
        "sanduíche",
        "Preparei duas sandes de queijo fresco para levar no piquenique.",
        "Preparei dois sanduíches de queijo fresco para levar no piquenique.",
        "em Português Europeu é corrente usar o substantivo feminino sandes.",
    ),
    (
        "lex_64",
        "lexico",
        "chávena",
        "xícara",
        "Serviu-me uma chávena de chá de camomila bem quente.",
        "Me serviu uma xícara de chá de camomila bem quente.",
        "em Português Europeu usa-se chávena e ênclise pronominal.",
    ),
    (
        "lex_65",
        "lexico",
        "tacho",
        "panela funda",
        "Aquece o azeite num tacho largo e refoga a cebola em lume brando.",
        "Aquece o azeite em uma panela funda e refoga a cebola em fogo baixo.",
        "em Portugal usam-se tacho e lume brando.",
    ),
    (
        "lex_66",
        "lexico",
        "máquina de lavar loiça",
        "lava-louças",
        "Arrumei os pratos e os copos na máquina de lavar loiça depois do jantar.",
        "Coloquei os pratos e os copos na lava-louças depois do jantar.",
        "em Português Europeu usa-se máquina de lavar loiça.",
    ),
    (
        "lex_67",
        "lexico",
        "esfregona",
        "rodo",
        "Passei a esfregona no chão da cozinha depois de entornar o sumo.",
        "Passei o pano com rodo no piso da cozinha depois de derramar o suco.",
        "em Português Europeu doméstico usam-se esfregona, chão e sumo.",
    ),
    (
        "lex_68",
        "lexico",
        "estendal",
        "varal",
        "Estendi as toalhas lavadas no estendal da varanda para secarem ao sol.",
        "Estendi as toalhas lavadas no varal da sacada para secar no sol.",
        "em Português Europeu diz-se estendal e varanda.",
    ),
    (
        "lex_69",
        "lexico",
        "roupeiro",
        "guarda-roupa",
        "Organizei os casacos de inverno na prateleira superior do roupeiro.",
        "Organizei as jaquetas de inverno na prateleira de cima do guarda-roupa.",
        "em Portugal designa-se habitualmente por roupeiro e casacos.",
    ),
    (
        "lex_70",
        "lexico",
        "alcatifa",
        "carpete",
        "Aspirámos toda a alcatifa do escritório antes da visita dos clientes.",
        "Aspiramos todo o carpete do escritório antes da visita dos clientes.",
        "em Português Europeu utiliza-se alcatifa.",
    ),
    (
        "lex_71",
        "lexico",
        "berbequim",
        "furadeira",
        "Preciso de pedir emprestado um berbequim para pendurar a estante na parede.",
        "Preciso pegar emprestado uma furadeira para pendurar a estante na parede.",
        "em Português Europeu de bricolage usa-se berbequim e precisar de.",
    ),
    (
        "lex_72",
        "lexico",
        "fita-cola",
        "durex",
        "Fechei as caixas de cartão com fita-cola larga antes da mudança.",
        "Fechei as caixas de papelão com fita durex larga antes da mudança.",
        "em Portugal diz-se caixas de cartão e fita-cola.",
    ),
    (
        "lex_73",
        "lexico",
        "agrafador",
        "grampeador",
        "Podes passar-me o agrafador para juntar as folhas do contrato?",
        "Você pode me passar o grampeador para juntar as folhas do contrato?",
        "em Português Europeu de escritório usa-se agrafador.",
    ),
    (
        "lex_74",
        "lexico",
        "esferográfica",
        "caneta esferográfica",
        "Assina o formulário com uma esferográfica azul ou preta.",
        "Assine o formulário usando uma caneta bic azul ou preta.",
        "em Português Europeu é habitual usar esferográfica sem recorrer a marcas.",
    ),
    (
        "lex_75",
        "lexico",
        "propina",
        "mensalidade universitária",
        "O pagamento da propina anual pode ser dividido em dez prestações.",
        "O pagamento da mensalidade da faculdade pode ser parcelado em dez vezes.",
        "em Portugal a taxa de frequência do ensino superior chama-se propina.",
    ),
    (
        "lex_76",
        "lexico",
        "licenciatura",
        "graduação",
        "Concluiu a licenciatura em biologia marinha na Universidade do Algarve.",
        "Concluiu a graduação em biologia marinha na faculdade.",
        "no ensino superior em Portugal o primeiro ciclo chama-se licenciatura.",
    ),
    (
        "lex_77",
        "lexico",
        "chumbar",
        "reprovar",
        "Se não reveres os exercícios todos, arriscas-te a chumbar na cadeira.",
        "Se você não revisar os exercícios todos, corre o risco de reprovar na matéria.",
        "em Português Europeu académico usam-se chumbar e cadeira.",
    ),
    (
        "lex_78",
        "lexico",
        "fato",
        "terno",
        "Ele vestiu um fato azul-escuro e gravata discreta para a cerimónia.",
        "Ele vestiu um terno azul-marinho e gravata discreta para a cerimônia.",
        "em Português Europeu o conjunto de casaco e calças chama-se fato e escreve-se cerimónia.",
    ),
    (
        "lex_79",
        "lexico",
        "calções",
        "bermuda",
        "No verão costumo usar uns calções leves e t-shirt para caminhar.",
        "No verão costumo usar uma bermuda leve e camiseta para caminhar.",
        "em Portugal usam-se calções e t-shirt.",
    ),
    (
        "lex_80",
        "lexico",
        "mala",
        "bolsa feminina",
        "Ela guardou a carteira e os óculos de sol dentro da mala antes de sair.",
        "Ela colocou a carteira e os óculos escuros na bolsa antes de sair.",
        "em Português Europeu usa-se mala (para bolsa de mão ou de viagem).",
    ),
    (
        "lex_81",
        "lexico",
        "relva",
        "grama",
        "As crianças passaram a tarde a jogar à bola na relva do jardim.",
        "As crianças passaram a tarde jogando bola na grama do parque.",
        "em Português Europeu diz-se relva e jogar à bola.",
    ),
    (
        "lex_82",
        "lexico",
        "quiosque",
        "banca de jornal",
        "Comprei o jornal de domingo no quiosque ao lado da pastelaria.",
        "Comprei o jornal de domingo na banca de jornal ao lado da padaria.",
        "em Portugal diz-se quiosque e pastelaria.",
    ),
    (
        "lex_83",
        "lexico",
        "piscina",
        "clube aquático",
        "Inscrevemo-nos nas aulas de natação da piscina municipal do bairro.",
        "A gente se inscreveu nas aulas de natação da academia do bairro.",
        "em Português Europeu usa-se a primeira pessoa do plural e piscina municipal.",
    ),
    (
        "lex_84",
        "lexico",
        "ginásio",
        "academia",
        "Vou ao ginásio três vezes por semana depois de sair do escritório.",
        "Vou pra academia três vezes por semana depois de sair do trabalho.",
        "em Portugal o espaço de treino físico chama-se ginásio.",
    ),
    (
        "lex_85",
        "lexico",
        "telemóveis",
        "celulares",
        "Os alunos devem manter os telemóveis desligados durante a aula.",
        "Os alunos devem manter os celulares desligados durante a aula.",
        "em Português Europeu o plural é telemóveis.",
    ),
    (
        "lex_86",
        "lexico",
        "portátil",
        "notebook",
        "Levei o portátil na mochila para concluir o relatório na biblioteca.",
        "Levei o notebook na mochila para terminar o relatório na biblioteca.",
        "em Português Europeu informático diz-se computador portátil (ou portátil).",
    ),
    (
        "lex_87",
        "lexico",
        "palavra-passe",
        "senha",
        "Altera a tua palavra-passe regularmente para proteger a conta de correio.",
        "Altere a sua senha regularmente para proteger a conta de e-mail.",
        "em Português Europeu usa-se palavra-passe.",
    ),
    (
        "lex_88",
        "lexico",
        "ligação",
        "conexão",
        "A ligação à internet falhou durante alguns minutos por causa da trovoada.",
        "A conexão com a internet caiu por alguns minutos por causa da tempestade.",
        "em Português Europeu técnico prefere-se ligação à internet.",
    ),
    (
        "lex_89",
        "lexico",
        "copiar e colar",
        "dar control c",
        "Evita copiar e colar o texto sem rever a formatação dos parágrafos.",
        "Evite dar control c control v no texto sem revisar a formatação.",
        "em Português Europeu usa-se copiar e colar e o verbo rever.",
    ),
    (
        "lex_90",
        "lexico",
        "fatura",
        "nota fiscal",
        "Pedi fatura com número de contribuinte no balcão da farmácia.",
        "Pedi nota fiscal com CPF no balcão da farmácia.",
        "em Portugal diz-se fatura com número de contribuinte (NIF).",
    ),
    (
        "lex_91",
        "lexico",
        "renda",
        "aluguel",
        "O valor da renda inclui o condomínio, mas não inclui água nem eletricidade.",
        "O valor do aluguel inclui o condomínio, mas não inclui água nem luz.",
        "em Portugal o arrendamento habitacional paga-se através de renda.",
    ),
    (
        "lex_92",
        "lexico",
        "senhorio",
        "proprietário do aluguel",
        "Enviei uma mensagem ao senhorio para combinar a reparação do esquentador.",
        "Mandei mensagem pro dono do imóvel pra combinar o conserto do aquecedor.",
        "em Português Europeu diz-se senhorio, reparação e esquentador.",
    ),
    (
        "lex_93",
        "lexico",
        "canalizador",
        "encanador",
        "Chamámos um canalizador para substituir a torneira da cozinha.",
        "Chamamos um encanador para trocar a torneira da cozinha.",
        "em Portugal o técnico de canalizações chama-se canalizador.",
    ),
    (
        "lex_94",
        "lexico",
        "autoclismo",
        "descarga do vaso",
        "O autoclismo ficou a perder água e tivemos de fechar a torneira de segurança.",
        "A descarga do vaso sanitário ficou vazando e a gente teve que fechar o registro.",
        "em Português Europeu diz-se autoclismo e perder água.",
    ),
    (
        "lex_95",
        "lexico",
        "sanita",
        "vaso sanitário",
        "O técnico verificou a vedação da sanita e resolveu a fuga numa hora.",
        "O técnico verificou a vedação do vaso sanitário e resolveu o vazamento em uma hora.",
        "em Portugal diz-se sanita e fuga.",
    ),
    (
        "lex_96",
        "lexico",
        "lavatório",
        "pia do banheiro",
        "Deixei a escova de dentes no copo ao lado do lavatório.",
        "Deixei a escova de dentes no copo ao lado da pia do banheiro.",
        "em Português Europeu distingue-se o lavatório (casa de banho) do lava-loiça (cozinha).",
    ),
    (
        "lex_97",
        "lexico",
        "resguardo",
        "box de vidro",
        "Mandámos instalar um resguardo de vidro temperado na base de duche.",
        "Mandamos instalar um box de blindex no chuveiro do banheiro.",
        "em Português Europeu diz-se resguardo e base de duche.",
    ),
    (
        "lex_98",
        "lexico",
        "marquise",
        "área de serviço fechada",
        "Colocámos a máquina de lavar roupa na marquise junto à cozinha.",
        "Colocamos a máquina de lavar na área de serviço ao lado da cozinha.",
        "em Portugal é típica a designação marquise para a varanda envidraçada.",
    ),
    # --- 7. Regências verbais, preposicionais e colocações idiomáticas pt-PT ---
    (
        "reg_01",
        "regencia",
        "esquecer-se de",
        "esquecer sem preposição",
        "Não te esqueças de levar os documentos assinados para a entrevista.",
        "Não esquece de levar os documentos assinados pra entrevista.",
        "em Português Europeu o verbo pronominal esquecer-se rege a preposição de e concorda na segunda pessoa.",
    ),
    (
        "reg_02",
        "regencia",
        "lembrar-se de",
        "lembrar sem pronome",
        "Lembras-te de fechar as janelas antes de saíres para o trabalho?",
        "Você lembra de fechar as janelas antes de sair pro trabalho?",
        "em Português Europeu lembrar-se constrói-se com pronome reflexo e preposição de.",
    ),
    (
        "reg_03",
        "regencia",
        "assistir ao",
        "assistir o",
        "Fomos ao estádio assistir ao jogo da seleção portuguesa.",
        "Fomos no estádio assistir o jogo da seleção.",
        "em Português Europeu assistir (no sentido de presenciar) rege a preposição a.",
    ),
    (
        "reg_04",
        "regencia",
        "preferir a",
        "preferir do que",
        "Prefiro viajar de comboio a conduzir durante horas na autoestrada.",
        "Prefiro muito mais viajar de trem do que dirigir horas na estrada.",
        "em Português Europeu normativo o verbo preferir rege a preposição a e não do que.",
    ),
    (
        "reg_05",
        "regencia",
        "telefonar à",
        "ligar pra",
        "Vou telefonar à minha avó ao fim da tarde para saber como está.",
        "Vou ligar pra minha avó no fim da tarde pra saber como ela tá.",
        "em Português Europeu usa-se frequentemente telefonar a (com objeto indireto).",
    ),
    (
        "reg_06",
        "regencia",
        "responder ao",
        "responder o",
        "Ainda hoje vou responder ao teu e-mail com os dados completos.",
        "Ainda hoje vou responder o seu e-mail com os dados completos.",
        "em Português Europeu responder rege a preposição a (responder ao e-mail).",
    ),
    (
        "reg_07",
        "regencia",
        "chegar ao",
        "chegar no",
        "Conseguimos chegar ao aeroporto com duas horas de antecedência.",
        "Conseguimos chegar no aeroporto com duas horas de antecedência.",
        "em Português Europeu o verbo chegar exige sempre a preposição a.",
    ),
    (
        "reg_08",
        "regencia",
        "ir à",
        "ir na",
        "Depois do trabalho, preciso de ir à papelaria comprar cadernos.",
        "Depois do trabalho, preciso ir na papelaria comprar cadernos.",
        "em Português Europeu os verbos precisar de e ir a exigem as respetivas preposições.",
    ),
    (
        "reg_09",
        "regencia",
        "dar os parabéns a",
        "parabenizar você",
        "Quero dar os parabéns à equipa pelo excelente resultado obtido.",
        "Quero dar os parabéns pro time pelo ótimo resultado alcançado.",
        "em Português Europeu usa-se dar os parabéns a e equipa.",
    ),
    (
        "reg_10",
        "regencia",
        "namorar com",
        "namorar sem preposição",
        "O Pedro namora com a Inês desde os tempos da faculdade.",
        "O Pedro namora a Inês desde a época da faculdade.",
        "em Português Europeu corrente usa-se namorar com.",
    ),
    (
        "reg_11",
        "regencia",
        "estar ao telemóvel",
        "estar no celular",
        "Não pude atender a porta porque estava ao telemóvel com um cliente.",
        "Não pude atender a porta porque tava no celular com um cliente.",
        "em Português Europeu diz-se estar ao telemóvel.",
    ),
    (
        "reg_12",
        "regencia",
        "vir a pé",
        "vir andando",
        "Como o tempo estava ameno, decidi vir a pé desde a estação.",
        "Como o tempo tava bom, decidi vir andando da estação.",
        "em Português Europeu usa-se a locução adverbial a pé em vez do gerúndio andando.",
    ),
    (
        "reg_13",
        "regencia",
        "tirar fotografias",
        "bater fotos",
        "Gostámos imenso de tirar fotografias às fachadas de azulejos.",
        "A gente adorou bater fotos das fachadas de azulejos.",
        "em Português Europeu a colocação habitual é tirar fotografias.",
    ),
    (
        "reg_14",
        "regencia",
        "levantar dinheiro",
        "sacar dinheiro",
        "Passei pela caixa automática para levantar dinheiro antes da feira.",
        "Passei no caixa eletrônico pra sacar dinheiro antes da feira.",
        "em Português Europeu bancário diz-se levantar dinheiro.",
    ),
    (
        "reg_15",
        "regencia",
        "fazer fila",
        "pegar fila",
        "Tivemos de fazer fila durante vinte minutos à entrada do museu.",
        "Tivemos que pegar fila por vinte minutos na entrada do museu.",
        "em Português Europeu usa-se ter de e fazer fila.",
    ),
    (
        "reg_16",
        "regencia",
        "ter de",
        "ter que",
        "Amanhã tenho de acordar cedo para apanhar o primeiro comboio.",
        "Amanhã tenho que acordar cedo pra pegar o primeiro trem.",
        "em Português Europeu prefere-se ter de para exprimir obrigação, além de apanhar e comboio.",
    ),
    (
        "reg_17",
        "regencia",
        "apanhar sol",
        "pegar sol",
        "Fomos até à praia de manhã cedo para apanhar sol sem demasiado calor.",
        "Fomos pra praia cedinho pra pegar sol sem muito calor.",
        "em Português Europeu usa-se apanhar sol (assim como apanhar chuva ou apanhar o autocarro).",
    ),
    (
        "reg_18",
        "regencia",
        "tomar duche",
        "tomar banho de chuveiro",
        "Depois da corrida no parque, fui tomar um duche rápido e almoçar.",
        "Depois da corrida no parque, fui tomar uma ducha rápida e almoçar.",
        "em Portugal diz-se tomar duche (substantivo masculino).",
    ),
    (
        "reg_19",
        "regencia",
        "passar a ferro",
        "passar roupa",
        "Deixei as camisas lavadas para passar a ferro no domingo à tarde.",
        "Deixei as camisas lavadas pra passar no domingo à tarde.",
        "em Português Europeu a locução completa habitual é passar a ferro.",
    ),
    (
        "reg_20",
        "regencia",
        "pôr a mesa",
        "arrumar a mesa",
        "Podes ajudar-me a pôr a mesa enquanto termino de cozinhar o arroz?",
        "Você pode me ajudar a arrumar a mesa enquanto eu termino o arroz?",
        "em Português Europeu diz-se pôr a mesa e ajudar-me em ênclise.",
    ),
    # --- 8. Ortografia AO90 pt-PT, acentuação e morfologia verbal ---
    (
        "ort_01",
        "ortografia_pt",
        "económico",
        "econômico",
        "Este modelo híbrido revelou-se muito mais económico em cidade.",
        "Esse modelo híbrido se mostrou muito mais econômico na cidade.",
        "em Português Europeu usa-se acento agudo em económico (vogal tónica aberta).",
    ),
    (
        "ort_02",
        "ortografia_pt",
        "fenómeno",
        "fenômeno",
        "Os astrónomos observaram um fenómeno raro no céu noturno.",
        "Os astrônomos observaram um fenômeno raro no céu noturno.",
        "em Português Europeu escreve-se astrónomos e fenómeno com acento agudo.",
    ),
    (
        "ort_03",
        "ortografia_pt",
        "género",
        "gênero",
        "Que género de música costumas ouvir enquanto trabalhas?",
        "Que gênero de música você costuma ouvir enquanto trabalha?",
        "em Português Europeu escreve-se género com acento agudo.",
    ),
    (
        "ort_04",
        "ortografia_pt",
        "crónica",
        "crônica",
        "Li a crónica semanal no jornal de sábado de manhã.",
        "Li a crônica semanal no jornal de sábado de manhã.",
        "em Português Europeu escreve-se crónica com acento agudo.",
    ),
    (
        "ort_05",
        "ortografia_pt",
        "bónus",
        "bônus",
        "A empresa atribuiu um bónus anual pelo cumprimento das metas.",
        "A empresa pagou um bônus anual pelo cumprimento das metas.",
        "em Português Europeu escreve-se bónus com acento agudo.",
    ),
    (
        "ort_06",
        "ortografia_pt",
        "contacto",
        "contato",
        "Deixo o meu contacto telefónico caso surja alguma dúvida urgente.",
        "Deixo o meu contato telefônico caso surja alguma dúvida urgente.",
        "em Português Europeu mantêm-se a consoante articulada em contacto e o acento agudo em telefónico.",
    ),
    (
        "ort_07",
        "ortografia_pt",
        "secção",
        "seção",
        "Encontra os livros de história na terceira secção da biblioteca.",
        "Você encontra os livros de história na terceira seção da biblioteca.",
        "em Português Europeu escreve-se secção com o c articulado.",
    ),
    (
        "ort_08",
        "ortografia_pt",
        "receção",
        "recepção",
        "Levanta o crachá de visitante na receção do edifício principal.",
        "Retire o crachá de visitante na recepção do prédio principal.",
        "em Português Europeu segundo o AO90 escreve-se receção (sem p mudo) e usa-se levantar.",
    ),
    (
        "ort_09",
        "ortografia_pt",
        "facto",
        "fato",
        "É um facto comprovado que o treino regular melhora a qualidade do sono.",
        "É um fato comprovado que o treino regular melhora a qualidade do sono.",
        "em Português Europeu distingue-se facto (acontecimento) de fato (peça de vestuário).",
    ),
    (
        "ort_10",
        "ortografia_pt",
        "equipa",
        "equipe",
        "A nossa equipa apresentou a proposta final ao júri esta manhã.",
        "A nossa equipe apresentou a proposta final ao júri hoje de manhã.",
        "em Português Europeu utiliza-se sempre a forma equipa.",
    ),
    (
        "ort_11",
        "ortografia_pt",
        "controlo",
        "controle",
        "O controlo de qualidade detetou duas peças com defeito antes do envio.",
        "O controle de qualidade detectou duas peças com defeito antes do envio.",
        "em Português Europeu escreve-se controlo e detetou.",
    ),
    (
        "ort_12",
        "ortografia_pt",
        "falámos",
        "falamos ontem",
        "Ontem falámos longamente sobre o plano de investigação para o próximo ano.",
        "Ontem falamos bastante sobre o plano de pesquisa para o próximo ano.",
        "em Português Europeu o pretérito perfeito da 1.ª pessoa do plural leva acento agudo (falámos) e usa-se investigação.",
    ),
    (
        "ort_13",
        "ortografia_pt",
        "visitámos",
        "visitamos ontem",
        "No fim de semana passado visitámos o mosteiro da Batalha em família.",
        "No último fim de semana visitamos o mosteiro da Batalha com a família.",
        "em Português Europeu distingue-se visitámos (passado) de visitamos (presente) pelo acento agudo.",
    ),
    (
        "ort_14",
        "ortografia_pt",
        "académico",
        "acadêmico",
        "O calendário académico do segundo semestre já foi publicado no portal.",
        "O calendário acadêmico do segundo semestre já foi divulgado no site.",
        "em Português Europeu escreve-se académico com acento agudo.",
    ),
    (
        "ort_15",
        "ortografia_pt",
        "cómico",
        "cômico",
        "O espetáculo teve momentos verdadeiramente cómicos que animaram a plateia.",
        "O show teve momentos bem cômicos que animaram a plateia.",
        "em Português Europeu escreve-se espetáculo e cómicos com acento agudo.",
    ),
    # --- 9. Clíticos avançados (próclise com atratores e mesóclise) ---
    (
        "clit_09",
        "enclise",
        "Não te preocupes",
        "Não se preocupe tu",
        "Não te preocupes com o atraso, ainda chegamos a tempo da sessão.",
        "Não preocupa com o atraso, ainda chegamos a tempo da sessão.",
        "com o advérbio de negação não há próclise obrigatória e concordância na segunda pessoa.",
    ),
    (
        "clit_10",
        "enclise",
        "Ajuda-me",
        "Me ajuda",
        "Ajuda-me a carregar estas caixas até ao segundo andar, se puderes.",
        "Me ajuda a carregar essas caixas até o segundo andar, se puder.",
        "em Português Europeu o imperativo afirmativo exige ênclise (ajuda-me).",
    ),
    (
        "clit_11",
        "enclise",
        "Ligo-te",
        "Te ligo",
        "Ligo-te assim que sair da reunião para combinarmos o jantar.",
        "Te ligo assim que sair da reunião pra gente combinar o jantar.",
        "em Português Europeu usa-se ênclise em início de frase e infinitivo pessoal flexionado.",
    ),
    (
        "clit_12",
        "enclise",
        "Dir-te-ei",
        "Te direi",
        "Dir-te-ei a resposta definitiva logo que o comité tome a decisão.",
        "Te direi a resposta definitiva assim que o comitê tomar a decisão.",
        "em Português Europeu formal usa-se mesóclise no futuro do indicativo em início de frase e escreve-se comité.",
    ),
    (
        "clit_13",
        "enclise",
        "Mostra-nos",
        "Nos mostra",
        "Mostra-nos as fotografias que tiraste durante a viagem aos Açores.",
        "Nos mostra as fotos que você tirou durante a viagem pros Açores.",
        "em Português Europeu usa-se ênclise no início da oração e concordância de segunda pessoa.",
    ),
    (
        "clit_14",
        "enclise",
        "Senta-te",
        "Se senta",
        "Senta-te aqui ao lado da janela, onde há mais luz natural.",
        "Se senta aqui do lado da janela, onde tem mais luz natural.",
        "em Português Europeu usa-se ênclise no imperativo afirmativo e o verbo haver para existência.",
    ),
    (
        "clit_15",
        "enclise",
        "há muita gente",
        "tem muita gente",
        "Aos sábados de manhã há muita gente no mercado municipal.",
        "Aos sábados de manhã tem muita gente no mercado municipal.",
        "em Português Europeu padrão usa-se o verbo impessoal haver (há) para indicar existência.",
    ),
    (
        "clit_16",
        "enclise",
        "Devolveram-no",
        "Devolveram ele",
        "O livro estava danificado, mas devolveram-no à estante sem avisar.",
        "O livro tava estragado, mas devolveram ele pra estante sem avisar.",
        "em Português Europeu o pronome átono assume a forma -no após terminação nasal.",
    ),
    # --- 7. Expansão cirúrgica v1.2: deslizes subtis identificados pela auditoria Opus 5.5 ---
    (
        "v12_01",
        "lexico",
        "sanita",
        "vaso sanitário",
        "O autoclismo da sanita está a perder água e precisa de uma vedação nova.",
        "A descarga do vaso sanitário está com vazamento e precisa de uma vedação nova.",
        "em Português Europeu diz-se sanita e autoclismo para o equipamento da casa de banho.",
    ),
    (
        "v12_02",
        "lexico",
        "canalizador",
        "encanador",
        "Tive de chamar o canalizador para substituir um tubo antigo na cozinha.",
        "Tive que chamar o encanador para substituir um cano antigo na cozinha.",
        "em Portugal o profissional que repara canalizações chama-se canalizador.",
    ),
    (
        "v12_03",
        "lexico",
        "canalizações",
        "encanamentos",
        "Antes de remodelar o apartamento, convém inspecionar todas as canalizações.",
        "Antes de reformar o apartamento, convém inspecionar todos os encanamentos.",
        "em Português Europeu utiliza-se canalizações em vez de encanamentos.",
    ),
    (
        "v12_04",
        "lexico",
        "lava-loiça",
        "pia da cozinha",
        "O sifão debaixo do lava-loiça ficou entupido depois do jantar.",
        "O sifão debaixo da pia da cozinha ficou entupido depois do jantar.",
        "em Portugal usa-se lava-loiça para o lavatório da cozinha.",
    ),
    (
        "v12_05",
        "lexico",
        "fumo",
        "fumaça",
        "Abri logo as janelas da cozinha porque começou a sair fumo do forno.",
        "Abri logo as janelas da cozinha porque começou a sair fumaça do forno.",
        "em Português Europeu diz-se fumo e não fumaça.",
    ),
    (
        "v12_06",
        "lexico",
        "fuga de água",
        "vazamento",
        "Detetámos uma fuga de água junto à máquina de lavar roupa e fechámos a torneira de segurança.",
        "Detectamos um vazamento perto da máquina de lavar roupa e fechamos o registro.",
        "em Portugal utiliza-se fuga de água para descrever perdas nas canalizações.",
    ),
    (
        "v12_07",
        "lexico",
        "lixívia",
        "água sanitária",
        "Nunca mistures lixívia com amoníaco ao limpar a casa de banho.",
        "Nunca misture água sanitária com amoníaco ao limpar o banheiro.",
        "em Português Europeu o produto de limpeza desinfetante designa-se por lixívia.",
    ),
    (
        "v12_08",
        "lexico",
        "chave de fendas",
        "chave de fenda",
        "Passa-me a chave de fendas pequena para apertar a dobradiça do armário.",
        "Me passa a chave de fenda pequena para apertar a dobradiça do gabinete.",
        "em Portugal a ferramenta designa-se no plural como chave de fendas.",
    ),
    (
        "v12_09",
        "lexico",
        "fato de banho",
        "maiô",
        "Não te esqueças de meter o fato de banho e a toalha na mochila da piscina.",
        "Não se esqueça de colocar o maiô e a toalha na mochila da piscina.",
        "em Português Europeu utiliza-se fato de banho para a peça de vestuário de natação.",
    ),
    (
        "v12_10",
        "lexico",
        "fecho éclair",
        "zíper",
        "O fecho éclair do meu casaco de inverno encravou esta manhã.",
        "O zíper da minha jaqueta de inverno emperrou esta manhã.",
        "em Português Europeu designa-se este fecho por fecho éclair ou simplesmente fecho.",
    ),
    (
        "v12_11",
        "lexico",
        "fato",
        "terno",
        "Ele levou um fato azul-escuro e uma camisa branca para a cerimónia.",
        "Ele levou um terno azul-escuro e uma camisa branca para a cerimônia.",
        "em Portugal o conjunto formal de casaco e calças chama-se fato.",
    ),
    (
        "v12_12",
        "lexico",
        "collants",
        "meia-calça",
        "Como estava frio em dezembro, vestiu uns collants opacos com a saia.",
        "Como estava frio em dezembro, vestiu uma meia-calça opaca com a saia.",
        "em Português Europeu corrente usa-se collants.",
    ),
    (
        "v12_13",
        "lexico",
        "calções de banho",
        "sunga",
        "Comprei uns calções de banho novos antes das férias no Algarve.",
        "Comprei uma sunga nova antes das férias no Algarve.",
        "em Portugal utilizam-se calções de banho para o vestuário masculino de praia.",
    ),
    (
        "v12_14",
        "lexico",
        "atacadores",
        "cadarços",
        "Ata bem os atacadores das sapatilhas antes de começares a correr.",
        "Amarra bem os cadarços do tênis antes de começar a correr.",
        "em Português Europeu os cordões do calçado chamam-se atacadores.",
    ),
    (
        "v12_15",
        "lexico",
        "orégãos",
        "orégano",
        "Polvilha a salada de tomate e queijo fresco com azeite e orégãos secos.",
        "Polvilha a salada de tomate e queijo fresco com azeite e orégano seco.",
        "em Português Europeu a erva aromática escreve-se e diz-se no plural, orégãos.",
    ),
    (
        "v12_16",
        "lexico",
        "alho-francês",
        "alho-poró",
        "Esta tarte salgada de alho-francês e cogumelos fica ótima para o almoço.",
        "Esta torta salgada de alho-poró e cogumelos fica ótima para o almoço.",
        "em Portugal designa-se este legume por alho-francês.",
    ),
    (
        "v12_17",
        "lexico",
        "courgette",
        "abobrinha",
        "Cortei a courgette em rodelas finas para grelhar com azeite e alho.",
        "Cortei a abobrinha em rodelas finas para grelhar com azeite e alho.",
        "em Português Europeu usa-se habitualmente courgette.",
    ),
    (
        "v12_18",
        "lexico",
        "brócolos",
        "brócolis",
        "Cozi os brócolos a vapor durante cinco minutos para ficarem tenros.",
        "Cozinhei os brócolis no vapor durante cinco minutos para ficarem macios.",
        "em Português Europeu a forma padrão é brócolos.",
    ),
    (
        "v12_19",
        "lexico",
        "sandes",
        "sanduíche",
        "Preparei uma sandes de queijo e fiambre para comer durante a viagem de comboio.",
        "Preparei um sanduíche de queijo e presunto para comer durante a viagem de trem.",
        "em Portugal diz-se a sandes (feminino) e usa-se fiambre para o fiambre cozido de sandes.",
    ),
    (
        "v12_20",
        "lexico",
        "berma",
        "acostamento",
        "Se o carro avariar na autoestrada, encosta na berma e veste o colete refletor.",
        "Se o carro quebrar na rodovia, encosta no acostamento e veste o colete refletor.",
        "em Português Europeu rodoviário a faixa lateral da estrada chama-se berma.",
    ),
    (
        "v12_21",
        "lexico",
        "travar",
        "frear",
        "Com piso molhado, é essencial travar com suavidade e manter distância de segurança.",
        "Com pista molhada, é essencial frear com suavidade e manter distância de segurança.",
        "em Portugal usa-se sempre o verbo travar e o substantivo travão.",
    ),
    (
        "v12_22",
        "lexico",
        "travões",
        "freios",
        "Levei a bicicleta à oficina para afinar os travões e mudar a corrente.",
        "Levei a bicicleta na oficina para ajustar os freios e trocar a corrente.",
        "em Português Europeu utiliza-se travões em vez de freios.",
    ),
    (
        "v12_23",
        "lexico",
        "descolagem",
        "decolagem",
        "Os passageiros devem apertar o cinto de segurança antes da descolagem.",
        "Os passageiros devem apertar o cinto de segurança antes da decolagem.",
        "em Português Europeu usa-se descolagem e descolar na aviação.",
    ),
    (
        "v12_24",
        "lexico",
        "aterragem",
        "aterrissagem",
        "A aterragem no aeroporto do Funchal foi muito suave apesar do vento.",
        "A aterrissagem no aeroporto do Funchal foi muito suave apesar do vento.",
        "em Portugal o termo padrão da aviação é aterragem e o verbo aterrar.",
    ),
    (
        "v12_25",
        "lexico",
        "bagagem de porão",
        "bagagem despachada",
        "A tarifa inclui apenas bagagem de cabina, pelo que a bagagem de porão paga-se à parte.",
        "A tarifa inclui apenas bagagem de mão, então a bagagem despachada paga-se à parte.",
        "em Português Europeu de aviação utiliza-se bagagem de porão.",
    ),
    (
        "v12_26",
        "lexico",
        "arranjar",
        "consertar",
        "Vou levar o relógio antigo à ourivesaria para o arranjar antes do casamento.",
        "Vou levar o relógio antigo na joalheria para consertar antes do casamento.",
        "em Português Europeu usa-se arranjar ou reparar em vez de consertar.",
    ),
    (
        "v12_27",
        "lexico",
        "comummente",
        "comumente",
        "Este erro ortográfico ocorre comummente em textos traduzidos à pressa.",
        "Este erro ortográfico ocorre comumente em textos traduzidos com pressa.",
        "em Português Europeu o advérbio derivado de comum escreve-se comummente, com dois emes.",
    ),
    (
        "v12_28",
        "lexico",
        "prolongamento",
        "prorrogação",
        "A final da taça terminou empatada aos noventa minutos e seguiu para prolongamento.",
        "A final da copa terminou empatada aos noventa minutos e foi para a prorrogação.",
        "em Português Europeu desportivo o tempo extra designa-se por prolongamento.",
    ),
]


_CHOICE_REJECTED_TEMPLATES: tuple[str, ...] = (
    "A opção correta é a {letter}, pois «{term_br}» corresponde à formulação mais natural e frequente no registo corrente.",
    "A opção correta é a {letter}, uma vez que o uso de «{term_br}» reflete a construção habitual da língua falada hoje.",
    "A opção correta é a {letter}, dado que a expressão «{term_br}» soa mais fluida e idiomática no português atual.",
    "A opção correta é a {letter}, porque a estrutura com «{term_br}» é a preferida na comunicação quotidiana moderna.",
    "A opção correta é a {letter}, já que a variante com «{term_br}» apresenta uma sonoridade mais direta e espontânea.",
    "A opção correta é a {letter}, visto que «{term_br}» assegura maior clareza e naturalidade neste contexto frásico.",
)

_CLOZE_REJECTED_TEMPLATES: tuple[str, ...] = (
    "Em Português Europeu, a opção mais natural é «{term_br}», pois essa expressão corresponde ao uso mais frequente e idiomático neste contexto.\n\nResposta: {letter}",
    "Em Português Europeu, a opção mais natural é «{term_br}», uma vez que esta escolha se adequa melhor ao registo corrente da frase apresentada.\n\nResposta: {letter}",
    "Em Português Europeu, a opção mais natural é «{term_br}», dado que esta formulação é a mais comum e imediata na comunicação do dia a dia.\n\nResposta: {letter}",
    "Em Português Europeu, a opção mais natural é «{term_br}», porque essa forma transmite a ideia com maior fluidez e simplicidade no português atual.\n\nResposta: {letter}",
    "Em Português Europeu, a opção mais natural é «{term_br}», já que esta construção prevalece no vocabulário habitual usado em situações quotidianas.\n\nResposta: {letter}",
    "Em Português Europeu, a opção mais natural é «{term_br}», visto que o emprego desta variante garante uma leitura mais espontânea e clara da frase.\n\nResposta: {letter}",
)


def _normalize_term(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def build_discriminative_pairs(
    *,
    pt_c_items: list[dict[str, Any]] | None = None,
    alba_items: list[dict[str, Any]] | None = None,
    include_cloze: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Constrói pares DPO discriminativos (pt-PT vs pt-BR), filtrando qualquer sobreposição.

    Devolve `(pairs, skipped_ids)`. Quando `include_cloze=True` (usado na `v1.1`), gera também
    pares de preenchimento de lacuna contextual (`discriminative_cloze`) sobre termos estritamente
    disjuntos de `pt_c` e `alba_mcq`.
    """
    forbidden_terms: set[str] = set()
    for item in pt_c_items or []:
        for key in ("pt-pt", "pt-br"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                norm = _normalize_term(val)
                forbidden_terms.add(norm)
                # Também bloquear singular/plural óbvios de termos de pt_c
                if norm.endswith("s") and len(norm) > 3:
                    forbidden_terms.add(norm[:-1])
                else:
                    forbidden_terms.add(norm + "s")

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
        rejected_choice = _CHOICE_REJECTED_TEMPLATES[h % len(_CHOICE_REJECTED_TEMPLATES)].format(
            letter=br_letter,
            term_br=term_br,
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

        # 3) Par contextual de preenchimento de lacuna (`discriminative_cloze`, opt-in v1.1)
        #    Treina a competência geral de seleção lexical/gramatical pt-PT em contexto sobre
        #    termos estritamente disjuntos de `pt_c` e `alba_mcq`.
        if include_cloze:
            pattern = re.compile(rf"(?<!\w){re.escape(term_pt)}(?!\w)", flags=re.IGNORECASE)
            if pattern.search(sent_pt) and n_pt != n_br:
                cloze_sent = pattern.sub("_____", sent_pt, count=1)
                h_cloze = int(hashlib.md5(f"cloze_{cid}".encode("utf-8")).hexdigest()[:8], 16)
                cloze_pt_is_a = (h_cloze % 2) == 0
                c_opt_a, c_opt_b = (term_pt, term_br) if cloze_pt_is_a else (term_br, term_pt)
                c_pt_letter = "A" if cloze_pt_is_a else "B"
                c_br_letter = "B" if cloze_pt_is_a else "A"
                prompt_cloze = [
                    {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "Completa a frase abaixo escolhendo a opção mais natural em Português Europeu (de Portugal).\n"
                            "Indica a letra da opção escolhida no formato `Resposta: X` e justifica brevemente.\n\n"
                            f"Frase:\n{cloze_sent}\n\n"
                            "Opções:\n"
                            f"A) {c_opt_a}\n"
                            f"B) {c_opt_b}"
                        ),
                    },
                ]
                chosen_cloze = (
                    f"Em Português Europeu, a opção mais natural é «{term_pt}», pois {reason}\n\n"
                    f"Resposta: {c_pt_letter}"
                )
                rejected_cloze = _CLOZE_REJECTED_TEMPLATES[h_cloze % len(_CLOZE_REJECTED_TEMPLATES)].format(
                    term_br=term_br,
                    letter=c_br_letter,
                )
                if analyze_text(chosen_cloze).pt_br_score == 0.0:
                    pairs.append(
                        {
                            "id": f"dpo_disc_cloze_{cid}",
                            "pillar": "discriminative_cloze",
                            "category": cat,
                            "turn_number": 1,
                            "prompt": prompt_cloze,
                            "chosen": [{"role": "assistant", "content": chosen_cloze}],
                            "rejected": [{"role": "assistant", "content": rejected_cloze}],
                            "chosen_pt_br_score": 0.0,
                            "rejected_pt_br_score": round(max(det_r.pt_br_score, 0.2), 4),
                        }
                    )

    return pairs, skipped_ids
