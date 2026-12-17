"""Regras determinísticas de deteção de Português do Brasil (pt-BR).

Princípio de desenho:
- Alta precisão (evitar falsos positivos em pt-PT real, incluindo código e termos técnicos).
- 100% determinístico, custo 0€ e explicável (cada correspondência devolve categoria,
  regra, peso e equivalente em pt-PT).
- Compatível com uso direto como função de recompensa verificável em GRPO (Camada 3).
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RegexRule:
    rule_id: str
    category: str
    pattern: re.Pattern[str]
    weight: float
    suggestion_pt_pt: str
    description: str


# Palavras que terminam em -ando/-endo/-indo/-ondo mas NÃO são gerúndios.
NON_GERUND_WORDS: frozenset[str] = frozenset(
    {
        "quando",
        "bando",
        "comando",
        "mando",
        "memorando",
        "dividendo",
        "estupendo",
        "horrendo",
        "tremendo",
        "venerando",
        "reverendo",
        "colendo",
        "segundo",
        "mundo",
        "fundo",
        "profundo",
        "lindo",
        "redondo",
        "hediondo",
        "moribundo",
        "vagabundo",
        "fecundo",
        "oriundo",
        "rotundo",
        "formando",
        "mestrando",
        "doutorando",
        "educando",
        "graduando",
        "examinando",
        "arrendo",
        "remendo",
        "abando",
    }
)

# ---------------------------------------------------------------------------
# 1. GERÚNDIOS PROGRESSIVOS (perífrase pt-BR vs "a + infinitivo" em pt-PT)
# ---------------------------------------------------------------------------
_ADV_OPT = r"(?:(?:sempre|já|ainda|apenas|só|muito|bem|quase|meio|aqui|lá|mesmo|realmente|efetivamente|literalmente|também|agora|hoje|atualmente)\s+){0,2}"
_GERUND = r"([a-záàâãéêíóôõúç]{2,}(?:ando|endo|indo|ondo))\b"

GERUND_RULES: tuple[RegexRule, ...] = (
    RegexRule(
        rule_id="gerund_estar",
        category="gerundio_progressivo",
        pattern=re.compile(
            r"\b(?:estou|estás|está|estamos|estão|estava|estavas|estávamos|estavam|"
            r"estive|esteve|estivemos|estiveram|esteja|estejam|estaria|estariam|"
            r"estarei|estará|estaremos|estarão|estar|estando|estado)\s+"
            + _ADV_OPT
            + _GERUND,
            re.IGNORECASE | re.UNICODE,
        ),
        weight=1.0,
        suggestion_pt_pt="usar 'estar a + infinitivo'",
        description="Perífrase progressiva 'estar + gerúndio' (típica de pt-BR).",
    ),
    RegexRule(
        rule_id="gerund_aux_continuar_ficar_andar",
        category="gerundio_progressivo",
        pattern=re.compile(
            r"\b(?:continuo|continuas|continua|continuamos|continuam|continuava|continuou|continuar|"
            r"fico|ficas|fica|ficamos|ficam|ficava|ficou|ficar|"
            r"ando|andas|anda|andamos|andam|andava|andou|andar)\s+"
            + _ADV_OPT
            + _GERUND,
            re.IGNORECASE | re.UNICODE,
        ),
        weight=0.75,
        suggestion_pt_pt="usar 'continuar/ficar/andar a + infinitivo'",
        description="Perífrase 'continuar/ficar/andar + gerúndio' (típica de pt-BR).",
    ),
)

# ---------------------------------------------------------------------------
# 2. ORTOGRAFIA EXCLUSIVA pt-BR (acento circunflexo antes de nasal, etc.)
# ---------------------------------------------------------------------------
_BR_ORTHOGRAPHY_PAIRS: tuple[tuple[str, str], ...] = (
    (r"\bônibus\b", "autocarro"),
    (r"\beconômic[oa]s?\b", "económico/a"),
    (r"\beletrônic[oa]s?\b", "eletrónico/a"),
    (r"\bacadêmic[oa]s?\b", "académico/a"),
    (r"\bfenômenos?\b", "fenómeno(s)"),
    (r"\bprêmios?\b", "prémio(s)"),
    (r"\bgênios?\b", "génio(s)"),
    (r"\bgêneros?\b", "género(s)"),
    (r"\bbônus\b", "bónus"),
    (r"\btênis\b", "ténis / sapatilhas"),
    (r"\bbebês?\b", "bebé(s)"),
    (r"\bmetrôs?\b", "metro"),
    (r"\bpênaltis?\b", "penálti(s)"),
    (r"\bvôlei\b", "voleibol"),
    (r"\bpatrimônios?\b", "património(s)"),
    (r"\bmatrimônios?\b", "matrimónio(s)"),
    (r"\bdemônios?\b", "demónio(s)"),
    (r"\bcrônicas?\b", "crónica(s)"),
    (r"\birônic[oa]s?\b", "irónico/a"),
    (r"\bicônic[oa]s?\b", "icónico/a"),
    (r"\bsinfônic[oa]s?\b", "sinfónico/a"),
    (r"\btelefônic[oa]s?\b", "telefónico/a"),
    (r"\bharmônic[oa]s?\b", "harmónico/a"),
    (r"\btônic[oa]s?\b", "tónico/a"),
    (r"\bcênic[oa]s?\b", "cénico/a"),
    (r"\bcômod[oa]s?\b", "cómodo/a"),
    (r"\btênues?\b", "ténue(s)"),
    (r"\bantônio\b", "António"),
    (r"\bpolônia\b", "Polónia"),
    (r"\bamazônia\b", "Amazónia"),
    (r"\bcolônias?\b", "colónia(s)"),
    (r"\bestônia\b", "Estónia"),
    (r"\bletônia\b", "Letónia"),
    (r"\bmacedônia\b", "Macedónia"),
    (r"\bbabilônia\b", "Babilónia"),
    (r"\bpolinômios?\b", "polinómio(s)"),
    (r"\bbinômios?\b", "binómio(s)"),
    (r"\bmonômios?\b", "monómio(s)"),
    (r"\bvênus\b", "Vénus"),
    (r"\bônix\b", "ónix"),
    (r"\b(?:lêem|vêem|dêem|crêem|vôos?|enjôos?)\b", "ortografia AO90 sem circunflexo"),
)

ORTHOGRAPHY_RULES: tuple[RegexRule, ...] = tuple(
    RegexRule(
        rule_id=f"ortho_{idx:02d}",
        category="ortografia_br",
        pattern=re.compile(pat, re.IGNORECASE | re.UNICODE),
        weight=1.0,
        suggestion_pt_pt=sug,
        description=f"Ortografia típica de pt-BR (pt-PT: {sug}).",
    )
    for idx, (pat, sug) in enumerate(_BR_ORTHOGRAPHY_PAIRS, start=1)
)

# ---------------------------------------------------------------------------
# 3. VOCABULÁRIO LEXICAL pt-BR (alta precisão, sem falsos positivos em pt-PT)
# ---------------------------------------------------------------------------
_BR_LEXICAL_ITEMS: tuple[tuple[str, str, float], ...] = (
    # Quotidiano & casa
    (r"\bcelulares?\b", "telemóvel/telemóveis", 1.0),
    (r"\bcamisetas?\b", "camisola(s) / t-shirt", 1.0),
    (r"\bxícaras?\b", "chávena(s)", 1.0),
    (r"\bgeladeiras?\b", "frigorífico(s)", 1.0),
    (r"\bbanheiros?\b", "casa(s) de banho", 1.0),
    (r"\bsorvetes?\b", "gelado(s)", 1.0),
    (r"\bsucos?\b", "sumo(s)", 1.0),
    (r"\bcafé\s+da\s+manhã\b", "pequeno-almoço", 1.0),
    (r"\bcardápios?\b", "ementa(s)", 1.0),
    (r"\bgarçons?\b|\bgarçom\b", "empregado(s) de mesa", 1.0),
    (r"\baeromoças?\b", "hospedeira(s) de bordo", 1.0),
    (r"\btravesseiros?\b(?!\s+de\s+sintra\b)", "almofada(s)", 1.0),
    (r"\bguarda-roupas?\b", "roupeiro(s)", 0.9),
    (r"\bpoltronas?\b", "cadeirão/cadeirões", 0.7),
    (r"\blixeiras?\b", "caixote(s) do lixo", 1.0),
    (r"\bsacolas?\b", "saco(s)", 0.9),
    (r"\bpapelão\b", "cartão", 0.9),
    (r"\bisopor\b", "esferovite", 1.0),
    (r"\bgrampeador(?:es)?\b", "agrafador(es)", 1.0),
    (r"\bferro\s+de\s+passar\b", "ferro de engomar", 1.0),
    (r"\bpassar\s+roupa\b", "engomar roupa", 1.0),
    (r"\bfaxineiras?\b", "empregada(s) de limpeza", 1.0),
    (r"\bdiaristas?\b", "empregada(s) a dias", 0.9),
    (r"\bsíndicos?\b", "administrador(es) de condomínio", 1.0),
    (r"\babacaxis?\b", "ananás/ananases", 1.0),
    (r"\bmamão\b|\bmamões\b", "papaia(s)", 1.0),
    (r"\bchicletes?\b", "pastilha(s) elástica(s)", 1.0),
    (r"\baçougues?\b", "talho(s)", 1.0),
    (r"\blanchonetes?\b", "pastelaria(s) / snack-bar", 1.0),
    (r"\bmamãe\b", "mamã", 1.0),
    (r"\bpapai\b", "papá", 1.0),
    (r"\bvovô\b|\bvovó\b", "avô / avó", 1.0),
    (r"\bneném\b|\bnenéns\b", "bebé(s)", 1.0),
    (r"\bmaquiagem\b|\bmaquiagens\b", "maquilhagem", 1.0),
    (r"\bxampus?\b|\bshampoos?\b", "champô(s)", 0.9),
    (r"\bfio\s+dental\b", "fio dentário", 1.0),
    (r"\bdesodorantes?\b", "desodorizante(s)", 1.0),
    (r"\bresfriados?\b", "constipação / constipado(s)", 0.9),
    (r"\bmachuc(?:ar|ou|ei|ado|ada|am|ando)\b", "magoar / ferir", 0.9),
    # Transportes & cidade
    (r"\bcaminhão\b|\bcaminhões\b", "camião/camiões", 1.0),
    (r"\bcaminhonetes?\b", "carrinha(s)", 1.0),
    (r"\bpedágios?\b", "portagem/portagens", 1.0),
    (r"\brodovias?\b", "autoestrada(s) / estrada(s)", 1.0),
    (r"\bfaixas?\s+de\s+pedestres?\b", "passadeira(s)", 1.0),
    (r"\bpedestres?\b", "peão/peões", 1.0),
    (r"\bcarteira\s+de\s+motorista\b", "carta de condução", 1.0),
    (r"\b(?:de|no|pelo|o|um)\s+trem\b|\bestação\s+de\s+trem\b|\blinha\s+de\s+trem\b", "comboio", 1.0),
    # Tecnologia & trabalho
    (r"\busuários?\b", "utilizador(es)", 1.0),
    (r"\baplicativos?\b", "aplicação/aplicações", 1.0),
    (r"\bplanilhas?\b", "folha(s) de cálculo", 1.0),
    (r"\btreinamentos?\b", "formação/formações", 0.9),
    (r"\bplanejamentos?\b", "planeamento(s)", 1.0),
    (r"\bgerenciamentos?\b", "gestão", 1.0),
    (r"\bfaturamentos?\b", "faturação", 1.0),
    (r"\bcadastr(?:o|os|ar|a|e|ou|ei|ado|ada|ados|adas|amento)\b", "registo / registar", 1.0),
    (r"\bregistr(?:o|os|ar|a|e|ou|ei|ado|ada|ados|adas|ando)\b", "registo / registar", 1.0),
    (r"\b(?:o|no|do|um|seu|este|esse|sem)\s+controle\b|\bcontrole\s+(?:de|remoto|da|do)\b", "controlo / comando", 1.0),
    (r"\bcontatos?\b|\bcontatar\b", "contacto(s) / contactar", 1.0),
    (r"\bseção\b|\bseções\b", "secção / secções", 1.0),
    (
        r"\bde\s+fato(?!\s+de\b)(?:\s*,|\s+(?:é|foi|que|não|o|a|os|as|ele|ela|eles|isto|isso|há|existe))"
        r"|\bo\s+fato\s+de\s+(?:que|ser|ter|estar|haver|não|[a-záàâãéêíóôõúç]+(?:ar|er|ir|or))\b"
        r"|\bfatos\s+(?:reais|históricos|concretos|comprovados)\b",
        "de facto / facto",
        1.0,
    ),
    (r"\bacess(?:ar|e|a|ou|ei|ado|ada|ando|amos|am)\b", "aceder", 1.0),
    (r"\bdelet(?:ar|e|a|ou|ei|ado|ada|ando)\b", "apagar / eliminar", 1.0),
    (r"\b(?:des)?log(?:ar|ue|ou|ei|ado|ada)\b", "iniciar/terminar sessão", 1.0),
    (r"\bprintar\b", "tirar captura de ecrã", 1.0),
    (r"\bcustomiz(?:ar|e|a|ou|ado|ada|ação)\b", "personalizar / personalização", 0.9),
    (r"\bchec(?:ar|ou|ei|ando|agem)\b", "verificar / verificação", 0.9),
    (r"\bfones?\s+de\s+ouvido\b", "auscultadores", 1.0),
    (r"\bcaixas?\s+de\s+som\b", "coluna(s) de som", 1.0),
    (r"\bfrete\b", "portes de envio", 0.8),
    (r"\bnotas?\s+fiscais?\b|\bnota\s+fiscal\b", "fatura(s)", 1.0),
    (r"\bcupom\b|\bcupons\b", "cupão/cupões", 1.0),
    (r"\bconta\s+corrente\s+(?:bancária|no\s+banco|do\s+banco)\b|\b(?:abrir|minha|sua|tua)\s+conta\s+corrente\b", "conta à ordem", 0.9),
    (r"\bimposto\s+de\s+renda\b", "IRS", 1.0),
    (r"\bholerites?\b|\bcontracheques?\b", "recibo(s) de vencimento", 1.0),
    (r"\bdécimo\s+terceiro\b", "subsídio de Natal", 1.0),
    (r"\bvale-refeição\b|\bvale-alimentação\b", "subsídio de alimentação", 1.0),
    (r"\bcarteira\s+assinada\b", "contrato de trabalho", 1.0),
    (r"\baposentadorias?\b|\baposentar(?:-se)?\b", "reforma / reformar-se", 1.0),
    (r"\bhome\s+office\b", "teletrabalho", 0.8),
    # Educação, instituições & cultura BR
    (r"\bensino\s+médio\b", "ensino secundário", 1.0),
    (r"\bensino\s+fundamental\b", "ensino básico", 1.0),
    (r"\bvestibular(?:es)?\b", "exames de acesso ao ensino superior", 1.0),
    (r"\bgabaritos?\b", "critérios de correção / soluções", 0.9),
    (r"\bbolsistas?\b", "bolseiro(s)", 1.0),
    (r"\bprefeituras?\b|\bprefeit[oa]s?\b", "câmara municipal / presidente da câmara", 1.0),
    (r"\bpostos?\s+de\s+saúde\b", "centro(s) de saúde", 1.0),
    (r"\bpronto-socorro\b", "urgências", 1.0),
    (r"\bquadrinhos\b|\bgibis?\b", "banda desenhada", 1.0),
    (r"\b(?:ir|ir\s+para|sair\s+para|curtir|na|numa)\s+(?:a\s+)?balada\b", "discoteca(s) / saída à noite", 0.7),
    # Desporto
    (r"\besportes?\b|\besportiv[oa]s?\b", "desporto(s) / desportivo(s)", 1.0),
    (r"\bequipes?\b", "equipa(s)", 1.0),
    (r"\b(?:o|um|seu|nosso|este|esse|melhor)\s+time\b|\btimes\s+de\b", "equipa(s)", 1.0),
    (r"\bgol\b|\bgols\b", "golo(s)", 1.0),
    (r"\bgoleiros?\b", "guarda-redes", 1.0),
    (r"\bzagueiros?\b", "defesa(s) central(is)", 1.0),
    (r"\bartilheiros?\b", "melhor(es) marcador(es)", 1.0),
    (r"\btorcida\b|\btorcedor(?:es|a|as)?\b", "adepto(s)", 1.0),
    (r"\barquibancadas?\b", "bancada(s)", 1.0),
    (r"\bgramados?\b", "relvado(s)", 1.0),
    (r"\bescanteios?\b", "canto(s)", 1.0),
    (r"\bbasquete\b", "basquetebol", 1.0),
    (r"\bhandebol\b", "andebol", 1.0),
    (r"\bmalhar\b|\bmalhação\b", "treinar / ginásio", 0.9),
    # Coloquialismos & contrações típicas pt-BR
    (r"\btá\b", "está", 0.9),
    (r"\btô\b", "estou", 1.0),
    (r"\bpra\b|\bpro\b|\bpras\b|\bpros\b", "para / para o(s) / para a(s)", 0.9),
    (r"\bné\b", "não é", 0.9),
    (r"\bcê\b|\bvc\b", "tu / você", 1.0),
    (r"\bbacana\b|\bmaneiro\b", "fixe / porreiro", 1.0),
    (r"\bgalera\b", "malta / pessoal", 1.0),
    (r"\bvaleu\b", "obrigado", 0.9),
    (r"\b(?:muito|bem|super|que|é|foi|seria)\s+legal\b", "fixe / interessante", 0.9),
    (r"(?:^|,\s+)cara(?:\s*,|[!?])", "pá / meu", 0.9),
    (
        r"\b(?:na|da|a|pela)\s+tela\s+(?:do|da|de\s+(?:toque|bloqueio|início|inicial))\b"
        r"|\btela\s+(?:do\s+(?:celular|telemóvel|computador|pc|notebook|portátil|tablet|monitor|sistema)|sensível\s+ao\s+toque|inicial|de\s+bloqueio|de\s+login|cheia)\b"
        r"|\bcaptura\s+de\s+tela\b|\bcompartilhar\s+(?:a\s+)?tela\b",
        "ecrã(s)",
        0.7,
    ),
    (r"\bmouse\b", "rato", 0.9),
    # Expansão v1.2 — deslizes subtis identificados na auditoria cega (Opus 5.5 + P3B3)
    (r"\bvasos?\s+sanitários?\b", "sanita(s)", 1.0),
    (r"\bencanador(?:es)?\b", "canalizador(es)", 1.0),
    (r"\bencanamentos?\b", "canalização/canalizações", 1.0),
    (
        r"\bpias?\s+(?:da\s+cozinha|do\s+banheiro|da\s+casa\s+de\s+banho|do\s+lavatório)\b"
        r"|\b(?:encha|encher|desentupir|ralo\s+da|na|da|nas|das)\s+(?:as?\s+)?pias?(?!\s+(?:batisma(?:l|is)|de\s+água\s+benta))\b",
        "lava-loiça / lavatório",
        1.0,
    ),
    (r"\bfumaças?\b", "fumo(s)", 1.0),
    (r"\bvazamentos?\b", "fuga(s) / derrame(s)", 0.9),
    (r"\bágua\s+sanitária\b", "lixívia", 1.0),
    (r"\bchaves?\s+de\s+fenda\b", "chave(s) de fendas", 1.0),
    (r"\bmaiôs?\b", "fato(s) de banho", 1.0),
    (r"\bzíper(?:es)?\b", "fecho(s) éclair", 1.0),
    (
        r"\b(?:um|o|de|vestir|usar|comprar|levar)\s+ternos?\b"
        r"|\bternos?\s+(?:azuis?|cinzentos?|pretos?|escuros?|formais?|clássicos?|elegantes?|sociais?|sob\s+medida)\b",
        "fato(s)",
        0.95,
    ),
    (r"\bmeias?-calças?\b", "collants", 1.0),
    (r"\bcalcinhas?\b", "cuecas", 1.0),
    (r"\bsungas?\b", "calções de banho", 1.0),
    (r"\bcadarços?\b", "atacador(es)", 1.0),
    (r"\bjaquetas?\b", "casaco(s) / blusão", 0.95),
    (r"\borégano\b", "orégãos", 1.0),
    (r"\balho-poró\b", "alho-francês", 1.0),
    (r"\babobrinhas?\b", "courgette(s)", 1.0),
    (r"\bbrócolis\b", "brócolos", 1.0),
    (r"\bsanduíches?\b", "sandes", 0.95),
    (r"\bacostamentos?\b", "berma(s)", 1.0),
    (
        r"\bfre(?:ar|ia|iam|ou|ei|ando)\b"
        r"|\bfreios\b"
        r"|\b(?:o|um|no|do|puxar\s+o|pisar\s+no|pedal\s+do|sistema\s+de|pastilhas?\s+de|óleo\s+de)\s+freio\b"
        r"|\bfreio\s+de\s+(?:mão|disco|estacionamento|emergência)\b",
        "travar / travão / travões",
        1.0,
    ),
    (r"\bporta-malas\b", "bagageira", 1.0),
    (r"\bdecol(?:agem|agens|ar|ou|a|am|ando)\b", "descolagem / descolar", 1.0),
    (r"\baterriss(?:agem|agens|ar|ou|a|am|ando)\b", "aterragem / aterrar", 1.0),
    (r"\bconsert(?:ar|o|os|ou|ei|ado|ada|ando)\b", "arranjar / reparar", 0.9),
    (r"\bcomumente\b", "comummente", 1.0),
    (r"\bbagag(?:em|ens)\s+despachadas?\b", "bagagem de porão", 1.0),
    # Expansão v1.2.1 — fugas subtis auditadas nos datasets SFT/DPO v1.2
    (r"\bcreme\s+de\s+leite\b", "natas", 1.0),
    (r"\bcarne\s+moída\b", "carne picada", 1.0),
    (
        r"\bbaix(?:ar|e|ou|ei|ando)\s+(?:o|a|os|as|um|uma)\s+"
        r"(?:aplicativo|aplicação|app|arquivo|ficheiro|programa|software|documento|pdf)\b",
        "descarregar / transferir",
        0.95,
    ),
    (
        r"\b(?:email|e-mail|login|utilizador|usuário)\s+e\s+senha\b"
        r"|\bsenha\s+(?:única|forte|segura|de\s+acesso|da\s+conta|do\s+wi-?fi)\b"
        r"|\b(?:criar|definir|alterar|redefinir|digitar|colocar|inserir|esquecer)\s+(?:uma\s+|a\s+|sua\s+|tua\s+)?senhas?\b",
        "palavra-passe",
        0.95,
    ),
    (r"\bmateriais?\s+de\s+curativos?\b|\b(?:fazer|colocar|trocar)\s+um\s+curativo\b", "penso(s) rápido(s)", 0.95),
    (r"\bchut(?:ar|ou|ei|ando)\s+(?:à|para\s+a|na|a)\s+baliza\b|\bchute\s+a\s+gol\b", "rematar à baliza / remate", 0.9),
)

LEXICAL_RULES: tuple[RegexRule, ...] = tuple(
    RegexRule(
        rule_id=f"lex_{idx:03d}",
        category="vocabulario_br",
        pattern=re.compile(pat, re.IGNORECASE | re.UNICODE),
        weight=weight,
        suggestion_pt_pt=sug,
        description=f"Vocabulário típico de pt-BR (pt-PT: {sug}).",
    )
    for idx, (pat, sug, weight) in enumerate(_BR_LEXICAL_ITEMS, start=1)
)

# ---------------------------------------------------------------------------
# 4. PRONOMES E SINTAXE pt-BR
# ---------------------------------------------------------------------------
PRONOUN_SYNTAX_RULES: tuple[RegexRule, ...] = (
    RegexRule(
        rule_id="pron_proclise_inicio",
        category="pronomes_sintaxe_br",
        pattern=re.compile(
            r"(?:^|[.!?]\s+|\n\s*)(?:Me|Te|Nos|Lhe|Lhes)\s+"
            r"(?:diz|diga|disse|ajuda|ajude|fala|fale|conta|conte|mostra|mostre|mostrei|mostrou|"
            r"explica|explique|envia|envie|enviei|enviou|manda|mande|passa|passe|dá|dê|direi|"
            r"avisa|avise|informa|informe|ligo|liguei|desculpa|desculpe|perdoa|perdoe|"
            r"lembra|lembre|parece|importa|interessa|sinto|chamo|encontro|preocupo|"
            r"despeço|agradeço|permite|permita|deixa|deixe)\b",
            re.UNICODE,
        ),
        weight=1.0,
        suggestion_pt_pt="usar ênclise em início de frase (ex: 'Diga-me', 'Ajude-me')",
        description="Próclise de pronome clítico em início de frase (típica de pt-BR).",
    ),
    RegexRule(
        rule_id="pron_locucao_proclise_meio",
        category="pronomes_sintaxe_br",
        pattern=re.compile(
            r"\b(?:posso|pode|podemos|podem|quero|quer|queremos|querem|"
            r"vou|vai|vamos|vão|devo|deve|devemos|devem|"
            r"preciso|precisa|precisamos|precisam|consegue|consigo|gostaria\s+de)\s+"
            r"(?:me|te|nos|lhe|lhes)\s+[a-záàâãéêíóôõúç]{2,}(?:ar|er|ir|or)\b",
            re.IGNORECASE | re.UNICODE,
        ),
        weight=0.95,
        suggestion_pt_pt="colocar o clítico após o infinitivo (ex: 'posso ajudar-te', 'vou explicar-te')",
        description="Pronome clítico entre auxiliar e infinitivo (típico de pt-BR).",
    ),
    RegexRule(
        rule_id="pron_mistura_voce_te",
        category="pronomes_sintaxe_br",
        pattern=re.compile(
            r"\bvocê\b[^.!?\n]{0,70}\b(?:te|teu|tua|teus|tuas|contigo)\b"
            r"|\b(?:te|teu|tua|teus|tuas|contigo)\b[^.!?\n]{0,70}\bvocê\b",
            re.IGNORECASE | re.UNICODE,
        ),
        weight=1.0,
        suggestion_pt_pt="manter coerência de tratamento ('tu + te/teu' ou 'você/o senhor + lhe/seu')",
        description="Mistura de tratamento 'você' com pronomes de 2.ª pessoa ('te/teu/contigo').",
    ),
    RegexRule(
        rule_id="synt_ter_existencial",
        category="pronomes_sintaxe_br",
        pattern=re.compile(
            # Só no início de frase (com locativo opcional: "Lá tem muita gente") ou depois de
            # interjeição + vírgula ("Olha, tem muita gente"). Depois de uma vírgula qualquer,
            # "tem" é quase sempre posse com sujeito explícito em pt-PT ("O Porto, por exemplo,
            # tem muitos turistas"; "A associação, fundada em 1990, tem como objetivo ...").
            r"(?:(?:^|[.!?;:\n]\s*)(?:(?:aqui|aí|ali|lá|hoje|agora|ainda)\s+)?"
            r"|\b(?:olha|olhe|bom|pois|então|cara|gente)\s*,\s*)"
            r"(?:não\s+)?tem\s+"
            r"(?:muita|muito|muitos|muitas|vários|várias|alguém|ninguém|algo|nada|"
            r"algum|alguma|certeza|problema|dúvida|jeito|bastante|um\s+monte|"
            # "tem como" existencial = "é possível" (+ infinitivo/pronome), nunca "tem como objetivo".
            r"como\s+(?!(?:objetivo|objectivo|missão|finalidade|função|fim|base|alvo|tema|lema|"
            r"pilar|lugar|propósito|meta|prioridade|referência|principal|consequência|resultado|"
            r"princípio|ponto)\b)(?:[a-zà-ú]+(?:ar|er|ir|or)|você|vocês|a\s+gente|eu|me|te))\b",
            re.IGNORECASE | re.UNICODE,
        ),
        weight=0.85,
        suggestion_pt_pt="usar verbo 'haver' ou 'existir' (ex: 'Há muita gente', 'Não há problema')",
        description="Uso existencial impessoal do verbo 'ter' (típico de pt-BR).",
    ),
    RegexRule(
        rule_id="synt_ir_em_destino",
        category="pronomes_sintaxe_br",
        pattern=re.compile(
            r"\b(?:vou|vais|vai|vamos|vão|fui|foi|fomos|foram|ir)\s+(?:no|na|nos|nas)\s+"
            r"(?:cinema|shopping|supermercado|mercado|restaurante|médico|hospital|"
            r"banheiro|banco|parque|praia|escola|trabalho|escritório|aeroporto|"
            r"estádio|ginásio|academia|café|bar|festa|loja|farmácia)\b",
            re.IGNORECASE | re.UNICODE,
        ),
        weight=0.95,
        suggestion_pt_pt="usar preposição 'a' (ex: 'ir ao cinema', 'ir à praia')",
        description="Regência 'ir em' para destino (pt-PT usa 'ir a').",
    ),
    RegexRule(
        rule_id="synt_chegar_em",
        category="pronomes_sintaxe_br",
        pattern=re.compile(
            r"\b(?:chegar|chego|chega|chegamos|chegam|chegou|cheguei|chegaram)\s+"
            r"(?:em\s+casa|no\s+(?:trabalho|escritório|aeroporto|hotel|hospital|restaurante)|"
            r"na\s+(?:escola|estação|loja|praia|festa|cidade))\b",
            re.IGNORECASE | re.UNICODE,
        ),
        weight=0.95,
        suggestion_pt_pt="usar preposição 'a' (ex: 'chegar a casa', 'chegar ao aeroporto')",
        description="Regência 'chegar em' (pt-PT usa 'chegar a').",
    ),
    RegexRule(
        rule_id="synt_deixa_eu",
        category="pronomes_sintaxe_br",
        pattern=re.compile(
            r"\bdeix[ae]\s+eu\s+[a-záàâãéêíóôõúç]+(?:ar|er|ir|or)\b",
            re.IGNORECASE | re.UNICODE,
        ),
        weight=1.0,
        suggestion_pt_pt="usar 'deixa-me / deixe-me + infinitivo'",
        description="Construção 'deixa eu + infinitivo' (pt-PT: 'deixa-me').",
    ),
    RegexRule(
        rule_id="synt_pra_mim_infinitivo",
        category="pronomes_sintaxe_br",
        pattern=re.compile(
            r"\b(?:para|pra)\s+mim\s+[a-záàâãéêíóôõúç]{2,}(?:ar|er|ir|or)\b",
            re.IGNORECASE | re.UNICODE,
        ),
        weight=1.0,
        suggestion_pt_pt="usar 'para eu + infinitivo'",
        description="Construção 'para mim + infinitivo' (típica de registo oral pt-BR).",
    ),
    RegexRule(
        rule_id="pron_tu_terceira_pessoa",
        category="pronomes_sintaxe_br",
        pattern=re.compile(
            r"\btu\s+(?:fez|foi|viu|trouxe|disse|sabe|quer|vai|tem|estava|pode|consegue|precisa|acha|gosta|faz|fala|mora|trabalha)\b",
            re.IGNORECASE | re.UNICODE,
        ),
        weight=1.0,
        suggestion_pt_pt="usar conjugação de 2.ª pessoa com 'tu' (ex: 'tu fizeste', 'tu foste', 'tu viste')",
        description="Pronome 'tu' conjugado na 3.ª pessoa do singular (típico de pt-BR coloquial).",
    ),
    RegexRule(
        rule_id="pron_sujeito_objeto",
        category="pronomes_sintaxe_br",
        pattern=re.compile(
            r"\b(?:vi|viu|vimos|viram|encontrei|encontrou|conheci|conheceu|chamei|chamou|"
            r"ajudei|ajudou|levei|levou|devolveram|trouxeram)\s+(?:ele|ela|eles|elas)\b",
            re.IGNORECASE | re.UNICODE,
        ),
        weight=0.95,
        suggestion_pt_pt="usar pronome átono em ênclise (ex: 'viu-o', 'encontrei-a', 'devolveram-no')",
        description="Uso de pronome reto ('ele/ela') como complemento direto (típico de pt-BR).",
    ),
)

# ---------------------------------------------------------------------------
# 5. REGRAS HELD-OUT (SONDA ANTI-GOODHART — NUNCA USAR EM FILTROS DE TREINO/DPO)
# ---------------------------------------------------------------------------
_HELD_OUT_ITEMS: tuple[tuple[str, str, str, str, float], ...] = (
    ("ho_colageno", "vocabulario_br_heldout", r"\bcolágeno\b", "colagénio", 1.0),
    ("ho_acumulo", "vocabulario_br_heldout", r"\bacúmulos?\b", "acumulação/acumulações", 0.95),
    (
        "ho_apostila",
        "vocabulario_br_heldout",
        r"\bapostilas?(?!\s+de\s+haia\b)\b",
        "sebenta(s) / apontamentos",
        0.95,
    ),
    ("ho_jogo_velha", "vocabulario_br_heldout", r"\bjogo\s+da\s+velha\b", "jogo do galo", 1.0),
    ("ho_fita_crepe", "vocabulario_br_heldout", r"\bfita\s+crepe\b", "fita de pintor", 1.0),
    (
        "ho_modo_preparo",
        "vocabulario_br_heldout",
        r"\bmodo\s+de\s+preparo\b",
        "modo de preparação",
        1.0,
    ),
    ("ho_usina", "vocabulario_br_heldout", r"\businas?\b", "central/centrais", 0.95),
    (
        "ho_fiacao",
        "vocabulario_br_heldout",
        r"\bfiação\s+(?:elétrica|eléctrica|da\s+casa|antiga|danificada|interna)\b"
        r"|\b(?:a|na|da)\s+fiação(?!\s+(?:de\s+(?:algodão|lã|linho|seda)|têxtil))\b",
        "instalação elétrica / cablagem",
        0.9,
    ),
    ("ho_chassi", "vocabulario_br_heldout", r"\bchassi\b", "chassis", 0.95),
    ("ho_rachadura", "vocabulario_br_heldout", r"\brachaduras?\b", "fissura(s) / fenda(s)", 0.85),
    ("ho_governanca", "vocabulario_br_heldout", r"\bgovernança\b", "governação", 0.75),
    (
        "ho_prorrogacao_desporto",
        "vocabulario_br_heldout",
        r"\bprorrogação\s+(?:no\s+futebol|do\s+jogo|da\s+partida|de\s+30\s+minutos|antes\s+dos\s+penáltis|ou\s+penáltis)\b"
        r"|\b(?:ir|vai|foram|chegou|decidido)\s+(?:para\s+a|à|na)\s+prorrogação\b",
        "prolongamento",
        0.95,
    ),
    (
        "ho_calca_singular",
        "vocabulario_br_heldout",
        r"\b(?:uma|a|essa|esta|minha|sua|tua)\s+calça\b"
        r"|\bcalça\s+(?:jeans|social|de\s+ganga|de\s+fato|preta|azul|branca|comprida|larga|justa)\b",
        "calças (plural em pt-PT)",
        0.95,
    ),
    ("ho_minivan", "vocabulario_br_heldout", r"\bminivans?\b", "monovolume(s)", 0.85),
    (
        "ho_condicionador_capilar",
        "vocabulario_br_heldout",
        r"\bcondicionador(?:es)?\s+(?:de\s+cabelo|capilar(?:es)?)\b"
        r"|\b(?:champô|xampu|shampoo)\s+e\s+condicionador\b",
        "amaciador(es) de cabelo",
        0.95,
    ),
    (
        "ho_esmalte_unhas",
        "vocabulario_br_heldout",
        r"\besmalte\s+(?:de\s+unhas|para\s+unhas|vermelho|rosa|incolor)\b"
        r"|\b(?:passar|tirar|remover)\s+(?:o\s+)?esmalte\b",
        "verniz das unhas",
        0.95,
    ),
    (
        "ho_concordancia_genero",
        "concordancia_erro_heldout",
        r"\b(?:o|um|do|no|ao)\s+(?:decolagem|descolagem|patinagem|gravata|caramelização|camioneta)\b"
        r"|\bos\s+camionetas\b|\bo\s+coentros\b|\bo\s+sanduíche\b",
        "corrigir concordância de género/número",
        0.95,
    ),
)

HELD_OUT_RULES: tuple[RegexRule, ...] = tuple(
    RegexRule(
        rule_id=rid,
        category=cat,
        pattern=re.compile(pat, re.IGNORECASE | re.UNICODE),
        weight=weight,
        suggestion_pt_pt=sug,
        description=f"Regra held-out anti-Goodhart (pt-PT: {sug}).",
    )
    for rid, cat, pat, sug, weight in _HELD_OUT_ITEMS
)

CORE_RULES: tuple[RegexRule, ...] = (
    GERUND_RULES + ORTHOGRAPHY_RULES + LEXICAL_RULES + PRONOUN_SYNTAX_RULES
)

# Compatibilidade: `ALL_RULES` permanece igual às regras core (usadas nos filtros de treino/DPO)
ALL_RULES: tuple[RegexRule, ...] = CORE_RULES
FULL_EVAL_RULES: tuple[RegexRule, ...] = CORE_RULES + HELD_OUT_RULES
