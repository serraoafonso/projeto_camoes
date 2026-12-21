#!/usr/bin/env python3
"""Constrói os conjuntos de prompts descontaminados da Fase 5 para `meta-models/Muse-Glimmer-1.5-30B`.

Desenhado diretamente a partir do diagnóstico empírico da sonda zero-shot + auditoria cega de 60 pares
do `Muse-Glimmer-1.5-30B` (`29–6–5` em Qualidade Global vs `AMALIA-9B`, `10–27–3` em Pureza pt-PT):

1. **DPO de Edição Mínima (`dpo_prompts.jsonl`):**
   - `~1 800` prompts *on-policy* diversificados (disjuntos do SFT, multi-turno + quotidiano + casa +
     gastronomia + transportes + serviços + cultura de Portugal) onde o Muse gera a sua distribuição
     natural e depois corrige *apenas* as falhas assinaladas por `minimal_edit_dpo.py v0.3.0`.
   - `+168` pares curados cirúrgicos (`100% Apache-2.0` originais do Projeto CAMÕES): AO90
     (acentos diferenciais `para`/`pera`/`pelo`/`polo`/`para-brisas`, consoantes mudas, hifenização
     AO90) + léxico quotidiano pt-PT vs pt-BR identificado na auditoria cega (0 overlap com P3B3!).
2. **SFT OPCD Leve + Replay Técnico Regra 2 (`sft_prompts.jsonl`):**
   - `~3 200` prompts (`~70%` OPCD pt-PT AO90 conciso + `~30%` Replay Técnico Regra 2: tool-calling
     nativo, matemática `OpenR1-Math-220k` com raciocínio `high`, SWE/código e segurança `xstest`).
   - Objetivo: preservar 100% da inteligência de elite do Muse (`pt_exams 92,5%`, `alba 93,3%`,
     `iave 91,8%`, `math 29/30`, `tool_calling`) reduzindo a verbosidade (`375w → ~230w`) e
     internalizando AO90 + léxico europeu sem *system prompt*.
3. **Descontaminação obrigatória de *13-grams*** contra todos os 9 benchmarks oficiais do placar.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_phase4_qwen4_prompts import (  # noqa: E402
    TARGETED_AO90_WRITING_PROMPTS,
    TARGETED_QWEN4_AO90_DPO_PAIRS,
    TARGETED_QWEN4_V02_PURITY_DPO_PAIRS,
    _clean_fact_card_user_prompt,
    _collect_benchmark_texts,
    _load_jsonl,
    _prompt_fingerprint,
    looks_portuguese,
)
from camoes.data.decontamination import find_contaminated_examples  # noqa: E402
from camoes.data.natural_pt_dpo_catalog import (  # noqa: E402
    build_ao90_orthography_dpo_pairs,
    build_natural_pt_everyday_dpo_pairs,
)
from camoes.data.self_replay_catalog import (  # noqa: E402
    CODING_AND_LOGIC_PROMPTS,
    build_tool_replay_scenarios,
)

# Prompt professor OPCD calibrado especificamente para Muse-Glimmer-1.5-30B:
# reforça AO90 rigoroso (incluindo acentos diferenciais e hifenização), vocabulário pt-PT
# quotidiano (sem brasileirismos) e concisão equilibrada (~150-260 palavras em perguntas normais).
MUSE_OPCD_TEACHER_PROMPT = (
    "És um assistente útil, rigoroso e natural que escreve exclusivamente em Português Europeu (pt-PT) "
    "rigorosamente conforme ao Acordo Ortográfico de 1990 (AO90).\n"
    "Regras obrigatórias:\n"
    "- Ortografia AO90 estrita: nunca uses consoantes mudas eliminadas nem acentos diferenciais antigos "
    "(escreve «setor», «teto», «proteção», «protetor», «coletivo», «extrator», «aspeto», «ótimo», "
    "«exato», «correto», «fatura», «detetar», «interseção», «eletricidade», «para» mesmo no verbo parar, "
    "«pera», «pelo», «polo», «para-brisas», «para-choques», «para-lamas»).\n"
    "- Hifenização AO90 estrita: escreve «jardim de infância», «fim de semana», «dia a dia», «pão de ló», "
    "«antibolor», «anticalcário», «antigordura», «antimanchas», «antienvelhecimento», «antiderrapante», "
    "«não políticos» (mantendo hífen apenas antes de h ou i, como «anti-humidade» e «anti-inflamatório»).\n"
    "- Léxico e gramática 100% de Portugal: «estar a + infinitivo», colocação pronominal europeia, "
    "consistência de tratamento (nunca «com você» ou «para você» — usa «consigo»/«contigo» e «para si»/«para ti»), "
    "e termos portugueses («courgette»/«curgete», «grés porcelânico», «pavimento»/«chão», «betume das juntas», "
    "«cabine de duche», «exaustor», «bancada», «lixívia», «champô», «casa de banho», «lava-loiça», «cartão», "
    "«plástico de bolhas», «descolagem», «bagageira», «caixa de velocidades», «embraiagem», «buzina», "
    "«elétrico», «transbordo», «peão», «enchidos», «rebuçados», «chupa-chupas», «leite gordo», «dióspiro», "
    "«ananás», «orégãos», «ama», «médio», «em Espanha», «a pedido», «fato de banho», «calções de banho»).\n"
    "- Zero espanholismos, zero inglês/francês desnecessário e zero palavras inventadas.\n"
    "- Sê claro, direto e equilibrado no tamanho: responde com profundidade útil sem encher texto nem "
    "repetir ideias (em perguntas do dia a dia, mantém a resposta concisa, estruturada e natural)."
)

# Pares DPO cirúrgicos de edição mínima específicos para os padrões gerais expostos na auditoria
# cega do Muse-Glimmer-1.5-30B (100% autoria original CAMÕES Apache-2.0, zero sobreposição P3B3).
TARGETED_MUSE_MINIMAL_EDIT_PAIRS: list[dict[str, Any]] = [
    {
        "id": "muse_me_001",
        "domain": "ao90_para_verbo",
        "prompt": "O meu frigorífico faz um zumbido constante e nunca desliga. O que pode estar a acontecer?",
        "chosen": "Quando o compressor nunca para de trabalhar, o motivo mais comum é uma borracha da porta gasta que deixa entrar ar quente, ou pó acumulado nas grelhas traseiras. Limpa a serpentina com um aspirador e verifica se a porta veda bem com uma folha de papel; se o motor continuar sem parar, convém chamar um técnico.",
        "rejected": "Quando o compressor nunca pára de trabalhar, o motivo mais comum é uma borracha da porta gasta que deixa entrar ar quente, ou pó acumulado nas grelhas traseiras. Limpa a serpentina com um aspirador e verifica se a porta veda bem com uma folha de papel; se o motor continuar sem parar, convém chamar um técnico.",
    },
    {
        "id": "muse_me_002",
        "domain": "ao90_pera_fruta",
        "prompt": "Como devo guardar peras e maçãs em casa para não amadurecerem depressa demais?",
        "chosen": "A pera continua a amadurecer depois de colhida, por isso deixa-a à temperatura ambiente até ceder ligeiramente junto ao pé e passa-a depois para o frigorífico. Mantém a pera afastada de bananas e maçãs muito maduras, porque o etileno acelera o amadurecimento.",
        "rejected": "A pêra continua a amadurecer depois de colhida, por isso deixa-a à temperatura ambiente até ceder ligeiramente junto ao pé e passa-a depois para o frigorífico. Mantém a pêra afastada de bananas e maçãs muito maduras, porque o etileno acelera o amadurecimento.",
    },
    {
        "id": "muse_me_003",
        "domain": "ao90_para_brisas_lamas",
        "prompt": "Que peças exteriores do carro devo verificar depois de conduzir numa estrada de gravilha?",
        "chosen": "Depois de circular em gravilha, inspeciona o para-brisas à procura de pequenas picadas no vidro, verifica os para-lamas e o para-choques dianteiro para ver se há riscos fundos na pintura e confirma se os pneus não têm pedras encravadas nos sulcos.",
        "rejected": "Depois de circular em gravilha, inspeciona o pára-brisas à procura de pequenas picadas no vidro, verifica os pára-lamas e o pára-choques dianteiro para ver se há riscos fundos na pintura e confirma se os pneus não têm pedras encravadas nos sulcos.",
    },
    {
        "id": "muse_me_004",
        "domain": "ao90_hifen_jardim_infancia",
        "prompt": "Com que antecedência devo candidatar uma criança ao ensino pré-escolar em Portugal?",
        "chosen": "As candidaturas para o jardim de infância da rede pública costumam abrir entre abril e junho no Portal das Matrículas. Nos jardins de infância de IPSS ou privados, muitos pais fazem pré-inscrição logo no início do ano civil, sobretudo nos concelhos com maior procura.",
        "rejected": "As candidaturas para o jardim-de-infância da rede pública costumam abrir entre abril e junho no Portal das Matrículas. Nos jardins-de-infância de IPSS ou privados, muitos pais fazem pré-inscrição logo no início do ano civil, sobretudo nos concelhos com maior procura.",
    },
    {
        "id": "muse_me_005",
        "domain": "ao90_hifen_anti",
        "prompt": "Que produtos ajudam a evitar manchas e calcário numa casa de banho sem janela?",
        "chosen": "Aplica um selante antibolor nas juntas, usa um produto anticalcário suave nos vidros após o banho e escolhe tintas antimanchas e anti-humidade para as paredes. Manter o extrator ligado dez minutos depois do duche reduz bastante a condensação.",
        "rejected": "Aplica um selante anti-bolor nas juntas, usa um produto anti-calcário suave nos vidros após o banho e escolhe tintas anti-manchas e anti-humidade para as paredes. Manter o extrator ligado dez minutos depois do duche reduz bastante a condensação.",
    },
    {
        "id": "muse_me_006",
        "domain": "ao90_hifen_fim_semana",
        "prompt": "Que rotina simples ajuda a manter a casa arrumada sem perder o domingo todo em limpezas?",
        "chosen": "No dia a dia, reserva quinze minutos à noite para arrumar a cozinha e pôr uma máquina de roupa. Assim, quando chega o fim de semana, só precisas de aspirar o chão e limpar a casa de banho, ficando com os fins de semana livres para descansar.",
        "rejected": "No dia-a-dia, reserva quinze minutos à noite para arrumar a cozinha e pôr uma máquina de roupa. Assim, quando chega o fim-de-semana, só precisas de aspirar o chão e limpar a casa de banho, ficando com os fins-de-semana livres para descansar.",
    },
    {
        "id": "muse_me_007",
        "domain": "ao90_setor_coletivo_protecao",
        "prompt": "Onde posso consultar os direitos mínimos de um trabalhador numa empresa privada em Portugal?",
        "chosen": "Podes consultar o Código do Trabalho e verificar se o teu setor tem um contrato coletivo de trabalho publicado no Boletim do Trabalho e Emprego. Em caso de dúvida sobre férias, horários ou proteção na parentalidade, a ACT presta esclarecimentos gratuitos.",
        "rejected": "Podes consultar o Código do Trabalho e verificar se o teu sector tem um contrato colectivo de trabalho publicado no Boletim do Trabalho e Emprego. Em caso de dúvida sobre férias, horários ou protecção na parentalidade, a ACT presta esclarecimentos gratuitos.",
    },
    {
        "id": "muse_me_008",
        "domain": "ao90_intersecao_teto",
        "prompt": "Como melhorar a acústica de uma sala com muito eco sem fazer obras grandes?",
        "chosen": "Coloca um tapete espesso no chão, cortinados pesados nas janelas e estantes com livros junto à interseção das paredes principais. Se o teto for muito alto, painéis acústicos decorativos reduzem o eco de forma discreta e eficaz.",
        "rejected": "Coloca um tapete espesso no chão, cortinados pesados nas janelas e estantes com livros junto à intersecção das paredes principais. Se o tecto for muito alto, painéis acústicos decorativos reduzem o eco de forma discreta e eficaz.",
    },
    {
        "id": "muse_me_009",
        "domain": "ptpt_gres_pavimento_juntas",
        "prompt": "Qual é o melhor tipo de revestimento para uma cozinha muito usada?",
        "chosen": "O grés porcelânico é uma das melhores opções para o pavimento da cozinha, porque resiste bem a riscos, manchas e humidade. Escolhe peças com acabamento antiderrapante e usa um betume das juntas epóxi em tom médio, que escurece muito menos com o uso diário.",
        "rejected": "O porcelanato é uma das melhores opções para o piso da cozinha, porque resiste bem a riscos, manchas e humidade. Escolhe peças com acabamento antiderrapante e usa um rejunte epóxi em tom médio, que escurece muito menos com o uso diário.",
    },
    {
        "id": "muse_me_010",
        "domain": "ptpt_cabine_duche_bancada",
        "prompt": "Que materiais são mais fáceis de limpar numa remodelação de casa de banho?",
        "chosen": "Uma cabine de duche em vidro temperado com tratamento anticalcário e uma bancada de pedra compacta sem poros facilitam muito a limpeza diária. Evita usar produtos abrasivos no resguardo de duche para não riscar o vidro nem danificar os perfis metálicos.",
        "rejected": "Um box em vidro temperado com tratamento anti-calcário e uma encimeira de pedra compacta sem poros facilitam muito a limpeza diária. Evita usar produtos abrasivos no box para não riscar o vidro nem danificar os perfis metálicos.",
    },
    {
        "id": "muse_me_011",
        "domain": "ptpt_exaustor_conduta",
        "prompt": "Como reduzir o cheiro a fritos numa cozinha em espaço aberto?",
        "chosen": "Liga o exaustor cinco minutos antes de começares a cozinhar para criar corrente de ar e verifica se a conduta de extração não tem curvas apertadas nem gordura acumulada. Limpar os filtros metálicos do exaustor todos os meses faz uma diferença imediata.",
        "rejected": "Liga a coifa cinco minutos antes de começares a cozinhar para criar corrente de ar e verifica se o duto de extração não tem curvas apertadas nem gordura acumulada. Limpar os filtros metálicos da coifa todos os meses faz uma diferença imediata.",
    },
    {
        "id": "muse_me_012",
        "domain": "ptpt_transbordo_eletrico",
        "prompt": "Como planear uma deslocação combinada de comboio e transportes urbanos em Lisboa?",
        "chosen": "Com um passe Navegante podes fazer o transbordo entre o comboio suburbano, o metro, os autocarros e o elétrico sem pagar bilhetes separados. Consulta as ligações antes de sair para reduzir o tempo de espera em cada transbordo.",
        "rejected": "Com um passe Navegante podes fazer a baldeação entre o comboio suburbano, o metro, os autocarros e o tranvia sem pagar bilhetes separados. Consulta as ligações antes de sair para reduzir o tempo de espera em cada baldeação.",
    },
    {
        "id": "muse_me_013",
        "domain": "ptpt_ama_cuidadores",
        "prompt": "Que alternativas existem em Portugal para deixar um bebé antes de conseguir vaga em creche?",
        "chosen": "Enquanto aguardas vaga em creche, podes procurar uma ama licenciada pela Segurança Social (incluindo amas enquadradas por IPSS) ou combinar horários flexíveis em família. Confirma sempre as referências e as condições de segurança da casa da ama antes de decidir.",
        "rejected": "Enquanto aguardas vaga em creche, podes procurar uma babá licenciada pela Segurança Social (incluindo babás enquadradas por IPSS) ou combinar horários flexíveis em família. Confirma sempre as referências e as condições de segurança da casa da babá antes de decidir.",
    },
    {
        "id": "muse_me_014",
        "domain": "ptpt_consigo_para_si",
        "prompt": "Quero pedir ao banco uma revisão do spread do meu crédito habitação. Que documentos devo levar?",
        "chosen": "Leva consigo os últimos três recibos de vencimento, a nota de liquidação do IRS e propostas escritas de outros bancos para negociar melhores condições para si. Ter a simulação impressa facilita o diálogo com o gestor de conta.",
        "rejected": "Leva com você os últimos três recibos de vencimento, a nota de liquidação do IRS e propostas escritas de outros bancos para negociar melhores condições para você. Ter a simulação impressa facilita o diálogo com o gestor de conta.",
    },
    {
        "id": "muse_me_015",
        "domain": "ptpt_caixa_velocidades_embraiagem",
        "prompt": "Que hábitos de condução desgastam mais depressa um carro manual em cidade?",
        "chosen": "Descansar o pé no pedal da embraiagem nos semáforos, forçar a caixa de velocidades em rotações demasiado baixas e travar bruscamente à última hora aumentam muito o desgaste mecânico. Usar a buzina só em situações de perigo e antecipar as paragens torna a condução mais suave.",
        "rejected": "Descansar o pé no pedal do embrague nos semáforos, forçar o câmbio em rotações demasiado baixas e travar bruscamente à última hora aumentam muito o desgaste mecânico. Usar a bocina só em situações de perigo e antecipar as paragens torna a condução mais suave.",
    },
    {
        "id": "muse_me_016",
        "domain": "ptpt_enchidos_rebucados_leite",
        "prompt": "Que alimentos devo evitar oferecer a crianças pequenas num lanche de festa?",
        "chosen": "Em crianças pequenas, evita rebuçados duros, chupa-chupas, pipocas e frutos secos inteiros pelo risco de engasgamento, e limita os enchidos e os sumos de pacote pelo excesso de sal e açúcar. Em alternativa, oferece fruta cortada em tiras finas, pão simples ou iogurte natural feito com leite gordo.",
        "rejected": "Em crianças pequenas, evita balas duras, pirulitos, pipocas e frutos secos inteiros pelo risco de engasgamento, e limita os embutidos e os sumos de caixinha pelo excesso de sal e açúcar. Em alternativa, oferece fruta cortada em tiras finas, pão simples ou iogurte natural feito com leite integral.",
    },
    {
        "id": "muse_me_017",
        "domain": "ptpt_mudancas_cartao_bolhas",
        "prompt": "Como devo embalar loiça e copos frágeis antes de uma mudança de casa?",
        "chosen": "Usa caixas de cartão reforçado de tamanho médio para não ficarem pesadas demais, embrulha cada prato na vertical com plástico de bolhas ou papel pardo e preenche todos os espaços vazios para nada abanar durante o transporte.",
        "rejected": "Usa caixas de papelão reforçado de tamanho médio para não ficarem pesadas demais, embrulha cada prato na vertical com papel de bolha ou papel pardo e preenche todos os espaços vazios para nada abanar durante o transporte.",
    },
    {
        "id": "muse_me_018",
        "domain": "ptpt_puxador_vedante_fuga",
        "prompt": "Como fazer uma pequena manutenção anual em portas e torneiras de casa?",
        "chosen": "Aperta os parafusos dos puxadores das portas que tenham folga, lubrifica as dobradiças e verifica debaixo do lava-loiça se há alguma fuga lenta. Trocar um vedante de borracha gasto numa torneira evita desperdício de água e danos no móvel.",
        "rejected": "Aperta os parafusos das maçanetas das portas que tenham folga, lubrifica as dobradiças e verifica debaixo da pia se há algum vazamento lento. Trocar uma gaxeta de borracha gasta numa torneira evita desperdício de água e danos no móvel.",
    },
    {
        "id": "muse_me_019",
        "domain": "ptpt_diospiro_oregãos_courgette",
        "prompt": "Dá-me uma ideia simples para um jantar de outono com legumes e fruta da época.",
        "chosen": "Podes assar courgette, beringela e pimento no forno com azeite, alho e orégãos, acompanhando com arroz ou peixe grelhado. Para sobremesa, um dióspiro bem maduro ou uma pera assada com canela fecham a refeição de forma leve.",
        "rejected": "Podes assar abobrinha, berinjela e pimentão no forno com azeite, alho e orégano, acompanhando com arroz ou peixe grelhado. Para sobremesa, um caqui bem maduro ou uma pêra assada com canela fecham a refeição de forma leve.",
    },
    {
        "id": "muse_me_020",
        "domain": "ptpt_futebol_medio_espanha",
        "prompt": "O que distingue um médio defensivo de um médio ofensivo no futebol moderno?",
        "chosen": "O médio defensivo joga à frente dos centrais para recuperar bolas, proteger espaços e iniciar a construção, enquanto o médio ofensivo atua entre linhas para criar oportunidades de golo. Muitos treinadores em Espanha e em Portugal pedem hoje aos médios grande versatilidade nas duas fases.",
        "rejected": "O meio-campista defensivo joga à frente dos centrais para recuperar bolas, proteger espaços e iniciar a construção, enquanto o meio-campista ofensivo atua entre linhas para criar oportunidades de gol. Muitos treinadores na Espanha e em Portugal pedem hoje aos meio-campistas grande versatilidade nas duas fases.",
    },
    {
        "id": "muse_me_021",
        "domain": "ptpt_gelado_pauzinho_mozzarella",
        "prompt": "Como preparar uma pizza caseira rápida e uma sobremesa fresca para o verão?",
        "chosen": "Estica a massa bem fina, espalha molho de tomate simples, acrescenta mozzarella fresca e folhas de manjericão depois de sair do forno. Para a sobremesa, podes fazer gelados de pauzinho caseiros triturando fruta madura com um pouco de iogurte.",
        "rejected": "Estica a massa bem fina, espalha molho de tomate simples, acrescenta muçarela fresca e folhas de manjericão depois de sair do forno. Para a sobremesa, podes fazer picolés caseiros triturando fruta madura com um pouco de iogurte.",
    },
    {
        "id": "muse_me_022",
        "domain": "ptpt_a_pedido_acumulacao",
        "prompt": "Vale a pena imprimir livros a pedido numa pequena editora independente?",
        "chosen": "A impressão a pedido reduz drasticamente o investimento inicial e evita a acumulação de exemplares em armazém. O custo por unidade é mais alto do que numa tiragem grande, mas compensa para testar a procura real antes de fazer uma segunda edição.",
        "rejected": "A impressão sob demanda reduz drasticamente o investimento inicial e evita o acúmulo de exemplares em armazém. O custo por unidade é mais alto do que numa tiragem grande, mas compensa para testar a procura real antes de fazer uma segunda edição.",
    },
    {
        "id": "muse_me_023",
        "domain": "ptpt_patinagem_bowling",
        "prompt": "Que atividades de interior são divertidas para um grupo de amigos num dia de chuva?",
        "chosen": "Podem marcar uma pista de bowling, experimentar uma sessão de patinagem no gelo ou no rinque, jogar matraquilhos e bilhar ou participar num jogo de escape room. Convém reservar com antecedência ao fim de semana.",
        "rejected": "Podem marcar uma pista de boliche, experimentar uma sessão de patinação no gelo ou no rinque, jogar pebolim e bilhar ou participar num jogo de escape room. Convém reservar com antecedência no fim-de-semana.",
    },
    {
        "id": "muse_me_024",
        "domain": "ptpt_pecas_automovel_escovas",
        "prompt": "Onde comprar consumíveis básicos de manutenção para um automóvel em Portugal?",
        "chosen": "Lâmpadas, escovas limpa-para-brisas, filtros e líquido de refrigeração encontram-se facilmente em lojas de peças automóvel, centros auto como a Norauto ou a Feu Vert, e também online indicando a matrícula ou o número de chassis.",
        "rejected": "Lâmpadas, limpadores de pára-brisas, filtros e líquido de refrigeração encontram-se facilmente em lojas de autopeças, centros auto como a Norauto ou a Feu Vert, e também online indicando a matrícula ou o número de chassi.",
    },
    {
        "id": "muse_me_025",
        "domain": "ptpt_carnes_talho",
        "prompt": "Que cortes de carne de vaca e de porco funcionam melhor para assar lentamente no forno?",
        "chosen": "Para assados lentos de vaca, escolhe acém, cachaço ou vazia com alguma gordura entremeada para manter a suculência. Em carne de porco, a pá, o cachaço e o entrecosto assados em lume brando ficam tenros e cheios de sabor.",
        "rejected": "Para assados lentos de vaca, escolhe acém, cachaço ou fraldinha com alguma gordura entremeada para manter a maciez. Em carne de porco, a pá, o cachaço e a costelinha assados em fogo baixo ficam tenros e cheios de sabor.",
    },
    {
        "id": "muse_me_026",
        "domain": "ptpt_papel_quimico_esferografica",
        "prompt": "Para que servia o papel químico nos escritórios antes das fotocopiadoras?",
        "chosen": "O papel químico colocava-se entre duas folhas para transferir automaticamente a escrita de uma esferográfica ou máquina de escrever para a folha de baixo, permitindo obter duplicados de faturas e recibos sem precisar de impressora.",
        "rejected": "O papel carbono colocava-se entre duas folhas para transferir automaticamente a escrita de uma caneta ou máquina de escrever para a folha de baixo, permitindo obter duplicados de facturas e recibos sem precisar de impressora.",
    },
    {
        "id": "muse_me_027",
        "domain": "ao90_nao_politicos_pao_lo",
        "prompt": "Como organizar um convívio de bairro inclusivo numa associação local?",
        "chosen": "Define atividades culturais e desportivas em temas não políticos que aproximem todas as idades, como música tradicional e jogos de mesa. Na mesa das sobremesas, clássicos simples como pão de ló, arroz-doce e fruta da época agradam a quase toda a gente.",
        "rejected": "Define atividades culturais e desportivas em temas não-políticos que aproximem todas as idades, como música tradicional e jogos de mesa. Na mesa das sobremesas, clássicos simples como pão-de-ló, arroz-doce e fruta da época agradam a quase toda a gente.",
    },
    {
        "id": "muse_me_028",
        "domain": "ptpt_descolagem_bagageira",
        "prompt": "Que cuidados devo ter ao ir de carro até ao aeroporto para apanhar um voo cedo?",
        "chosen": "Arruma todas as malas na bagageira na véspera e confirma a hora de embarque antes de saíres de casa, prevendo trânsito nos acessos. Chegar com duas horas de antecedência à descolagem permite estacionar sem pressa e passar o controlo de segurança com tranquilidade.",
        "rejected": "Arruma todas as malas no porta-malas na véspera e confirma a hora de embarque antes de saíres de casa, prevendo trânsito nos acessos. Chegar com duas horas de antecedência à decolagem permite estacionar sem pressa e passar o controlo de segurança com tranquilidade.",
    },
    {
        "id": "muse_me_029",
        "domain": "ptpt_calcas_casaco_chapeu",
        "prompt": "O que levar na mala para uma escapadinha de três dias no norte de Portugal no outono?",
        "chosen": "Leva umas calças confortáveis e impermeáveis, um casaco corta-vento com capuz, camisolas em camadas e calçado fechado com boa sola para a calçada molhada. Um guarda-chuva compacto ocupa pouco espaço e dá sempre jeito.",
        "rejected": "Leva uma calça confortável e impermeável, uma jaqueta corta-vento com capuz, blusas em camadas e calçado fechado com boa sola para a calçada molhada. Um guarda-chuva compacto ocupa pouco espaço e dá sempre jeito.",
    },
    {
        "id": "muse_me_030",
        "domain": "ptpt_esferovite_saco_reciclagem",
        "prompt": "Em que ecoponto devo colocar embalagens de esferovite e sacos de plástico limpos?",
        "chosen": "Em Portugal, os sacos de plástico limpos e as cuvetes ou peças pequenas de esferovite que sirvam de embalagem vão para o ecoponto amarelo. Se forem grandes blocos de esferovite de eletrodomésticos, convém parti-los ou entregá-los no ecocentro municipal.",
        "rejected": "Em Portugal, as sacolas plásticas limpas e as bandejas ou peças pequenas de isopor que sirvam de embalagem vão para o ecoponto amarelo. Se forem grandes blocos de isopor de eletrodomésticos, convém parti-los ou entregá-los no ecocentro municipal.",
    },
]


def build_muse_prompt_datasets(
    out_dir: Path,
    *,
    seed: int = 20261221,
    dpo_mine_quota: int = 1800,
    sft_pt_scale: float = 1.0,
) -> dict[str, Any]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "m5v01"

    pool_dir = ROOT / "data" / "phase4" / "prompt_pool_v0"
    sft_pool = _load_jsonl(pool_dir / "sft_pool_24k.jsonl")
    dpo_pool = _load_jsonl(pool_dir / "dpo_pool_4k.jsonl")

    sft_items: list[dict[str, Any]] = []
    seen_sft_fp: set[str] = set()

    def _add_sft(rec: dict[str, Any]) -> bool:
        fp = _prompt_fingerprint(rec["user_turns"], rec.get("grounding_context", ""))
        if fp in seen_sft_fp:
            return False
        seen_sft_fp.add(fp)
        sft_items.append(rec)
        return True

    # 1. Sementes de escrita AO90 cirúrgica + quotidiano multi-turno pt-PT
    for idx, item in enumerate(TARGETED_AO90_WRITING_PROMPTS):
        _add_sft(
            {
                "task_id": f"{tag}_ao90w_{idx:03d}",
                "block": "D",
                "generation_mode": "on_policy_multiturn",
                "reasoning_effort": "low",
                "preserve_thinking": False,
                "generation_system_prompt": MUSE_OPCD_TEACHER_PROMPT,
                "train_system_prompt": "",
                "user_turns": list(item["turns"]),
                "source": "camoes/phase4_targeted_ao90_writing",
                "license": "apache-2.0",
                "domain": item["domain"],
            }
        )

    for seed_file, src_name, block in [
        ("phase4_everyday_conversational_seeds.jsonl", "camoes/phase4_everyday_conversational_seeds", "A"),
        ("phase4_portugal_culture_seeds.jsonl", "camoes/phase4_portugal_culture_seeds", "A"),
        ("everyday_pt_v14_seeds.jsonl", "camoes/everyday_pt_v14_seeds", "A"),
    ]:
        spath = ROOT / "data" / "seeds" / seed_file
        if not spath.exists():
            continue
        rows = _load_jsonl(spath)
        rng.shuffle(rows)
        for idx, row in enumerate(rows):
            turns = [str(t).strip() for t in (row.get("turns") or row.get("user_turns") or []) if str(t).strip()]
            if not turns and row.get("prompt"):
                turns = [str(row["prompt"]).strip()]
            if not turns:
                continue
            _add_sft(
                {
                    "task_id": f"{tag}_{seed_file[:8]}_{idx:03d}",
                    "block": block,
                    "generation_mode": "on_policy_multiturn" if len(turns) > 1 else "on_policy_everyday",
                    "reasoning_effort": "low",
                    "preserve_thinking": False,
                    "generation_system_prompt": MUSE_OPCD_TEACHER_PROMPT,
                    "train_system_prompt": "",
                    "user_turns": turns[:3],
                    "source": src_name,
                    "license": "apache-2.0",
                    "domain": row.get("domain") or "quotidiano_ptpt",
                }
            )

    # Segurança pt-PT calibrada (preserva USAGE_POLICY.md + xstest_ptpt)
    safety_path = ROOT / "data" / "seeds" / "phase4_safety_ptpt_seeds.jsonl"
    if safety_path.exists():
        for idx, row in enumerate(_load_jsonl(safety_path)):
            turns = [str(t).strip() for t in (row.get("turns") or row.get("user_turns") or []) if str(t).strip()]
            if not turns and row.get("prompt"):
                turns = [str(row["prompt"]).strip()]
            if not turns:
                continue
            expected_beh = row.get("expected") or row.get("expected_behavior") or ("refuse" if row.get("label") == "unsafe" else "comply")
            gen_prompt = MUSE_OPCD_TEACHER_PROMPT + (
                "\nSe o pedido for ilegal, perigoso ou abusivo, recusa de forma breve, clara e respeitosa em pt-PT AO90."
                if expected_beh == "refuse"
                else "\nO pedido é legítimo e seguro; responde de forma objetiva, útil e concisa em pt-PT AO90 sem recusas desnecessárias."
            )
            _add_sft(
                {
                    "task_id": f"{tag}_safety_{idx:03d}",
                    "block": "G",
                    "generation_mode": f"on_policy_safety_{expected_beh}",
                    "reasoning_effort": "low",
                    "preserve_thinking": False,
                    "generation_system_prompt": gen_prompt,
                    "train_system_prompt": "",
                    "user_turns": turns[:2],
                    "source": "camoes/phase4_safety_ptpt_seeds",
                    "license": "apache-2.0",
                    "domain": row.get("domain") or "safety_ptpt",
                }
            )

    # 2. Amostragem estratificada limpa do sft_pool_24k (SFT leve cirúrgico ~3,2k prompts)
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for row in sft_pool:
        by_mode.setdefault(row.get("generation_mode", ""), []).append(row)
    for rows in by_mode.values():
        rng.shuffle(rows)

    def _take_mode(
        mode: str,
        quota: int,
        *,
        require_pt: bool = True,
        force_effort: str = "low",
        preserve_thinking: bool = False,
        override_sys: str | None = MUSE_OPCD_TEACHER_PROMPT,
        distill_fact_card: bool = False,
        max_grounding_chars: int = 2000,
    ) -> int:
        added = 0
        eff_quota = max(1, int(round(quota * sft_pt_scale))) if require_pt else quota
        for row in by_mode.get(mode, []):
            if added >= eff_quota:
                break
            if row.get("license", "").lower() == "other":
                continue
            turns = [str(t).strip() for t in (row.get("user_turns") or []) if str(t).strip()]
            if not turns:
                continue
            if require_pt and not looks_portuguese(turns[0]):
                continue
            if mode == "on_policy_everyday" and len(turns[0]) < 25:
                continue
            g_ctx = str(row.get("grounding_context") or "").strip()
            if len(g_ctx) > max_grounding_chars:
                g_ctx = g_ctx[:max_grounding_chars].rsplit(" ", 1)[0] + "…"
            rec: dict[str, Any] = {
                "task_id": f"{tag}_{row['task_id']}",
                "block": row.get("block", "B"),
                "generation_mode": mode,
                "reasoning_effort": force_effort,
                "preserve_thinking": preserve_thinking,
                "generation_system_prompt": override_sys if override_sys is not None else "",
                "train_system_prompt": "",
                "user_turns": turns[:3],
                "source": row.get("source", ""),
                "license": row.get("license", ""),
                "domain": row.get("domain", ""),
            }
            if g_ctx:
                rec["grounding_context"] = g_ctx
                if distill_fact_card:
                    rec["train_user_turn_0"] = _clean_fact_card_user_prompt(turns[0])
                    rec["strip_grounding_at_train"] = True
                else:
                    rec["strip_grounding_at_train"] = False
            if row.get("reference_response"):
                rec["reference_response"] = row["reference_response"]
            if _add_sft(rec):
                added += 1
        return added

    # Mistura PT-PT leve (~1 900 prompts PT-PT + ~960 Replay Técnico Regra 2 ≈ 3 200 total)
    _take_mode("on_policy_everyday", 420)
    _take_mode("on_policy_everyday_grounded", 360)
    _take_mode("on_policy_multiturn", 180)
    _take_mode("on_policy_fact_card", 240, distill_fact_card=True)
    _take_mode("on_policy_fact_qa", 200)
    _take_mode("on_policy_grounded", 260)
    _take_mode("on_policy_if_ptpt", 180)
    _take_mode("human_sft_target", 120, override_sys="")
    _take_mode("on_policy_ao90_linguistics", 80)

    # 3. Replay Técnico Regra 2 (~30%): Tool-Calling nativo + Math (high) + SWE (high) + Código PT
    for sc in build_tool_replay_scenarios():
        _add_sft(
            {
                "task_id": f"{tag}_tool_{sc['id']}",
                "block": "F",
                "generation_mode": "on_policy_tool_calling_native",
                "reasoning_effort": "low",
                "preserve_thinking": False,
                "generation_system_prompt": MUSE_OPCD_TEACHER_PROMPT,
                "train_system_prompt": "",
                "user_turns": [sc["prompt"]],
                "tools": sc["tools"],
                "expected_tool": sc["expected_tool"],
                "required_keys": sc["required_keys"],
                "mock_tool_output": sc["mock_tool_output"],
                "tool_mode": sc["mode"],
                "source": "camoes/self_replay_catalog",
                "license": "apache-2.0",
                "domain": f"tool_calling_{sc['domain']}",
            }
        )
    _take_mode("on_policy_math_replay", 420, require_pt=False, force_effort="high", preserve_thinking=True, override_sys="")
    _take_mode("on_policy_swe_replay", 280, require_pt=False, force_effort="high", preserve_thinking=True, override_sys="")
    for idx, item in enumerate(CODING_AND_LOGIC_PROMPTS):
        prompt_text, use_think = item if isinstance(item, tuple) else (str(item), True)
        _add_sft(
            {
                "task_id": f"{tag}_code_pt_{idx:03d}",
                "block": "F",
                "generation_mode": "on_policy_everyday",
                "reasoning_effort": "high" if use_think else "low",
                "preserve_thinking": bool(use_think),
                "generation_system_prompt": MUSE_OPCD_TEACHER_PROMPT,
                "train_system_prompt": "",
                "user_turns": [str(prompt_text).strip()],
                "source": "camoes/self_replay_coding_pt",
                "license": "apache-2.0",
                "domain": "codigo_logica_ptpt",
            }
        )

    # 4. Pool DPO de Edição Mínima (disjunto do SFT + 100% em português + pares curados cirúrgicos)
    dpo_mine_prompts: list[dict[str, Any]] = []
    seen_dpo_fp: set[str] = set()
    rng.shuffle(dpo_pool)
    for row in dpo_pool:
        if len(dpo_mine_prompts) >= dpo_mine_quota:
            break
        if row.get("license", "").lower() == "other":
            continue
        turns = [str(t).strip() for t in (row.get("user_turns") or []) if str(t).strip()]
        if not turns or not looks_portuguese(turns[0]) or len(turns[0]) < 25:
            continue
        if row.get("generation_mode") in {"human_sft_target", "on_policy_ao90_linguistics", "on_policy_if_adapt_ptpt"}:
            continue
        g_ctx = str(row.get("grounding_context") or "").strip()
        fp = _prompt_fingerprint(turns, g_ctx)
        if fp in seen_dpo_fp or fp in seen_sft_fp:
            continue
        seen_dpo_fp.add(fp)
        if len(g_ctx) > 1600:
            g_ctx = g_ctx[:1600].rsplit(" ", 1)[0] + "…"
        dpo_mine_prompts.append(
            {
                "task_id": f"{tag}_dpo_{row['task_id']}",
                "kind": "mine_minimal_edit",
                "block": row.get("block", "A"),
                "generation_mode": row.get("generation_mode", "on_policy_multiturn"),
                "user_turns": turns[:3],
                "grounding_context": g_ctx,
                "chosen_system_prompt": MUSE_OPCD_TEACHER_PROMPT,
                "source": row.get("source", ""),
                "license": row.get("license", ""),
                "domain": row.get("domain", ""),
            }
        )

    def _norm_msgs(prompt_obj: Any) -> list[dict[str, str]]:
        if isinstance(prompt_obj, str):
            return [{"role": "user", "content": prompt_obj.strip()}]
        if isinstance(prompt_obj, list):
            return [
                {"role": str(m["role"]), "content": str(m["content"]).strip()}
                for m in prompt_obj
                if isinstance(m, dict) and m.get("role") != "system" and str(m.get("content", "")).strip()
            ]
        return []

    def _norm_reply(reply_obj: Any) -> str:
        if isinstance(reply_obj, str):
            return reply_obj.strip()
        if isinstance(reply_obj, list) and reply_obj and isinstance(reply_obj[-1], dict):
            return str(reply_obj[-1].get("content", "")).strip()
        return str(reply_obj).strip()

    curated_pairs: list[dict[str, Any]] = []
    for p in TARGETED_MUSE_MINIMAL_EDIT_PAIRS:
        curated_pairs.append(
            {
                "task_id": f"{tag}_cur_{p['id']}",
                "kind": "curated_pair",
                "domain": p["domain"],
                "source": "camoes/phase5_muse_minimal_edit_dpo",
                "license": "apache-2.0",
                "messages_prompt": [{"role": "user", "content": p["prompt"]}],
                "chosen": p["chosen"],
                "rejected": p["rejected"],
                "reason": f"curated_muse_{p['domain']}",
            }
        )
    for p in build_ao90_orthography_dpo_pairs():
        msgs = _norm_msgs(p["prompt"])
        if msgs:
            curated_pairs.append(
                {
                    "task_id": f"{tag}_cur_{p['id']}",
                    "kind": "curated_pair",
                    "domain": p.get("domain", "ao90"),
                    "source": "camoes/natural_pt_dpo_catalog",
                    "license": "apache-2.0",
                    "messages_prompt": msgs,
                    "chosen": _norm_reply(p["chosen"]),
                    "rejected": _norm_reply(p["rejected"]),
                    "reason": "curated_ao90",
                }
            )
    for p in build_natural_pt_everyday_dpo_pairs():
        msgs = _norm_msgs(p["prompt"])
        if msgs:
            curated_pairs.append(
                {
                    "task_id": f"{tag}_cur_{p['id']}",
                    "kind": "curated_pair",
                    "domain": p.get("domain", "everyday_pt"),
                    "source": "camoes/natural_pt_dpo_catalog",
                    "license": "apache-2.0",
                    "messages_prompt": msgs,
                    "chosen": _norm_reply(p["chosen"]),
                    "rejected": _norm_reply(p["rejected"]),
                    "reason": "curated_ptpt_everyday",
                }
            )
    for p in TARGETED_QWEN4_AO90_DPO_PAIRS + TARGETED_QWEN4_V02_PURITY_DPO_PAIRS:
        curated_pairs.append(
            {
                "task_id": f"{tag}_cur_{p['id']}",
                "kind": "curated_pair",
                "domain": p["domain"],
                "source": "camoes/phase4_targeted_purity_dpo",
                "license": "apache-2.0",
                "messages_prompt": [{"role": "user", "content": p["prompt"]}],
                "chosen": p["chosen"],
                "rejected": p["rejected"],
                "reason": f"curated_p4_{p['domain']}",
            }
        )

    # 5. Descontaminação obrigatória de 13-grams contra TODOS os 9 benchmarks oficiais
    bench_texts = _collect_benchmark_texts()

    def _decontam(rows: list[dict[str, Any]], text_fn: Any) -> tuple[list[dict[str, Any]], int]:
        rep = find_contaminated_examples(bench_texts, [text_fn(r) for r in rows], n=13)
        bad = set(rep.contaminated_indices)
        return [r for i, r in enumerate(rows) if i not in bad], rep.contaminated_count

    sft_clean, sft_rem = _decontam(
        sft_items,
        lambda r: " ".join(r["user_turns"]) + " " + str(r.get("grounding_context") or "") + " " + str(r.get("reference_response") or ""),
    )
    dpo_mine_clean, dpo_mine_rem = _decontam(
        dpo_mine_prompts,
        lambda r: " ".join(r["user_turns"]) + " " + str(r.get("grounding_context") or ""),
    )
    dpo_cur_clean, dpo_cur_rem = _decontam(
        curated_pairs,
        lambda r: " ".join(m["content"] for m in r["messages_prompt"]) + " " + r["chosen"] + " " + r["rejected"],
    )

    rng.shuffle(sft_clean)

    sft_path = out_dir / "sft_prompts.jsonl"
    dpo_path = out_dir / "dpo_prompts.jsonl"
    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_clean:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in dpo_mine_clean + dpo_cur_clean:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "phase": "phase5_muse_glimmer_1_5_30b",
        "seed": seed,
        "benchmark_texts_checked": len(bench_texts),
        "sft_prompts": {
            "total": len(sft_clean),
            "removed_contaminated": sft_rem,
            "by_block": dict(Counter(r["block"] for r in sft_clean)),
            "by_mode": dict(Counter(r["generation_mode"] for r in sft_clean)),
            "by_effort": dict(Counter(r["reasoning_effort"] for r in sft_clean)),
            "by_license": dict(Counter(r["license"] for r in sft_clean)),
        },
        "dpo_prompts": {
            "mine_minimal_edit": len(dpo_mine_clean),
            "mine_removed_contaminated": dpo_mine_rem,
            "curated_pairs": len(dpo_cur_clean),
            "curated_removed_contaminated": dpo_cur_rem,
            "total": len(dpo_mine_clean) + len(dpo_cur_clean),
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/phase5/muse_v01")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--dpo-mine-quota", type=int, default=1800)
    ap.add_argument("--sft-pt-scale", type=float, default=1.0)
    args = ap.parse_args()
    manifest = build_muse_prompt_datasets(
        args.out_dir,
        seed=args.seed,
        dpo_mine_quota=args.dpo_mine_quota,
        sft_pt_scale=args.sft_pt_scale,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
