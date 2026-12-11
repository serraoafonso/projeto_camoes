"""Catálogo original (Apache-2.0) de concisão seletiva em Português Europeu (pt-PT).

Desenhado para a iteração `CAMÕES-v1.2b-BF16` com dois objetivos complementares:
1. `build_concise_everyday_dialogues()`: diálogos quotidianos multi-turno (2–3 turnos)
   em pt-PT natural e fluente com respostas curtas e diretas (`~25–48` palavras, 0 bullets)
   para perguntas simples, equilibrando a distribuição de comprimentos do SFT sem regressão
   para respostas secas ou telegráficas.
2. `build_concise_selective_dpo_pairs()`: 36 pares DPO (`pillar="concise_selective"`) apenas
   para perguntas simples/diretas onde o utilizador não pede guia nem lista:
   - `chosen`: resposta natural, clara e direta em pt-PT (`2–4` frases, sem enchimento nem bullets);
   - `rejected`: resposta prolixa com introduções/conclusões de enchimento, subtítulos e listas
     desnecessárias, também em pt-PT limpo (isolando concisão seletiva de variante linguística).

Todo o conteúdo é autoria original do Projeto CAMÕES sob licença `apache-2.0`.
"""

from __future__ import annotations

from typing import Any

from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT

# ---------------------------------------------------------------------------
# 1. Diálogos quotidianos curtos e naturais em pt-PT (SFT v1.2b)
#    Cada turno do assistente: 2–4 frases naturais (~25–48 palavras), 0 bullets.
# ---------------------------------------------------------------------------
_CONCISE_DIALOGUE_SPECS: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...] = (
    (
        "c_01",
        "cozinha_frigorifico",
        (
            (
                "A que temperatura devo manter o frigorífico em casa?",
                "O ideal é manter o frigorífico entre 3 °C e 5 °C. Essa faixa conserva bem os alimentos frescos sem congelar legumes ou fruta. No congelador, convém apontar para cerca de -18 °C.",
            ),
            (
                "E onde devo guardar a carne crua para não contaminar o resto?",
                "Guarda a carne crua na prateleira mais baixa, dentro de um recipiente fechado ou de um prato fundo. Como é a zona mais fria do frigorífico, evitas que algum líquido pingue para outros alimentos.",
            ),
            (
                "Se houver um corte de luz curto, a comida estraga-se logo?",
                "Não, desde que mantenhas a porta fechada. Um frigorífico bem vedado aguenta a temperatura segura durante cerca de quatro horas sem eletricidade, por isso evita abri-lo até a corrente voltar.",
            ),
        ),
    ),
    (
        "c_02",
        "padaria_pao",
        (
            (
                "Qual é a melhor forma de congelar pão para ficar bom depois?",
                "Corta o pão em fatias antes de congelar e guarda-o num saco bem fechado, retirando o máximo de ar possível. Assim só descongelas a quantidade que precisas e podes pô-lo diretamente na torradeira.",
            ),
            (
                "E quanto tempo se aguenta no congelador sem perder sabor?",
                "Mantém boa textura e sabor durante cerca de dois a três meses. Passado esse tempo continua seguro para consumo, mas tende a ficar mais seco e a ganhar sabor a congelador.",
            ),
        ),
    ),
    (
        "c_03",
        "transportes_comboio",
        (
            (
                "Nos comboios da CP, posso mostrar o bilhete no telemóvel ou tenho de imprimir?",
                "Podes apresentar o bilhete diretamente no telemóvel, seja em PDF ou na aplicação da CP, desde que o código QR esteja bem legível. Leva também um documento de identificação caso o revisor peça para confirmar o nome.",
            ),
            (
                "E se perder o comboio Intercidades por uns minutos, o bilhete serve no seguinte?",
                "Em regra, precisas de revalidar ou trocar o bilhete antes da partida, mas vale sempre a pena ir à bilheteira ou falar com o apoio ao cliente na estação. Dependendo da tarifa, podem reemitir mediante pequena taxa ou diferença de preço.",
            ),
        ),
    ),
    (
        "c_04",
        "pequeno_almoco_cafe",
        (
            (
                "Como posso evitar que o café de cafeteira italiana fique amargo?",
                "Usa água já quente na base para a cafeteira não sobreaquecer e mantém o lume brando. Assim que o café começar a sair de forma contínua e clara, retira logo do fogão para não queimar a extração.",
            ),
            (
                "Devo lavar a cafeteira com detergente da loiça?",
                "É preferível lavá-la apenas com água quente e esfregar suavemente com a mão ou uma esponja macia. O detergente pode deixar resíduos nos poros do alumínio e alterar o sabor dos cafés seguintes.",
            ),
        ),
    ),
    (
        "c_05",
        "roupa_lavagem",
        (
            (
                "A que temperatura devo lavar roupa de cor para não desbotar?",
                "Lava a roupa de cor a 30 °C ou mesmo a frio, virada do avesso. Os detergentes atuais limpam bem a baixas temperaturas, preservam as cores e ainda reduzem o consumo de eletricidade.",
            ),
            (
                "E posso juntar toalhas novas com camisolas claras na primeira lavagem?",
                "Convém evitar na primeira ou segunda lavagem, porque as toalhas novas costumam largar bastante pelo e algum excesso de tinta. Lava-as separadamente primeiro para não manchar nem encher as camisolas de borboto.",
            ),
            (
                "O vinagre branco substitui mesmo o amaciador nas toalhas?",
                "Sim, meia chávena de vinagre branco no compartimento do amaciador ajuda a remover restos de detergente e deixa as toalhas mais macias e absorventes. O cheiro desaparece completamente assim que secam.",
            ),
        ),
    ),
    (
        "c_06",
        "multibanco_cartao",
        (
            (
                "O que acontece se me enganar três vezes no PIN no multibanco?",
                "À terceira tentativa errada, o cartão fica temporariamente bloqueado por segurança e, em alguns terminais, pode até ser retido pela máquina. Terás de contactar o teu banco para o desbloquear ou pedir um novo código.",
            ),
            (
                "Se a máquina retiver o cartão, consigo recuperá-lo no próprio dia?",
                "Se o multibanco pertencer a um balcão aberto do teu banco, por vezes conseguem devolver-to após confirmação de identidade. Caso contrário, por normas de segurança o cartão é destruído e o banco envia uma segunda via.",
            ),
        ),
    ),
    (
        "c_07",
        "casa_humidade",
        (
            (
                "Qual é o truque mais simples para reduzir a condensação nas janelas de manhã?",
                "Abre as janelas durante dez minutos logo pela manhã para renovar o ar húmido acumulado durante a noite. Limpar a água dos vidros com um pano seco também impede que a humidade passe para as borrachas e paredes.",
            ),
            (
                "Secar roupa dentro de casa piora muito a humidade?",
                "Piora bastante, porque cada máquina de roupa liberta litros de água para o ar da divisão. Se não tiveres estendal exterior, coloca o estendal numa divisão com janela entreaberta ou liga um desumidificador por perto.",
            ),
        ),
    ),
    (
        "c_08",
        "telemovel_bateria",
        (
            (
                "Faz mal deixar o telemóvel a carregar durante toda a noite?",
                "Nos telemóveis modernos não há perigo imediato, porque o sistema abranda ou interrompe a carga perto dos 100%. Ainda assim, ativar o carregamento otimizado nas definições ajuda a prolongar a vida útil da bateria.",
            ),
            (
                "E deixá-lo descarregar até aos 0% ajuda a calibrar a bateria?",
                "Não, nas baterias de iões de lítio isso faz mais mal do que bem. O mais saudável é manter a carga normalmente entre os 20% e os 80% sempre que for prático.",
            ),
        ),
    ),
    (
        "c_09",
        "cozinha_massa",
        (
            (
                "Devo pôr azeite na água da massa para ela não colar?",
                "Não é necessário e até atrapalha, porque o azeite cria uma película que impede o molho de aderir bem à massa. Basta usar bastante água a ferver, sal e mexer nos primeiros dois minutos de cozedura.",
            ),
            (
                "E devo passar a massa por água fria depois de a escorrer?",
                "Só se fores usá-la numa salada fria. Para pratos quentes, não a laves: o amido à superfície ajuda o molho a envolver melhor a massa, e até podes juntar uma colher da água da cozedura.",
            ),
        ),
    ),
    (
        "c_10",
        "carro_pneus",
        (
            (
                "Devo verificar a pressão dos pneus a frio ou depois de conduzir?",
                "Verifica sempre a frio, antes de fazeres muitos quilómetros. Com o carro em andamento o ar aquece e expande, o que dá uma leitura artificialmente mais alta e pode levar-te a deixar os pneus vazios demais.",
            ),
            (
                "Onde encontro a pressão certa para o meu carro?",
                "Normalmente está numa etiqueta colada no pilar da porta do condutor ou no interior da tampa do depósito de combustível. Também a encontras no manual do veículo, com valores separados para carga normal e carro cheio.",
            ),
            (
                "E o pneu suplente também precisa de verificação?",
                "Sim, convém verificar o pneu suplente a cada dois ou três meses, ou antes de uma viagem longa. Não há nada mais frustrante do que ter um furo na autoestrada e descobrir o suplente sem ar.",
            ),
        ),
    ),
    (
        "c_11",
        "escrita_ortografia",
        (
            (
                "Escreve-se «ao encontro de» ou «de encontro a» quando concordo com alguém?",
                "Quando concordas ou vais na mesma direção de uma ideia, usa-se «ao encontro de». A expressão «de encontro a» tem o sentido contrário, indicando choque, oposição ou desacordo.",
            ),
            (
                "E entre «há cerca de» e «acerca de», como distingo rápido?",
                "Usa «acerca de» quando significar «sobre» um assunto. Já «há cerca de» junta o verbo haver com «aproximadamente» e usa-se para tempo decorrido ou quantidades, como em «moro aqui há cerca de cinco anos».",
            ),
        ),
    ),
    (
        "c_12",
        "encomendas_devolucao",
        (
            (
                "Nas compras online em Portugal, quantos dias tenho para devolver um artigo?",
                "Tens 14 dias seguidos a contar da data em que recebes a encomenda para desistir da compra, sem precisar de apresentar justificação. O prazo aplica-se à maioria dos produtos, com exceções como bens personalizados ou perecíveis.",
            ),
            (
                "Quem paga os portes de envio na devolução?",
                "Por lei, o custo da devolução fica a cargo do comprador, a menos que a loja ofereça devoluções gratuitas ou que o artigo tenha chegado com defeito. Se o produto vier danificado, a loja tem de assumir todos os encargos.",
            ),
        ),
    ),
    (
        "c_13",
        "saude_sono",
        (
            (
                "Até que horas é sensato beber café sem estragar o sono?",
                "Para a maioria das pessoas, o ideal é parar cerca de seis a oito horas antes de dormir — ou seja, por volta das 14h ou 15h. A cafeína demora várias horas a ser eliminada e reduz a qualidade do sono profundo.",
            ),
            (
                "E o chá verde também tem cafeína?",
                "Tem sim, embora em quantidade menor do que um café expresso. Se fores sensível à cafeína à noite, opta antes por infusões sem teína, como camomila, tília ou cidreira.",
            ),
        ),
    ),
    (
        "c_14",
        "plantas_rega",
        (
            (
                "Como sei se uma planta de interior precisa mesmo de água?",
                "Enfia o dedo dois ou três centímetros na terra do vaso. Se sentires o substrato seco a essa profundidade, está na altura de regar; se ainda estiver húmido, espera mais uns dias para não apodrecer as raízes.",
            ),
            (
                "Devo deixar água acumulada no prato por baixo do vaso?",
                "Não convém. Depois de regares, espera cerca de quinze minutos e esvazia o excesso que ficar no prato, porque a água parada sufoca as raízes e atrai fungos.",
            ),
        ),
    ),
    (
        "c_15",
        "limpeza_cozinha",
        (
            (
                "Posso misturar lixívia com vinagre para desinfetar melhor a casa de banho?",
                "Nunca mistures lixívia com vinagre nem com produtos ácidos ou amoníaco. Essa reação liberta gás cloro, que é tóxico e irrita gravemente as vias respiratórias; usa sempre um produto de cada vez e enxagua bem entre aplicações.",
            ),
            (
                "E para tirar o cheiro a peixe das mãos depois de cozinhar?",
                "Esfrega as mãos com um pouco de sumo de limão ou passa-as por aço inoxidável sob água fria corrente, como a própria torneira ou uma colher. Depois lava normalmente com sabão e o odor sai facilmente.",
            ),
        ),
    ),
    (
        "c_16",
        "culinaria_legumes",
        (
            (
                "Quanto tempo devo cozer brócolos para não ficarem moles nem amarelos?",
                "Coze os brócolos em água a ferver com sal durante apenas três a cinco minutos, ou cerca de seis minutos a vapor. Assim ficam tenros mas ainda firmes e mantêm a cor verde viva e os nutrientes.",
            ),
            (
                "E com a courgette na frigideira, como evito que largue demasiada água?",
                "Corta-a em rodelas médias, aquece bem a frigideira com um fio de azeite e evita sobrepor demasiado os pedaços. Só juntes o sal perto do fim, porque salgar logo no início puxa a água toda para fora.",
            ),
        ),
    ),
    (
        "c_17",
        "viagem_aviao",
        (
            (
                "Qual é o limite de líquidos na bagagem de mão nos aeroportos europeus?",
                "A regra geral continua a ser embalagens individuais até 100 ml, todas dentro de um saco transparente resselável de um litro por passageiro. Alguns aeroportos já têm novos scanners mais flexíveis, mas convém cumprir os 100 ml para evitar surpresas no regresso.",
            ),
            (
                "Posso levar um carregador portátil na bagagem de porão?",
                "Não, os carregadores portáteis com bateria de lítio têm de ir sempre na bagagem de mão, nunca no porão. É uma regra de segurança aérea internacional para permitir intervenção rápida em caso de sobreaquecimento.",
            ),
            (
                "E uma garrafa vazia passa no controlo de segurança?",
                "Passa sem qualquer problema, desde que esteja completamente vazia ao atravessar o raio-X. Depois do controlo podes enchê-la nos bebedouros do terminal antes do embarque.",
            ),
        ),
    ),
    (
        "c_18",
        "financas_fatura",
        (
            (
                "Vale a pena pedir fatura com NIF no supermercado?",
                "Vale sim, porque entra na dedução de despesas gerais familiares no IRS, até ao limite anual de 250 euros por sujeito passivo. Além disso, ficas sempre com o registo organizado no portal e-Fatura.",
            ),
            (
                "E se o comerciante não emitir a fatura no portal logo no dia?",
                "É normal demorar alguns dias, porque as empresas têm até ao início do mês seguinte para comunicar as faturas à Autoridade Tributária. Guarda o talão em papel apenas até confirmares que já aparece corretamente no e-Fatura.",
            ),
        ),
    ),
    (
        "c_19",
        "informatica_wifi",
        (
            (
                "O Wi-Fi está lento numa ponta da casa; reiniciar o router ajuda mesmo?",
                "Por vezes ajuda a limpar bloqueios temporários e a escolher um canal de rádio menos congestionado. Se o problema for distância ou paredes grossas, porém, vais precisar de aproximar o router ou instalar um repetidor ou sistema mesh.",
            ),
            (
                "Qual é a diferença prática entre a rede 2,4 GHz e a de 5 GHz?",
                "A banda de 5 GHz é bastante mais rápida, mas tem menor alcance e atravessa pior as paredes. A de 2,4 GHz chega mais longe pela casa toda, embora atinja velocidades inferiores e sofra mais interferências.",
            ),
        ),
    ),
    (
        "c_20",
        "desporto_corrida",
        (
            (
                "Devo fazer alongamentos estáticos antes de sair para correr?",
                "Antes da corrida é melhor fazer um aquecimento dinâmico de cinco minutos, como marcha rápida, mobilidade articular e passadas suaves. Guarda os alongamentos estáticos para o final, quando os músculos já estão quentes.",
            ),
            (
                "Como sei que está na altura de trocar de sapatilhas de corrida?",
                "Em geral, as sapatilhas de corrida duram entre 500 e 800 quilómetros. Se notares a sola muito gasta num lado, menos amortecimento ou dores novas nos joelhos e tornozelos, é sinal claro de que precisam de substituição.",
            ),
        ),
    ),
    (
        "c_21",
        "cozinha_ovos",
        (
            (
                "Como posso testar se um ovo ainda está fresco sem o partir?",
                "Coloca-o suavemente num copo com água fria. Se ficar deitado no fundo, está fresco; se ficar inclinado ou em pé no fundo, ainda serve para cozer bem; se flutuar à superfície, deita-o fora.",
            ),
            (
                "Quanto tempo demora a cozer um ovo para ficar com a gema cremosa?",
                "Com a água já a ferver suavemente, deixa o ovo cerca de seis a sete minutos e passa-o logo por água fria para travar a cozedura. Para gema completamente firme, conta nove a dez minutos.",
            ),
        ),
    ),
    (
        "c_22",
        "autocarro_cidade",
        (
            (
                "Se o meu cartão Navegante perder o saldo, posso carregá-lo no multibanco?",
                "Podes carregar passes e zapping nas caixas multibanco, nas máquinas automáticas das estações de metro e comboio, ou até na aplicação oficial usando NFC no telemóvel. Guarda o talão caso precises de confirmar o carregamento.",
            ),
            (
                "O cartão Navegante ocasional tem validade?",
                "Sim, o cartão ocasional de papel tem validade de um ano a partir da primeira compra e pode ser recarregado durante esse período. Se viajas com frequência, compensa pedir o cartão personalizado.",
            ),
        ),
    ),
    (
        "c_23",
        "animais_caes",
        (
            (
                "Os cães podem comer uvas ou chocolate em pequenas quantidades?",
                "Não, ambos são tóxicos para os cães mesmo em doses reduzidas. O chocolate contém teobromina e as uvas ou passas podem causar insuficiência renal aguda, por isso se o cão ingerir algum deles contacta logo o veterinário.",
            ),
            (
                "E cenoura crua como guloseima, faz bem?",
                "Faz muito bem, desde que lavada e cortada num tamanho seguro para o porte do cão. Tem poucas calorias, ajuda na higiene dentária e a maioria dos cães adora a textura estaladiça.",
            ),
        ),
    ),
    (
        "c_24",
        "cozinha_gelado",
        (
            (
                "Como evito que o gelado fique cheio de cristais de gelo no congelador?",
                "Coloca uma folha de papel vegetal ou película aderente encostada diretamente à superfície do gelado antes de fechar a tampa. Guarda a embalagem na zona mais funda do congelador, nunca na porta, onde a temperatura oscila mais.",
            ),
            (
                "Posso voltar a congelar gelado que derreteu completamente?",
                "Não é recomendável, tanto pela segurança alimentar como pela textura. O gelado derretido pode desenvolver bactérias rapidamente à temperatura ambiente e, mesmo recongelado, fica duro e granulado.",
            ),
        ),
    ),
    (
        "c_25",
        "trabalho_email",
        (
            (
                "Num e-mail profissional em Portugal, devo abrir com «Caro» ou «Exmo. Senhor»?",
                "«Caro/a» seguido do nome próprio ou apelido é hoje o padrão mais natural e educado na maioria das empresas. Reserva «Exmo./a Senhor/a» apenas para comunicações muito formais, institucionais ou jurídicas.",
            ),
            (
                "E qual é o fecho mais adequado sem soar demasiado rígido?",
                "«Com os melhores cumprimentos» funciona em quase todos os contextos profissionais em Portugal. Se já tiveres alguma proximidade com o destinatário, um simples «Cumprimentos» ou «Obrigado desde já» fica perfeitamente natural.",
            ),
        ),
    ),
    (
        "c_26",
        "condominio_barulho",
        (
            (
                "A que horas começa o período de silêncio noturno nos prédios em Portugal?",
                "A lei do ruído em Portugal define o período noturno entre as 23h00 e as 07h00. Durante essas horas não é permitido ruído de vizinhança que perturbe o descanso, e as obras em casa só podem decorrer nos dias úteis entre as 08h00 e as 20h00.",
            ),
            (
                "Se houver obras ao sábado no prédio, posso reclamar?",
                "Podes sim, porque as obras de recuperação ou remodelação em habitações não são permitidas aos sábados, domingos e feriados, salvo situações urgentes de avaria grave. Tenta primeiro falar com o vizinho ou com o administrador do condomínio.",
            ),
        ),
    ),
    (
        "c_27",
        "praia_protetor",
        (
            (
                "O protetor solar do verão passado ainda serve este ano?",
                "Depende do prazo após abertura indicado no frasco (normalmente 6 ou 12 meses) e de como foi guardado. Se ficou ao sol na praia ou mudou de cheiro e consistência, é mais seguro comprar um novo.",
            ),
            (
                "E em dias nublados na praia, preciso de pôr protetor na mesma?",
                "Sim, grande parte da radiação ultravioleta atravessa as nuvens mesmo quando não sentes calor. Aplicar protetor em dias encobertos evita queimaduras inesperadas, sobretudo entre as 11h e as 16h.",
            ),
        ),
    ),
    (
        "c_28",
        "bricolage_parede",
        (
            (
                "Antes de furar uma parede para pendurar um quadro, o que devo verificar?",
                "Confirma se não há tomadas ou interruptores alinhados na vertical ou horizontal desse ponto, porque os cabos elétricos costumam seguir esses eixos. Se tiveres um detetor de metais e cabos, passa-o primeiro na zona.",
            ),
            (
                "Que tipo de bucha devo usar numa parede de pladur?",
                "Em pladur não uses buchas simples de plástico para cargas médias ou pesadas. Opta por buchas próprias para gesso cartonado, como as de borboleta ou metálicas expansivas, que distribuem o peso por trás da placa.",
            ),
        ),
    ),
    (
        "c_29",
        "cozinha_lanche",
        (
            (
                "Como faço uma sandes para levar para o trabalho sem ficar empapada ao almoço?",
                "Espalha uma camada fina de manteiga ou queijo creme no pão antes de pôr ingredientes húmidos como tomate ou alface. Também ajuda embalar o tomate à parte e juntá-lo apenas na hora de comer.",
            ),
            (
                "E se levar sumo natural de laranja, perde muitas vitaminas até à tarde?",
                "Perde apenas uma pequena fração de vitamina C, mas continua nutritivo se o guardares num frasco escuro bem fechado e no frio. Ainda assim, comer a peça de fruta inteira conserva a fibra e sacia mais.",
            ),
        ),
    ),
    (
        "c_30",
        "tecnologia_backup",
        (
            (
                "Qual é a forma mais simples de não perder as fotografias do telemóvel?",
                "Ativa a cópia de segurança automática na nuvem que já vem integrada no telemóvel e faz, de vez em quando, uma cópia adicional para um disco externo em casa. Ter duas cópias em locais distintos protege-te contra roubo ou avaria.",
            ),
            (
                "Se apagar uma foto no telemóvel, ela desaparece logo da nuvem?",
                "Na maioria dos serviços com sincronização ativa, apagar no telemóvel também envia a foto para a reciclagem da nuvem, onde costuma ficar durante 30 dias. Se quiseres libertar espaço local sem perder a cópia online, usa a opção própria de libertar espaço na aplicação.",
            ),
        ),
    ),
    (
        "c_31",
        "estrada_avaria",
        (
            (
                "Se o carro avariar na autoestrada, qual é a primeira coisa a fazer?",
                "Liga os quatro piscas, encosta o máximo possível à berma direita e veste o colete refletor antes de saíres do carro. Depois coloca o triângulo de pré-sinalização pelo menos a 30 metros e aguarda sempre atrás das guardas de segurança.",
            ),
            (
                "Posso ficar dentro do carro enquanto espero pelo reboque?",
                "Não é seguro, sobretudo numa autoestrada onde o trânsito circula a alta velocidade. Sai sempre pelo lado contrário ao da faixa de rodagem e espera num local elevado ou protegido atrás da barreira.",
            ),
        ),
    ),
    (
        "c_32",
        "cozinha_azeite",
        (
            (
                "O azeite virgem extra perde qualidade se ficar junto ao fogão?",
                "Perde bastante, porque o calor e a luz aceleram a oxidação e tiram-lhe aroma e antioxidantes. Guarda-o num armário fresco e escuro, numa garrafa de vidro escuro bem rolhada.",
            ),
            (
                "E posso usar azeite para fritar em vez de óleo vegetal?",
                "Podes perfeitamente, porque o azeite resiste bem a temperaturas normais de fritura doméstica (até cerca de 180 °C) e é mais estável do que vários óleos de sementes. Só evita deixá-lo fumegar na frigideira.",
            ),
        ),
    ),
    (
        "c_33",
        "saude_constipacao",
        (
            (
                "Os antibióticos ajudam a curar mais depressa uma constipação forte?",
                "Não, porque as constipações e a gripe são causadas por vírus e os antibióticos só atuam contra bactérias. Tomá-los sem prescrição médica não acelera a recuperação e aumenta a resistência bacteriana.",
            ),
            (
                "Então o que alivia mais os sintomas nos primeiros dias?",
                "Descanso, boa hidratação com água ou chás mornos e lavagens nasais com soro fisiológico fazem bastante diferença. Para febre ou dores no corpo, podes pedir aconselhamento na farmácia sobre um analgésico adequado.",
            ),
        ),
    ),
    (
        "c_34",
        "reciclagem_casa",
        (
            (
                "Os pacotes de leite vão para o ecoponto azul ou para o amarelo?",
                "Vão para o ecoponto amarelo, apesar de parecerem cartão. Como têm camadas internas de plástico e alumínio para conservar o líquido, são reciclados juntamente com as embalagens de plástico e metal.",
            ),
            (
                "E preciso de lavar os frascos e pacotes antes de os pôr no ecoponto?",
                "Não precisas de os lavar com água e sabão — basta escorrê-los bem e espalmá-los para ocupar menos espaço. Retirar os restos sólidos de comida é suficiente para não contaminar os outros materiais.",
            ),
        ),
    ),
    (
        "c_35",
        "energia_casa",
        (
            (
                "Desligar o televisor apenas no comando gasta eletricidade na mesma?",
                "Gasta um pouco em modo de espera, embora nos modelos recentes esse consumo seja baixo, muitas vezes abaixo de 1 watt. Onde se poupa mais é em boxes de televisão, consolas e carregadores antigos ligados a extensões com interruptor.",
            ),
            (
                "A tarifa bi-horária compensa para toda a gente?",
                "Só compensa se conseguires concentrar uma boa parte do consumo pesado — como máquinas de lavar ou termoacumulador — nas horas de vazio, à noite ou ao fim de semana. Se gastares sobretudo durante o dia nos dias úteis, a tarifa simples costuma sair mais barata.",
            ),
        ),
    ),
    (
        "c_36",
        "cozinha_cha",
        (
            (
                "A água do chá verde deve ferver mesmo antes de juntar as folhas?",
                "Não, a água a ferver queima as folhas do chá verde e deixa a infusão amarga. O ideal é aquecer a água até cerca de 75 °C a 80 °C — ou deixá-la arrefecer dois minutos depois de ferver — e deixar em infusão apenas dois a três minutos.",
            ),
            (
                "E para o chá preto a temperatura é diferente?",
                "Sim, o chá preto suporta bem água mais quente, entre 90 °C e 95 °C, durante três a quatro minutos. Se o deixares muito mais tempo na chávena, os taninos libertam-se em excesso e tornam o sabor adstringente.",
            ),
        ),
    ),
)


def build_concise_everyday_dialogues() -> list[dict[str, Any]]:
    """Devolve 36 diálogos quotidianos curtos e naturais em pt-PT (`apache-2.0`)."""
    rows: list[dict[str, Any]] = []
    for cid, domain, turns in _CONCISE_DIALOGUE_SPECS:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT}
        ]
        for user_txt, asst_txt in turns:
            messages.append({"role": "user", "content": user_txt})
            messages.append({"role": "assistant", "content": asst_txt})
        rows.append(
            {
                "id": f"concise_sft_{cid}",
                "messages": messages,
                "source": f"camoes_concise_pt:{domain}",
                "license": "apache-2.0",
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 2. Pares DPO de concisão seletiva (`pillar="concise_selective"`)
#    Apenas perguntas simples/diretas (sem pedido de lista/guia):
#    - chosen: 2–4 frases naturais e diretas em pt-PT (0 bullets, 0 enchimento)
#    - rejected: resposta prolixa em pt-PT com subtítulos, bullets e enchimento
# ---------------------------------------------------------------------------
def _make_bloated_pt(intro: str, heading1: str, bullets1: tuple[str, ...], heading2: str, body2: str, outro: str) -> str:
    b_lines = "\n".join(f"- **{k}:** {v}" for k, v in (b.split("::", 1) for b in bullets1))
    return f"{intro}\n\n### {heading1}\n{b_lines}\n\n### {heading2}\n{body2}\n\n{outro}"


_CONCISE_DPO_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "cs_01",
        "cozinha",
        "Quanto tempo posso guardar sopa caseira no frigorífico?",
        "A sopa caseira conserva-se bem no frigorífico durante três a quatro dias, desde que a guardes num recipiente bem fechado depois de arrefecer. Se quiseres mantê-la mais tempo, congela-a em doses individuais até três meses.",
        _make_bloated_pt(
            "Excelente pergunta! A conservação de alimentos preparados em casa é um aspeto fundamental para garantir a segurança alimentar e evitar o desperdício doméstico.",
            "Fatores Essenciais de Conservação",
            (
                "Prazo recomendado no frio::Em condições ideais, uma sopa caseira aguenta entre três e quatro dias no frigorífico, mantendo as suas propriedades nutritivas e organoléticas.",
                "Temperatura de armazenamento::Certifica-te de que o equipamento está devidamente regulado abaixo dos 5 °C para travar o crescimento de microrganismos indesejados.",
                "Tipo de recipiente::Prefere caixas de vidro ou plástico alimentar com tampa hermética, evitando deixar a panela aberta nas prateleiras.",
            ),
            "Alternativa de Longa Duração",
            "Caso tenhas cozinhado uma grande quantidade, o congelamento em porções individuais permite preservar a sopa até cerca de três meses com qualidade satisfatória.",
            "Em resumo, respeitando estas boas práticas de higiene e refrigeração, poderás desfrutar da tua sopa caseira com toda a tranquilidade e sabor.",
        ),
    ),
    (
        "cs_02",
        "financas",
        "Qual é a diferença principal entre um cartão de débito e um cartão de crédito?",
        "No cartão de débito, o dinheiro sai imediatamente da tua conta à ordem quando pagas. No cartão de crédito, o banco adianta o pagamento e só cobras a fatura no fim do mês — sem juros se pagares a 100%, ou com juros se fracionares.",
        _make_bloated_pt(
            "Sem dúvida, compreender bem os diferentes meios de pagamento disponíveis é indispensável para uma gestão financeira pessoal equilibrada e consciente.",
            "Principais Características de Cada Modalidade",
            (
                "Cartão de débito::Está diretamente associado à tua conta à ordem, o que significa que cada compra ou levantamento é debitado de imediato do saldo disponível.",
                "Cartão de crédito::Funciona como um empréstimo de curto prazo concedido pela instituição bancária, acumulando as despesas num extrato mensal.",
                "Juros e reembolso::Se optares pelo pagamento integral do extrato na data de vencimento não pagas juros; caso escolhas o pagamento parcial, incidem taxas de juro sobre o montante em dívida.",
            ),
            "Escolha Adequada ao Perfil",
            "Enquanto o débito favorece um controlo direto do orçamento diário, o crédito pode ser útil em reservas de viagens ou compras que exijam caução.",
            "Em conclusão, conhecer estas distinções permite-te utilizar cada cartão de forma mais estratégica e responsável no teu dia a dia.",
        ),
    ),
    (
        "cs_03",
        "gramatica",
        "Qual é a diferença entre «mau» e «mal»?",
        "«Mau» é um adjetivo e é o contrário de «bom» (ex.: um mau resultado). «Mal» é sobretudo advérbio ou substantivo e é o contrário de «bem» (ex.: dormi mal, o mal está feito).",
        _make_bloated_pt(
            "Essa é uma dúvida muito frequente na língua portuguesa, mas existe uma regra bastante simples que permite esclarecê-la de forma definitiva.",
            "Distinção Gramatical Fundamental",
            (
                "Uso de «mau»::Trata-se de um adjetivo qualificativo que acompanha nomes e tem como antónimo direto a palavra «bom» (por exemplo, «um mau filme»).",
                "Uso de «mal»::Funciona habitualmente como advérbio de modo, substantivo ou conjunção temporal, opondo-se à palavra «bem» (por exemplo, «o plano correu mal»).",
                "Truque prático de substituição::Sempre que hesitares, tenta trocar a palavra por «bom» ou «bem» na frase para confirmar imediatamente qual é a forma correta.",
            ),
            "Importância na Escrita Diária",
            "Dominar este contraste evita lapsos ortográficos comuns tanto em mensagens informais como em documentos profissionais ou académicos.",
            "Em suma, associando «mau» a «bom» e «mal» a «bem», conseguirás acertar sempre sem qualquer dificuldade.",
        ),
    ),
    (
        "cs_04",
        "cozinha",
        "Para que serve pôr sal na água quando cozo massa?",
        "Serve essencialmente para temperar a massa por dentro enquanto ela absorve água. O sal também sobe ligeiramente o ponto de ebulição, mas o efeito no tempo de cozedura é mínimo — o que importa mesmo é o sabor.",
        _make_bloated_pt(
            "Ótima questão culinária! Embora muitas pessoas coloquem sal na água quase por hábito, existem razões concretas por trás desse gesto clássico da cozinha.",
            "Principais Funções do Sal na Cozedura",
            (
                "Tempero uniforme::Durante a cozedura, a massa absorve parte da água e, com ela, o sal dissolvido, garantindo sabor equilibrado em cada garfada.",
                "Mito da fervura rápida::Apesar da crença popular, a quantidade habitual de sal altera de forma residual o ponto de ebulição e não faz a água ferver mais depressa.",
                "Momento ideal::Convém juntar o sal apenas quando a água já está a ferver, para se dissolver depressa e evitar marcas no fundo de panelas de inox.",
            ),
            "Impacto no Prato Final",
            "Sem sal na água, mesmo um bom molho tem dificuldade em compensar uma massa insípida no interior.",
            "Em conclusão, salgar adequadamente a água da cozedura é um detalhe simples que eleva imediatamente o resultado final do prato.",
        ),
    ),
    (
        "cs_05",
        "viagem",
        "Os cidadãos portugueses precisam de passaporte para viajar para Espanha ou França?",
        "Não, para viajar dentro do Espaço Schengen basta o Cartão de Cidadão português válido. Só precisas de passaporte para destinos fora da União Europeia e de alguns países europeus específicos como o Reino Unido.",
        _make_bloated_pt(
            "Antes de qualquer deslocação internacional, verificar a documentação exigida é um passo indispensável para evitar contratempos no embarque.",
            "Documentação Válida no Espaço Schengen",
            (
                "Cartão de Cidadão::Para cidadãos nacionais que viajem para Espanha, França ou outros Estados-membros da União Europeia, o Cartão de Cidadão em vigor é inteiramente suficiente.",
                "Validade do documento::Confirma sempre a data de expiração antes da viagem, porque algumas companhias aéreas recusam embarque com documentos caducados.",
                "Destinos fora do espaço europeu::Caso o destino seja o Reino Unido ou um país fora da Europa, o passaporte passa a ser obrigatório e pode exigir autorização eletrónica.",
            ),
            "Recomendações Adicionais de Viagem",
            "É igualmente boa prática levar o Cartão Europeu de Seguro de Doença para aceder a cuidados médicos públicos durante estadias temporárias.",
            "Em resumo, para Espanha e França o teu Cartão de Cidadão válido resolve tudo sem necessidade de passaporte.",
        ),
    ),
    (
        "cs_06",
        "casa",
        "Com que frequência devo limpar o filtro da máquina de lavar roupa?",
        "Limpa o filtro da máquina de lavar roupa a cada dois ou três meses, ou logo que notes a máquina a escoar água mais devagar. Basta pôr uma toalha no chão, abrir a tampa inferior, retirar cotão e moedas e enxaguar bem.",
        _make_bloated_pt(
            "A manutenção preventiva dos eletrodomésticos é essencial para prolongar a sua durabilidade e evitar avarias dispendiosas a médio prazo.",
            "Periodicidade e Sinais de Alerta",
            (
                "Intervalo recomendado::Numa utilização doméstica normal, recomenda-se limpar o filtro de dois em dois ou de três em três meses.",
                "Indícios de entupimento::Drenagem lenta, odores desagradáveis ou ruídos anómalos durante a centrifugação sugerem acumulação de resíduos no filtro.",
                "Cuidados práticos::Antes de desapertar a tampa inferior, coloca uma toalha absorvente e um recipiente baixo para recolher a água residual.",
            ),
            "Benefícios da Limpeza Regular",
            "Remover fios, botões, cabelos e moedas protege a bomba de esgoto e mantém a eficiência energética de cada ciclo de lavagem.",
            "Em suma, dedicar cinco minutos trimestralmente a esta tarefa simples ajuda a manter a máquina a funcionar em perfeitas condições.",
        ),
    ),
    (
        "cs_07",
        "saude",
        "Quantos litros de água devo beber por dia em média?",
        "Como referência geral, cerca de 1,5 a 2 litros por dia chegam para a maioria dos adultos, ajustando para cima em dias quentes ou quando fazes exercício. Um bom indicador prático é a sede e manter a urina clara.",
        _make_bloated_pt(
            "Manter uma hidratação adequada ao longo do dia é um dos pilares fundamentais para o bom funcionamento do organismo e do bem-estar geral.",
            "Recomendações Gerais de Ingestão",
            (
                "Média diária::A referência habitual situa-se entre 1,5 e 2 litros de água por dia, podendo variar consoante o peso corporal, a idade e o clima.",
                "Atividade física e calor::Em dias de temperaturas elevadas ou durante treinos intensos, a perda de líquidos pela transpiração exige um reforço proporcional.",
                "Outras fontes de líquidos::Sopas, fruta, legumes e infusões sem açúcar também contribuem para o equilíbrio hídrico diário.",
            ),
            "Como Avaliar a Hidratação",
            "Observar a cor da urina — que deve manter-se amarelo-clara — e beber de forma regular sem esperar por sede intensa são estratégias simples e eficazes.",
            "Em conclusão, adapta a ingestão às tuas necessidades diárias e escuta os sinais do teu corpo para te manteres bem hidratado.",
        ),
    ),
    (
        "cs_08",
        "cozinha",
        "Posso substituir manteiga por azeite num bolo simples?",
        "Sim, na maioria dos bolos simples podes trocar manteiga por azeite suave usando cerca de 80% do peso da manteiga (por exemplo, 80 g de azeite em vez de 100 g de manteiga). O bolo fica até mais húmido e conserva-se macio mais dias.",
        _make_bloated_pt(
            "Substituir gorduras na pastelaria caseira é perfeitamente possível e pode até trazer vantagens interessantes a nível de textura e perfil nutricional.",
            "Proporção e Escolha do Azeite",
            (
                "Conversão correta::Como a manteiga contém cerca de 15% a 20% de água e o azeite é gordura pura, deves usar aproximadamente três quartos ou 80% da quantidade original.",
                "Perfil de sabor::Prefere um azeite virgem extra mais suave e frutado para não sobrepor o sabor dos restantes ingredientes do bolo.",
                "Resultado na massa::Os bolos feitos com azeite tendem a ficar mais fofos e húmidos durante vários dias após saírem do forno.",
            ),
            "Quando Manter a Manteiga",
            "Em receitas onde a manteiga precisa de ser batida em creme com o açúcar para criar estrutura, como certas bolachas ou massas quebradas, a substituição altera mais a consistência.",
            "Em resumo, para bolos caseiros simples o azeite é uma excelente alternativa se ajustares ligeiramente a quantidade.",
        ),
    ),
    (
        "cs_09",
        "informatica",
        "O que faz exatamente o modo avião no telemóvel?",
        "O modo avião desliga todas as ligações sem fios do telemóvel: rede móvel, dados, Wi-Fi e Bluetooth. Depois de o ativares, podes voltar a ligar manualmente o Wi-Fi ou o Bluetooth sem reativar a rede móvel.",
        _make_bloated_pt(
            "O modo avião é uma funcionalidade muito útil presente em todos os telemóveis modernos e não serve exclusivamente para viagens aéreas.",
            "O Que Fica Desativado",
            (
                "Rede celular::Interrompe chamadas telefónicas, mensagens SMS e dados móveis, evitando interferências com equipamentos de bordo e gastos de roaming.",
                "Wi-Fi e Bluetooth::São desligados automaticamente no momento da ativação, embora a maioria dos sistemas permita religá-los individualmente logo a seguir.",
                "Consumo de energia::Ao suspender a procura contínua de sinal, o telemóvel poupa bastante bateria em zonas com fraca cobertura.",
            ),
            "Utilizações Práticas no Quotidiano",
            "Além dos voos, é uma forma rápida de evitar distrações durante reuniões, acelerar ligeiramente o carregamento ou repor uma ligação de rede instável.",
            "Em conclusão, o modo avião funciona como um interruptor rápido de todas as comunicações sem fios do dispositivo.",
        ),
    ),
    (
        "cs_10",
        "casa",
        "Por que razão se deve desligar o quadro elétrico antes de mudar um candeeiro?",
        "Porque desligar apenas o interruptor da parede não garante que não haja corrente elétrica nos fios do teto, sobretudo se a instalação tiver alguma ligação invertida. Desligar o disjuntor correspondente no quadro elimina o risco de choque elétrico.",
        _make_bloated_pt(
            "A segurança elétrica em casa nunca deve ser subestimada, mesmo em pequenas tarefas aparentemente simples como a substituição de um candeeiro.",
            "Riscos de Confiar Apenas no Interruptor",
            (
                "Fase ainda ativa::Em instalações mais antigas ou mal executadas, o interruptor pode cortar o neutro em vez da fase, deixando o fio com tensão.",
                "Ativação acidental::Outra pessoa em casa pode carregar inadvertidamente no interruptor enquanto estás a mexer nos cabos.",
                "Proteção garantida::Baixar o disjuntor de iluminação ou o interruptor geral no quadro assegura o corte efetivo da alimentação.",
            ),
            "Verificação Complementar",
            "Antes de tocar nos condutores, convém ainda confirmar a ausência de tensão com um busca-polos ou multímetro e trabalhar sempre com mãos secas.",
            "Em suma, perder dez segundos no quadro elétrico é a única forma segura de fazer essa troca sem riscos.",
        ),
    ),
    (
        "cs_11",
        "cultura_geral",
        "Por que razão o céu parece azul durante o dia?",
        "A luz solar contém todas as cores, mas ao atravessar a atmosfera as ondas mais curtas — como o azul — dispersam-se muito mais nas moléculas de ar do que as ondas vermelhas. É essa luz azul espalhada em todas as direções que vemos ao olhar para cima.",
        _make_bloated_pt(
            "Esta é uma das perguntas mais fascinantes da física do quotidiano e tem uma explicação clara ligada ao comportamento da luz na atmosfera terrestre.",
            "O Fenómeno da Dispersão de Rayleigh",
            (
                "Composição da luz solar::Embora pareça branca, a luz do Sol resulta da combinação de todo o espectro visível, do violeta ao vermelho.",
                "Interação com a atmosfera::As moléculas de azoto e oxigénio espalham com muito maior intensidade os comprimentos de onda curtos, especialmente o azul.",
                "Perceção humana::Apesar de o violeta também se dispersar fortemente, os nossos olhos são bastante mais sensíveis à gama do azul.",
            ),
            "O Que Muda ao Pôr do Sol",
            "Ao fim da tarde, a luz percorre uma camada atmosférica muito maior; grande parte do azul já se dispersou pelo caminho e chegam-nos sobretudo os tons laranja e vermelho.",
            "Em resumo, o azul do céu resulta diretamente da forma seletiva como a atmosfera espalha a luz solar.",
        ),
    ),
    (
        "cs_12",
        "transito",
        "Em Portugal, quem tem prioridade ao entrar numa rotunda?",
        "Quem já está a circular dentro da rotunda tem prioridade sobre quem vai entrar. Além disso, deves usar a via mais à direita apenas se fores sair na primeira saída, escolhendo as vias interiores para as saídas seguintes.",
        _make_bloated_pt(
            "Circular corretamente nas rotundas é essencial para a fluidez do trânsito e para a prevenção de acidentes rodoviários nas estradas portuguesas.",
            "Regras Fundamentais do Código da Estrada",
            (
                "Cedência de passagem::Todos os condutores que se aproximam de uma rotunda têm de ceder a passagem aos veículos que já nela circulam.",
                "Escolha da via correta::A via da direita destina-se a quem sai na primeira saída; para a segunda ou seguintes deves posicionar-te nas vias mais interiores.",
                "Sinalização obrigatória::Utiliza sempre o pisca ao mudar de via no interior da rotunda e ao aproximar-te da tua saída.",
            ),
            "Erros Comuns a Evitar",
            "Contornar toda a rotunda por fora quando se pretende sair na terceira saída dificulta as manobras dos outros condutores e constitui contraordenação.",
            "Em conclusão, respeitar a prioridade de quem já circula no anel e escolher bem a via torna a condução mais segura para todos.",
        ),
    ),
    (
        "cs_13",
        "cozinha",
        "Como tiro facilmente o cheiro a alho de uma tábua de cortar?",
        "Esfrega a tábua com meio limão e um pouco de sal grosso, deixa atuar uns dois minutos e enxagua com água morna. O sal ajuda a soltar os resíduos e o ácido do limão neutraliza o cheiro.",
        _make_bloated_pt(
            "Remover odores persistentes como o alho ou a cebola dos utensílios de cozinha é uma tarefa comum que se resolve facilmente com ingredientes caseiros.",
            "Método Natural Mais Eficaz",
            (
                "Ação do sal grosso::Funciona como um abrasivo suave que ajuda a desincrustar partículas agarradas às ranhuras da madeira ou do plástico.",
                "Poder do limão::A acidez natural do sumo de limão neutraliza os compostos sulfurosos responsáveis pelo aroma forte do alho.",
                "Enxaguamento e secagem::Passa bem por água morna e seca a tábua na vertical para evitar deformações ou acumulação de humidade.",
            ),
            "Dica de Prevenção",
            "Usar uma tábua separada apenas para fruta e pão evita transferir aromas fortes de legumes ou temperos para outros alimentos.",
            "Em suma, com sal grosso e meio limão devolves rapidamente a frescura à tua tábua de cortar.",
        ),
    ),
    (
        "cs_14",
        "trabalho",
        "O que significa pôr alguém em BCC (Cco) num e-mail?",
        "Pôr alguém em BCC (cópia oculta) envia uma cópia do e-mail a essa pessoa sem que os outros destinatários vejam o endereço dela. É muito útil para envios em grupo onde queres proteger a privacidade dos contactos.",
        _make_bloated_pt(
            "Utilizar corretamente os campos de destinatários no correio eletrónico é uma regra básica de etiqueta profissional e de proteção de dados pessoais.",
            "Funcionamento do Campo BCC / Cco",
            (
                "Ocultação de endereços::Os destinatários colocados em BCC recebem a mensagem normalmente, mas permanecem invisíveis para quem está em Para, CC ou até para os restantes contactos em BCC.",
                "Proteção da privacidade::Em comunicações enviadas a vários clientes ou participantes externos, evita expor endereços pessoais e previne respostas em massa indesejadas.",
                "Diferença face ao CC::No campo CC todos os intervenientes conseguem ver quem mais foi incluído na conversa.",
            ),
            "Cuidados de Utilização",
            "Evita usar o BCC para incluir terceiros às escondidas em discussões sensíveis de equipa, pois isso pode gerar mal-entendidos se a pessoa responder por engano.",
            "Em resumo, o BCC serve sobretudo para preservar a privacidade dos endereços em envios para múltiplos destinatários.",
        ),
    ),
    (
        "cs_15",
        "casa",
        "Devo abrir as janelas durante uma onda de calor para arejar a casa?",
        "Durante as horas de maior calor, não — mantém janelas e estores fechados para impedir que o ar quente entre. Abre tudo apenas à noite ou de madrugada, quando a temperatura exterior já estiver mais baixa do que dentro de casa.",
        _make_bloated_pt(
            "Gerir bem a ventilação da habitação durante dias de calor extremo faz uma enorme diferença no conforto térmico sem depender apenas do ar condicionado.",
            "Estratégia Diurna vs Noturna",
            (
                "Horas mais quentes::Entre o meio da manhã e o fim da tarde, mantém as janelas fechadas e baixa estores ou persianas nas fachadas expostas ao sol.",
                "Ventilação cruzada noturna::Assim que o ar exterior arrefecer ao fim da noite ou ao amanhecer, abre janelas opostas para criar corrente de ar e renovar o ambiente.",
                "Redução de fontes internas::Evita usar o forno ou aparelhos que libertem muito calor nas horas de pico.",
            ),
            "Benefício Térmico",
            "Esta rotina simples pode manter o interior da casa vários graus mais fresco do que a rua ao longo da tarde.",
            "Em conclusão, fecha a casa durante o pico solar e aproveita o fresco da noite para arejar eficazmente.",
        ),
    ),
    (
        "cs_16",
        "gramatica",
        "Em Português Europeu, diz-se «obrigado» ou «obrigada»?",
        "Depende de quem fala, não de quem ouve: um homem diz sempre «obrigado» e uma mulher diz sempre «obrigada», independentemente do género da pessoa a quem estão a agradecer.",
        _make_bloated_pt(
            "Esta é uma questão clássica de concordância na língua portuguesa cuja regra é muito clara e vale a pena ter sempre presente.",
            "Regra de Concordância de Género",
            (
                "Falante masculino::Um homem utiliza «obrigado» quer esteja a dirigir-se a outro homem quer a uma mulher.",
                "Falante feminino::Uma mulher utiliza «obrigada» em ambas as situações, pois a palavra funciona historicamente como particípio que concorda com o emissor.",
                "No plural::Quando falam várias pessoas em conjunto, pode usar-se «obrigados» ou «obrigadas», embora na prática o singular continue a ser muito comum.",
            ),
            "Origem da Expressão",
            "A forma deriva da ideia de ficar «obrigado/a» (grato/a) pelo favor recebido, o que explica facilmente a concordância com quem agradece.",
            "Em suma, recorda apenas que a palavra concorda sempre com quem pronuncia o agradecimento.",
        ),
    ),
    (
        "cs_17",
        "tecnologia",
        "Qual é a diferença entre guardar um ficheiro em PNG e em JPG?",
        "O JPG comprime mais a imagem e é ideal para fotografias, ocupando menos espaço mas perdendo algum detalhe em texto ou linhas finas. O PNG não perde qualidade e suporta fundo transparente, sendo melhor para logótipos, gráficos e capturas de ecrã.",
        _make_bloated_pt(
            "Escolher o formato de imagem certo faz diferença tanto na qualidade visual como no tamanho dos ficheiros enviados por e-mail ou publicados na web.",
            "Comparação Direta dos Formatos",
            (
                "Formato JPG::Utiliza compressão com perdas, excelente para fotografias com muitas cores e gradientes, gerando ficheiros bastante leves.",
                "Formato PNG::Emprega compressão sem perdas e suporta transparência, preservando bordas nítidas em texto, ícones e ilustrações.",
                "Peso do ficheiro::Em fotos reais, um PNG pode ocupar várias vezes mais espaço do que um JPG visualmente semelhante.",
            ),
            "Regra Prática de Escolha",
            "Usa JPG para fotografias do dia a dia e reserva PNG para imagens com transparência, esquemas ou texto legível.",
            "Em resumo, cada formato brilha no seu contexto específico: JPG para fotos leves e PNG para nitidez e transparência.",
        ),
    ),
    (
        "cs_18",
        "cozinha",
        "Devo lavar os cogumelos frescos debaixo de água corrente?",
        "Evita deixá-los de molho, porque absorvem água como esponjas e perdem sabor na frigideira. O melhor é limpá-los com um pano húmido ou uma escova macia — ou passar muito rápido por água e secar logo em papel de cozinha.",
        _make_bloated_pt(
            "A preparação correta dos cogumelos frescos é um detalhe importante para garantir que ficam dourados e saborosos em vez de cozidos no próprio líquido.",
            "Cuidados na Limpeza dos Cogumelos",
            (
                "Limpeza a seco ou húmida::Retira a terra visível com papel de cozinha ligeiramente húmido ou uma escova pequena própria para legumes.",
                "Lavagem rápida opcional::Se estiverem muito sujos, passa-os brevemente por água fria corrente e seca-os imediatamente antes de cozinhar.",
                "O que evitar::Nunca os mergulhes numa taça com água, pois encharcam e dificultam a caramelização na frigideira.",
            ),
            "Dica ao Saltear",
            "Cozinha-os em lume médio-alto sem encher demasiado a frigideira para que a humidade evapore depressa.",
            "Em conclusão, menos água na limpeza significa muito mais sabor e melhor textura no prato.",
        ),
    ),
    (
        "cs_19",
        "financas",
        "O que é a taxa TAEG num crédito habitação ou pessoal?",
        "A TAEG (Taxa Anual de Encargos Efetiva Global) mostra o custo total real de um empréstimo por ano, incluindo não só os juros mas também comissões, seguros obrigatórios e impostos. É o número mais fiável para comparar propostas entre bancos.",
        _make_bloated_pt(
            "Ao analisar propostas de financiamento bancário, compreender os diferentes indicadores apresentados na ficha de informação normalizada é fundamental.",
            "O Que Inclui a TAEG",
            (
                "Juros do empréstimo::Reflete a taxa nominal aplicada ao capital em dívida ao longo do contrato.",
                "Encargos associados::Engloba comissões de abertura, manutenção de conta obrigatória, impostos e seguros exigidos pela instituição.",
                "Ferramenta de comparação::Permite colocar duas propostas de bancos diferentes lado a lado na mesma base de custo efetivo anual.",
            ),
            "Diferença Face à TAN",
            "Enquanto a TAN considera apenas os juros puros, a TAEG traduz a fatura global real que o cliente vai suportar.",
            "Em resumo, sempre que comparares créditos com o mesmo prazo e montante, olha primeiro para a TAEG e para o MTIC.",
        ),
    ),
    (
        "cs_20",
        "casa",
        "Por que é que os óculos embaciam quando entro num sítio quente no inverno?",
        "Porque as lentes chegam frias da rua e, ao encontrarem o ar quente e húmido do interior, o vapor de água condensa-se em gotículas minúsculas sobre o vidro. Em menos de um minuto, assim que as lentes aquecem, o embaciamento desaparece.",
        _make_bloated_pt(
            "Este fenómeno acontece a quase toda a gente que usa óculos nos meses frios e explica-se por um princípio simples da termodinâmica.",
            "Causa Física do Embaciamento",
            (
                "Contraste térmico::As lentes trazem a temperatura baixa do exterior para um espaço fechado mais quente.",
                "Condensação da humidade::O vapor de água presente no ar interior arrefece em contacto com a superfície fria e transforma-se em microgotículas que dispersam a luz.",
                "Equilíbrio rápido::Assim que o vidro atinge uma temperatura próxima da divisão, a película de humidade volta a evaporar.",
            ),
            "Como Minimizar o Incómodo",
            "Manter as lentes bem limpas ou usar um spray antiembaciamento reduz a tensão superficial das gotículas e acelera a dissipação.",
            "Em conclusão, trata-se apenas de condensação passageira causada pela mudança brusca de temperatura.",
        ),
    ),
    (
        "cs_21",
        "cozinha",
        "Qual é a diferença entre fermento em pó e bicarbonato de sódio?",
        "O bicarbonato de sódio precisa de um ingrediente ácido (como limão, iogurte ou vinagre) para reagir e fazer crescer a massa. O fermento em pó já traz esse ácido incorporado, por isso basta juntá-lo à massa húmida e levar ao forno.",
        _make_bloated_pt(
            "Apesar de ambos servirem como agentes levedantes na cozinha e terem aspeto semelhante, não funcionam da mesma maneira nas receitas.",
            "Principais Diferenças Químicas e Práticas",
            (
                "Bicarbonato de sódio::É uma base pura, mais potente, que exige a presença de um componente ácido na massa para libertar dióxido de carbono.",
                "Fermento em pó::Combina bicarbonato com um ácido seco e amido, reagindo automaticamente em contacto com líquidos e calor.",
                "Troca em receitas::Substituir um pelo outro sem ajustar a proporção e a acidez pode deixar o bolo baixo ou com sabor metálico.",
            ),
            "Quando Usar Cada Um",
            "Segue a indicação da receita: muitas massas com cacau natural ou iogurte usam bicarbonato, enquanto bolos clássicos recorrem ao fermento em pó.",
            "Em resumo, o fermento já é completo por si só, ao passo que o bicarbonato precisa sempre de um ácido para atuar.",
        ),
    ),
    (
        "cs_22",
        "saude",
        "Devo lavar os dentes logo a seguir a beber sumo de laranja?",
        "É melhor esperar cerca de 30 minutos. A acidez do sumo amolece temporariamente o esmalte dos dentes, e escovar imediatamente pode desgastá-lo mais depressa; entretanto, basta bochechar com um pouco de água simples.",
        _make_bloated_pt(
            "A higiene oral diária é indispensável, mas o momento exato da escovagem após alimentos ácidos merece atenção especial para proteger o esmalte.",
            "Efeito dos Alimentos Ácidos no Esmalte",
            (
                "Desmineralização temporária::Bebidas cítricas, refrigerantes ou vinagre baixam o pH da boca e deixam a camada superficial do esmalte mais vulnerável.",
                "Ação da escova::Escovar de imediato aplica fricção mecânica sobre essa superfície fragilizada, acelerando a erosão dentária.",
                "Intervalo seguro::Aguardar cerca de meia hora dá tempo à saliva para neutralizar a acidez e remineralizar os dentes.",
            ),
            "Alternativa Imediata",
            "Se quiseres tirar logo o sabor ácido da boca, faz um bochecho simples com água pura antes de esperar pela escovagem.",
            "Em suma, esperar meia hora após bebidas ácidas é um hábito simples que ajuda a preservar o esmalte a longo prazo.",
        ),
    ),
    (
        "cs_23",
        "tecnologia",
        "Para que serve a tecla F5 no navegador de internet?",
        "A tecla F5 atualiza (recarrega) a página atual no navegador. Se quiseres forçar o carregamento completo ignorando ficheiros guardados em cache, usa Ctrl + F5 no Windows ou Cmd + Shift + R no Mac.",
        _make_bloated_pt(
            "Os atalhos de teclado são uma excelente forma de poupar tempo e navegar com maior fluidez no computador.",
            "Funções da Tecla F5",
            (
                "Atualização normal::Carregar em F5 pede ao navegador para recarregar a página web aberta, mostrando conteúdos ou alterações recentes.",
                "Atualização forçada::Combinar Ctrl + F5 limpa a cache dessa página específica, resolvendo frequentemente erros visuais ou folhas de estilo desatualizadas.",
                "Equivalente em macOS::Nos computadores Mac, o atalho correspondente para atualizar é Cmd + R.",
            ),
            "Utilidade no Dia a Dia",
            "Este atalho é particularmente prático para acompanhar notícias em direto, verificar novos e-mails no webmail ou testar alterações num site.",
            "Em resumo, F5 recarrega a página rapidamente e Ctrl + F5 força uma atualização completa sem cache.",
        ),
    ),
    (
        "cs_24",
        "cultura_geral",
        "Por que razão existem anos bissextos de quatro em quatro anos?",
        "Porque a Terra não demora exatamente 365 dias a dar a volta ao Sol, mas sim cerca de 365 dias e 6 horas. Somando essas seis horas durante quatro anos, ganhamos um dia extra — o 29 de fevereiro — para manter o calendário alinhado com as estações.",
        _make_bloated_pt(
            "O nosso calendário civil procura acompanhar com a maior precisão possível o movimento real da Terra em torno do Sol.",
            "A Matemática por Trás do Ano Bissexto",
            (
                "Duração real da órbita::Uma volta completa da Terra ao Sol leva aproximadamente 365 dias, 5 horas e 49 minutos.",
                "Compensação periódica::Sem um ajuste regular, o desfasamento acumularia cerca de um dia a cada quatro anos, deslocando gradualmente o início das estações.",
                "Regra dos séculos::Para afinar ainda mais o cálculo, anos divisíveis por 100 só são bissextos se também forem divisíveis por 400 (como 2000, mas não 1900).",
            ),
            "Importância Prática",
            "Graças a esta correção do calendário gregoriano, a primavera e o inverno continuam a chegar nas mesmas datas ao longo dos séculos.",
            "Em conclusão, o dia 29 de fevereiro existe para compensar o quarto de dia extra que sobra em cada ano solar.",
        ),
    ),
    (
        "cs_25",
        "viagem",
        "Qual é a hora de diferença entre Portugal continental e os Açores?",
        "Nos Açores é sempre menos uma hora do que em Portugal continental e na Madeira. Quando são 12h00 em Lisboa ou no Funchal, são 11h00 em Ponta Delgada, tanto no horário de inverno como no de verão.",
        _make_bloated_pt(
            "Conhecer os fusos horários do território português é útil sobretudo quando marcas voos, chamadas de trabalho ou reuniões entre o continente e as ilhas.",
            "Fusos Horários em Portugal",
            (
                "Portugal continental e Madeira::Partilham exatamente a mesma hora legal durante todo o ano (WET no inverno e WEST no verão).",
                "Arquipélago dos Açores::Funciona uma hora atrás face ao continente, devido à sua localização geográfica mais ocidental no Atlântico.",
                "Mudança da hora::Todas as regiões mudam a hora nas mesmas datas na primavera e no outono, mantendo constante a diferença de uma hora.",
            ),
            "Dica para Voos",
            "Os horários dos bilhetes de avião são sempre apresentados na hora local de cada aeroporto, por isso lembra-te desse acerto ao calcular a duração da viagem.",
            "Em resumo, os Açores estão sempre uma hora atrás relativamente a Lisboa, Porto e Madeira.",
        ),
    ),
    (
        "cs_26",
        "cozinha",
        "Como sei se o abacate está maduro sem o esmagar no supermercado?",
        "Aperta-o muito ao de leve com a palma da mão perto da base do pé: se ceder ligeiramente sem ficar mole, está no ponto. Se estiver duro como pedra, ainda precisa de dois ou três dias à temperatura ambiente para amadurecer.",
        _make_bloated_pt(
            "Escolher um abacate no ponto exato de maturação pode parecer difícil, mas existem sinais visuais e táteis muito fiáveis.",
            "Sinais de Maturação Adequada",
            (
                "Pressão suave::Usa a palma da mão em vez das pontas dos dedos para sentir uma cedência ligeira sem magoar a polpa interior.",
                "Cor da casca::Em variedades como o Hass, a casca tende a escurecer de verde vivo para verde-escuro ou arroxeado à medida que amadurece.",
                "Acelerar em casa::Se comprares ainda firme, guarda-o num saco de papel junto a uma banana ou maçã para amadurecer mais depressa.",
            ),
            "Conservação Depois de Maduro",
            "Assim que atingir o ponto certo, podes colocá-lo no frigorífico durante dois ou três dias para abrandar o amadurecimento.",
            "Em conclusão, um toque suave com a palma da mão é a forma mais segura de escolher sem danificar o fruto.",
        ),
    ),
    (
        "cs_27",
        "casa",
        "Qual é o sentido certo das pás da ventoinha de teto no verão?",
        "No verão, as pás devem girar no sentido contrário ao dos ponteiros do relógio (olhando de baixo para cima). Assim empurram o ar diretamente para baixo e criam uma brisa fresca sobre a pele.",
        _make_bloated_pt(
            "Muitas pessoas desconhecem que a maioria das ventoinhas de teto possui um interruptor para inverter o sentido de rotação consoante a estação do ano.",
            "Rotação no Verão vs Inverno",
            (
                "Modo de verão::A rotação anti-horária direciona o fluxo de ar para baixo, produzindo sensação imediata de frescura na divisão.",
                "Modo de inverno::Em sentido horário e a velocidade baixa, puxa o ar frio para cima e redistribui o ar quente acumulado junto ao teto.",
                "Poupança energética::Ajustar corretamente a direção melhora o conforto térmico com um consumo elétrico muito reduzido.",
            ),
            "Como Confirmar na Prática",
            "Se te colocares por baixo da ventoinha ligada e sentires logo a brisa direta no rosto, o sentido está configurado corretamente para o verão.",
            "Em resumo, usa sentido contrário ao dos ponteiros do relógio no verão para sentir o ar fresco a descer.",
        ),
    ),
    (
        "cs_28",
        "gramatica",
        "Devo escrever «à parte» com acento grave ou «aparte» tudo junto?",
        "Usa «à parte» (separado e com crase) quando significa «separadamente» ou «de lado», como em «vamos tratar disso à parte». Escreve «aparte» (junto) apenas como substantivo para um comentário paralelo numa conversa ou discurso.",
        _make_bloated_pt(
            "A semelhança sonora entre estas duas formas leva frequentemente a hesitações na escrita, mas a diferença de significado ajuda a distingui-las facilmente.",
            "Usos Corretos de Cada Forma",
            (
                "Locução «à parte»::Escreve-se em duas palavras com acento grave e equivale a «em separado» ou «excluindo» (ex.: «brincadeiras à parte»).",
                "Substantivo «aparte»::Grafado numa única palavra, designa uma observação breve feita à margem da conversa principal (ex.: «fez um aparte oportuno»).",
                "Teste simples::Se puderes pôr o artigo «um» antes da palavra, trata-se do substantivo «aparte».",
            ),
            "Clareza na Escrita",
            "Aplicar esta distinção torna textos profissionais e académicos mais rigorosos e fáceis de ler.",
            "Em suma, «à parte» indica separação e «aparte» refere-se a um breve comentário lateral.",
        ),
    ),
    (
        "cs_29",
        "tecnologia",
        "O que significa o cadeado ao lado do endereço de um site no navegador?",
        "Significa que a ligação entre o teu navegador e o site está encriptada (HTTPS), impedindo que terceiros na mesma rede leiam palavras-passe ou dados enviados. No entanto, não garante por si só que o site seja honesto — verifica sempre o domínio.",
        _make_bloated_pt(
            "Compreender os indicadores de segurança do navegador é uma competência importante para navegar e fazer compras online com maior tranquilidade.",
            "O Que o Cadeado Garante e Não Garante",
            (
                "Ligação encriptada (HTTPS)::Confirma que os dados trocados entre o teu dispositivo e o servidor viajam cifrados, protegendo-os contra interceção na rede.",
                "Certificado válido::Indica que o servidor apresentou um certificado digital reconhecido para aquele domínio específico.",
                "Limite da proteção::Um site fraudulento também pode ter certificado HTTPS, pelo que o cadeado nunca substitui a verificação cuidadosa do endereço.",
            ),
            "Boas Práticas Online",
            "Antes de introduzires dados bancários, confirma se o nome do site está escrito exatamente como esperado e desconfia de ligações recebidas por SMS inesperado.",
            "Em conclusão, o cadeado assegura privacidade na ligação, mas a confiança no site continua a depender da verificação do endereço.",
        ),
    ),
    (
        "cs_30",
        "cozinha",
        "Por que é que as maçãs cortadas escurecem tão depressa?",
        "Quando cortas a maçã, as células abertas expõem enzimas ao oxigénio do ar, desencadeando uma oxidação natural que escurece a polpa. Passar umas gotas de sumo de limão atrasa bastante esse processo.",
        _make_bloated_pt(
            "Ver uma maçã mudar de cor poucos minutos depois de ser fatiada é uma reação química natural muito conhecida na ciência dos alimentos.",
            "Explicação do Escurecimento Enzimático",
            (
                "Contacto com o oxigénio::Ao cortar o fruto, enzimas presentes na polpa entram em contacto direto com o oxigénio atmosférico e formam pigmentos acastanhados.",
                "Segurança alimentar::Apesar do aspeto menos apelativo, a maçã ligeiramente oxidada continua perfeitamente segura para comer.",
                "Como travar a oxidação::Borrifar com sumo de limão ou mergulhar brevemente em água fria com uma pitada de sal reduz a atividade enzimática.",
            ),
            "Dica para Marmitas",
            "Guardar as fatias num recipiente bem fechado e com pouco ar também ajuda a mantê-las claras durante mais horas.",
            "Em resumo, o escurecimento é apenas oxidação natural ao ar e resolve-se facilmente com um toque de limão.",
        ),
    ),
    (
        "cs_31",
        "desporto",
        "É melhor caminhar de manhã ou ao fim do dia?",
        "A melhor hora é aquela que consegues cumprir com regularidade. De manhã ajuda a despertar e a criar rotina; ao fim do dia ajuda a descomprimir do trabalho e o corpo costuma estar mais solto e aquecido.",
        _make_bloated_pt(
            "A caminhada é uma das formas mais acessíveis e benéficas de exercício físico, e a escolha do horário depende sobretudo do teu ritmo de vida.",
            "Vantagens de Cada Período",
            (
                "Caminhar de manhã::Favorece a consistência antes de surgirem imprevistos diários, expõe-te à luz natural e aumenta a energia logo cedo.",
                "Caminhar ao fim do dia::Ajuda a aliviar a tensão acumulada no trabalho, melhora a digestão após as refeições e aproveita músculos já mais quentes.",
                "Fator decisivo::Os benefícios cardiovasculares a longo prazo vêm da frequência semanal, e não da hora exata no relógio.",
            ),
            "Conselho Prático",
            "Escolhe um horário realista na tua agenda e usa calçado confortável adaptado ao terreno.",
            "Em conclusão, qualquer hora serve desde que se encaixe bem na tua rotina e te permita manter consistência.",
        ),
    ),
    (
        "cs_32",
        "financas",
        "O que é o IBAN de uma conta bancária?",
        "O IBAN é o número internacional que identifica de forma única a tua conta bancária para fazer e receber transferências. Em Portugal tem 25 caracteres e começa sempre por «PT50» seguido dos 21 dígitos do antigo NIB.",
        _make_bloated_pt(
            "O IBAN tornou-se o padrão universal para transferências bancárias na Europa e simplifica significativamente os pagamentos entre contas.",
            "Estrutura do IBAN em Portugal",
            (
                "Prefixo nacional::Começa sempre pelas letras «PT» seguidas de dois dígitos de controlo (habitualmente «PT50»), que validam automaticamente o número.",
                "Ligação ao antigo NIB::Os 21 algarismos seguintes correspondem exatamente ao tradicional Número de Identificação Bancária.",
                "Utilização segura::Podes partilhar o teu IBAN sem receio para receber pagamentos, pois ele não permite a terceiros levantar dinheiro da conta.",
            ),
            "Onde Consultar Rapidamente",
            "Encontras o teu IBAN na aplicação do banco, no extrato mensal ou num comprovativo tirado em qualquer caixa multibanco.",
            "Em suma, o IBAN é a morada internacional da tua conta e em Portugal basta acrescentar «PT50» antes do NIB.",
        ),
    ),
    (
        "cs_33",
        "casa",
        "Posso pôr panelas quentes diretamente no frigorífico?",
        "Convém deixar arrefecer primeiro até ficar morno (sem ultrapassar duas horas fora do frio). Uma panela a ferver aquece o interior do frigorífico, faz o motor trabalhar mais e pode elevar a temperatura dos alimentos ao lado.",
        _make_bloated_pt(
            "Saber o momento certo para refrigerar comida acabada de cozinhar ajuda tanto a poupar energia como a manter a segurança dos outros alimentos.",
            "Impacto de Guardar Comida a Ferver",
            (
                "Esforço do equipamento::O vapor e o calor obrigam o compressor do frigorífico a consumir mais eletricidade para restabelecer a temperatura interna.",
                "Risco para outros produtos::Alimentos sensíveis próximos da panela quente podem aquecer temporariamente acima da zona segura.",
                "Regra prática das duas horas::Divide a comida em recipientes rasos para arrefecer mais depressa e guarda no frio assim que deixar de libertar vapor intenso.",
            ),
            "Equilíbrio Certo",
            "Também não deves deixar comida à temperatura ambiente durante toda a noite, pois ao fim de duas horas o risco bacteriano aumenta.",
            "Em resumo, deixa arrefecer brevemente até ficar morno e guarda logo de seguida num recipiente fechado.",
        ),
    ),
    (
        "cs_34",
        "cultura_geral",
        "Qual é a diferença entre tempo atmosférico e clima?",
        "O tempo atmosférico é o estado da atmosfera num dado momento e lugar — por exemplo, chover hoje no Porto. O clima é o padrão médio desse tempo ao longo de décadas (normalmente 30 anos) numa região.",
        _make_bloated_pt(
            "Embora sejam muitas vezes usados como sinónimos em conversas do dia a dia, tempo e clima representam escalas temporais muito distintas na meteorologia.",
            "Distinção Essencial",
            (
                "Tempo atmosférico::Refere-se às condições imediatas e passageiras de temperatura, vento, nuvens ou precipitação num dia ou semana específicos.",
                "Clima::Resulta da análise estatística prolongada desses fenómenos ao longo de pelo menos três décadas numa determinada área geográfica.",
                "Analogia útil::Costuma dizer-se que o clima é o roupeiro que tens em casa e o tempo é a roupa que escolhes vestir hoje.",
            ),
            "Porque Importa Distinguir",
            "Um único dia frio de inverno não contradiz uma tendência climática de aquecimento observada ao longo de dezenas de anos.",
            "Em conclusão, o tempo muda de hora para hora, enquanto o clima descreve o comportamento habitual ao longo de décadas.",
        ),
    ),
    (
        "cs_35",
        "tecnologia",
        "Por que é que os discos externos mostram menos espaço do que o anunciado na caixa?",
        "Os fabricantes calculam gigabytes em base decimal (1 GB = 1 000 MB), enquanto o sistema operativo costuma mostrar em base binária (1 GiB = 1 024 MiB). Não falta espaço físico real — é apenas uma diferença na unidade de medida.",
        _make_bloated_pt(
            "É muito comum comprar um disco de 1 TB e estranhar ao ligá-lo ao computador por ver apenas cerca de 931 GB disponíveis, mas existe uma explicação técnica simples.",
            "Base Decimal vs Base Binária",
            (
                "Convenção dos fabricantes::Na embalagem, 1 terabyte equivale exatamente a um bilião de bytes em potências de 10.",
                "Leitura do sistema operativo::Muitos sistemas calculam a capacidade em potências de 2 (gibibytes e tebibytes), o que produz um número visualmente cerca de 7% menor.",
                "Espaço de formatação::Uma pequena fração adicional é ainda reservada pelo sistema de ficheiros para gerir pastas e índices.",
            ),
            "Não Há Defeito no Equipamento",
            "O disco contém efetivamente toda a quantidade de bytes prometida pelo fabricante, apenas expressa noutra escala.",
            "Em resumo, essa diferença deve-se à forma distinta como fabricantes e sistemas operativos convertem bytes em gigabytes.",
        ),
    ),
    (
        "cs_36",
        "cozinha",
        "Para que serve deixar a carne repousar alguns minutos depois de grelhar?",
        "Enquanto a carne cozinha, os líquidos concentram-se no centro devido ao calor. Deixá-la repousar cinco minutos antes de cortar permite que esses sumos naturais se redistribuam pelas fibras, mantendo a carne mais tenra e suculenta em vez de perder o líquido todo na tábua.",
        _make_bloated_pt(
            "O tempo de repouso após a confeção é uma técnica simples de cozinha que muitos ignoram, mas que melhora drasticamente o resultado no prato.",
            "O Que Acontece Durante o Repouso",
            (
                "Redistribuição dos líquidos::À medida que a temperatura exterior baixa ligeiramente, as fibras musculares relaxam e voltam a absorver os sumos internos.",
                "Menos perda ao fatiar::Cortar imediatamente faz os líquidos escorrerem para a tábua, deixando cada fatia mais seca.",
                "Tempo adequado::Para bifes individuais bastam três a cinco minutos; para assados grandes convém aguardar dez a quinze minutos.",
            ),
            "Como Fazer Sem Arrefecer Demais",
            "Coloca a carne num prato morno e cobre-a soltamente com papel de alumínio sem selar completamente, para não perder a crosta dourada.",
            "Em conclusão, esperar uns breves minutos antes de cortar garante uma carne visivelmente mais suculenta e saborosa.",
        ),
    ),
)


def build_concise_selective_dpo_pairs() -> list[dict[str, Any]]:
    """Devolve 36 pares DPO de concisão seletiva (`pillar="concise_selective"`, `apache-2.0`)."""
    pairs: list[dict[str, Any]] = []
    for pid, domain, question, chosen_txt, rejected_txt in _CONCISE_DPO_SPECS:
        pairs.append(
            {
                "id": f"dpo_concise_{pid}",
                "pillar": "concise_selective",
                "domain": domain,
                "turn_number": 1,
                "prompt": [
                    {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                "chosen": [{"role": "assistant", "content": chosen_txt}],
                "rejected": [{"role": "assistant", "content": rejected_txt}],
                "chosen_pt_br_score": 0.0,
                "rejected_pt_br_score": 0.0,
                "source": "camoes_concise_pt",
                "license": "apache-2.0",
            }
        )
    return pairs


def _make_repetitive_enum(intro: str, prefix: str, items: tuple[str, ...], suffix: str) -> str:
    """Gera uma enumeração mecânica e repetitiva em pt-PT limpo para contraste DPO anti-loop."""
    lines = [intro, ""]
    for idx, item in enumerate(items, start=1):
        lines.append(f"{idx}. **{prefix} {item}** ({suffix}).")
    lines.append("")
    lines.append(
        "Para além destas opções, existem ainda muitas outras variantes semelhantes dependendo do contexto, "
        "da preferência pessoal e da disponibilidade local."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Pares DPO anti-enumeração / fecho natural em listas abertas (v1.3)
#    `chosen`: resposta natural e equilibrada em pt-PT (4–6 exemplos bem escolhidos + fecho limpo).
#    `rejected`: enumeração mecânica/repetitiva de 14–16 itens com o mesmo molde sintático.
# ---------------------------------------------------------------------------
_ANTI_ENUM_DPO_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "ae_01",
        "lazer",
        "Que atividades ao ar livre posso fazer num parque urbano ao fim de semana?",
        "Num parque urbano podes facilmente combinar descanso com movimento: fazer uma caminhada ou corrida leve pelos trilhos, estender uma manta para ler ou fazer um piquenique, andar de bicicleta nas ciclovias ou jogar badminton e frisbee na relva. Muitos parques têm também equipamentos de manutenção física, zonas de parque infantil e quiosques para tomar um café ao sol.",
        _make_repetitive_enum(
            "Existem inúmeras atividades ao ar livre num parque urbano ao fim de semana:",
            "Atividade de",
            (
                "caminhada matinal", "caminhada ao meio-dia", "caminhada ao fim da tarde",
                "corrida ligeira", "corrida moderada", "corrida prolongada",
                "passeio de bicicleta", "passeio a pé", "passeio com o cão",
                "leitura no banco", "leitura na relva", "piquenique em família",
                "piquenique com amigos", "alongamentos na relva", "observação de aves",
            ),
            "se o tempo estiver agradável e o parque tiver espaço disponível",
        ),
    ),
    (
        "ae_02",
        "gastronomia",
        "Que queijos tradicionais portugueses vale a pena provar numa tábua?",
        "Para uma tábua equilibrada, combina texturas e intensidades diferentes: um Queijo da Serra da Estrela amanteigado, um Queijo de Azeitão cremoso, um Queijo de São Jorge com cura média e toque picante, um Queijo de Serpa de pasta mole e um Queijo de Nisa mais firme. Acompanha com pão alentejano, nozes e marmelada ou doce de abóbora.",
        _make_repetitive_enum(
            "Numa tábua de queijos tradicionais portugueses podes incluir as seguintes opções:",
            "Queijo tradicional de",
            (
                "Serra da Estrela novo", "Serra da Estrela curado", "Serra da Estrela velho",
                "Azeitão amanteigado", "Azeitão meio curado", "São Jorge três meses",
                "São Jorge sete meses", "São Jorge doze meses", "Serpa amanteigado",
                "Serpa curado", "Nisa curado", "Castelo Branco curado",
                "Rabaçal curado", "Évora seco", "Cabra transmontano",
            ),
            "se gostares de queijos regionais portugueses para servir numa tábua",
        ),
    ),
    (
        "ae_03",
        "viagem",
        "Que verificações básicas devo fazer ao automóvel antes de uma viagem longa?",
        "Antes de sair para estrada, confirma cinco pontos essenciais: a pressão e o estado do piso dos pneus (incluindo o suplente), os níveis de óleo do motor, líquido de refrigeração e limpa-para-brisas, o funcionamento de todas as luzes, o estado das escovas e a presença do triângulo e do colete refletor no habitáculo.",
        _make_repetitive_enum(
            "Antes de iniciar uma viagem longa de automóvel deves verificar todos os seguintes elementos:",
            "Verificação do estado de",
            (
                "pneu dianteiro esquerdo", "pneu dianteiro direito", "pneu traseiro esquerdo",
                "pneu traseiro direito", "pneu suplente", "nível de óleo do motor",
                "nível de líquido refrigerante", "nível de líquido dos travões", "nível de água do limpa-vidros",
                "faróis de médios", "faróis de máximos", "luzes de travagem",
                "luzes de mudança de direção", "escova dianteira esquerda", "escova dianteira direita",
            ),
            "se o veículo for utilizado numa deslocação longa em autoestrada ou estrada nacional",
        ),
    ),
    (
        "ae_04",
        "casa",
        "Que plantas de interior são fáceis de manter num apartamento com pouca luz?",
        "Se o apartamento recebe pouca luz direta, aposta em plantas resistentes como a zamioculca, a espada-de-são-jorge, o potos, o lírio-da-paz ou a aspidistra. Todas toleram bem zonas de meia-sombra e só precisam de regas moderadas quando a superfície do substrato estiver seca.",
        _make_repetitive_enum(
            "Para um apartamento com pouca luz natural existem várias plantas de interior resistentes:",
            "Planta de interior",
            (
                "zamioculca verde", "zamioculca anã", "espada-de-são-jorge alta",
                "espada-de-são-jorge anã", "potos verde", "potos dourado",
                "potos prateado", "lírio-da-paz pequeno", "lírio-da-paz grande",
                "aspidistra clássica", "filodendro trepador", "dracena marginal",
                "maranta tricolor", "calateia riscada", "samambaia de interior",
            ),
            "se a divisão tiver iluminação natural reduzida e temperatura estável",
        ),
    ),
    (
        "ae_05",
        "desporto",
        "Que desportos aquáticos são bons para iniciantes durante as férias de verão?",
        "Para quem está a começar, o stand-up paddle (SUP) e o caiaque em águas calmas são ótimas escolhas porque têm uma curva de aprendizagem rápida. Se preferires mar com ondas suaves, uma aula de iniciação ao surf ou ao bodyboard com instrutor é divertida e segura, enquanto o snorkeling permite explorar fundos marinhos quase sem equipamento técnico.",
        _make_repetitive_enum(
            "Durante as férias de verão existem muitos desportos aquáticos adequados a iniciantes:",
            "Modalidade aquática de",
            (
                "stand-up paddle em lagoa", "stand-up paddle em rio", "stand-up paddle em baía",
                "caiaque individual", "caiaque duplo", "canoagem de lazer",
                "surf de iniciação", "bodyboard em praia vigiada", "snorkeling junto à costa",
                "natação em águas abertas", "vela ligeira acompanhada", "windsurf básico",
                "remo de passeio", "gaivota a pedais", "hidroginástica na praia",
            ),
            "se a pessoa estiver a experimentar desportos aquáticos pela primeira vez",
        ),
    ),
    (
        "ae_06",
        "viagem",
        "Que documentos convém levar numa viagem pela União Europeia?",
        "Para viajar dentro da União Europeia, leva o Cartão de Cidadão válido (ou passaporte), o Cartão Europeu de Seguro de Doença (gratuito através da Segurança Social) e a carta de condução caso penses alugar carro. Convém também guardar os cartões de embarque e confirmações de alojamento no telemóvel, além de uma cópia digital dos documentos principais.",
        _make_repetitive_enum(
            "Numa viagem pela União Europeia deves levar contigo todos os seguintes documentos:",
            "Documento de",
            (
                "Cartão de Cidadão válido", "passaporte pessoal", "cópia do Cartão de Cidadão",
                "Cartão Europeu de Seguro de Doença", "apólice de seguro de viagem", "carta de condução europeia",
                "cartão de embarque de ida", "cartão de embarque de volta", "reserva do hotel",
                "comprovativo de aluguer de carro", "comprovativo de bilhetes de comboio", "comprovativo de bilhetes de museu",
                "contacto de emergência familiar", "contacto da embaixada", "cartão bancário principal",
            ),
            "se fores viajar para outro país membro da União Europeia",
        ),
    ),
    (
        "ae_07",
        "cozinha",
        "Que ingredientes básicos vale a pena ter sempre na despensa para cozinhar depressa?",
        "Com uma boa base de despensa resolves quase qualquer refeição em vinte minutos: azeite virgem extra, alho e cebola, arroz e massa, leguminosas em conserva (grão-de-bico e feijão), tomate pelado, atum ou sardinha em lata, ovos e algumas especiarias como pimentão-doce, orégãos e pimenta preta.",
        _make_repetitive_enum(
            "Para cozinhar refeições rápidas durante a semana deves manter na despensa estes ingredientes:",
            "Ingrediente de despensa:",
            (
                "azeite virgem extra", "vinagre de vinho", "sal fino",
                "sal grosso", "pimenta preta", "alho seco",
                "cebola amarela", "arroz agulha", "arroz carolino",
                "esparguete", "massa fusilli", "grão-de-bico cozido",
                "feijão encarnado", "tomate pelado em lata", "atum em conserva",
            ),
            "se quiseres preparar refeições rápidas sem ir às compras",
        ),
    ),
    (
        "ae_08",
        "educacao",
        "Que técnicas ajudam a estudar melhor para um exame sem passar a noite em branco?",
        "As estratégias com melhores resultados são a prática de recuperação (testares-te sem olhar para os apontamentos), o estudo espaçado ao longo de vários dias e a técnica de explicar a matéria em voz alta com palavras próprias. Trabalhar em blocos de 25 a 45 minutos com pausas curtas e dormir bem na véspera consolida muito mais a memória do que reler resumos toda a noite.",
        _make_repetitive_enum(
            "Para estudar de forma eficaz para um exame existem diversas técnicas recomendadas:",
            "Técnica de estudo de",
            (
                "leitura silenciosa", "leitura em voz alta", "sublinhado a cores",
                "resumo manuscrito", "resumo digital", "esquema em árvore",
                "mapa mental", "cartões de memória", "resolução de exames antigos",
                "explicação a colegas", "revisão matinal", "revisão noturna",
                "pausa de cinco minutos", "pausa de dez minutos", "silêncio absoluto",
            ),
            "se quiseres melhorar o teu desempenho na preparação para um exame",
        ),
    ),
    (
        "ae_09",
        "tecnologia",
        "Que hábitos simples ajudam a proteger as contas online contra acessos indevidos?",
        "Quatro hábitos eliminam a grande maioria dos riscos: usar palavras-passe únicas e longas guardadas num gestor de senhas, ativar a autenticação de dois fatores (de preferência por aplicação autenticadora em vez de SMS), manter o sistema operativo e o navegador atualizados, e desconfiar sempre de ligações urgentes recebidas por email ou mensagem.",
        _make_repetitive_enum(
            "Para protegeres todas as tuas contas online deves adotar rigorosamente estes procedimentos:",
            "Procedimento de segurança de",
            (
                "palavra-passe de email", "palavra-passe de banco", "palavra-passe de redes sociais",
                "palavra-passe de compras", "autenticação por código", "autenticação por chave",
                "atualização do navegador", "atualização do telemóvel", "atualização do portátil",
                "verificação de remetente", "verificação de hiperligações", "cópia de segurança semanal",
                "cópia de segurança mensal", "encerramento de sessão", "bloqueio automático de ecrã",
            ),
            "se quiseres evitar acessos não autorizados nas tuas contas digitais",
        ),
    ),
    (
        "ae_10",
        "casa",
        "Que pequenas ferramentas convém ter numa caixa básica lá em casa?",
        "Para resolver quase todas as pequenas reparações domésticas bastam uma chave de fendas e uma chave estrela (ou uma chave de pontas intercambiáveis), um martelo, um alicate universal, uma fita métrica, uma chave inglesa ajustável, x-ato, fita isoladora e um pequeno sortido de pregos, buchas e parafusos.",
        _make_repetitive_enum(
            "Uma caixa de ferramentas doméstica deve conter todos estes utensílios:",
            "Ferramenta doméstica:",
            (
                "chave de fendas pequena", "chave de fendas média", "chave de fendas grande",
                "chave estrela pequena", "chave estrela média", "chave estrela grande",
                "martelo de orelhas", "alicate universal", "alicate de pontas",
                "alicate de corte", "chave inglesa", "fita métrica",
                "nível de bolha", "x-ato retrátil", "fita isoladora preta",
            ),
            "se precisares de fazer pequenos arranjos e montagens em casa",
        ),
    ),
    (
        "ae_11",
        "saude",
        "Que sinais mostram que devo procurar um médico quando tenho uma constipação?",
        "A maioria das constipações melhora em cinco a sete dias com repouso e hidratação. Deves procurar avaliação médica se tiveres febre alta persistente por mais de três dias, falta de ar ou pieira, dor forte no peito, nos ouvidos ou na face, dificuldade em engolir líquidos ou agravamento súbito dos sintomas depois de pareceres estar a melhorar.",
        _make_repetitive_enum(
            "Deves consultar um médico perante uma constipação se surgirem os seguintes sinais:",
            "Sinal clínico de",
            (
                "febre ao primeiro dia", "febre ao segundo dia", "febre ao terceiro dia",
                "febre ao quarto dia", "tosse seca persistente", "tosse produtiva persistente",
                "dor de garganta ligeira", "dor de garganta intensa", "dor de cabeça frontal",
                "dor de ouvidos", "dor muscular generalizada", "cansaço excessivo",
                "falta de ar em repouso", "falta de ar ao caminhar", "perda de apetite prolongada",
            ),
            "se os sintomas da constipação não mostrarem sinais de melhoria",
        ),
    ),
    (
        "ae_12",
        "financas",
        "Que despesas mensais costumam pesar mais num orçamento familiar e merecem revisão?",
        "As maiores poupanças quase sempre vêm de rever quatro rubricas: habitação (prestação ou renda e seguros associados), telecomunicações e eletricidade (comparar tarifários anualmente), alimentação (planear ementas reduz o desperdício e as refeições fora) e subscrições digitais recorrentes que acabam por ficar sem uso.",
        _make_repetitive_enum(
            "Num orçamento familiar existem muitas categorias de despesas que deves analisar mensalmente:",
            "Despesa mensal de",
            (
                "renda ou prestação da casa", "seguro multirriscos", "seguro de vida",
                "eletricidade doméstica", "gás natural", "água municipal",
                "internet fixa", "telemóvel principal", "telemóvel secundário",
                "supermercado semanal", "refeições fora de casa", "combustível automóvel",
                "portagens mensais", "subscrições de vídeo", "subscrições de música",
            ),
            "se pretenderes controlar e reduzir os custos fixos do agregado familiar",
        ),
    ),
    (
        "ae_13",
        "cultura",
        "Que géneros literários posso explorar se quiser variar das novelas policiais?",
        "Se queres mudar de ritmo, experimenta o romance histórico (que mistura enredo envolvente com contexto real), a ficção científica especulativa, as coletâneas de contos curtos para leituras mais rápidas, a crónica literária ou biografias narrativas. Escolher um livro mais curto de um género novo costuma ser a forma mais fácil de descobrir novos autores.",
        _make_repetitive_enum(
            "Para variar das novelas policiais existem muitos outros géneros literários interessantes:",
            "Género literário de",
            (
                "romance histórico antigo", "romance histórico moderno", "romance contemporâneo",
                "ficção científica espacial", "ficção científica distópica", "fantasia épica",
                "fantasia urbana", "contos realistas", "contos fantásticos",
                "crónica quotidiana", "crónica de viagem", "biografia histórica",
                "autobiografia pessoal", "ensaio filosófico", "poesia lírica",
            ),
            "se quiseres experimentar leituras diferentes das histórias policiais habituais",
        ),
    ),
    (
        "ae_14",
        "natureza",
        "Que tipos de calçado e roupa convém levar para uma caminhada na serra no outono?",
        "No outono na serra o tempo muda depressa, por isso veste-te por camadas: uma camisola interior respirável, um polar leve e um corta-vento impermeável. Nos pés, botas ou ténis de trilho com boa aderência e meias técnicas que evitem bolhas fazem toda a diferença, sobretudo em pedra húmida e folhas caídas.",
        _make_repetitive_enum(
            "Para uma caminhada na serra durante o outono deves levar o seguinte vestuário e calçado:",
            "Peça de equipamento:",
            (
                "camisola interior fina", "camisola interior térmica", "camisola de algodão",
                "polar leve", "polar grosso", "casaco corta-vento",
                "casaco impermeável", "calças de caminhada", "calças impermeáveis",
                "meias de lã", "meias sintéticas", "botas de montanha",
                "ténis de trilho", "gorro quente", "luvas leves",
            ),
            "se fores percorrer trilhos de serra com tempo fresco ou húmido",
        ),
    ),
    (
        "ae_15",
        "cozinha",
        "Que frutos secos e sementes funcionam bem para juntar a iogurte natural ou papas de aveia?",
        "Nozes, amêndoas laminadas e avelãs dão crocância e gordura saudável, enquanto sementes de chia, linhaça moída ou sementes de abóbora acrescentam fibra e textura sem dominar o sabor. Se quiseres um toque ligeiramente doce sem açúcar refinado, combina-os com canela e fruta fresca da época ou um fio de mel.",
        _make_repetitive_enum(
            "Podes enriquecer iogurte natural ou papas de aveia com os seguintes frutos secos e sementes:",
            "Complemento nutritivo de",
            (
                "nozes picadas", "nozes inteiras", "amêndoas com pele",
                "amêndoas laminadas", "avelãs torradas", "avelãs cruas",
                "cajus naturais", "pistácios descascados", "pinhões tostados",
                "sementes de chia", "sementes de linhaça dourada", "sementes de linhaça castanha",
                "sementes de abóbora", "sementes de girassol", "sementes de sésamo",
            ),
            "se quiseres adicionar crocância e nutrientes ao pequeno-almoço",
        ),
    ),
    (
        "ae_16",
        "trabalho",
        "Que boas práticas tornam uma reunião de equipa mais curta e produtiva?",
        "Uma boa reunião começa antes da hora marcada: definir uma ordem de trabalhos clara com dois ou três pontos concretos e convidar apenas quem precisa mesmo de decidir ou contribuir. Durante a conversa, controla o tempo por tópico e termina sempre nos últimos cinco minutos a confirmar ações, responsáveis e prazos.",
        _make_repetitive_enum(
            "Para tornar uma reunião de equipa mais produtiva deves seguir todas estas boas práticas:",
            "Prática de reunião:",
            (
                "definir objetivo principal", "definir objetivos secundários", "enviar agenda com antecedência",
                "confirmar lista de convidados", "preparar documentos de apoio", "começar exatamente a horas",
                "nomear moderador", "nomear quem tira notas", "limitar intervenções longas",
                "evitar distrações no telemóvel", "evitar distrações no email", "registar decisões tomadas",
                "atribuir responsáveis", "definir prazos claros", "enviar resumo por escrito",
            ),
            "se quiseres que a reunião da equipa decorra sem atrasos nem dispersão",
        ),
    ),
    (
        "ae_17",
        "casa",
        "Que medidas simples ajudam a manter a casa fresca no verão sem ligar logo o ar condicionado?",
        "Fecha persianas e cortinas nas janelas expostas ao sol durante as horas de maior calor e abre as janelas de lados opostos da casa à noite ou de madrugada para criar ventilação cruzada. Reduzir o uso do forno à tarde, usar lâmpadas LED e colocar uma ventoinha a circular o ar fresco noturno também baixa bastante a temperatura interior.",
        _make_repetitive_enum(
            "Para manter a habitação mais fresca durante o verão existem várias medidas práticas:",
            "Medida de arrefecimento:",
            (
                "fechar persianas da sala", "fechar persianas dos quartos", "fechar cortinas opacas",
                "abrir janelas de madrugada", "abrir janelas à noite", "criar corrente de ar",
                "desligar o forno à tarde", "desligar eletrodomésticos em espera", "substituir lâmpadas antigas",
                "usar ventoinha de pé", "usar ventoinha de teto", "colocar toldo na varanda",
                "usar lençóis de algodão leve", "manter portas interiores abertas", "regar plantas da varanda à noite",
            ),
            "se quiseres reduzir o calor dentro de casa nos dias quentes de verão",
        ),
    ),
    (
        "ae_18",
        "mobilidade",
        "Que alternativas existem para me deslocar numa cidade portuguesa sem usar carro próprio?",
        "Nas áreas metropolitanas de Lisboa e Porto tens metro, autocarros urbanos, comboios suburbanos e passes mensais integrados como o Navegante ou o Andante. Para trajetos mais curtos, bicicletas partilhadas, caminhar ou combinar transportes públicos com táxi ou TVDE nos horários noturnos costuma ser mais económico e evita a procura de estacionamento.",
        _make_repetitive_enum(
            "Para te deslocares numa cidade portuguesa sem automóvel próprio tens estas alternativas:",
            "Alternativa de mobilidade:",
            (
                "autocarro urbano diurno", "autocarro urbano noturno", "metro de superfície",
                "metro subterrâneo", "comboio suburbano", "elétrico histórico",
                "barco fluvial", "bicicleta própria", "bicicleta partilhada",
                "bicicleta elétrica", "trotinete partilhada", "deslocação a pé",
                "táxi tradicional", "serviço TVDE", "boleia partilhada",
            ),
            "se quiseres circular na cidade sem depender de estacionamento",
        ),
    ),
    (
        "ae_19",
        "animais",
        "Que cuidados básicos devo preparar antes de adotar um gato pela primeira vez?",
        "Antes de trazeres o gato para casa, prepara uma caixa de areia num local sossegado, comedouro e bebedouro afastados da areia, ração adequada à idade, um arranhador resistente e uma transportadora segura. Marca também uma consulta veterinária inicial para desparasitação, vacinação e colocação do microchip obrigatório.",
        _make_repetitive_enum(
            "Antes de adotares um gato pela primeira vez deves providenciar todos os seguintes cuidados:",
            "Preparação essencial de",
            (
                "caixa de areia aberta", "caixa de areia fechada", "areia aglomerante",
                "pá para limpar areia", "taça de comida", "taça de água",
                "fonte de água", "ração seca adequada", "comida húmida complementar",
                "arranhador vertical", "arranhador horizontal", "cama acolchoada",
                "transportadora rígida", "consulta veterinária inicial", "identificação por microchip",
            ),
            "se fores acolher um gato novo em casa pela primeira vez",
        ),
    ),
    (
        "ae_20",
        "musica",
        "Que instrumentos musicais são mais acessíveis para um adulto começar a aprender do zero?",
        "O teclado ou piano digital e o uquelele são dos mais gratificantes no início porque produzem som limpo logo na primeira semana e ajudam a perceber acordes e ritmo depressa. A guitarra acústica ou clássica também é muito versátil e tem recursos abundantes, embora exija algumas semanas de prática até os dedos ganharem resistência nas cordas.",
        _make_repetitive_enum(
            "Para um adulto que deseja iniciar a aprendizagem musical do zero existem vários instrumentos:",
            "Instrumento para iniciantes:",
            (
                "piano acústico", "piano digital", "teclado portátil",
                "uquelele soprano", "uquelele concerto", "uquelele tenor",
                "guitarra clássica", "guitarra acústica", "guitarra elétrica",
                "baixo elétrico", "flauta de bisel", "harmónica diatónica",
                "cajón acústico", "bateria eletrónica", "kalimba de polegar",
            ),
            "se fores um adulto a aprender música sem experiência anterior",
        ),
    ),
)


def build_anti_enumeration_dpo_pairs() -> list[dict[str, Any]]:
    """Devolve 20 pares DPO de fecho limpo anti-enumeração (`pillar="anti_enumeration"`, `apache-2.0`)."""
    pairs: list[dict[str, Any]] = []
    for pid, domain, question, chosen_txt, rejected_txt in _ANTI_ENUM_DPO_SPECS:
        pairs.append(
            {
                "id": f"dpo_antienum_{pid}",
                "pillar": "anti_enumeration",
                "domain": domain,
                "turn_number": 1,
                "prompt": [
                    {"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                "chosen": [{"role": "assistant", "content": chosen_txt}],
                "rejected": [{"role": "assistant", "content": rejected_txt}],
                "chosen_pt_br_score": 0.0,
                "rejected_pt_br_score": 0.0,
                "source": "camoes_concise_pt",
                "license": "apache-2.0",
            }
        )
    return pairs
