"""Catálogo original (Apache-2.0) de pares DPO de conversa quotidiana natural pt-PT vs pt-BR.

Desenhado para a `CAMÕES-v1.3-BF16` após a auditoria de traces:
- Zero comentários meta-linguísticos ("Em PT-PT diz-se...", aspas `«...»`, explicações de dialeto).
- Respostas naturais, diretas e concisas (`~40–105` palavras, 0 listas extensas) em Português Europeu
  (`chosen`) vs variantes equivalentes com léxico/sintaxe pt-BR natural (`rejected`).
- Zero sobreposição com prompts de `P3B3` ou `pt_c` e zero uso de regras `HELD_OUT_RULES`.
- Todo o conteúdo é autoria original do Projeto CAMÕES sob licença `apache-2.0`.
"""

from __future__ import annotations

from typing import Any

from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT

# (id, domain, user_prompt, chosen_pt_pt, rejected_pt_br)
_NATURAL_PT_DPO_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "np_01",
        "automovel",
        "Como devo organizar as malas no carro para uma viagem em família?",
        "Coloca primeiro as malas mais pesadas encostadas ao fundo da bagageira, bem centradas para manter o equilíbrio do carro. Por cima e nos lados arruma os sacos mais leves e deixa o triângulo e o colete num sítio acessível sem teres de tirar tudo para fora.",
        "Coloque primeiro as malas mais pesadas encostadas no fundo do porta-malas, bem centralizadas para manter o equilíbrio do carro. Por cima e nos cantos, você está organizando os sacos mais leves e deixando o triângulo e o colete em um local acessível.",
    ),
    (
        "np_02",
        "aviacao",
        "Porque é que nos aviões pedem para abrir as persianas das janelas antes de levantar voo?",
        "Durante a descolagem e a aterragem, abrir as persianas permite que os passageiros e a tripulação vejam imediatamente o exterior caso haja alguma emergência. Também ajuda os olhos a adaptarem-se à luz natural lá fora, o que facilita uma evacuação rápida.",
        "Durante a decolagem e a aterrissagem, abrir as persianas permite que os passageiros e a tripulação estejam vendo imediatamente o exterior caso haja alguma emergência. Também ajuda os olhos a se adaptarem à luz natural lá fora, facilitando uma evacuação rápida.",
    ),
    (
        "np_03",
        "cozinha",
        "Como posso conservar ervas frescas durante mais dias depois de as comprar?",
        "Lava e seca muito bem as ervas, embrulha-as num pano limpo ou papel de cozinha ligeiramente húmido e guarda-as numa caixa fechada no frigorífico. Evita deixá-las encostadas ao fundo da prateleira, onde o frio excessivo queima as folhas.",
        "Lave e seque muito bem as ervas, embrulhe elas em um pano limpo ou papel-toalha levemente úmido e guarde em um pote fechado na geladeira. Evite deixar encostado no fundo da prateleira, onde o frio excessivo queima as folhas.",
    ),
    (
        "np_04",
        "casa",
        "O que devo fazer primeiro se detetar humidade perto dos tubos debaixo do lava-loiça?",
        "Fecha logo a torneira de segurança desse ponto ou a torneira geral de água e seca bem a zona com um pano para perceber de onde vem a fuga de água. Se o problema estiver numa junta gasta da canalização, chama um canalizador antes que o móvel inche.",
        "Feche logo o registro desse ponto ou o registro geral de água e seque bem a área com um pano para perceber de onde está vindo o vazamento. Se o problema estiver em uma junta gasta do encanamento, chame um encanador antes que o móvel estrague.",
    ),
    (
        "np_05",
        "casa",
        "Como posso evitar mau cheiro nos ralos da casa de banho no verão?",
        "Deita periodicamente água bem quente com um pouco de bicarbonato de sódio e vinagre pelos ralos da casa de banho para soltar gorduras e restos de sabonete. Se um ralo estiver seco por pouco uso, deixa correr água durante meio minuto para encher o sifão.",
        "Jogue periodicamente água bem quente com um pouco de bicarbonato de sódio e vinagre pelos ralos do banheiro para soltar gorduras e restos de sabonete. Se um ralo estiver seco por pouco uso, deixe correndo água por meio minuto para encher o sifão.",
    ),
    (
        "np_06",
        "higiene",
        "Qual é a quantidade certa de produto para lavar o cabelo sem deixar resíduos?",
        "Para a maioria dos cabelos basta uma quantidade de champô do tamanho de uma noz, aplicada primeiro nas mãos e massajada suavemente no couro cabeludo. Enxagua bem com água morna, porque a água demasiado quente resseca a pele e aumenta a oleosidade.",
        "Para a maioria dos cabelos basta uma quantidade de shampoo do tamanho de uma moeda, aplicada primeiro nas mãos e massageada suavemente no couro cabeludo. Enxágue bem com água morna, porque você está ressecando a pele se usar água quente demais.",
    ),
    (
        "np_07",
        "cozinha",
        "Como consigo fazer um molho cremoso para massa sem usar queijo em excesso?",
        "Refoga alho e cebola em azeite, junta natas frescas em lume brando e acrescenta meia concha da água da cozedura da massa para ligar o molho. Um pouco de noz-moscada, pimenta preta e raspas de limão dão sabor intenso sem precisar de muito queijo.",
        "Refogue alho e cebola no azeite, junte creme de leite em fogo baixo e acrescente meia concha da água do cozimento do macarrão para engrossar o molho. Um pouco de noz-moscada e pimenta-do-reino dão sabor intenso sem precisar de muito queijo.",
    ),
    (
        "np_08",
        "cozinha",
        "Como devo cozinhar courgette na frigideira para não ficar empapada?",
        "Corta a courgette em rodelas médias, seca-a ligeiramente com papel de cozinha e salteia-a em azeite bem quente sem encher demasiado a frigideira. Tempera com sal apenas no final, já que o sal puxa a água para fora e faz o legume cozer em vez de dourar.",
        "Corte a abobrinha em rodelas médias, seque ela levemente com papel-toalha e refogue no azeite bem quente sem lotar a frigideira. Tempere com sal apenas no final, já que o sal está puxando a água para fora e fazendo o legume cozinhar em vez de dourar.",
    ),
    (
        "np_09",
        "alimentacao",
        "É melhor beber sumo de laranja natural ou comer a fruta inteira ao pequeno-almoço?",
        "Comer a laranja inteira ao pequeno-almoço é mais saciante porque mantém toda a fibra, o que desacelera a absorção do açúcar. O sumo natural continua a ser uma boa opção ocasional, mas usa duas ou três peças de fruta num único copo sem a mesma fibra.",
        "Comer a laranja inteira no café da manhã é mais saciante porque mantém toda a fibra, desacelerando a absorção do açúcar. O suco natural continua sendo uma boa opção ocasional, mas você está consumindo duas ou três frutas em um único copo.",
    ),
    (
        "np_10",
        "sobremesas",
        "Como evito que um gelado caseiro fique cheio de cristais de gelo no congelador?",
        "Arrefece bem a base no frigorífico antes de a congelar e mexe o preparado de trinta em trinta minutos nas primeiras duas horas se não tiveres sorveteira. Guardar o gelado num recipiente baixo com película aderente encostada à superfície também reduz o gelo.",
        "Esfrie bem a base na geladeira antes de congelar e mexa o preparo a cada trinta minutos nas primeiras duas horas se você não tiver sorveteira. Guardar o sorvete em um pote baixo com plástico filme encostado na superfície também está reduzindo o gelo.",
    ),
    (
        "np_11",
        "transportes",
        "Vale a pena ir de comboio ou de autocarro numa viagem entre Lisboa e o Porto?",
        "O comboio costuma ser mais confortável e previsível, sobretudo o Alfa Pendular ou o Intercidades, porque não depende do trânsito nas entradas das cidades. Já o autocarro expresso tende a ser mais barato quando compras bilhete perto da data e tem horários muito frequentes.",
        "O trem costuma ser mais confortável e previsível porque você não está dependendo do trânsito nas entradas das cidades. Já o ônibus rodoviário tende a ser mais barato quando você compra a passagem perto da data e tem horários muito frequentes.",
    ),
    (
        "np_12",
        "praia",
        "Como devo cuidar do fato de banho depois de ir à piscina para não perder elasticidade?",
        "Passa o fato de banho por água doce fria logo que saias da piscina para remover o cloro antes que ataque as fibras de elastano. Espreme suavemente sem torcer e deixa secar à sombra, longe de aquecedores ou sol direto intenso.",
        "Passe o maiô ou a sunga em água doce fria logo que você sair da piscina para remover o cloro antes que estrague as fibras. Esprema suavemente sem torcer e deixe secando na sombra, longe do sol direto intenso.",
    ),
    (
        "np_13",
        "cozinha",
        "Que ideias simples há para levar um lanche salgado para o trabalho?",
        "Podes preparar uma sandes de pão escuro com queijo fresco, tomate e orégãos, ou uma sandes de fiambre e alface embalada em papel vegetal para não amolecer o pão. Outra alternativa prática são ovos cozidos com palitos de cenoura e húmus numa caixa térmica.",
        "Você pode preparar um sanduíche de pão integral com queijo fresco, tomate e orégano, ou um sanduíche de presunto e alface embrulhado para não amolecer. Outra alternativa prática são ovos cozidos com cenoura e homus em um pote na geladeira do trabalho.",
    ),
    (
        "np_14",
        "condominio",
        "Quem devo contactar se a luz das escadas do prédio deixar de funcionar?",
        "Deves avisar a administração do condomínio, que é responsável pela manutenção das zonas comuns do prédio e por acionar um eletricista se não for apenas uma lâmpada fundida. Regista o aviso por email ou mensagem para ficar documentado.",
        "Você deve avisar o síndico do prédio, que é responsável pela manutenção das áreas comuns e por estar chamando um eletricista se não for apenas uma lâmpada queimada. Registre o aviso por email ou mensagem para ficar documentado.",
    ),
    (
        "np_15",
        "cozinha",
        "O que faço se começar a sair muito fumo do forno enquanto estou a assar comida?",
        "Desliga imediatamente o forno, liga o exaustor na potência máxima e abre uma janela próxima para arejar a cozinha. Mantém a porta do forno fechada durante uns instantes se houver gordura a arder lá dentro, para não alimentar uma chama com oxigénio.",
        "Desligue imediatamente o forno, ligue a coifa na potência máxima e abra uma janela próxima para ventilar a cozinha se estiver saindo muita fumaça. Mantenha a porta fechada se tiver gordura pegando fogo lá dentro para não aumentar a fumaça.",
    ),
    (
        "np_16",
        "tecnologia",
        "Como posso limpar o ecrã do telemóvel sem riscar o vidro?",
        "Desliga o telemóvel e passa suavemente um pano de microfibra seco em movimentos circulares. Se houver marcas de gordura difíceis, humedece ligeiramente o pano com água destilada ou álcool isopropílico a 70%, nunca pulverizando diretamente sobre o ecrã.",
        "Desligue o celular e passe suavemente um pano de microfibra seco na tela em movimentos circulares. Se tiver marcas de gordura difíceis, umedeça levemente o pano com álcool isopropílico, nunca borrifando diretamente na tela do celular.",
    ),
    (
        "np_17",
        "automovel",
        "Como sei se está na altura de trocar as pastilhas dos travões do carro?",
        "Os sinais mais comuns são um chiar metálico agudo ao travar, o pedal ficar mais fundo do que o habitual ou o carro precisar de mais distância para parar. Se notares vibração no volante durante a travagem, leva o automóvel à oficina sem adiar.",
        "Os sinais mais comuns são um barulho metálico agudo ao frear, o pedal do freio ficar mais fundo do que o normal ou o carro precisar de mais distância para parar. Se você estiver sentindo vibração no volante ao frear, leve o carro para a oficina.",
    ),
    (
        "np_18",
        "estrada",
        "O que devo fazer se o carro avariar na autoestrada?",
        "Liga logo os quatro piscas, encosta o mais à direita possível na berma e veste o colete refletor antes de saíres do veículo. Coloca o triângulo de sinalização à distância regulamentar, afasta-te para trás das guardas de segurança e chama a assistência em viagem.",
        "Ligue logo o pisca-alerta, encoste o mais à direita possível no acostamento e vista o colete refletor antes de sair do carro. Coloque o triângulo na pista, fique afastado atrás da mureta e esteja chamando o guincho ou a assistência.",
    ),
    (
        "np_19",
        "cozinha",
        "Posso usar azeite para fazer um refogado ou perde as propriedades?",
        "Sim, o azeite virgem extra aguenta muito bem temperaturas de refogado doméstico em lume brando ou médio. O segredo é não o deixar aquecer até deitar fumo, juntando a cebola e o alho logo que fique quente e fluido.",
        "Sim, o azeite aguenta bem temperaturas de refogado em fogo baixo ou médio. O segredo é você não estar deixando o azeite esquentar até soltar fumaça, colocando a cebola e o alho assim que ele ficar quente.",
    ),
    (
        "np_20",
        "roupa",
        "Como consigo deslizar um fecho éclair de casaco que ficou preso no tecido?",
        "Não puxes com força para não partir os dentes do fecho éclair. Tenta soltar devagar o tecido preso pelos lados e passa a ponta de um lápis de grafite ou um pouco de sabão seco nos dentes metálicos para lubrificar e destravar o cursor.",
        "Não puxe com força para não quebrar os dentes do zíper. Tente soltar devagar o tecido preso e passe um lápis ou um pouco de sabão seco nos dentes do zíper para estar lubrificando e destravando.",
    ),
    (
        "np_21",
        "casa",
        "Que cuidados devo ter ao limpar a sanita com lixívia?",
        "Nunca mistures lixívia com amoníaco, vinagre ou outros produtos ácidos, porque libertam gases tóxicos muito perigosos. Usa luvas, mantém a janela ou o extrator da casa de banho ligados e deixa atuar apenas alguns minutos antes de puxar o autoclismo.",
        "Nunca misture água sanitária com vinagre ou outros produtos ácidos no vaso sanitário, pois eles estão liberando gases tóxicos perigosos. Use luvas, deixe o banheiro ventilado e espere alguns minutos antes de dar a descarga.",
    ),
    (
        "np_22",
        "roupa",
        "Que tipo de ténis devo escolher para começar a correr no alcatrão?",
        "Procura uns ténis de corrida com bom amortecimento na sola e espaço de meio centímetro à frente dos dedos, porque o pé incha durante o treino. Experimenta-os ao fim do dia com as meias que vais usar e ajusta bem os atacadores sem apertar o peito do pé.",
        "Procure um tênis de corrida com bom amortecimento no solado e folga na frente dos dedos, pois o pé está inchando durante o treino. Experimente no fim do dia com as meias certas e ajuste bem o cadarço sem apertar demais.",
    ),
    (
        "np_23",
        "cozinha",
        "Como devo lavar brócolos e alho-francês antes de os pôr na sopa?",
        "Separa os raminhos dos brócolos e deixa-os uns minutos em água fria com um fio de vinagre antes de passar por água corrente. No alho-francês, abre-o ao meio no sentido do comprimento e lava bem entre as folhas interiores, onde costuma ficar terra.",
        "Separe os floretes do brócolis e deixe alguns minutos na água antes de enxaguar. No alho-poró, corte ele ao meio no sentido do comprimento e lave bem entre as camadas internas, onde geralmente está ficando terra.",
    ),
    (
        "np_24",
        "frutas",
        "Como escolher um ananás maduro no supermercado?",
        "Cheira a base do ananás: deve ter um aroma doce e agradável, sem cheiro a fermentado. A casca deve ter tom dourado na parte inferior, sentir-se pesado para o tamanho e ceder muito ligeiramente ao pressionar com o polegar.",
        "Cheire a base do abacaxi: ele precisa estar tendo um aroma doce e agradável, sem cheiro forte de fermentado. A casca deve ficar dourada embaixo, o abacaxi deve parecer pesado e ceder levemente quando você aperta.",
    ),
    (
        "np_25",
        "viagem",
        "O que nunca devo colocar na bagagem de porão quando viajo de avião?",
        "Nunca despaches na bagagem de porão baterias de lítio soltas, carregadores portáteis (powerbanks), documentos de identificação, medicamentos essenciais nem objetos frágeis de valor. Leva tudo isso na bagagem de mão, tanto por normas de segurança aérea como para evitar prejuízos em caso de extravio.",
        "Nunca despache na mala despachada baterias de lítio soltas, carregadores portáteis, documentos, remédios essenciais nem eletrônicos caros. Leve tudo na bagagem de mão na decolagem, tanto por segurança quanto para evitar problemas se a mala sumir.",
    ),
    (
        "np_26",
        "desporto",
        "Como funciona o desempate numa eliminatória de futebol quando o jogo termina empatado?",
        "Quando o tempo regulamentar termina empatado numa eliminatória a um só jogo, disputam-se normalmente duas partes de quinze minutos de prolongamento. Se a igualdade se mantiver no final desse período, o vencedor decide-se no desempate por grandes penalidades.",
        "Quando o tempo normal termina empatado em um mata-mata de jogo único, os times estão jogando uma prorrogação com dois tempos de quinze minutos. Se o empate continuar no fim da prorrogação, o vencedor é decidido nos pênaltis.",
    ),
    (
        "np_27",
        "cozinha",
        "Qual é a diferença entre usar orégãos secos e frescos na pizza caseira?",
        "Os orégãos secos têm um sabor mais concentrado e resistem melhor ao calor forte do forno, podendo ir diretamente sobre o molho de tomate antes de cozer. Já os orégãos frescos são mais delicados e ficam melhor polvilhados assim que a pizza sai do forno.",
        "O orégano seco tem sabor mais concentrado e aguenta melhor o calor do forno sobre o molho de tomate. Já o orégano fresco é mais delicado e você deve estar jogando por cima apenas quando a pizza sair do forno.",
    ),
    (
        "np_28",
        "casa",
        "Como posso reduzir o mau cheiro no caixote do lixo da cozinha?",
        "Lava o balde do lixo uma vez por semana com água morna e detergente, seca-o bem e coloca uma colher de bicarbonato de sódio no fundo antes de pôr o saco novo. Separar restos orgânicos húmidos e levá-los com mais frequência ao contentor também resolve quase todo o odor.",
        "Lave a lixeira da cozinha uma vez por semana com água e sabão, seque bem e coloque bicarbonato de sódio no fundo antes de colocar o saco. Estar separando os restos orgânicos e jogando fora com mais frequência resolve quase todo o cheiro.",
    ),
    (
        "np_29",
        "restauracao",
        "É obrigatório deixar gorjeta num restaurante em Portugal?",
        "Não é obrigatório deixar gorjeta em Portugal, porque o serviço já está incluído nos preços da ementa. Ainda assim, se o atendimento do empregado de mesa tiver sido particularmente simpático ou atencioso, é comum arredondar a conta ou deixar cerca de 5% a 10%.",
        "Não é obrigatório deixar gorjeta, pois o serviço já está incluído no cardápio. Mesmo assim, se o atendimento do garçom tiver sido muito bom, você pode estar arredondando a conta ou deixando cerca de 10%.",
    ),
    (
        "np_30",
        "vestuario",
        "O que devo vestir para uma entrevista de emprego num escritório formal no inverno?",
        "Um fato escuro bem cortado com camisa lisa e sapatos fechados é a escolha mais segura num ambiente formal. Se o código for ligeiramente menos rígido, umas calças de tecido com blazer e uma camisola fina de malha por baixo mantêm uma apresentação cuidada e confortável.",
        "Um terno escuro bem cortado com camisa lisa e sapato social é a escolha mais segura. Se o ambiente for menos formal, calças sociais com blazer e um suéter fino por baixo também estão passando uma ótima impressão.",
    ),
    (
        "np_31",
        "informatica",
        "Porque é que o meu portátil fica muito lento quando abro muitos separadores no navegador?",
        "Cada separador aberto consome memória RAM e ciclos de processador, especialmente páginas com vídeo ou aplicações web pesadas. Fechar os separadores que não estás a usar, ativar o modo de suspensão de separadores nas definições e reiniciar o portátil de vez em quando melhora logo a fluidez.",
        "Cada aba aberta no navegador está consumindo memória RAM e processamento do notebook, principalmente sites com vídeos. Fechar as abas que você não está usando e reiniciar o notebook de vez em quando melhora logo a velocidade.",
    ),
    (
        "np_32",
        "transito",
        "O que devo fazer quando me aproximo de uma passadeira e há um peão à espera?",
        "Abranda com antecedência e para completamente antes da passadeira para deixar o peão atravessar em segurança. Olha também pelos espelhos retrovisores para verificar se o veículo atrás de ti está a travar e nunca ultrapasses outro carro parado junto à passadeira.",
        "Reduza a velocidade com antecedência e pare completamente antes da faixa de pedestres para deixar o pedestre atravessar. Olhe nos retrovisores para ver se o carro de trás está freando e nunca ultrapasse outro veículo parado na faixa.",
    ),
    (
        "np_33",
        "cozinha",
        "Como consigo fazer uma chávena de chá verde sem ficar amargo?",
        "Evita usar água a ferver, porque queima as folhas e liberta taninos amargos. Deixa a água arrefecer durante cerca de dois minutos após a fervura (até aos 75–80 °C) e faz uma infusão curta de dois a três minutos na chávena ou no bule.",
        "Evite usar água fervendo porque ela está queimando as folhas e deixando o chá amargo. Espere a água esfriar uns dois minutos depois de ferver e faça uma infusão curta de dois a três minutos na xícara.",
    ),
    (
        "np_34",
        "trabalho",
        "Como devo responder a um colega que me pediu ajuda quando estou sem tempo?",
        "Sê transparente e educado: diz-lhe que neste momento estás a terminar uma tarefa prioritária, mas indica uma hora concreta em que podes ajudá-lo. Assim evitas atrasar o teu trabalho sem o deixares sem resposta.",
        "Seja transparente e educado: diga para ele que agora você está terminando uma tarefa urgente, mas dê um horário concreto em que pode estar ajudando ele. Assim você não atrasa o seu trabalho e não deixa ele sem resposta.",
    ),
    (
        "np_35",
        "compras",
        "Posso devolver um artigo comprado online se mudar de ideias?",
        "Nas compras à distância na União Europeia tens, por regra, catorze dias seguidos após receberes a encomenda para exercer o direito de livre resolução sem precisar de justificação. Basta avisar a loja por escrito e devolver o artigo em bom estado, exceto produtos personalizados ou perecíveis.",
        "Nas compras pela internet você tem o direito de arrependimento e pode estar devolvendo o produto se mudar de ideia. Basta avisar a loja por escrito e enviar o item de volta em bom estado, exceto se for personalizado.",
    ),
    (
        "np_36",
        "saude",
        "O que ajuda a aliviar dores musculares no dia seguinte a um treino intenso?",
        "Faz uma caminhada ligeira ou alongamentos suaves para ativar a circulação, bebe bastante água e garante boas horas de sono, que é quando o músculo recupera melhor. Um banho morno também ajuda a relaxar a tensão acumulada.",
        "Faça uma caminhada leve ou alongamentos suaves para ativar a circulação, beba bastante água e durma bem, pois você está recuperando o músculo durante o sono. Um banho morno também está ajudando a relaxar a tensão.",
    ),
    (
        "np_37",
        "financas",
        "Qual é a vantagem de ter uma conta poupança separada da conta à ordem?",
        "Separar o dinheiro da poupança da conta à ordem reduz a tentação de gastar esse valor nas despesas do dia a dia e torna mais fácil acompanhar quanto já acumulaste para o fundo de emergência. Programar uma transferência automática no dia em que recebes o ordenado ajuda a manter a disciplina.",
        "Separar o dinheiro da poupança da conta corrente diminui a tentação de você estar gastando esse valor no dia a dia e facilita acompanhar seu fundo de emergência. Programar uma transferência automática quando cai o salário ajuda muito.",
    ),
    (
        "np_38",
        "escrita",
        "Quando devo usar 'a gente' ou 'nós' num email profissional?",
        "Num email profissional usa sempre 'nós', porque 'a gente' é uma expressão coloquial adequada apenas a conversa informal. Escrever 'nós analisámos a proposta' ou 'enviamos hoje o relatório' soa muito mais claro e profissional.",
        "Em um email profissional você deve estar usando 'nós', pois 'a gente' é coloquial. Escrever 'nós analisamos a proposta' ou 'estamos enviando o relatório hoje' soa bem mais claro e profissional.",
    ),
    (
        "np_39",
        "cozinha",
        "Como sei se um ovo ainda está fresco antes de o partir?",
        "Coloca o ovo num copo alto com água fria: se ficar deitado no fundo está bem fresco; se ficar inclinado ainda serve, mas convém consumi-lo em breve; se flutuar à superfície é melhor deitá-lo fora porque já acumulou demasiado ar no interior.",
        "Coloque o ovo em um copo alto com água fria da geladeira: se ele ficar no fundo está fresco; se ficar inclinado ainda dá para usar logo; mas se você estiver vendo o ovo boiar na superfície, é melhor jogar fora.",
    ),
    (
        "np_40",
        "jardim",
        "Com que frequência devo regar vasos de ervas aromáticas na varanda?",
        "Não sigas um calendário rígido: toca na terra com o dedo a dois centímetros de profundidade e rega apenas quando a sentires seca. Em dias quentes de verão pode ser preciso regar quase todos os dias ao início da manhã ou ao fim da tarde, garantindo que o vaso drena bem o excesso de água.",
        "Não siga um calendário fixo: coloque o dedo na terra e regue só quando estiver sentindo ela seca. No verão quente você pode estar regando quase todo dia de manhã cedo ou no fim da tarde, garantindo boa drenagem.",
    ),
    (
        "np_41",
        "viagem",
        "Que cuidados devo ter ao usar o cartão bancário no estrangeiro fora da zona euro?",
        "Sempre que o terminal perguntar se queres pagar em euros ou na moeda local, escolhe a moeda local para evitares taxas de câmbio desfavoráveis do terminal. Antes de viajar, confirma na aplicação do teu banco se há comissões por pagamento ou levantamento em moeda estrangeira.",
        "Sempre que a maquininha perguntar se você quer pagar em euros ou na moeda local, escolha a moeda local para não estar pagando taxas ruins. Antes da viagem, confira no aplicativo do seu banco se tem tarifas extras.",
    ),
    (
        "np_42",
        "tecnologia",
        "Vale a pena fechar todas as aplicações em segundo plano no telemóvel para poupar bateria?",
        "Normalmente não: nos sistemas operativos modernos, as aplicações em segundo plano ficam suspensas sem consumir quase energia, e fechá-las constantemente obriga o telemóvel a recarregá-las do zero, gastando mais bateria. Só compensa forçar o fecho se uma aplicação estiver bloqueada ou a consumir energia anormalmente.",
        "Geralmente não vale a pena: no celular moderno os aplicativos em segundo plano ficam suspensos quase sem gastar energia, e fechar eles toda hora faz o celular estar recarregando tudo do zero. Só feche se algum aplicativo travar.",
    ),
    (
        "np_43",
        "casa",
        "Como tiro manchas de gordura fresca de uma camisola antes de ir à máquina?",
        "Polvilha logo pó de talco ou amido de milho sobre a nódoa para absorver o excesso de gordura, espera quinze minutos e sacode suavemente. Depois aplica uma gota de detergente da loiça sobre a mancha, esfrega com cuidado e lava a camisola normalmente na máquina.",
        "Coloque logo talco ou amido de milho na mancha porque ele está absorvendo a gordura, espere quinze minutos e tire o excesso. Depois passe uma gota de detergente de louça na mancha, esfregue devagar e lave a camiseta normalmente.",
    ),
    (
        "np_44",
        "cozinha",
        "Como evitar que o arroz branco fique empapado no tacho?",
        "Lava o arroz numa rede fina até a água sair quase transparente para retirar o excesso de amido e respeita a proporção de duas medidas de água quente para uma de arroz agulha. Coze em lume brando com o tacho tapado, sem mexer durante a cozedura, e deixa repousar cinco minutos antes de soltar com um garfo.",
        "Lave o arroz para tirar o excesso de amido e use duas medidas de água quente para uma de arroz na panela. Cozinhe em fogo baixo com a tampa fechada sem estar mexendo, e deixe descansando cinco minutos antes de soltar com o garfo.",
    ),
    (
        "np_45",
        "transporte",
        "Como posso evitar enjoos quando viajo de carro ou autocarro em estradas com muitas curvas?",
        "Senta-te num lugar dianteiro, fixa o olhar no horizonte pela janela da frente e evita ler ou olhar para o ecrã do telemóvel durante o percurso. Manter o habitáculo bem arejado e fazer uma refeição leve antes de partir também ajuda bastante.",
        "Sente nos bancos da frente do carro ou do ônibus, olhe para o horizonte e evite estar lendo ou mexendo na tela do celular durante a viagem. Manter o ar circulando e comer algo leve antes também está ajudando muito.",
    ),
    (
        "np_46",
        "lazer",
        "Qual é a melhor hora do dia para tirar fotografias ao ar livre com boa luz?",
        "As melhores janelas são a primeira hora após o nascer do sol e a última hora antes do pôr do sol, conhecidas como hora dourada. Nesses momentos a luz é mais baixa, quente e suave, evitando sombras duras no rosto e céus estourados.",
        "Os melhores horários são logo depois do nascer do sol e na última hora antes do pôr do sol. Nesses momentos você está pegando uma luz mais baixa, quente e suave, evitando sombras fortes no rosto.",
    ),
    (
        "np_47",
        "casa",
        "O que devo verificar antes de furar uma parede para pendurar uma prateleira?",
        "Verifica primeiro se passam cabos elétricos ou tubos de água na vertical ou horizontal de tomadas, interruptores e torneiras próximas, de preferência com um detetor de metais e corrente. Escolhe depois buchas e parafusos adequados ao tipo de parede (tijolo, betão ou pladur) e ao peso que a prateleira vai suportar.",
        "Veja primeiro se não estão passando fios elétricos ou encanamento perto de tomadas e registros, usando um detector se tiver. Depois escolha buchas e parafusos certos para o tipo de parede e para o peso que você vai estar colocando.",
    ),
    (
        "np_48",
        "alimentacao",
        "Como montar um pequeno-almoço rápido e equilibrado antes de sair de casa?",
        "Combina uma fonte de proteína, hidratos de absorção lenta e fruta: por exemplo, iogurte natural com aveia e frutos vermelhos, ou duas fatias de pão de mistura com queijo fresco ou ovo mexido e uma peça de fruta. Demora menos de cinco minutos e evita quebras de energia a meio da manhã.",
        "Combine proteína, carboidratos integrais e fruta no café da manhã: por exemplo, iogurte natural com aveia e morangos, ou pão integral com queijo fresco ou ovo mexido e um copo de suco. Você está preparando em cinco minutos e evitando fome logo cedo.",
    ),
)


def build_natural_pt_everyday_dpo_pairs() -> list[dict[str, Any]]:
    """Devolve 48 pares DPO de conversa quotidiana natural pt-PT vs pt-BR (`apache-2.0`)."""
    pairs: list[dict[str, Any]] = []
    for pid, domain, question, chosen_txt, rejected_txt in _NATURAL_PT_DPO_SPECS:
        pairs.append(
            {
                "id": f"dpo_natpt_{pid}",
                "pillar": "natural_everyday_pt_contrast",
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
