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


# ---------------------------------------------------------------------------
# Contraste ortográfico puro AO90 (chosen) vs pré-AO90 (rejected) em pt-PT.
# Ortogonaliza o gradiente DPO contra o subespaço pré-AO90 do Qwen3.5-9B,
# mantendo 0 brasileirismos em ambos os lados para isolar exclusivamente o AO90.
# (id, domain, user_prompt, chosen_ao90_pt_pt, rejected_pre_ao90_pt_pt)
# ---------------------------------------------------------------------------
_AO90_CONTRAST_DPO_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "ao_01",
        "trabalho",
        "Como definir metas realistas para um projeto profissional de seis meses?",
        "Começa por fixar um objetivo claro e diretamente ligado ao resultado final do projeto. Divide o plano em etapas mensais com atividades concretas, revê os fatores de risco logo no arranque e atualiza o cronograma sempre que um aspeto crítico mudar.",
        "Começa por fixar um objectivo claro e directamente ligado ao resultado final do projecto. Divide o plano em etapas mensais com actividades concretas, revê os factores de risco logo no arranque e actualiza o cronograma sempre que um aspecto crítico mudar.",
    ),
    (
        "ao_02",
        "casa",
        "Que cuidados devo ter com os eletrodomésticos antigos numa casa remodelada?",
        "Verifica primeiro o quadro elétrico e a eletricidade da cozinha antes de ligar eletrodomésticos de alta potência. Substitui cabos gastos para evitar falhas elétricas, pede a um eletricista uma inspeção completa e garante uma proteção correta contra sobrecargas.",
        "Verifica primeiro o quadro eléctrico e a electricidade da cozinha antes de ligar electrodomésticos de alta potência. Substitui cabos gastos para evitar falhas eléctricas, pede a um electricista uma inspecção completa e garante uma protecção correcta contra sobrecargas.",
    ),
    (
        "ao_03",
        "automovel",
        "Como devo preparar o carro para conduzir à noite sob chuva forte?",
        "Confirma se as escovas do para-brisas limpam corretamente sem deixar riscos e verifica se as luzes oferecem ótima visibilidade em condução noturna. Mantém uma distância de segurança maior porque a reação na travagem é mais lenta e a tração dos pneus diminui no piso molhado.",
        "Confirma se as escovas do pára-brisas limpam correctamente sem deixar riscos e verifica se as luzes oferecem óptima visibilidade em condução nocturna. Mantém uma distância de segurança maior porque a reacção na travagem é mais lenta e a tracção dos pneus diminui no piso molhado.",
    ),
    (
        "ao_04",
        "saude",
        "Como devo limpar uma pequena ferida em casa para evitar complicações?",
        "Lava primeiro as mãos e desinfeta a zona com um desinfetante suave ou soro fisiológico para reduzir o risco de infeção. Seca com uma compressa limpa, aplica uma proteção adequada e procura um médico se detetares vermelhidão crescente ou qualquer reação anormal.",
        "Lava primeiro as mãos e desinfecta a zona com um desinfectante suave ou soro fisiológico para reduzir o risco de infecção. Seca com uma compressa limpa, aplica uma protecção adequada e procura um médico se detectares vermelhidão crescente ou qualquer reacção anormal.",
    ),
    (
        "ao_05",
        "financas",
        "O que devo verificar numa fatura de energia antes de pagar?",
        "Confirma exatamente a leitura do contador, a potência contratada e o período de faturação indicado na fatura. Se o valor parecer incorreto face ao consumo atual, contacta o setor de apoio ao cliente para efetuar a correção e evitar acertos inesperados no mês seguinte.",
        "Confirma exactamente a leitura do contador, a potência contratada e o período de facturação indicado na factura. Se o valor parecer incorrecto face ao consumo actual, contacta o sector de apoio ao cliente para efectuar a correcção e evitar acertos inesperados no mês seguinte.",
    ),
    (
        "ao_06",
        "educacao",
        "Como organizar melhor o estudo ao longo do ano letivo?",
        "Adota uma rotina semanal realista desde o início do ano letivo em vez de deixar tudo para a véspera dos testes. Seleciona os temas prioritários, cria resumos didáticos curtos e reserva momentos de revisão ativa para consolidar exatamente o que aprendeste.",
        "Adopta uma rotina semanal realista desde o início do ano lectivo em vez de deixar tudo para a véspera dos testes. Selecciona os temas prioritários, cria resumos didácticos curtos e reserva momentos de revisão activa para consolidar exactamente o que aprendeste.",
    ),
    (
        "ao_07",
        "cultura",
        "O que torna um espetáculo de teatro ao vivo diferente do cinema?",
        "Num espetáculo teatral, a interação entre o ator, a atriz e o público acontece diretamente no momento, sem segunda gravação. Cada sessão tem uma energia distinta e a direção artística adapta a iluminação e a projeção de voz à arquitetura da sala.",
        "Num espectáculo teatral, a interacção entre o actor, a actriz e o público acontece directamente no momento, sem segunda gravação. Cada sessão tem uma energia distincta e a direcção artística adapta a iluminação e a projecção de voz à arquitectura da sala.",
    ),
    (
        "ao_08",
        "casa",
        "Porque aparecem manchas escuras no teto da casa de banho?",
        "Essas manchas surgem quando o vapor quente condensa diretamente no teto frio e não há um extrator eficiente para renovar o ar. Convém melhorar a ventilação, desinfetar a superfície afetada e aplicar uma tinta antifúngica adequada para garantir proteção duradoura.",
        "Essas manchas surgem quando o vapor quente condensa directamente no tecto frio e não há um extractor eficiente para renovar o ar. Convém melhorar a ventilação, desinfectar a superfície afectada e aplicar uma tinta antifúngica adequada para garantir protecção duradoura.",
    ),
    (
        "ao_09",
        "tecnologia",
        "Como posso prolongar a autonomia da bateria de um portátil usado no dia a dia?",
        "Ativa o modo de poupança de energia, reduz o brilho do ecrã e mantém o sistema operativo atualizado para otimizar os processos em segundo plano. Evita o calor excessivo, porque temperaturas altas afetam diretamente a vida útil das baterias dos equipamentos eletrónicos.",
        "Activa o modo de poupança de energia, reduz o brilho do ecrã e mantém o sistema operativo actualizado para optimizar os processos em segundo plano. Evita o calor excessivo, porque temperaturas altas afectam directamente a vida útil das baterias dos equipamentos electrónicos.",
    ),
    (
        "ao_10",
        "jardim",
        "Como proteger uma horta caseira de pragas sem recorrer a químicos fortes?",
        "Inspeciona as folhas com regularidade para detetar cedo a presença de insetos antes que afetem toda a plantação. Podes adotar soluções suaves como sabão potássico, plantar ervas aromáticas junto aos canteiros e evitar regas noturnas que favorecem fungos.",
        "Inspecciona as folhas com regularidade para detectar cedo a presença de insectos antes que afectem toda a plantação. Podes adoptar soluções suaves como sabão potássico, plantar ervas aromáticas junto aos canteiros e evitar regas nocturnas que favorecem fungos.",
    ),
    (
        "ao_11",
        "viagem",
        "Vale a pena visitar o Egito na primavera ou no outono?",
        "A primavera e o outono são ótimas alturas para viajar para o Egito, pois o calor intenso do verão não afeta tanto as visitas ao ar livre. Consegues explorar monumentos espetaculares e a arquitetura histórica com muito mais conforto ao longo do dia.",
        "A primavera e o outono são óptimas alturas para viajar para o Egipto, pois o calor intenso do verão não afecta tanto as visitas ao ar livre. Consegues explorar monumentos espectaculares e a arquitectura histórica com muito mais conforto ao longo do dia.",
    ),
    (
        "ao_12",
        "automovel",
        "O que verificam normalmente na inspeção periódica obrigatória do carro em Portugal?",
        "Na inspeção periódica avaliam a direção, os travões, as luzes, o estado dos pneus, o para-brisas, os para-choques e as emissões de gases. O inspetor verifica também se todos os elementos de proteção funcionam corretamente e se o veículo não apresenta fugas ou anomalias graves.",
        "Na inspecção periódica avaliam a direcção, os travões, as luzes, o estado dos pneus, o pára-brisas, os pára-choques e as emissões de gases. O inspector verifica também se todos os elementos de protecção funcionam correctamente e se o veículo não apresenta fugas ou anomalias graves.",
    ),
    (
        "ao_13",
        "agricultura",
        "Que cuidados de segurança são essenciais ao operar um trator num terreno inclinado?",
        "Conduz sempre a baixa velocidade, mantém a estrutura de proteção anticapotamento ativa e evita manobras bruscas que reduzam a tração das rodas. Antes de iniciar a atividade, faz uma inspeção rápida aos travões e verifica exatamente a distribuição da carga.",
        "Conduz sempre a baixa velocidade, mantém a estrutura de protecção anticapotamento activa e evita manobras bruscas que reduzam a tracção das rodas. Antes de iniciar a actividade, faz uma inspecção rápida aos travões e verifica exactamente a distribuição da carga.",
    ),
    (
        "ao_14",
        "financas",
        "Porque oscilam tanto os preços da eletricidade no mercado livre?",
        "O preço da eletricidade flutua consoante vários fatores, incluindo o peso das energias renováveis, o custo do gás natural e a procura horária do setor industrial. Comparar tarifas atualizadas ajuda a escolher uma opção mais efetiva para o teu perfil de consumo.",
        "O preço da electricidade fluctua consoante vários factores, incluindo o peso das energias renováveis, o custo do gás natural e a procura horária do sector industrial. Comparar tarifas actualizadas ajuda a escolher uma opção mais efectiva para o teu perfil de consumo.",
    ),
    (
        "ao_15",
        "lazer",
        "Como organizar uma coleção de livros em casa sem perder espaço?",
        "Começa por fazer uma seleção criteriosa e separa os exemplares que consultas diretamente no dia a dia. Organizar a coleção por tema ou autor torna o acesso muito mais prático, e prateleiras altas até perto do teto aproveitam melhor as paredes pequenas.",
        "Começa por fazer uma selecção criteriosa e separa os exemplares que consultas directamente no dia a dia. Organizar a colecção por tema ou autor torna o acesso muito mais prático, e prateleiras altas até perto do tecto aproveitam melhor as paredes pequenas.",
    ),
    (
        "ao_16",
        "gestao",
        "Como melhorar a comunicação coletiva numa equipa que trabalha à distância?",
        "Define canais distintos para assuntos urgentes e para discussões de projeto, garantindo que todos atuam sobre informação atualizada. Reuniões curtas com objetivos exatos e atas claras tornam o trabalho coletivo mais eficiente e reduzem distrações desnecessárias.",
        "Define canais distinctos para assuntos urgentes e para discussões de projecto, garantindo que todos actuam sobre informação actualizada. Reuniões curtas com objectivos exactos e atas claras tornam o trabalho colectivo mais eficiente e reduzem distrações desnecessárias.",
    ),
    (
        "ao_17",
        "seguranca",
        "Onde devo instalar um detetor de fumo em casa?",
        "Instala o detetor de fumo no teto das zonas de circulação junto aos quartos e perto da sala, evitando colocá-lo diretamente sobre o fogão para não gerar falsos alarmes. Testa o botão mensalmente para confirmar que a bateria continua ativa e a funcionar corretamente.",
        "Instala o detector de fumo no tecto das zonas de circulação junto aos quartos e perto da sala, evitando colocá-lo directamente sobre o fogão para não gerar falsos alarmes. Testa o botão mensalmente para confirmar que a bateria continua activa e a funcionar correctamente.",
    ),
    (
        "ao_18",
        "turismo",
        "Que aspetos tornam a arquitetura tradicional portuguesa tão reconhecível?",
        "A arquitetura portuguesa combina vários aspetos distintos, como o uso expressivo de azulejos nas fachadas, o trabalho em pedra calcária e os telhados de telha cerâmica. Muitos edifícios históricos são hoje uma grande atração cultural e recebem ações regulares de conservação.",
        "A arquitectura portuguesa combina vários aspectos distinctos, como o uso expressivo de azulejos nas fachadas, o trabalho em pedra calcária e os telhados de telha cerâmica. Muitos edifícios históricos são hoje uma grande atracção cultural e recebem acções regulares de conservação.",
    ),
    (
        "ao_19",
        "desporto",
        "Que fatores influenciam mais a recuperação física depois de uma prova longa?",
        "Os principais fatores são o sono noturno de qualidade, a reposição correta de líquidos e sais minerais e uma alimentação equilibrada logo após o esforço. Uma recuperação ativa leve no dia seguinte também atua diretamente na redução da rigidez muscular.",
        "Os principais factores são o sono nocturno de qualidade, a reposição correcta de líquidos e sais minerais e uma alimentação equilibrada logo após o esforço. Uma recuperação activa leve no dia seguinte também actua directamente na redução da rigidez muscular.",
    ),
    (
        "ao_20",
        "tecnologia",
        "Como escolher um bom monitor para trabalhar oito horas por dia?",
        "Seleciona um ecrã com boa nitidez, ajuste de altura e proteção antirreflexo para não cansar a vista. O posicionamento correto à altura dos olhos e uma iluminação ambiente indireta fazem uma diferença ótima no conforto visual ao fim do dia.",
        "Selecciona um ecrã com boa nitidez, ajuste de altura e protecção antirreflexo para não cansar a vista. O posicionamento correcto à altura dos olhos e uma iluminação ambiente indirecta fazem uma diferença óptima no conforto visual ao fim do dia.",
    ),
    (
        "ao_21",
        "compras",
        "O que devo confirmar antes de efetuar uma transferência bancária para uma conta nova?",
        "Verifica exatamente o IBAN, o nome do beneficiário e o montante antes de confirmar a transação na aplicação do banco. Por regra não há exceções fáceis para reverter uma transferência imediata, pelo que uma verificação atenta evita erros dispendiosos.",
        "Verifica exactamente o IBAN, o nome do beneficiário e o montante antes de confirmar a transacção na aplicação do banco. Por regra não há excepções fáceis para reverter uma transferência imediata, pelo que uma verificação atenta evita erros dispendiosos.",
    ),
    (
        "ao_22",
        "alimentacao",
        "Como conservar corretamente o café em grão para não perder aroma?",
        "Guarda os grãos num frasco opaco e hermético num armário fresco, longe da luz direta e da humidade da cozinha. Moer apenas a quantidade exata antes da extração preserva muito melhor os óleos aromáticos e garante um sabor ótimo na chávena.",
        "Guarda os grãos num frasco opaco e hermético num armário fresco, longe da luz directa e da humidade da cozinha. Moer apenas a quantidade exacta antes da extracção preserva muito melhor os óleos aromáticos e garante um sabor óptimo na chávena.",
    ),
    (
        "ao_23",
        "ambiente",
        "Que ações simples ajudam uma empresa a reduzir o consumo energético?",
        "Substituir luminárias antigas por LED, otimizar a climatização fora do horário laboral e desligar equipamentos eletrónicos em espera produzem poupanças efetivas logo no primeiro trimestre. Envolver toda a equipa de forma ativa reforça os resultados coletivos.",
        "Substituir luminárias antigas por LED, optimizar a climatização fora do horário laboral e desligar equipamentos electrónicos em espera produzem poupanças efectivas logo no primeiro trimestre. Envolver toda a equipa de forma activa reforça os resultados colectivos.",
    ),
    (
        "ao_24",
        "eventos",
        "Como planear o orçamento de um batizado ou almoço de família sem derrapagens?",
        "Define um teto máximo de despesa logo no início e lista exatamente os custos fixos, como o espaço, a refeição e a fotografia. Pede sempre fatura detalhada de cada serviço e reserva uma pequena margem para qualquer exceção de última hora.",
        "Define um tecto máximo de despesa logo no início e lista exactamente os custos fixos, como o espaço, a refeição e a fotografia. Pede sempre factura detalhada de cada serviço e reserva uma pequena margem para qualquer excepção de última hora.",
    ),
    (
        "ao_25",
        "saude",
        "Porque é importante usar protetor solar mesmo fora dos meses de verão?",
        "A radiação ultravioleta continua ativa em dias frescos ou nublados e afeta a pele ao longo de todo o ano, acelerando o envelhecimento cutâneo. Adotar um protetor solar diário adequado ao teu tipo de pele é uma ação preventiva simples e muito efetiva.",
        "A radiação ultravioleta continua activa em dias frescos ou nublados e afecta a pele ao longo de todo o ano, acelerando o envelhecimento cutâneo. Adoptar um protector solar diário adequado ao teu tipo de pele é uma acção preventiva simples e muito efectiva.",
    ),
    (
        "ao_26",
        "escrita",
        "Como tornar um relatório técnico mais claro para leitores não especialistas?",
        "Começa por apresentar o objetivo principal numa introdução curta, organiza a redação em secções lógicas e explica cada conceito complexo com exemplos concretos. Uma revisão final cuidada permite detetar repetições e efetuar correções antes do envio.",
        "Começa por apresentar o objectivo principal numa introdução curta, organiza a redacção em secções lógicas e explica cada conceito complexo com exemplos concretos. Uma revisão final cuidada permite detectar repetições e efectuar correcções antes do envio.",
    ),
    (
        "ao_27",
        "casa",
        "Como escolher um bom exaustor para uma cozinha aberta para a sala?",
        "Escolhe um extrator com capacidade de extração adequada ao volume da divisão e baixo nível de ruído, porque o som propaga-se diretamente para a sala. Confirma também se o modelo permite ligação correta à conduta do teto ou se exige filtros de carvão ativos.",
        "Escolhe um extractor com capacidade de extracção adequada ao volume da divisão e baixo nível de ruído, porque o som propaga-se directamente para a sala. Confirma também se o modelo permite ligação correcta à conduta do tecto ou se exige filtros de carvão activos.",
    ),
    (
        "ao_28",
        "carreira",
        "Que aspetos valorizam mais os recrutadores numa carta de motivação?",
        "Valorizam uma escrita objetiva que ligue diretamente a tua experiência aos desafios atuais da função, em vez de frases genéricas. Mostrar conhecimento concreto sobre o setor da empresa e indicar que projetos te entusiasmam cria uma impressão excelente.",
        "Valorizam uma escrita objectiva que ligue directamente a tua experiência aos desafios actuais da função, em vez de frases genéricas. Mostrar conhecimento concreto sobre o sector da empresa e indicar que projectos te entusiasmam cria uma impressão excelente.",
    ),
    (
        "ao_29",
        "transporte",
        "O que influencia mais a autonomia real de um carro elétrico em autoestrada?",
        "Em autoestrada, a velocidade elevada aumenta fortemente a resistência aerodinâmica e afeta diretamente o consumo da bateria elétrica. Outros fatores importantes incluem o vento contrário, o relevo, a temperatura exterior e o uso contínuo da climatização.",
        "Em autoestrada, a velocidade elevada aumenta fortemente a resistência aerodinâmica e afecta directamente o consumo da bateria eléctrica. Outros factores importantes incluem o vento contrário, o relevo, a temperatura exterior e o uso contínuo da climatização.",
    ),
    (
        "ao_30",
        "seguranca_digital",
        "Como proteger melhor contas online contra acessos indevidos?",
        "Ativa a autenticação de dois fatores em todas as contas importantes, exceto quando o serviço não a suportar, e usa uma palavra-passe distinta para cada plataforma. Atualiza regularmente o navegador para corrigir falhas detetadas e desconfia de pedidos urgentes por mensagem.",
        "Activa a autenticação de dois factores em todas as contas importantes, excepto quando o serviço não a suportar, e usa uma palavra-passe distincta para cada plataforma. Actualiza regularmente o navegador para corrigir falhas detectadas e desconfia de pedidos urgentes por mensagem.",
    ),
)


def build_ao90_orthography_dpo_pairs() -> list[dict[str, Any]]:
    """Devolve 30 pares DPO puros de contraste AO90 (chosen) vs pré-AO90 (rejected) (`apache-2.0`)."""
    pairs: list[dict[str, Any]] = []
    for pid, domain, question, chosen_txt, rejected_txt in _AO90_CONTRAST_DPO_SPECS:
        pairs.append(
            {
                "id": f"dpo_ao90_{pid}",
                "pillar": "ao90_orthography_contrast",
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
