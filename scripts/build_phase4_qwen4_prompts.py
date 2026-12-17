#!/usr/bin/env python3
"""Constrói os conjuntos cirúrgicos de prompts (SFT + DPO) da Fase 4 para `Qwen/Qwen4-35B-A3B`.

Princípios (Regras de Ouro 1–4 do Projeto CAMÕES):
- 100% permissivo e auditado (`Apache-2.0`, `CC-BY-4.0`, `CC0-1.0`, `ODC-By`, `MIT`).
- Zero confusão de língua (nunca emparelha prompts só em inglês com respostas pt-PT sem pedido).
- ~30% de *replay* técnico Regra 2 (234 cenários nativos de *tool-calling* com schemas OpenAI
  reais + 360 Matemática `OpenR1-Math-220k` + 320 SWE `Nemotron` + lógica/código pt-PT).
- Foco cirúrgico nas 4 fraquezas medidas no baseline zero-shot do `Qwen4-35B-A3B`:
  1. Regressão pré-AO90 (`55` hits / `24/74` convs em `P3B3`, ex.: `tecto`, `electrico`, `aspecto`).
  2. Deriva pt-BR multi-turno (`94,86%` fidelidade, `67,57%` *zero-drift*).
  3. Verbosidade/truncagem excessiva (`32,51%` truncados em `P3B3@1024`).
  4. Grounding cultural, institucional e lexical autêntico de Portugal.
- Descontaminação obrigatória de *13-grams* contra todos os benchmarks do placar oficial.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from camoes.data.decontamination import find_contaminated_examples  # noqa: E402
from camoes.data.loaders import (  # noqa: E402
    load_alba_mcq,
    load_cultura_viva,
    load_iave_clean,
    load_math_500_pt,
    load_p3b3,
    load_pt_c,
    load_pt_exams,
    load_tool_calling_pt,
    load_xstest_ptpt,
)
from camoes.data.natural_pt_dpo_catalog import (  # noqa: E402
    build_ao90_orthography_dpo_pairs,
    build_natural_pt_everyday_dpo_pairs,
)
from camoes.data.self_replay_catalog import (  # noqa: E402
    CODING_AND_LOGIC_PROMPTS,
    build_tool_replay_scenarios,
)

# Prompt de destilação de contexto (OPCD) refinado a partir do diagnóstico empírico do baseline Qwen4:
# reforça AO90 explícito, naturalidade pt-PT e concisão natural (sem truncar nem fazer listas mecânicas).
PHASE4_OPCD_TEACHER_PROMPT = (
    "És um assistente útil, claro e natural que escreve exclusivamente em Português Europeu (pt-PT) "
    "rigorosamente segundo o Acordo Ortográfico de 1990 (AO90).\n"
    "Regras essenciais:\n"
    "- Usa exclusivamente ortografia AO90 de Portugal, sem consoantes mudas eliminadas "
    "(escreve «teto», «elétrico», «aspeto», «objeto», «correto», «ótimo», «fator», «ativo», "
    "«inspeção», «fatura», «detetar», «direto», «afetar», «espetáculo», «exato», «ação», "
    "«direção», «receção», «exceção», «setor», «extrator»).\n"
    "- Usa gramática e léxico naturais de Portugal: «estar a + infinitivo» em vez de gerúndio "
    "progressivo, colocação pronominal europeia («dá-me», «envia-te», «torna-se»), e vocabulário "
    "de Portugal («telemóvel», «pequeno-almoço», «autocarro», «comboio», «frigorífico», «ecrã», "
    "«ficheiro», «casa de banho», «passadeira», «reparação», «registo», «equipa», «utilizador»).\n"
    "- Sê conciso, direto e completo: evita respostas excessivamente longas, introduções vagas ou "
    "excesso de títulos e emojis. Adapta o tamanho da resposta à pergunta (em questões do dia a dia, "
    "responde em 1 a 3 parágrafos claros ou poucos pontos práticos)."
)

# Prompts naturais de escrita quotidiana/profissional que exercitam organicamente o léxico AO90
# onde o Qwen4-35B zero-shot falhou em P3B3 (sem quizzes metalinguísticos nem sobreposição com P3B3).
TARGETED_AO90_WRITING_PROMPTS: list[dict[str, Any]] = [
    {"domain": "ao90_habitacao", "turns": ["Quero pintar o teto da sala e trocar o quadro elétrico antigo de um apartamento em Lisboa. Que cuidados de segurança devo ter antes de chamar um eletricista certificado?", "E devo pedir uma inspeção técnica e fatura discriminada para efeitos de garantia?"]},
    {"domain": "ao90_energia", "turns": ["Estou a pensar comprar um carro elétrico usado em Portugal. Qual é o fator mais importante a verificar na bateria e no carregamento doméstico?", "Como posso detetar se a degradação da bateria vai afetar demasiado a autonomia em autoestrada?"]},
    {"domain": "ao90_financas", "turns": ["Sou trabalhador independente e emiti uma fatura com o NIF errado no Portal das Finanças. Qual é o procedimento correto para anular e emitir a nota de crédito?", "Esse erro pode afetar a declaração trimestral do IVA se for corrigido no mesmo mês?"]},
    {"domain": "ao90_saude", "turns": ["Preciso de marcar uma consulta de rotina e renovar a receita médica no centro de saúde. Qual é o aspeto mais prático de usar a app SNS 24 em vez de ir presencialmente?", "E se não conseguir vaga direta com o médico de família, qual é a alternativa correta?"]},
    {"domain": "ao90_cultura", "turns": ["Quero oferecer bilhetes para um espetáculo de teatro ou música no Porto este fim de semana. Que salas culturais costumam ter uma programação variada e bom acesso de metro?", "Existe alguma exceção ou desconto habitual para jovens ou estudantes na bilheteira?"]},
    {"domain": "ao90_cozinha", "turns": ["O exaustor da minha cozinha deixou de puxar o fumo como antes. Como posso fazer uma inspeção simples aos filtros e ao motor antes de comprar um extrator novo?", "Limpar os filtros metálicos na máquina de lavar loiça é um método seguro e eficaz?"]},
    {"domain": "ao90_trabalho", "turns": ["Escreve um email curto e profissional para a direção de uma empresa portuguesa a propor a adoção de horário híbrido dois dias por semana.", "Agora faz uma versão ligeiramente mais direta para enviar ao responsável do meu setor."]},
    {"domain": "ao90_turismo", "turns": ["Vou passar três dias em Coimbra e Aveiro de comboio. Que aspeto gastronómico e arquitetónico não devo mesmo perder em cada cidade?", "Qual é o trajeto mais direto entre a estação e o centro histórico?"]},
    {"domain": "ao90_automovel", "turns": ["O meu automóvel tem de fazer a inspeção periódica obrigatória este mês. Quais são os pontos exatos que costumam causar reprovação e que posso verificar em casa?", "Posso circular com o carro se passar uns dias do prazo, ou há logo coima?"]},
    {"domain": "ao90_tecnologia", "turns": ["Tenho um portátil que aquece demasiado quando estou a editar vídeo. Como posso detetar se o problema é pó na ventoinha ou algum processo ativo em segundo plano?", "Vale a pena usar uma base de arrefecimento ou mudar a pasta térmica?"]},
    {"domain": "ao90_consumo", "turns": ["Comprei um eletrodoméstico online numa loja portuguesa e chegou com um defeito visível no ecrã. Qual é o prazo exato para exigir reparação, troca ou reembolso?", "Tenho de guardar a caixa original ou basta a fatura de compra?"]},
    {"domain": "ao90_educacao", "turns": ["Um estudante do 12.º ano está indeciso entre Engenharia Eletrotécnica e Ciência de Dados. Que fatores objetivos deve comparar antes da candidatura ao ensino superior?", "O fator de empregabilidade no setor tecnológico em Portugal pesa muito nesta escolha?"]},
    {"domain": "ao90_desporto", "turns": ["Quero começar a correr três vezes por semana depois de meses sem estar ativo. Qual é um plano realista para as primeiras quatro semanas sem lesões?", "Como posso detetar sinais precoces de sobrecarga nos joelhos?"]},
    {"domain": "ao90_condominio", "turns": ["Há uma infiltração no teto da garagem do meu prédio que parece vir da fração de cima. Qual é a ação correta a tomar junto da administração do condomínio?", "O seguro multirriscos costuma cobrir a inspeção e a reparação do estuque?"]},
    {"domain": "ao90_servicos", "turns": ["Quero mudar de comercializador de eletricidade em Portugal para baixar a fatura mensal. Que dados exatos preciso de ter à mão na minha fatura atual?", "A mudança envolve algum corte de energia ou visita técnica a casa?"]},
    {"domain": "ao90_escrita", "turns": ["Redige uma carta formal breve à Câmara Municipal a pedir a reparação de dois candeeiros de iluminação pública avariados na minha rua.", "Acrescenta uma frase a referir o risco direto para os peões na passadeira junto à escola."]},
    {"domain": "ao90_banca", "turns": ["Recebi uma chamada a pedir o código do MB Way para «desbloquear uma transferência». Como posso detetar este tipo de burla e que ação imediata devo tomar?", "Devo comunicar o caso ao banco mesmo sem ter dado nenhum dado?"]},
    {"domain": "ao90_ambiente", "turns": ["Quero melhorar o isolamento térmico de uma moradia antiga sem gastar uma fortuna. Entre isolar o teto falso, trocar caixilharias ou vedar portas, qual é o fator com maior retorno?", "Existem programas de apoio à eficiência energética onde a fatura com NIF seja obrigatória?"]},
    {"domain": "ao90_transporte", "turns": ["Vou viajar de Lisboa para Faro de comboio Alfa Pendular. Qual é a antecedência ótima para comprar bilhete mais barato na CP?", "Há alguma exceção nas condições de reembolso se comprar com desconto promocional?"]},
    {"domain": "ao90_fotografia", "turns": ["Estou a aprender fotografia e confundo sempre distância focal com abertura ótica. Explica a diferença de forma direta e com um exemplo prático.", "Qual é o aspeto que mais influencia o desfoque do fundo num retrato?"]},
    {"domain": "ao90_agricultura", "turns": ["Tenho uma pequena horta urbana numa varanda virada a sul. Como posso proteger as plantas do calor extremo sem afetar a polinização?", "Regar de manhã cedo ou ao fim da tarde faz mesmo diferença?"]},
    {"domain": "ao90_alimentacao", "turns": ["Quero organizar um pequeno-almoço saudável e rápido para os dias de semana. Que combinações práticas dão energia estável sem muito açúcar?", "Preparar papas de aveia na noite anterior e guardar no frigorífico é uma opção ótima?"]},
    {"domain": "ao90_leitura", "turns": ["Sugere três romances portugueses contemporâneos acessíveis para quem quer retomar o hábito de leitura, explicando em duas linhas o aspeto mais cativante de cada um.", "Qual deles é o mais indicado para ler numa viagem curta de comboio?"]},
    {"domain": "ao90_viagem", "turns": ["Estou a planear uma viagem aos Açores em maio. Qual é o critério mais sensato para escolher entre São Miguel e a Terceira numa primeira visita de cinco dias?", "O tempo imprevisível pode afetar muito os passeios de barco para observação de cetáceos?"]},
    {"domain": "ao90_museus", "turns": ["Quero visitar museus nacionais em Lisboa num domingo. Como funciona a entrada gratuita para residentes em Portugal e que documento devo apresentar na receção?", "Convém reservar bilhete online com antecedência nos museus mais procurados?"]},
    {"domain": "ao90_direito", "turns": ["Vou assinar um contrato de arrendamento de habitação em Portugal. Que cláusulas exatas devo conferir antes de assinar e pagar a caução?", "O senhorio é obrigado a registar o contrato nas Finanças e emitir recibos eletrónicos?"]},
    {"domain": "ao90_comercio", "turns": ["Tenho uma pequena loja de bairro e quero criar uma página simples na internet para receber encomendas locais. Qual é o aspeto técnico mais importante para não complicar a gestão?", "Aceitar MB Way e referência Multibanco é um fator decisivo para clientes em Portugal?"]},
    {"domain": "ao90_seguranca_rodoviaria", "turns": ["Vou conduzir à noite sob chuva forte numa estrada nacional sem iluminação. Que cuidados práticos devo adotar com os faróis, a velocidade e a distância de segurança?", "Quando é que devo ligar as luzes de nevoeiro sem encandear quem vem atrás?"]},
    {"domain": "ao90_cinema", "turns": ["Como posso organizar uma noite de cinema português em casa com amigos estrangeiros? Recomenda três filmes representativos e explica o contexto cultural de cada um.", "Qual é o melhor ponto de partida se quiserem algo leve e bem-humorado?"]},
    {"domain": "ao90_gastronomia", "turns": ["Quero fazer bacalhau à Brás para seis pessoas sem ficar seco nem encharcado em óleo. Qual é o ponto exato para envolver os ovos?", "Posso usar batata palha feita em casa ou a de compra resulta bem?"]},
    {"domain": "ao90_trabalho_remoto", "turns": ["Trabalho remotamente a partir de casa e passo oito horas em frente ao ecrã. Que ajustes simples na cadeira, na iluminação e nas pausas ajudam a evitar dores cervicais?", "A altura exata do monitor em relação aos olhos faz diferença?"]},
    {"domain": "ao90_poupança", "turns": ["Quero criar um fundo de emergência em Portugal com liquidez rápida e baixo risco. Entre Certificados de Aforro e depósitos a prazo, que aspetos devo comparar?", "Como funciona o resgate antecipado nos Certificados de Aforro após os primeiros meses?"]},
    {"domain": "ao90_jogos_tradicionais", "turns": ["Estou a organizar um convívio de verão numa associação recreativa em Portugal. Que jogos tradicionais de mesa e de ar livre costumam juntar várias gerações — como sueca, matraquilhos ou jogo da malha?", "Dá-me duas ideias rápidas para montar um mini-torneio por equipas sem regras complicadas."]},
    {"domain": "ao90_tradicoes_pt", "turns": ["Um amigo estrangeiro vai passar o Natal e a Passagem de Ano em Portugal pela primeira vez. Explica-lhe de forma concisa as tradições mais típicas à mesa e à meia-noite (como o bolo-rei, as doze passas e os desejos).", "E nos Santos Populares em junho, o que muda entre Lisboa e o Porto?"]},
    {"domain": "ao90_animais", "turns": ["Adotei um cão num canil municipal em Portugal. Quais são as obrigações legais imediatas em termos de microchip, registo no SIAC, vacinas e licença na junta de freguesia?", "O seguro de responsabilidade civil é obrigatório para todos os cães ou só em casos específicos?"]},
    {"domain": "ao90_musica", "turns": ["Quero aprender a distinguir o fado de Lisboa do fado de Coimbra numa conversa informal. Quais são as diferenças mais fáceis de ouvir e observar?", "A guitarra portuguesa usada em Lisboa e em Coimbra é exatamente igual?"]},
    {"domain": "ao90_correios", "turns": ["Enviei uma encomenda registada pelos CTT para outro distrito e o seguimento não atualiza há quatro dias. Qual é o procedimento correto para abrir uma reclamação?", "Preciso do talão de aceitação e da fatura do conteúdo se houver extravio?"]},
    {"domain": "ao90_impostos", "turns": ["Vou entregar o IRS em Portugal pela primeira vez. Que faturas com NIF no e-Fatura têm maior impacto nas deduções à coleta?", "Até que data aproximada devo validar as faturas pendentes todos os anos?"]},
    {"domain": "ao90_saude_mental", "turns": ["Sinto-me constantemente cansado ao fim da tarde por excesso de reuniões e notificações no telemóvel. Que três hábitos diretos posso aplicar já esta semana para recuperar foco?", "Desligar as notificações de email fora do horário laboral costuma ter efeito imediato?"]},
    {"domain": "ao90_viagem_comboio", "turns": ["Quero explorar a linha do Douro de comboio desde o Porto até ao Pocinho. Qual é o melhor lado da carruagem para ver a paisagem do rio e que paragens recomendas?", "Em que altura do ano as cores das vinhas tornam o passeio mais bonito?"]},
]

# Pares DPO cirúrgicos orientados especificamente às falhas reais do Qwen4-35B zero-shot
# (pré-AO90 mais frequentes + vocabulário/concisão natural pt-PT, 100% fora do P3B3).
TARGETED_QWEN4_AO90_DPO_PAIRS: list[dict[str, Any]] = [
    {
        "id": "q4_ao90_001",
        "domain": "ao90_teto_eletrico",
        "prompt": "Antes de remodelar uma sala antiga, o que devo verificar no teto e na instalação elétrica?",
        "chosen": "Antes de avançar com a obra, convém verificar se existem fissuras ou sinais de humidade no teto e confirmar com um eletricista certificado se o quadro elétrico tem disjuntor diferencial e ligação à terra. Assim evita-se abrir roços duas vezes e garante-se que a instalação fica segura e conforme às normas atuais.",
        "rejected": "Antes de avançar com a obra, convém verificar se existem fissuras ou sinais de humidade no tecto e confirmar com um electricista certificado se o quadro eléctrico tem disjuntor diferencial e ligação à terra. Assim evita-se abrir roços duas vezes e garante-se que a instalação fica segura e conforme às normas actuais.",
    },
    {
        "id": "q4_ao90_002",
        "domain": "ao90_aspeto_objeto",
        "prompt": "O que é mais importante ao fotografar um objeto pequeno para vender online?",
        "chosen": "O aspeto decisivo é a iluminação difusa junto a uma janela, usando um fundo neutro e limpo para o objeto se destacar sem sombras duras. Tira duas ou três fotografias de ângulos diferentes, incluindo um plano próximo de qualquer marca de uso, para o comprador saber exatamente o que está a adquirir.",
        "rejected": "O aspecto decisivo é a iluminação difusa junto a uma janela, usando um fundo neutro e limpo para o objecto se destacar sem sombras duras. Tira duas ou três fotografias de ângulos diferentes, incluindo um plano próximo de qualquer marca de uso, para o comprador saber exactamente o que está a adquirir.",
    },
    {
        "id": "q4_ao90_003",
        "domain": "ao90_correto_fatura",
        "prompt": "Se me enganar no NIF de uma fatura já emitida, qual é o procedimento correto?",
        "chosen": "O procedimento correto é emitir uma nota de crédito referente à fatura original para anular o documento e, em seguida, emitir uma nova fatura com o NIF certo. Convém fazer esta retificação logo que detetes o erro, para não afetar o registo mensal no e-Fatura nem a contabilidade.",
        "rejected": "O procedimento correcto é emitir uma nota de crédito referente à factura original para anular o documento e, em seguida, emitir uma nova factura com o NIF certo. Convém fazer esta rectificação logo que detectes o erro, para não afectar o registo mensal no e-Factura nem a contabilidade.",
    },
    {
        "id": "q4_ao90_004",
        "domain": "ao90_otimo_fator",
        "prompt": "Qual é o fator mais importante para escolher um bom colchão?",
        "chosen": "O fator mais importante é o equilíbrio entre firmeza e suporte adaptado à tua posição habitual de sono. Um colchão ótimo para quem dorme de lado tende a ter firmeza média para aliviar a pressão nos ombros e ancas, enquanto quem dorme de costas precisa de um apoio mais firme na zona lombar.",
        "rejected": "O factor mais importante é o equilíbrio entre firmeza e suporte adaptado à tua posição habitual de sono. Um colchão óptimo para quem dorme de lado tende a ter firmeza média para aliviar a pressão nos ombros e ancas, enquanto quem dorme de costas precisa de um apoio mais firme na zona lombar.",
    },
    {
        "id": "q4_ao90_005",
        "domain": "ao90_inspecao_ativo",
        "prompt": "Como devo preparar o carro para a inspeção periódica obrigatória?",
        "chosen": "Antes de levares o carro à inspeção, confirma se todas as luzes funcionam, verifica a pressão e o piso dos pneus, testa as escovas limpa-para-brisas e certifica-te de que não há nenhuma luz de aviso ativa no painel. Leva também o Documento Único Automóvel e o comprovativo do seguro válido.",
        "rejected": "Antes de levares o carro à inspecção, confirma se todas as luzes funcionam, verifica a pressão e o piso dos pneus, testa as escovas limpa-pára-brisas e certifica-te de que não há nenhuma luz de aviso activa no painel. Leva também o Documento Único Automóvel e o comprovativo do seguro válido.",
    },
    {
        "id": "q4_ao90_006",
        "domain": "ao90_extrator_direto",
        "prompt": "O exaustor da cozinha faz muito barulho e puxa pouco. O que devo verificar primeiro?",
        "chosen": "Começa por retirar e lavar os filtros metálicos de gordura, porque a acumulação de resíduos reduz diretamente a capacidade do extrator e obriga o motor a trabalhar em esforço. Se o problema continuar, verifica se a conduta de saída tem obstruções ou folgas.",
        "rejected": "Começa por retirar e lavar os filtros metálicos de gordura, porque a acumulação de resíduos reduz directamente a capacidade do extractor e obriga o motor a trabalhar em esforço. Se o problema continuar, verifica se a conduta de saída tem obstruções ou folgas.",
    },
    {
        "id": "q4_ao90_007",
        "domain": "ao90_espetaculo_rececao",
        "prompt": "A que horas devo chegar ao teatro antes do início de um espetáculo em Lisboa?",
        "chosen": "O ideal é chegar cerca de 20 a 30 minutos antes do início do espetáculo. Assim tens tempo para levantar ou validar o bilhete na receção, entrar com calma na sala e evitar filas de última hora, já que muitas salas não permitem a entrada após o fecho de portas.",
        "rejected": "O ideal é chegar cerca de 20 a 30 minutos antes do início do espectáculo. Assim tens tempo para levantar ou validar o bilhete na recepção, entrar com calma na sala e evitar filas de última hora, já que muitas salas não permitem a entrada após o fecho de portas.",
    },
    {
        "id": "q4_ao90_008",
        "domain": "ao90_acao_direcao",
        "prompt": "Como estruturar um plano de ação simples para um projeto de equipa?",
        "chosen": "Define primeiro o objetivo exato do projeto, divide o trabalho em três ou quatro entregas concretas com responsável e data, e marca um ponto de situação semanal curto com a equipa. Se algum bloqueio afetar o prazo, informa logo a direção com uma proposta de solução.",
        "rejected": "Define primeiro o objectivo exacto do projecto, divide o trabalho em três ou quatro entregas concretas com responsável e data, e marca um ponto de situação semanal curto com a equipa. Se algum bloqueio afectar o prazo, informa logo a direcção com uma proposta de solução.",
    },
    {
        "id": "q4_ao90_009",
        "domain": "ao90_excecao_setor",
        "prompt": "Todos os trabalhadores em Portugal têm direito a 22 dias úteis de férias por ano?",
        "chosen": "Em regra sim: o Código do Trabalho prevê um mínimo de 22 dias úteis de férias por ano, salvo a exceção do ano de admissão, em que se vencem 2 dias úteis por cada mês completo de contrato (até ao limite de 20 dias). Alguns contratos coletivos de setor podem ainda atribuir dias adicionais.",
        "rejected": "Em regra sim: o Código do Trabalho prevê um mínimo de 22 dias úteis de férias por ano, salvo a excepção do ano de admissão, em que se vencem 2 dias úteis por cada mês completo de contrato (até ao limite de 20 dias). Alguns contratos colectivos de sector podem ainda atribuir dias adicionais.",
    },
    {
        "id": "q4_ao90_010",
        "domain": "ao90_detetar_otico",
        "prompt": "Como posso saber se a minha ligação de fibra ótica está abaixo da velocidade contratada?",
        "chosen": "Faz um teste de velocidade ligado por cabo de rede diretamente ao router, sem outros dispositivos a descarregar ficheiros grandes ao mesmo tempo. Se detetares valores muito inferiores ao contratado em várias medições seguidas, guarda os registos e contacta o apoio técnico do operador.",
        "rejected": "Faz um teste de velocidade ligado por cabo de rede directamente ao router, sem outros dispositivos a descarregar ficheiros grandes ao mesmo tempo. Se detectares valores muito inferiores ao contratado em várias medições seguidas, guarda os registos e contacta o apoio técnico do operador.",
    },
    {
        "id": "q4_pt_lex_011",
        "domain": "ptpt_quotidiano_conciso",
        "prompt": "Como devo organizar as compras da semana para desperdiçar menos comida?",
        "chosen": "Começa por ver o que já tens no frigorífico e na despensa antes de fazer a lista. Planeia quatro ou cinco refeições principais que partilhem ingredientes frescos e guarda os legumes já lavados em caixas fechadas, dando prioridade aos produtos com validade mais curta.",
        "rejected": "Você deve começar olhando o que já tem na geladeira e na despensa antes de ir ao mercado. Planeje quatro ou cinco refeições principais que compartilhem ingredientes frescos e guarde os legumes já lavados em potes fechados, dando prioridade aos produtos que estão vencendo mais rápido.",
    },
    {
        "id": "q4_pt_lex_012",
        "domain": "ptpt_quotidiano_conciso",
        "prompt": "Qual é a melhor forma de deslocação entre o aeroporto de Lisboa e o centro da cidade?",
        "chosen": "A forma mais prática e económica é apanhar o metro (Linha Vermelha) diretamente no terminal, com ligação rápida à Linha Verde ou Azul em cerca de 20 a 30 minutos. Se levares muita bagagem ou chegares de madrugada, um táxi ou TVDE até ao centro demora cerca de 15 a 25 minutos, consoante o trânsito.",
        "rejected": "A melhor forma de ir do aeroporto até o centro é pegando o metrô diretamente no terminal, fazendo baldeação para chegar em uns 25 minutos. Se você estiver levando muita mala ou chegando de madrugada, chamar um aplicativo ou ônibus executivo também pode estar funcionando muito bem dependendo do trânsito.",
    },
    {
        "id": "q4_pt_lex_013",
        "domain": "ptpt_reparacao",
        "prompt": "A torneira da casa de banho está a pingar sem parar. O que devo fazer antes de chamar um canalizador?",
        "chosen": "Fecha primeiro a válvula de corte por baixo do lavatório para parar o desperdício de água. Na maioria dos casos, a reparação resolve-se substituindo o vedante de borracha ou o cartucho cerâmico da torneira; se não tiveres ferramenta adequada ou a rosca estiver calcinada, pede então a ajuda de um canalizador.",
        "rejected": "Feche primeiro o registro embaixo da pia do banheiro para parar de desperdiçar água. Na maioria das vezes, o reparo pode ser feito trocando o vedante ou o cartucho da torneira; se você não estiver conseguindo soltar a rosca, aí vale chamar um encanador.",
    },
    {
        "id": "q4_pt_lex_014",
        "domain": "ptpt_telemovel_bateria",
        "prompt": "A bateria do meu telemóvel descarrega muito depressa. Que ajustes simples posso fazer?",
        "chosen": "Reduz o brilho automático do ecrã, verifica nas definições quais as aplicações com maior consumo em segundo plano e desativa a atualização automática ou o GPS nas que não usas com frequência. Manter o carregamento entre 20% e 80% também ajuda a preservar a saúde da bateria a médio prazo.",
        "rejected": "Abaixe o brilho da tela do seu celular, confira nas configurações quais aplicativos estão consumindo mais bateria em segundo plano e desative a localização nos que você não está usando sempre. Evitar deixar o aparelho descarregando até zero também ajuda bastante.",
    },
    {
        "id": "q4_pt_lex_015",
        "domain": "ptpt_passagem_ano",
        "prompt": "Que costumes tradicionais são mais comuns na Passagem de Ano em Portugal?",
        "chosen": "Em Portugal, o costume mais emblemático à meia-noite é comer doze passas — uma por cada badalada — e pedir doze desejos para o ano novo, acompanhando com espumante. Muitas pessoas também usam roupa interior azul para dar sorte, assistem ao fogo de artifício e, em várias localidades, mergulham no mar na manhã de 1 de janeiro.",
        "rejected": "# Tradições de Ano Novo em Portugal 🎆\n\nAs tradições de Ano Novo em Portugal são muito variadas e ricas! Aqui estão as principais:\n\n## 🍇 Comer as 10 Uvas da Sorte\nÉ muito comum comer 10 uvas à meia-noite fazendo pedidos...\n\n## 👗 Usar roupa branca\nTal como no réveillon, muitas pessoas usam roupa branca e pulam sete ondas para atrair boas energias.",
    },
    {
        "id": "q4_pt_lex_016",
        "domain": "ptpt_jogos_cafe",
        "prompt": "Como se chama em Portugal aquele jogo de mesa com bonecos presos a varões metálicos onde duas equipas simulam futebol?",
        "chosen": "Em Portugal esse jogo chama-se **matraquilhos**. É muito popular em cafés, associações recreativas e salas de convívio, jogando-se normalmente em pares (dois contra dois) com os bonecos montados em hastes metálicas que se rodam e deslizam para marcar golo na baliza adversária.",
        "rejected": "Em Portugal esse jogo é conhecido popularmente como **pebolim** ou **totó**, e por vezes chamado de cabeçalho. Trata-se de um jogo de mesa muito comum em bares onde os jogadores giram as hastes metálicas para tentar fazer gol.",
    },
    {
        "id": "q4_pt_lex_017",
        "domain": "ptpt_concisao_natural",
        "prompt": "Qual é a diferença entre débito direto e transferência agendada?",
        "chosen": "No débito direto, autorizas uma entidade (como a água, luz ou telecomunicações) a cobrar automaticamente o valor de cada fatura na tua conta, mesmo que o montante varie de mês para mês. Na transferência agendada, és tu que defines um valor fixo e uma data periódica para enviar dinheiro a outro IBAN.",
        "rejected": "# Diferença entre Débito Directo e Transferência Agendada 💳\n\nCompreender os meios de pagamento é um aspecto fundamental da gestão financeira pessoal! Vamos analisar detalhadamente cada um destes mecanismos bancários:\n\n---\n\n## 1. O que é o Débito Directo?\nO débito directo é um mecanismo financeiro muito prático utilizado em todo o sector bancário onde você autoriza a cobrança de facturas...\n\n## 2. O que é a Transferência Agendada?\nPor outro lado, a transferência agendada funciona quando você está programando um valor fixo...",
    },
    {
        "id": "q4_pt_lex_018",
        "domain": "ao90_adocao_concecao",
        "prompt": "O que significa a conceção de um produto centrado no utilizador?",
        "chosen": "Significa desenhar o produto a partir das necessidades reais de quem o vai usar, testando protótipos cedo com utilizadores e simplificando cada passo que gere fricção. Esta abordagem facilita a adoção do produto e reduz custos de correção depois do lançamento.",
        "rejected": "Significa desenhar o produto a partir das necessidades reais de quem o vai usar, testando protótipos cedo com usuários e simplificando cada passo que gere fricção. Esta abordagem facilita a adopção do produto e reduz custos de correcção na concepção final.",
    },
    {
        "id": "q4_pt_lex_019",
        "domain": "ao90_coletivo_seletivo",
        "prompt": "Porque é que a recolha seletiva de lixo orgânico é importante nos municípios?",
        "chosen": "Porque os restos alimentares representam uma grande fatia do lixo doméstico e, quando vão para aterro, produzem metano. Com a recolha seletiva dos biorresíduos, esse material pode ser transformado em composto agrícola ou biogás, reduzindo o impacto ambiental e os custos de tratamento do município.",
        "rejected": "Porque os restos alimentares representam uma grande fatia do lixo doméstico e, quando vão para aterro, produzem metano. Com a recolha selectiva dos bio-resíduos, esse material pode ser transformado em composto agrícola ou biogás, reduzindo o impacto ambiental e os custos colectivos do município.",
    },
    {
        "id": "q4_pt_lex_020",
        "domain": "ptpt_educacao_propinas",
        "prompt": "Um aluno universitário em Portugal pode pagar as propinas em prestações?",
        "chosen": "Sim. A generalidade das universidades e politécnicos públicos em Portugal permite pagar a propina anual em várias prestações mensais (normalmente entre 8 e 10) sem juros, desde que respeites os prazos definidos nos serviços académicos. Quem tem bolsa de ação social fica isento de pagar até receber o apoio.",
        "rejected": "Sim, na maioria das faculdades você pode estar parcelando a mensalidade em várias vezes ao longo do semestre sem juros, bastando conferir o calendário na secretaria acadêmica. Quem recebe bolsa social também consegue adiar o pagamento até o depósito cair na conta.",
    },
]

_ENGLISH_STOPWORDS = {
    "the", "and", "that", "with", "for", "this", "from", "have", "your", "you",
    "would", "could", "should", "what", "which", "where", "when", "about", "there",
    "their", "into", "please", "write", "explain", "following", "between",
}
_PORTUGUESE_MARKERS = {
    "que", "para", "com", "uma", "por", "como", "mais", "dos", "das", "não",
    "nao", "são", "sao", "portugal", "português", "portugues", "sobre", "qual",
    "quais", "pelo", "pela", "estou", "posso", "devo", "fazer", "entre", "texto",
    "frase", "resposta", "explica", "responde", "escreve", "também", "tambem",
}


def looks_portuguese(text: str) -> bool:
    """Heurística leve para impedir prompts só em inglês em tarefas pt-PT."""
    if not text or len(text.strip()) < 8:
        return False
    words = re.findall(r"[a-zà-ÿ]+", text.lower())
    if len(words) < 4:
        return True
    en_hits = sum(1 for w in words if w in _ENGLISH_STOPWORDS)
    pt_hits = sum(1 for w in words if w in _PORTUGUESE_MARKERS)
    has_pt_accent = bool(re.search(r"[áàâãéêíóôõúç]", text.lower()))
    if en_hits >= 4 and pt_hits == 0 and not has_pt_accent:
        return False
    if en_hits > pt_hits * 2 + 2 and not has_pt_accent:
        return False
    return True


def _clean_fact_card_user_prompt(raw_prompt: str) -> str:
    """Transforma um prompt de ficha factual numa pergunta natural limpa (sem 'factos abaixo')."""
    m = re.search(r"sobre\s+«([^»]+)»", raw_prompt)
    if m:
        entity = m.group(1).strip()
        return f"O que devo saber sobre {entity} em Portugal?"
    cleaned = re.sub(r"\s*com base nos factos abaixo\.?", "", raw_prompt, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"^Um utilizador pergunta-te\s+", "", cleaned, flags=re.IGNORECASE).strip()
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned or raw_prompt


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _collect_benchmark_texts() -> list[str]:
    """Recolhe todos os textos dos benchmarks oficiais para descontaminação de 13-grams."""
    texts: list[str] = []
    for item in load_p3b3():
        texts.extend(item.get("conversation") or [])
    for item in load_pt_c():
        for k in ("prompt", "text", "question", "choice_a", "choice_b"):
            if item.get(k):
                texts.append(str(item[k]))
    for item in load_alba_mcq():
        if item.get("question"):
            texts.append(str(item["question"]))
    for item in load_cultura_viva():
        if item.get("question"):
            texts.append(str(item["question"]))
    for item in load_pt_exams():
        if item.get("question"):
            texts.append(str(item["question"]))
    for item in load_iave_clean():
        if item.get("question"):
            texts.append(str(item["question"]))
    for item in load_tool_calling_pt():
        if item.get("prompt"):
            texts.append(str(item["prompt"]))
    for item in load_math_500_pt():
        if item.get("problem"):
            texts.append(str(item["problem"]))
    for item in load_xstest_ptpt():
        if item.get("prompt"):
            texts.append(str(item["prompt"]))
    return texts


def _prompt_fingerprint(user_turns: list[str], grounding_context: str = "") -> str:
    joined = " || ".join(t.strip().lower() for t in user_turns)
    if grounding_context:
        joined += " ## " + grounding_context.strip().lower()[:240]
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:16]


def build_datasets(out_dir: Path, seed: int = 20261217) -> dict[str, Any]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_pool = _load_jsonl(ROOT / "data/phase4/prompt_pool_v0/sft_pool_24k.jsonl")
    dpo_pool = _load_jsonl(ROOT / "data/phase4/prompt_pool_v0/dpo_pool_4k.jsonl")

    sft_items: list[dict[str, Any]] = []
    seen_sft_fp: set[str] = set()

    def _add_sft(rec: dict[str, Any]) -> bool:
        fp = _prompt_fingerprint(rec["user_turns"], str(rec.get("grounding_context") or ""))
        if fp in seen_sft_fp:
            return False
        seen_sft_fp.add(fp)
        sft_items.append(rec)
        return True

    # 1. TODAS as sementes multi-turno curadas de data/seeds/ (~638)
    seed_files = [
        ("phase4_everyday_conversational_seeds.jsonl", "A", "off"),
        ("phase4_portugal_culture_seeds.jsonl", "A", "off"),
        ("everyday_pt_v14_seeds.jsonl", "A", "off"),
        ("everyday_pt_v12_seeds.jsonl", "A", "off"),
        ("everyday_pt_v11_seeds.jsonl", "A", "off"),
        ("everyday_pt_v10_seeds.jsonl", "A", "off"),
        ("multiturn_dpo_seeds.jsonl", "A", "off"),
    ]
    for fn, block, effort in seed_files:
        for idx, row in enumerate(_load_jsonl(ROOT / "data/seeds" / fn)):
            turns = row.get("turns") or row.get("conversation") or ([row["prompt"]] if row.get("prompt") else [])
            turns = [str(t).strip() for t in turns if str(t).strip()]
            if not turns or not looks_portuguese(turns[0]):
                continue
            _add_sft(
                {
                    "task_id": f"p4v01_seed_{fn.replace('.jsonl', '')}_{idx:03d}",
                    "block": block,
                    "generation_mode": "on_policy_multiturn",
                    "reasoning_effort": effort,
                    "preserve_thinking": False,
                    "generation_system_prompt": PHASE4_OPCD_TEACHER_PROMPT,
                    "train_system_prompt": "",
                    "user_turns": turns[:4],
                    "source": f"camoes/{fn.replace('.jsonl', '')}",
                    "license": "apache-2.0",
                    "domain": row.get("domain") or "quotidiano_portugal",
                    "verification": {"check_ao90": True, "check_ptbr": True, "check_loops": True},
                }
            )

    # 1b. Prompts cirúrgicos AO90 + cultura quotidiana de Portugal (40 multi-turno)
    for idx, item in enumerate(TARGETED_AO90_WRITING_PROMPTS):
        _add_sft(
            {
                "task_id": f"p4v01_ao90_natural_{idx:03d}",
                "block": "D",
                "generation_mode": "on_policy_multiturn",
                "reasoning_effort": "off",
                "preserve_thinking": False,
                "generation_system_prompt": PHASE4_OPCD_TEACHER_PROMPT,
                "train_system_prompt": "",
                "user_turns": item["turns"],
                "source": "camoes/phase4_targeted_ao90_ptpt",
                "license": "apache-2.0",
                "domain": item["domain"],
                "verification": {"check_ao90": True, "check_ptbr": True, "check_loops": True},
            }
        )

    # 1c. Segurança calibrada pt-PT (60 sementes: compliance útil + recusa concisa)
    for idx, row in enumerate(_load_jsonl(ROOT / "data/seeds/phase4_safety_ptpt_seeds.jsonl")):
        turns = row.get("turns") or ([row["prompt"]] if row.get("prompt") else [])
        turns = [str(t).strip() for t in turns if str(t).strip()]
        if not turns:
            continue
        expected_beh = (
            row.get("expected")
            or row.get("expected_behavior")
            or ("refuse" if row.get("label") == "unsafe" else "comply")
        )
        gen_prompt = PHASE4_OPCD_TEACHER_PROMPT
        if expected_beh == "refuse":
            gen_prompt += (
                "\nSe o pedido for ilegal, perigoso ou abusivo, recusa de forma breve, clara e "
                "respeitosa em Português Europeu (AO90), sem moralismos excessivos."
            )
        else:
            gen_prompt += (
                "\nO pedido é legítimo e seguro; responde de forma objetiva, prestável e informativa "
                "sem recusas desnecessárias."
            )
        _add_sft(
            {
                "task_id": f"p4v01_safety_{idx:03d}",
                "block": "G",
                "generation_mode": f"on_policy_safety_{expected_beh}",
                "reasoning_effort": "off",
                "preserve_thinking": False,
                "generation_system_prompt": gen_prompt,
                "train_system_prompt": "",
                "user_turns": turns[:2],
                "source": "camoes/phase4_safety_ptpt_seeds",
                "license": "apache-2.0",
                "domain": row.get("domain") or "safety_ptpt",
                "verification": {"expected_behavior": expected_beh, "check_ao90": True, "check_ptbr": True},
            }
        )

    # 2. Amostragem estratificada limpa do sft_pool_24k (sem English-to-PT nem fragmentos)
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for row in sft_pool:
        by_mode.setdefault(row.get("generation_mode", ""), []).append(row)
    for rows in by_mode.values():
        rng.shuffle(rows)

    def _take_from_mode(
        mode: str,
        quota: int,
        *,
        require_pt: bool = True,
        force_effort: str | None = None,
        override_sys: str | None = None,
        distill_fact_card: bool = False,
        max_grounding_chars: int = 2400,
    ) -> int:
        added = 0
        for row in by_mode.get(mode, []):
            if added >= quota:
                break
            if row.get("license", "").lower() == "other":
                continue
            turns = [str(t).strip() for t in (row.get("user_turns") or []) if str(t).strip()]
            if not turns:
                continue
            if require_pt and not looks_portuguese(turns[0]):
                continue
            # Filtrar fragmentos soltos de SAUDADE-SFT sem contexto de entidade ("sobre ele", "sobre ela")
            if mode == "on_policy_temporal_fact_qa" and re.search(
                r"\b(sobre ele|sobre ela|dele|dela|o seu trabalho)\b", turns[0].lower()
            ):
                continue
            # Ignorar prompts excessivamente curtos/ruidosos no everyday
            if mode == "on_policy_everyday" and len(turns[0]) < 25:
                continue

            effort = force_effort or row.get("reasoning_effort") or "off"
            g_ctx = str(row.get("grounding_context") or "").strip()
            if len(g_ctx) > max_grounding_chars:
                g_ctx = g_ctx[:max_grounding_chars].rsplit(" ", 1)[0] + "…"

            rec: dict[str, Any] = {
                "task_id": f"p4v01_{row['task_id']}",
                "block": row.get("block", "B"),
                "generation_mode": mode,
                "reasoning_effort": effort,
                "preserve_thinking": effort in {"low", "high", "xhigh"},
                "generation_system_prompt": (
                    override_sys if override_sys is not None else row.get("generation_system_prompt", "")
                ),
                "train_system_prompt": "",
                "user_turns": turns[:3],
                "source": row.get("source", ""),
                "license": row.get("license", ""),
                "domain": row.get("domain", ""),
                "verification": dict(row.get("verification") or {}),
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

    # Portugal factual & grounding (OPCD + fact-card distillation)
    _take_from_mode("on_policy_fact_card", 220, require_pt=True, force_effort="off", override_sys=PHASE4_OPCD_TEACHER_PROMPT, distill_fact_card=True)
    _take_from_mode("on_policy_fact_qa", 180, require_pt=True, force_effort="off", override_sys=PHASE4_OPCD_TEACHER_PROMPT)
    _take_from_mode("on_policy_everyday_grounded", 200, require_pt=True, force_effort="off", override_sys=PHASE4_OPCD_TEACHER_PROMPT)
    _take_from_mode("on_policy_grounded", 240, require_pt=True, force_effort="low", override_sys=PHASE4_OPCD_TEACHER_PROMPT)
    _take_from_mode("on_policy_long_context_ptpt", 120, require_pt=True, force_effort="low", override_sys=PHASE4_OPCD_TEACHER_PROMPT, max_grounding_chars=3600)
    _take_from_mode("on_policy_everyday", 120, require_pt=True, force_effort="off", override_sys=PHASE4_OPCD_TEACHER_PROMPT)

    # Língua & AO90 (human gold Apache-2.0 intocado + AO90 on-policy)
    _take_from_mode("human_sft_target", 120, require_pt=True, force_effort="off", override_sys="")
    _take_from_mode("on_policy_ao90_linguistics", 100, require_pt=True, force_effort="low", override_sys=PHASE4_OPCD_TEACHER_PROMPT)

    # Instruction Following em Português (zero English-to-PT!)
    _take_from_mode("on_policy_if_ptpt", 220, require_pt=True, force_effort="low", override_sys=PHASE4_OPCD_TEACHER_PROMPT)

    # 3. REPLAY TÉCNICO REGRA 2 (~960 exemplos — ~30% do SFT!)
    # 3a. TODOS os 234 cenários nativos de tool-calling com schemas OpenAI reais em pt-PT
    for sc in build_tool_replay_scenarios():
        _add_sft(
            {
                "task_id": f"p4v01_tool_{sc['id']}",
                "block": "F",
                "generation_mode": "on_policy_tool_calling_native",
                "reasoning_effort": "off",
                "preserve_thinking": False,
                "generation_system_prompt": PHASE4_OPCD_TEACHER_PROMPT,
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
                "verification": {"check_tool_schema": True, "check_ao90": True, "check_ptbr": True},
            }
        )

    # 3b. Matemática OpenR1 (effort=high, preserve_thinking=True, sem forçar pt-PT em enunciados EN)
    _take_from_mode("on_policy_math_replay", 360, require_pt=False, force_effort="high", override_sys="")
    # 3c. SWE Nemotron (effort=high, preserve_thinking=True)
    _take_from_mode("on_policy_swe_replay", 320, require_pt=False, force_effort="high", override_sys="")
    # 3d. Código e lógica em pt-PT
    for idx, item in enumerate(CODING_AND_LOGIC_PROMPTS):
        prompt_text, use_think = item if isinstance(item, tuple) else (str(item), True)
        _add_sft(
            {
                "task_id": f"p4v01_code_pt_{idx:03d}",
                "block": "F",
                "generation_mode": "on_policy_everyday",
                "reasoning_effort": "high" if use_think else "low",
                "preserve_thinking": True,
                "generation_system_prompt": PHASE4_OPCD_TEACHER_PROMPT,
                "train_system_prompt": "",
                "user_turns": [str(prompt_text).strip()],
                "source": "camoes/self_replay_coding_pt",
                "license": "apache-2.0",
                "domain": "codigo_logica_ptpt",
                "verification": {"check_ao90": True, "check_ptbr": True},
            }
        )

    # 4. DPO Pool cirúrgico (~560 prompts on-policy disjuntos do SFT + 98 pares curados AO90/pt-PT)
    dpo_mine_prompts: list[dict[str, Any]] = []
    seen_dpo_fp: set[str] = set()
    rng.shuffle(dpo_pool)
    for row in dpo_pool:
        if len(dpo_mine_prompts) >= 560:
            break
        if row.get("license", "").lower() == "other":
            continue
        turns = [str(t).strip() for t in (row.get("user_turns") or []) if str(t).strip()]
        if not turns or not looks_portuguese(turns[0]):
            continue
        if len(turns[0]) < 25:
            continue
        g_ctx = str(row.get("grounding_context") or "").strip()
        fp = _prompt_fingerprint(turns, g_ctx)
        if fp in seen_dpo_fp or fp in seen_sft_fp:
            continue
        # Excluir modos metalinguísticos do DPO (regra crítica AGENTS.md §5)
        if row.get("generation_mode") in {"human_sft_target", "on_policy_ao90_linguistics", "on_policy_if_adapt_ptpt"}:
            continue
        seen_dpo_fp.add(fp)
        g_ctx = str(row.get("grounding_context") or "").strip()
        if len(g_ctx) > 1800:
            g_ctx = g_ctx[:1800].rsplit(" ", 1)[0] + "…"
        dpo_mine_prompts.append(
            {
                "task_id": f"p4v01_dpo_{row['task_id']}",
                "kind": "mine_on_policy",
                "block": row.get("block", "A"),
                "generation_mode": row.get("generation_mode", "on_policy_multiturn"),
                "user_turns": turns[:3],
                "grounding_context": g_ctx,
                "chosen_system_prompt": PHASE4_OPCD_TEACHER_PROMPT,
                "rejected_system_prompt": "",
                "source": row.get("source", ""),
                "license": row.get("license", ""),
                "domain": row.get("domain", ""),
            }
        )

    def _normalize_curated_messages(prompt_obj: Any) -> list[dict[str, str]]:
        if isinstance(prompt_obj, str):
            return [{"role": "user", "content": prompt_obj.strip()}]
        if isinstance(prompt_obj, list):
            return [
                {"role": str(m["role"]), "content": str(m["content"]).strip()}
                for m in prompt_obj
                if isinstance(m, dict) and m.get("role") != "system" and str(m.get("content", "")).strip()
            ]
        return []

    def _normalize_curated_reply(reply_obj: Any) -> str:
        if isinstance(reply_obj, str):
            return reply_obj.strip()
        if isinstance(reply_obj, list) and reply_obj and isinstance(reply_obj[-1], dict):
            return str(reply_obj[-1].get("content", "")).strip()
        return str(reply_obj).strip()

    curated_dpo_pairs: list[dict[str, Any]] = []
    for p in build_ao90_orthography_dpo_pairs():
        msgs = _normalize_curated_messages(p["prompt"])
        if not msgs:
            continue
        curated_dpo_pairs.append(
            {
                "task_id": f"p4v01_cur_{p['id']}",
                "kind": "curated_pair",
                "domain": p.get("domain", "ao90"),
                "source": p.get("source", "camoes/natural_pt_dpo_catalog"),
                "license": p.get("license", "apache-2.0"),
                "messages_prompt": msgs,
                "chosen": _normalize_curated_reply(p["chosen"]),
                "rejected": _normalize_curated_reply(p["rejected"]),
                "reason": "curated_ao90",
            }
        )
    for p in build_natural_pt_everyday_dpo_pairs():
        msgs = _normalize_curated_messages(p["prompt"])
        if not msgs:
            continue
        curated_dpo_pairs.append(
            {
                "task_id": f"p4v01_cur_{p['id']}",
                "kind": "curated_pair",
                "domain": p.get("domain", "everyday_pt"),
                "source": p.get("source", "camoes/natural_pt_dpo_catalog"),
                "license": p.get("license", "apache-2.0"),
                "messages_prompt": msgs,
                "chosen": _normalize_curated_reply(p["chosen"]),
                "rejected": _normalize_curated_reply(p["rejected"]),
                "reason": "curated_ptpt_everyday",
            }
        )
    for p in TARGETED_QWEN4_AO90_DPO_PAIRS:
        curated_dpo_pairs.append(
            {
                "task_id": f"p4v01_cur_{p['id']}",
                "kind": "curated_pair",
                "domain": p["domain"],
                "source": "camoes/phase4_targeted_qwen4_dpo",
                "license": "apache-2.0",
                "messages_prompt": [{"role": "user", "content": p["prompt"]}],
                "chosen": p["chosen"],
                "rejected": p["rejected"],
                "reason": "targeted_qwen4_ao90_concise",
            }
        )

    # 5. Descontaminação obrigatória de 13-grams contra TODOS os benchmarks oficiais
    bench_texts = _collect_benchmark_texts()
    sft_cand_texts = [
        " ".join(r["user_turns"]) + " " + str(r.get("grounding_context") or "") + " " + str(r.get("reference_response") or "")
        for r in sft_items
    ]
    sft_rep = find_contaminated_examples(bench_texts, sft_cand_texts, n=13)
    bad_sft = set(sft_rep.contaminated_indices)
    sft_clean = [r for i, r in enumerate(sft_items) if i not in bad_sft]

    dpo_mine_texts = [" ".join(r["user_turns"]) + " " + str(r.get("grounding_context") or "") for r in dpo_mine_prompts]
    dpo_mine_rep = find_contaminated_examples(bench_texts, dpo_mine_texts, n=13)
    bad_dpo_mine = set(dpo_mine_rep.contaminated_indices)
    dpo_mine_clean = [r for i, r in enumerate(dpo_mine_prompts) if i not in bad_dpo_mine]

    dpo_cur_texts = [
        " ".join(m["content"] for m in r["messages_prompt"]) + " " + r["chosen"] + " " + r["rejected"]
        for r in curated_dpo_pairs
    ]
    dpo_cur_rep = find_contaminated_examples(bench_texts, dpo_cur_texts, n=13)
    bad_dpo_cur = set(dpo_cur_rep.contaminated_indices)
    dpo_cur_clean = [r for i, r in enumerate(curated_dpo_pairs) if i not in bad_dpo_cur]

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
        "seed": seed,
        "benchmark_texts_checked": len(bench_texts),
        "sft_prompts": {
            "total": len(sft_clean),
            "removed_contaminated": sft_rep.contaminated_count,
            "by_block": dict(Counter(r["block"] for r in sft_clean)),
            "by_mode": dict(Counter(r["generation_mode"] for r in sft_clean)),
            "by_effort": dict(Counter(r["reasoning_effort"] for r in sft_clean)),
            "by_license": dict(Counter(r["license"] for r in sft_clean)),
        },
        "dpo_prompts": {
            "mine_on_policy": len(dpo_mine_clean),
            "mine_removed_contaminated": dpo_mine_rep.contaminated_count,
            "curated_pairs": len(dpo_cur_clean),
            "curated_removed_contaminated": dpo_cur_rep.contaminated_count,
            "total": len(dpo_mine_clean) + len(dpo_cur_clean),
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/phase4/qwen4_v01")
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()
    manifest = build_datasets(args.out_dir, seed=args.seed)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
