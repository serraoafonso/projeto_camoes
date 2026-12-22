#!/usr/bin/env python3
"""Prepara os trabalhos de geração e monta o dataset do Ciclo 4 ("Professor com fontes").

Etapas (todas locais, 0 GPU; a geração corre em `scripts/generate_cycle4_data.py`):
- `onda0`: pede ao Muse perguntas de cidadãos sobre artigos do grupo A, conversas do dia a dia, pedidos
  simples e perguntas de escolha múltipla; prepara também o teste do professor em conversas de dev.
- `onda1`: filtra e descontamina as perguntas, junta as fontes e cria o teste prático do professor,
  os exemplos em que o aluno escreve (KL reversa) e o replay.
- `onda2`: cria os exemplos em que o professor escreve (KL direta), com ou sem revisão.
- `monta`: filtra, conta e escreve o dataset final com manifesto.

Proveniência: perguntas e respostas são escritas pelo Muse (ou vêm de fontes humanas com licença
permissiva registada). Nenhum texto de treino é escrito ou corrigido por outros modelos.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from camoes.data import find_contaminated_examples  # noqa: E402
from camoes.data.law_library import LawIndex, format_passages, load_library  # noqa: E402
from camoes.detector import analyze_pre_ao90, analyze_text  # noqa: E402
from camoes.eval.prompts import DEFAULT_PT_PT_SYSTEM_PROMPT, MCQ_PROMPT_TEMPLATE  # noqa: E402
from camoes.eval.stats import is_degenerate_loop  # noqa: E402

SEED = 20261222
ALVO = {"artigos_treino": 125, "artigos_dev": 40, "conversas": 150, "cultura": 40, "simples": 64, "mcq": 50}

EPIGRAFES_FORA = re.compile(
    r"(?i)objeto|âmbito|contraordena|contra-ordena|coima|san[çc][õo]es|regi[õo]es aut|revogat|entrada em vigor|"
    r"tratamento de dados|dados pessoais|fiscaliza|transit[óo]ria|regulamenta|defini[çc]|compet[êe]ncia|delega|"
    r"interconex|princ[íi]pio|avalia[çc][ãa]o do|conselho|comiss[ãa]o|estat[íi]stic|instru[çc][ãa]o do processo|"
    r"publica[çc]|disposi[çc][õo]es|aplica[çc][ãa]o (da|do|no)|remiss|nulidade|qualidade de|direito subsid"
)

TEMAS_CONVERSA = """cozinha do dia a dia; jantar com o que há em casa; compras no supermercado e poupança; limpar e arrumar a casa;
pequenas avarias em casa; plantas na varanda; cão ou gato em apartamento; sono e rotinas; começar a fazer exercício;
gripe e constipações; consulta médica e o que perguntar; ansiedade antes de uma prova; discussão com um amigo; namoro e ciúmes;
sogros e festas de família; filhos adolescentes e telemóvel; birras de crianças; ajudar um filho nos trabalhos de casa;
cuidar de pais idosos; luto e apoio a um amigo; mudar de cidade; procurar casa com amigos; entrevista de emprego;
pedir um aumento; colega difícil; organizar o tempo de estudo; escolher curso; preparar uma apresentação oral;
escrever um e-mail formal; mensagem de parabéns; discurso de casamento; carta de reclamação educada; rever um texto;
legenda para uma fotografia; ideias de prenda; viagem de comboio em Portugal; fim de semana no Minho; Alentejo com crianças;
Açores com pouco dinheiro; roteiro de um dia no Porto; praia e segurança no mar; trilhos na serra; aprender inglês;
aprender a tocar guitarra; livros para voltar a ler; filmes portugueses; fado e música portuguesa; história de Portugal;
25 de Abril explicado a um jovem; poesia portuguesa; provérbios e o que querem dizer; dúvidas de português; futebol e outros desportos;
santos populares; Natal e tradições; telemóvel lento; palavras-passe e burlas; fotografias e cópias de segurança;
folha de cálculo simples; programar pela primeira vez; como funciona uma vacina; energia em casa; estrelas e planetas;
alterações climáticas; orçamento familiar; poupar para uma viagem; carro usado; bicicleta na cidade; voluntariado;
condomínio e convivência; organizar uma festa; mudança de casa; reciclagem; hortas e agricultura; pão e fermentação;
vinho e petiscos; bebé recém-nascido; escola nova; reforma e tempo livre; solidão; decisões difíceis; memória e concentração""".replace("\n", " ").split(";")
PERFIS = ["uma estudante de 19 anos, informal", "um reformado de 71 anos, educado e formal", "uma mãe com pouco tempo, direta",
          "um trabalhador por turnos, linguagem simples", "uma professora, cuidadosa a escrever", "um jovem de 16 anos, descontraído",
          "um pequeno comerciante, prático", "uma enfermeira cansada, mensagens curtas", "um emigrante que voltou a Portugal, com dúvidas",
          "uma pessoa curiosa que gosta de pormenores"]
CATEGORIAS_SIMPLES = ["facto geral de geografia ou história", "significado de uma palavra ou expressão portuguesa", "conta ou percentagem do dia a dia",
                      "conversão de unidades", "tradução de uma frase curta", "sinónimo ou alternativa para uma palavra", "corrigir uma frase com um erro",
                      "escolher entre duas opções simples", "tempo de cozedura ou quantidade numa receita", "data, feriado ou calendário",
                      "dúvida rápida de tecnologia", "escrever uma mensagem de uma linha", "facto de ciência", "autor, obra ou personagem da cultura portuguesa"]


def le(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def escreve(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def le_json(texto: str) -> Any:
    """Extrai o primeiro objeto ou lista JSON de uma resposta."""
    match = re.search(r"(?s)[\[{].*[\]}]", texto)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except ValueError:
        return None


def pedido(ident: str, texto: str, *, effort: str = "low", max_tokens: int = 1500, temperature: float = 0.9) -> dict[str, Any]:
    return {"id": ident, "modo": "cru", "messages": [{"role": "user", "content": texto}], "effort": effort,
            "max_tokens": max_tokens, "temperature": temperature}


def artigos_candidatos(artigos: list[dict[str, Any]], por_tema: int = 9) -> list[dict[str, Any]]:
    rng, grupos = random.Random(SEED), defaultdict(list)
    for artigo in artigos:
        if artigo["grupo"] == "A" and 180 <= len(artigo["texto"]) <= 4500 and not EPIGRAFES_FORA.search(artigo["epigrafe"]):
            grupos[artigo["tema"]].append(artigo)
    escolhidos = []
    for tema in sorted(grupos):
        rng.shuffle(grupos[tema])
        limite = 24 if tema in {"arrendamento", "casamento e divórcio"} else por_tema
        escolhidos += grupos[tema][:limite]
    return escolhidos


def onda0(args: argparse.Namespace) -> None:
    rng = random.Random(SEED)
    artigos = load_library()
    jobs = []
    for artigo in artigos_candidatos(artigos):
        jobs.append(pedido(f"q_{artigo['id']}", (
            "Lê este artigo da lei portuguesa e pensa em quem precisa dele no dia a dia.\n\n"
            f"[{artigo['lei']}, artigo {artigo['artigo']}.º — {artigo['epigrafe']}]\n{artigo['texto']}\n\n"
            "Escreve em Português Europeu, como escreve um cidadão comum em Portugal que não conhece a lei e conta a sua "
            "situação concreta. Não cites leis nem artigos e não reveles a resposta na pergunta.\n"
            "Devolve só este JSON:\n"
            '{"frequencia": <1 a 5: quantas pessoas comuns têm esta dúvida; 1 = quase ninguém, 5 = muita gente>, '
            '"pergunta": "<uma mensagem única>", "conversa": ["<primeira mensagem, com outra situação>", '
            '"<segunda mensagem da mesma pessoa, a aprofundar ou com um «e se»>"]}'
        )))
    pares = [(tema.strip(), perfil) for tema in TEMAS_CONVERSA for perfil in rng.sample(PERFIS, 3)]
    rng.shuffle(pares)
    for i, (tema, perfil) in enumerate(pares[:230]):
        n = 2 if i % 3 else 3
        jobs.append(pedido(f"c_{i:03d}", (
            f"Imagina {perfil}, em Portugal, a falar com um assistente. Assunto: {tema}.\n"
            f"Escreve em Português Europeu as {n} mensagens que essa pessoa envia (só as dela), com pormenores concretos e um "
            "pedido claro em cada uma; as seguintes continuam a conversa e fazem sentido com qualquer boa resposta anterior. "
            f'Nada de frases feitas nem de textos em falta. Devolve só uma lista JSON com {n} textos.'
        )))
    for i, categoria in enumerate(CATEGORIAS_SIMPLES):
        jobs.append(pedido(f"s_{i:02d}", (
            f"Escreve 9 pedidos curtos e diferentes que pessoas em Portugal fariam a um assistente, do tipo: {categoria}. "
            "Cada um tem de ter uma resposta curta e certa (uma palavra a três frases). Português Europeu, linguagem natural. "
            "Devolve só uma lista JSON com 9 textos."
        )))
    textos = [r for r in le(ROOT / "data/phase4/curated/ptpt_web_grounding.jsonl") if 700 <= len(r["text"]) <= 2200]
    textos += [r for r in le(ROOT / "data/phase4/curated/portugal_knowledge.jsonl") if 500 <= len(r["text"]) <= 2200]
    for i, registo in enumerate(rng.sample(textos, 80)):
        foco = ["compreensão do texto e intenção do autor", "gramática portuguesa (funções sintáticas, classes de palavras, orações)",
                "conhecimento que se deduz do texto", "sentido de palavras e relações entre frases"][i % 4]
        job = pedido(f"m_{i:02d}", (
            f"Texto:\n{registo['text'][:2000]}\n\nCria uma pergunta de escolha múltipla de nível de 12.º ano sobre: {foco}. "
            "Inclui no enunciado a passagem necessária. Quatro opções plausíveis e só uma certa. Português Europeu. "
            'Devolve só este JSON: {"enunciado": "...", "opcoes": ["...", "...", "...", "..."]}'
        ))
        job["origem"] = {"source": registo["source"], "license": registo["license"]}
        jobs.append(job)
    conversas = sorted(le(ROOT / "data/benchmarks/camoes_eval_100/conversations.jsonl"), key=lambda c: c["id"])
    for conversa in random.Random(SEED).sample(conversas, args.dev):
        for variante in ("v1", "v2"):
            jobs.append({"id": f"dev_{variante}_{conversa['id']}", "modo": variante, "user_turns": conversa["user_turns"]})
    escreve(args.dir / "onda0_jobs.jsonl", jobs)
    print(Counter(job["id"].split("_")[0] for job in jobs))


def textos_de_avaliacao(selado: Path) -> tuple[list[str], list[str]]:
    from build_cycle3_opcd_prompts import _collect_all_eval_texts

    treze, oito = _collect_all_eval_texts()
    extra: list[str] = []
    tuga = ROOT / "results/tugabench/driver/prompts.jsonl"
    if tuga.exists():
        extra += [m["content"] for r in le(tuga) for m in r["messages"] if m["role"] == "user"]
    if not (selado / "praticas.jsonl").exists():
        raise SystemExit("ABORTADO: faltam os testes selados para verificar sobreposição")
    # Só para verificar sobreposição; o conteúdo selado nunca se imprime.
    extra += [t for r in le(selado / "conversas.jsonl") for t in r["user_turns"]]
    extra += [r["pergunta"] for r in le(selado / "praticas.jsonl")]
    return treze + extra, oito + extra


def limpos(grupos: list[list[str]], selado: Path) -> list[bool]:
    """True quando a conversa não partilha 13-gramas (nem 8-gramas nos testes conversacionais)."""
    treze, oito = textos_de_avaliacao(selado)
    blobs = [" ".join(turnos) for turnos in grupos]
    maus = set(find_contaminated_examples(treze, blobs, n=13).contaminated_indices)
    maus |= set(find_contaminated_examples(oito, blobs, n=8).contaminated_indices)
    return [i not in maus for i in range(len(blobs))]


def pergunta_boa(texto: Any, *, minimo: int = 25, maximo: int = 700) -> bool:
    return (isinstance(texto, str) and minimo <= len(texto.strip()) <= maximo and not analyze_text(texto).matches
            and not analyze_pre_ao90(texto).matches and not re.search(r"(?i)\bartigos?\s+\d|decreto-lei|\[|<", texto))


def onda1(args: argparse.Namespace) -> None:
    rng = random.Random(SEED + 1)
    artigos = {a["id"]: a for a in load_library()}
    indice = LawIndex([a for a in artigos.values() if a["grupo"] == "A"])
    origem_mcq = {j["id"]: j["origem"] for j in le(args.dir / "onda0_jobs.jsonl") if j["id"].startswith("m_")}
    bruto = {r["id"]: r["texto"] for r in le(args.dir / "onda0.jsonl") if r["modo"] == "cru"}

    praticas, conversas, simples, mcq, contas = [], [], [], [], Counter()
    for ident, texto in bruto.items():
        dados = le_json(texto)
        tipo = ident.split("_")[0]
        contas[f"{tipo}_recebidas"] += 1
        if tipo == "q" and isinstance(dados, dict):
            try:
                frequencia = int(dados.get("frequencia", 0))
            except (TypeError, ValueError):
                continue
            conversa = dados.get("conversa")
            if pergunta_boa(dados.get("pergunta")) and isinstance(conversa, list) and len(conversa) == 2 and all(map(pergunta_boa, conversa)):
                praticas.append({"artigo": ident[2:], "freq": frequencia, "pergunta": dados["pergunta"].strip(),
                                 "conversa": [t.strip() for t in conversa]})
        elif tipo == "c" and isinstance(dados, list) and 2 <= len(dados) <= 3 and all(pergunta_boa(t, minimo=12) for t in dados):
            conversas.append([t.strip() for t in dados])
        elif tipo == "s" and isinstance(dados, list):
            simples += [[t.strip()] for t in dados if pergunta_boa(t, minimo=8, maximo=250)]
        elif tipo == "m" and isinstance(dados, dict) and isinstance(dados.get("opcoes"), list) and len(dados["opcoes"]) == 4:
            if isinstance(dados.get("enunciado"), str) and all(isinstance(o, str) and o.strip() for o in dados["opcoes"]):
                mcq.append({"enunciado": dados["enunciado"].strip(), "opcoes": [re.sub(r"^[A-D][).:]\s*", "", o.strip()) for o in dados["opcoes"]],
                            **origem_mcq[ident]})

    cultura = [r for r in le(ROOT / "data/phase5/muse_v02/dpo_prompts.jsonl")
               if r.get("source") == "amalia-llm/PT-Culture_Data" and r.get("user_turns") and all(pergunta_boa(t, minimo=15) for t in r["user_turns"])]
    rng.shuffle(cultura)
    cultura_t = [r["user_turns"][:2] for r in cultura[:120]]

    limpa = lambda grupos: [g for g, ok in zip(grupos, limpos(grupos, args.selado), strict=True) if ok]  # noqa: E731
    ok = limpos([[p["pergunta"], *p["conversa"]] for p in praticas], args.selado)
    praticas = [p for p, bom in zip(praticas, ok, strict=True) if bom]
    conversas, simples, cultura_t = limpa(conversas), limpa(simples), limpa(cultura_t)
    ok = limpos([[m["enunciado"]] for m in mcq], args.selado)
    mcq = [m for m, bom in zip(mcq, ok, strict=True) if bom]

    # Artigos mais procurados primeiro, com um máximo por tema para não concentrar o treino.
    rng.shuffle(praticas)
    praticas.sort(key=lambda p: -p["freq"])
    por_tema: Counter[str] = Counter()
    escolhidas = []
    for p in praticas:
        tema = artigos[p["artigo"]]["tema"]
        if p["freq"] >= 3 and por_tema[tema] < (16 if tema in {"arrendamento", "casamento e divórcio"} else 7):
            por_tema[tema] += 1
            escolhidas.append(p)
    escolhidas = escolhidas[: ALVO["artigos_treino"] + ALVO["artigos_dev"]]
    rng.shuffle(escolhidas)
    n_dev = min(ALVO["artigos_dev"], len(escolhidas) // 4)
    dev, treino = escolhidas[:n_dev], escolhidas[n_dev:]

    def fontes(ident: str, turnos: list[str]) -> str:
        artigo = artigos[ident]
        vizinhos = [a for a in indice.search([" ".join(turnos), f"{artigo['epigrafe']} {artigo['tema']}"], k=6) if a["id"] != ident]
        return format_passages([artigo, *vizinhos[:4]])

    jobs: list[dict[str, Any]] = []
    for p in dev:
        base = {"user_turns": [p["pergunta"]], "artigo": p["artigo"]}
        jobs.append({"id": f"devp_aluno_{p['artigo']}", "modo": "aluno", **base})
        for variante in ("v1", "v2"):
            jobs.append({"id": f"devp_{variante}_{p['artigo']}", "modo": variante, "fontes": fontes(p["artigo"], [p["pergunta"]]), **base})

    futuros: list[dict[str, Any]] = []  # exemplos em que o professor escreve (onda 2)

    def reparte(grupo: str, i: int, turnos: list[str], proveniencia: dict[str, str], *, aluno_escreve: bool, **extra: Any) -> None:
        job = {"id": f"t_{grupo}_{i:03d}_{'rev' if aluno_escreve else 'fwd'}", "modo": "treino_rev" if aluno_escreve else "treino_fwd",
               "grupo": grupo, "user_turns": turnos, "proveniencia": proveniencia, **extra}
        (jobs if aluno_escreve else futuros).append(job)

    muse = {"source": "Muse-Glimmer-1.5-30B (perguntas geradas)", "license": "derivado do modelo base"}
    for i, p in enumerate(treino):
        lei = {**muse, "source": muse["source"] + " + legislação oficial"}
        for j, turnos in enumerate(([p["pergunta"]], p["conversa"])):
            reparte("pratica", 2 * i + j, turnos, lei, aluno_escreve=(i + j) % 2 == 0, artigo=p["artigo"], fontes=fontes(p["artigo"], turnos))
    rng.shuffle(conversas)
    rng.shuffle(simples)
    for i, turnos in enumerate(conversas[: ALVO["conversas"]]):
        reparte("conversa", i, turnos, muse, aluno_escreve=i % 2 == 0)
    for i, turnos in enumerate(cultura_t[: ALVO["cultura"]]):
        reparte("cultura", i, turnos, {"source": "amalia-llm/PT-Culture_Data", "license": "apache-2.0"}, aluno_escreve=i % 2 == 0)
    for i, turnos in enumerate(simples[: ALVO["simples"]]):
        reparte("simples", i, turnos, muse, aluno_escreve=i % 2 == 0)
    for i, m in enumerate(mcq[: ALVO["mcq"]]):
        opcoes = "\n".join(f"{letra}) {texto}" for letra, texto in zip("ABCD", m["opcoes"], strict=True))
        if i % 2:
            mensagens = [{"role": "system", "content": DEFAULT_PT_PT_SYSTEM_PROMPT},
                         {"role": "user", "content": MCQ_PROMPT_TEMPLATE.format(question=m["enunciado"], options=opcoes)}]
        else:
            mensagens = [{"role": "user", "content": f"{m['enunciado']}\n\n{opcoes}\n\nQual é a opção correta? Justifica em poucas frases."}]
        jobs.append({"id": f"r_mcq_{i:02d}", "modo": "cru", "messages": mensagens, "effort": "low", "max_tokens": 4096, "grupo": "mcq",
                     "proveniencia": {"source": m["source"] + " (pergunta gerada pelo Muse)", "license": m["license"]}})
    escreve(args.dir / "onda1_jobs.jsonl", jobs)
    escreve(args.dir / "onda2_base.jsonl", futuros)
    resumo = {"recebidas": dict(contas), "validas": {"praticas": len(praticas), "conversas": len(conversas), "simples": len(simples),
              "cultura": len(cultura_t), "mcq": len(mcq)}, "dev_pratica": len(dev), "artigos_treino": len(treino),
              "temas_treino": len({artigos[p["artigo"]]["tema"] for p in treino}), "onda1": len(jobs), "onda2": len(futuros)}
    (args.dir / "onda1_resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(resumo, ensure_ascii=False))
    if len(treino) < 90 or len(conversas) < 110:
        raise SystemExit("ABORTADO: perguntas válidas a menos para treinar")


def onda2(args: argparse.Namespace) -> None:
    jobs = le(args.dir / "onda2_base.jsonl")
    for job in jobs:
        job["revisao"] = args.variante == "v2"
    escreve(args.dir / "onda2_jobs.jsonl", jobs)
    print(len(jobs), "trabalhos, revisão =", args.variante == "v2")


FUGA_DE_CONTEXTO = re.compile(r"(?i)\b(textos? (oficia|fornecid|acima|dado)|excertos?|fontes? (fornecid|oficia|acima)|documentos? fornecid|"
                              r"vers[ãa]o (final|revista)|rascunho|artigo \d+\.?º)")


def motivo_de_rejeicao(linha: dict[str, Any]) -> str | None:
    texto, ultimo = linha["response_text"], linha["turnos"][-1]
    if any(t["fim"] != "stop" for t in linha["turnos"]):
        return "cortada"
    if len(texto) < 2 or is_degenerate_loop(texto):
        return "vazia_ou_loop"
    if linha["modo"] == "treino_fwd":
        if analyze_text(texto).matches or analyze_pre_ao90(texto).matches:
            return "marca_do_detetor"
        if FUGA_DE_CONTEXTO.search(texto):
            return "fala_das_fontes"
        if ultimo.get("rascunho") and len(texto) < 0.35 * len(ultimo["rascunho"]):
            return "revisao_curta_demais"
    if not linha.get("teacher_reasoning") or not linha.get("student_reasoning"):
        return "sem_raciocinio"
    return None


def monta(args: argparse.Namespace) -> None:
    jobs = {j["id"]: j for nome in ("onda1_jobs", "onda2_jobs") for j in le(args.dir / f"{nome}.jsonl")}
    linhas, fora, por_fonte = [], Counter(), Counter()
    for bruto in le(args.dir / "onda1.jsonl") + le(args.dir / "onda2.jsonl"):
        job = jobs.get(bruto["id"])
        if not job or not job.get("grupo"):
            continue
        if bruto["modo"] == "cru":  # replay de perguntas de escolha múltipla: professor = Base
            if bruto["fim"] != "stop" or not bruto["texto"] or is_degenerate_loop(bruto["texto"]):
                fora["replay_mau"] += 1
                continue
            linha = {"task_id": bruto["id"], "kind": "replay", "subkind": "replay_mcq", "kl_mode": "reverse_kl", "reasoning_effort": "low",
                     "student_messages": job["messages"], "teacher_messages": job["messages"], "response_text": bruto["texto"],
                     "reasoning_content": bruto["raciocinio"]}
        else:
            motivo = motivo_de_rejeicao(bruto)
            if motivo:
                fora[f"{job['grupo']}:{motivo}"] += 1
                continue
            rev = bruto["modo"] == "treino_rev"
            marcas = bool(analyze_text(bruto["response_text"]).matches or analyze_pre_ao90(bruto["response_text"]).matches)
            linha = {"task_id": bruto["id"], "kind": "chat", "subkind": f"{job['grupo']}_{'rev' if rev else 'fwd'}",
                     "kl_mode": "reverse_kl" if rev else "forward_kl", "reasoning_effort": "low", "teacher_reasoning_effort": args.teacher_effort,
                     "student_messages": bruto["student_messages"], "teacher_messages": bruto["teacher_messages"],
                     "student_reasoning": bruto["student_reasoning"], "teacher_reasoning": bruto["teacher_reasoning"],
                     "response_text": bruto["response_text"], "has_detector_marks": marcas,
                     # o aluno pode escrever factos errados: aí só conta a correção do professor, nunca o texto dele
                     "sft_alpha_override": 0.0 if rev else None}
        linha.update(job["proveniencia"])
        linhas.append(linha)
    antigos = [r for r in le(ROOT / "results/cycle3_stage1/opcd_rollouts/opcd_train_480.jsonl") if r["kind"] == "replay"]
    linhas += antigos
    respostas_ok = limpos([[r["response_text"]] for r in linhas], args.selado)
    fora["contaminada"] = respostas_ok.count(False)
    linhas = [r for r, bom in zip(linhas, respostas_ok, strict=True) if bom]
    random.Random(SEED).shuffle(linhas)
    for linha in linhas:
        por_fonte[f"{linha['source']} | {linha['license']}"] += 1
    destino = args.dir / "treino_c4.jsonl"
    escreve(destino, linhas)
    manifesto = {"exemplos": len(linhas), "por_tipo": dict(Counter(r["subkind"] for r in linhas)), "por_kl": dict(Counter(r["kl_mode"] for r in linhas)),
                 "por_fonte_e_licenca": dict(por_fonte), "rejeitados": dict(fora), "sha256": hashlib.sha256(destino.read_bytes()).hexdigest()}
    (args.dir / "treino_c4_manifest.json").write_text(json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifesto, ensure_ascii=False))
    if len(linhas) < 450:
        raise SystemExit("ABORTADO: menos de 450 exemplos válidos")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("etapa", choices=["onda0", "onda1", "onda2", "monta"])
    parser.add_argument("--dir", type=Path, default=ROOT / "data/phase5/cycle4/geracao")
    parser.add_argument("--selado", type=Path, default=ROOT / "results/cycle4/selado")
    parser.add_argument("--dev", type=int, default=50)
    parser.add_argument("--variante", choices=["v1", "v2"], default="v2")
    parser.add_argument("--teacher-effort", default="medium")
    args = parser.parse_args()
    {"onda0": onda0, "onda1": onda1, "onda2": onda2, "monta": monta}[args.etapa](args)


if __name__ == "__main__":
    main()
