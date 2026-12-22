"""Biblioteca de legislação portuguesa de uso quotidiano (Ciclo 4, "Professor com fontes").

Descarrega legislação consolidada (1 pedido por segundo), divide-a por artigo e escreve
`data/phase5/cycle4/biblioteca/artigos.jsonl` + `manifest.json`.

Direitos: os textos de leis e atos oficiais não são protegidos (CDADC, art. 8.º); só se guarda
o texto do artigo e a sua origem, nunca notas, comentários ou jurisprudência das páginas.
As leis foram escolhidas por área da vida quotidiana e nunca a partir de perguntas de benchmarks.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import time
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/phase5/cycle4/biblioteca"
UA = "Mozilla/5.0 (compatible; research-crawler)"
PGDL = "https://www.pgdlisboa.pt/leis/lei_mostra_articulado.php?nid={nid}&tabela=leis&so_miolo="
PGDL_PAGINA = (
    "https://www.pgdlisboa.pt/leis/lei_mostra_articulado.php?ficha={ficha}&artigo_id=&nid={nid}"
    "&pagina={pagina}&tabela=leis&nversao=&so_miolo="
)
AT = "https://info.portaldasfinancas.gov.pt/pt/informacao_fiscal/codigos_tributarios/"

# (nid, nome curto, área, intervalos de artigos ou None = todos)
LEIS: list[tuple[int, str, str, list[tuple[int, int]] | None]] = [
    (1047, "Código do Trabalho", "trabalho", [(24, 65), (89, 96), (106, 114), (127, 129), (139, 149),
     (165, 171), (197, 269), (270, 280), (323, 325), (333, 337), (338, 403)]),
    (2944, "Regime do Serviço Doméstico", "trabalho", None),
    (1156, "Regime de Acidentes de Trabalho e Doenças Profissionais", "trabalho", [(1, 75)]),
    (1136, "Regulamentação do Código do Trabalho (menores e trabalhador-estudante)", "trabalho", None),
    (775, "Código Civil", "casa_familia", [(122, 133), (309, 327), (874, 922), (1022, 1113), (1207, 1230),
     (1346, 1375), (1414, 1438), (1577, 1625), (1671, 1736), (1773, 1795), (1874, 1920), (2003, 2020),
     (2024, 2078), (2101, 2168), (2179, 2210)]),
    (691, "Novo Regime do Arrendamento Urbano (NRAU)", "habitacao", None),
    (725, "Regime da Propriedade Horizontal", "habitacao", None),
    (3085, "Regime do Alojamento Local", "habitacao", None),
    (2842, "Regime do Crédito à Habitação", "credito", [(1, 45)]),
    (1107, "Regime do Crédito aos Consumidores", "credito", None),
    (2811, "Mudança de Contas de Pagamento", "credito", None),
    (3471, "Direitos do Consumidor na Compra de Bens e Serviços Digitais", "consumo", None),
    (2062, "Contratos à Distância e Fora do Estabelecimento", "consumo", None),
    (726, "Lei de Defesa do Consumidor", "consumo", None),
    (1436, "Lei dos Serviços Públicos Essenciais", "consumo", None),
    (3560, "Lei das Comunicações Eletrónicas", "consumo", [(110, 145)]),
    (737, "Livro de Reclamações", "consumo", None),
    (1067, "Práticas Comerciais Desleais", "consumo", None),
    (837, "Cláusulas Contratuais Gerais", "consumo", [(1, 25)]),
    (2657, "Regime do Contrato de Seguro", "consumo", [(1, 62), (91, 122)]),
    (973, "Seguro Automóvel Obrigatório", "automovel", [(1, 75)]),
    (349, "Código da Estrada", "automovel", None),
    (1757, "Regulamento da Habilitação Legal para Conduzir", "automovel", None),
    (3394, "Transporte Rodoviário de Passageiros", "consumo", None),
    (2616, "Atendimento Prioritário", "servicos_publicos", None),
    (2807, "Cartão de Cidadão", "servicos_publicos", None),
    (1445, "Regime dos Passaportes", "servicos_publicos", None),
    (2248, "Código do Procedimento Administrativo", "servicos_publicos", [(1, 19), (53, 133), (184, 199)]),
    (614, "Lei da Nacionalidade", "estrangeiros", None),
    (920, "Lei de Estrangeiros", "estrangeiros", [(1, 133)]),
    (873, "Residência de Cidadãos da UE e Famílias", "estrangeiros", None),
    (2292, "Direitos e Deveres do Utente de Saúde", "saude", None),
    (3557, "Estatuto do Serviço Nacional de Saúde", "saude", [(1, 30)]),
    (1765, "Testamento Vital", "saude", None),
    (3144, "Estatuto do Cuidador Informal", "apoios_sociais", None),
    (3510, "Reconhecimento do Cuidador Informal", "apoios_sociais", None),
    (2243, "Bases da Segurança Social", "apoios_sociais", None),
    # Lei n.º 13/2003 (RSI) fica de fora: revogada pelo DL n.º 166/2026 com efeitos a 31/12/2026.
    (2779, "Prestação Social para a Inclusão", "apoios_sociais", None),
    (4079, "Prestação Social Única", "apoios_sociais", None),
    (80, "Acesso ao Direito e aos Tribunais (apoio judiciário)", "justica", None),
    (724, "Julgados de Paz", "justica", [(1, 65)]),
    (901, "Proteção das Uniões de Facto", "casa_familia", None),
    (682, "Código do Registo Civil", "casa_familia", [(96, 116), (117, 160), (187, 214), (271, 274)]),
    (1210, "Regulamento Geral do Ruído", "vizinhanca", None),
    (347, "Proteção dos Animais de Companhia", "vizinhanca", [(1, 30)]),
    (3093, "Sistema de Informação de Animais de Companhia", "vizinhanca", None),
    (1310, "Detenção de Animais Perigosos", "vizinhanca", None),
    (1793, "Estatuto do Aluno e Ética Escolar", "educacao", None),
    (3545, "Pagamento de Impostos em Prestações", "impostos", None),
]

# (pasta do índice, nome curto, artigos)
CODIGOS_AT = [
    ("cirs_rep/Pages/codigo-do-irs-indice.aspx", "Código do IRS", r"^(1|2|3|8|9|10|12|13|15|16|22|25|28|31|41|43|50|51|53|55|56|57|58|59|60|68|69|70|71|72|75|76|77|78|79|81|83|84|97|98|99|101|102|104|112|115|116|119|128)(-[A-Z])?$"),
    ("civa_rep/Pages/codigo-do-iva-indice.aspx", "Código do IVA", r"^(1|2|3|4|7|8|9|16|18|29|32|35|36|37|40|41|53|54|55|56|57|58|60)(-[A-Z])?$"),
    ("cimi/Pages/codigo-do-imi-indice.aspx", "Código do IMI", r"^(1|2|3|4|5|6|7|8|9|10|11|13|37|38|45|46|112|113|118|119|120|129|130)(-[A-Z])?$"),
    ("cimt/Pages/codigo-do-imt-indice.aspx", "Código do IMT", r"^(1|2|4|5|9|11|12|17|18|19|21|22|36|37)(-[A-Z])?$"),
    ("selo/Pages/codigo-do-imposto-do-selo-indice.aspx", "Código do Imposto do Selo", r"^(1|2|3|5|6|26|28|60)(-[A-Z])?$"),
]


def fetch(url: str, cache: Path) -> bytes:
    if cache.exists():
        return cache.read_bytes()
    time.sleep(1.0)
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    data = urllib.request.urlopen(request, timeout=90).read()
    cache.write_bytes(data)
    return data


def limpa(fragmento: str) -> str:
    texto = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>|</tr>", "\n", fragmento)
    texto = html.unescape(re.sub(r"<[^>]+>", "", texto)).replace("\xa0", " ").replace("\u200b", "")
    linhas = [re.sub(r"[ \t\r]+", " ", linha).strip() for linha in texto.split("\n")]
    return "\n".join(linha for linha in linhas if linha)


def parse_pgdl(raw: bytes) -> list[tuple[str, str, str]]:
    """Devolve (número, epígrafe, texto) de cada artigo de uma página da PGDL."""
    s = re.sub(r"(?s)<!--.*?-->", "", raw.decode("cp1252", errors="replace"))
    padrao = re.compile(
        r"(?s)class=txt_base_b_l>.{0,200}?Artigo\s+(\d+)\s*\.?\s*[ºo°]?\s*((?:-\s*[A-Z]{1,2})?)\s*<br>(.*?)</td>"
        r".*?class=txt_base_n_l>(.*?)</td>"
    )
    artigos = []
    for numero, letra, epigrafe, corpo in padrao.findall(s):
        artigos.append((numero + letra.replace(" ", ""), limpa(epigrafe).strip("() "), limpa(corpo)))
    return artigos


def parse_at(raw: bytes) -> str:
    s = raw.decode("utf-8", errors="replace")
    s = re.sub(r"(?s)<!--.*?-->|<script.*?</script>|<style.*?</style>", "", s)
    inicio = re.search(r"(?i)<div[^>]*id=\"[^\"]*(?:RichHtmlField|PageContent|WebPartWPQ)[^\"]*\"[^>]*>", s)
    return limpa(s[inicio.end():] if inicio else s)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="só estes nids, separados por vírgulas")
    args = parser.parse_args()
    so = {int(x) for x in args.only.split(",")} if args.only else None
    raw_dir = OUT / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    registos, fontes = [], []

    for nid, nome, area, intervalos in LEIS:
        if so and nid not in so:
            continue
        url = PGDL.format(nid=nid)
        primeira = fetch(url, raw_dir / f"pgdl_{nid}.html")
        artigos = parse_pgdl(primeira)
        fichas = {int(f) for f in re.findall(rf"ficha=(\d+)&(?:amp;)?artigo_id=&(?:amp;)?nid={nid}&",
                                             primeira.decode("cp1252", errors="replace"))}
        for ficha in range(101, max(fichas, default=0) + 1, 100):
            pagina = ficha // 100 + 1
            endereco = PGDL_PAGINA.format(ficha=ficha, nid=nid, pagina=pagina)
            artigos += parse_pgdl(fetch(endereco, raw_dir / f"pgdl_{nid}_p{pagina}.html"))
        vistos: set[str] = set()
        for numero, epigrafe, texto in artigos:
            n = int(re.match(r"\d+", numero).group())
            if intervalos and not any(a <= n <= b for a, b in intervalos):
                continue
            if numero in vistos or len(texto) < 40 or re.search(r"(?i)^[\[(]?\s*revogad", texto):
                continue
            vistos.add(numero)
            registos.append({"id": f"pgdl{nid}_{numero}", "lei": nome, "area": area, "artigo": numero,
                             "epigrafe": epigrafe, "texto": texto, "url": url, "nid": nid})
        fontes.append({"nid": nid, "lei": nome, "area": area, "url": url, "artigos_na_pagina": len(artigos),
                       "artigos_guardados": len(vistos)})
        print(f"{nid:5d} {nome[:60]:60s} {len(artigos):5d} -> {len(vistos)}")

    for caminho, nome, regra in ([] if so else CODIGOS_AT):
        url = AT + caminho
        indice = fetch(url, raw_dir / ("at_" + caminho.split("/")[0] + "_indice.html")).decode("utf-8", errors="replace")
        guardados = 0
        ligacoes: dict[str, tuple[str, str]] = {}
        for href, rotulo in re.findall(r"(?s)<a[^>]*href=\"([^\"]+\.aspx)\"[^>]*>(.*?)</a>", indice):
            m = re.search(r"/[a-z_-]+?(\d+)-?([a-z])?\.aspx$", href)
            titulo = limpa(rotulo)
            if m and titulo and not re.match(r"(?i)cap[íi]tulo|sec[çc]|subsec|artigo|t[íi]tulo", titulo):
                ligacoes.setdefault(m.group(1) + ("-" + m.group(2).upper() if m.group(2) else ""),
                                    (html.unescape(href), titulo))
        if nome == "Código do IVA":  # o índice usa outro nome de ficheiro no artigo 53.º
            ligacoes.setdefault("53", ("/pt/informacao_fiscal/codigos_tributarios/civa_rep/Pages/artigo-53-o-do-civa.aspx",
                                       "Âmbito de aplicação do regime especial de isenção"))
        for numero, (href, titulo) in ligacoes.items():
            if not re.match(regra, numero):
                continue
            alvo = href if href.startswith("http") else "https://info.portaldasfinancas.gov.pt" + href
            cache = raw_dir / ("at_" + re.sub(r"\W+", "_", alvo.split("codigos_tributarios/")[-1]) + ".html")
            try:
                texto = parse_at(fetch(alvo, cache))
            except Exception as erro:  # registado no manifesto pelo total
                print("falhou", alvo, erro)
                continue
            registos.append({"id": f"at_{nome.split()[-1].lower()}_{numero}", "lei": nome, "area": "impostos",
                             "artigo": numero, "epigrafe": titulo, "texto": texto, "url": alvo, "nid": None})
            guardados += 1
        fontes.append({"lei": nome, "area": "impostos", "url": url, "artigos_na_pagina": len(ligacoes),
                       "artigos_guardados": guardados})
        print(f"   AT {nome:60s} {len(ligacoes):5d} -> {guardados}")

    destino = OUT / "artigos.jsonl"
    destino.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in registos), encoding="utf-8")
    manifesto = {"data": date.today().isoformat(), "direitos": "atos oficiais, CDADC art. 8.º", "fontes": fontes,
                 "artigos": len(registos), "sha256": hashlib.sha256(destino.read_bytes()).hexdigest()}
    (OUT / "manifest.json").write_text(json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8")
    print("total", len(registos))


if __name__ == "__main__":
    main()
