"""Testes do Ciclo 4: biblioteca de leis, geração do professor com fontes e destilação com raciocínios separados."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from build_cycle4_jobs import FUGA_DE_CONTEXTO, le_json, motivo_de_rejeicao, pergunta_boa  # noqa: E402
from build_cycle4_library import parse_pgdl  # noqa: E402
from generate_cycle4_data import Gerador  # noqa: E402

from camoes.data.law_library import LawIndex, format_passages, split_themes, theme_of  # noqa: E402


def _artigo(nid: int, lei: str, area: str, numero: str, epigrafe: str, texto: str) -> dict:
    return {"id": f"{nid}_{numero}", "nid": nid, "lei": lei, "area": area, "artigo": numero, "epigrafe": epigrafe, "texto": texto}


ARTIGOS = [
    _artigo(775, "Código Civil", "casa_familia", "1076", "Antecipação de rendas", "As partes podem caucionar até duas rendas."),
    _artigo(691, "NRAU", "habitacao", "24", "Coeficiente de atualização", "O coeficiente de atualização anual da renda."),
    _artigo(1047, "Código do Trabalho", "trabalho", "238", "Duração do período de férias", "O período anual de férias tem 22 dias úteis."),
    _artigo(1047, "Código do Trabalho", "trabalho", "43", "Licença parental do pai", "É obrigatório o gozo de uma licença."),
    _artigo(349, "Código da Estrada", "automovel", "27", "Limites de velocidade", "Dentro das localidades, 50 km/h."),
]


def test_temas_juntam_leis_do_mesmo_assunto_e_o_sorteio_e_estavel():
    assert theme_of(ARTIGOS[0]) == theme_of(ARTIGOS[1]) == "arrendamento"
    assert theme_of(ARTIGOS[2]) != theme_of(ARTIGOS[3])
    split = split_themes(ARTIGOS)
    assert set(split.values()) == {"A", "B"}
    assert split_themes(ARTIGOS) == split


def test_pesquisa_encontra_o_artigo_e_respeita_limite_de_texto():
    index = LawIndex([{**a, "tema": theme_of(a)} for a in ARTIGOS])
    assert index.search("quantos dias de férias tenho", 1)[0]["artigo"] == "238"
    assert index.search(["limite de velocidade", "localidades"], 1)[0]["nid"] == 349
    texto = format_passages([{**ARTIGOS[2], "texto": "linha\n" * 2000}, ARTIGOS[4]], max_chars=300, total_chars=400)
    assert texto.count("[") == 1 and "(…)" in texto


def test_leitura_da_pagina_ignora_comentarios_html():
    pagina = (
        "<!-- <td class=txt_base_b_l>x Artigo 9.º<br> Falso</td><td class=txt_base_n_l>não</td> -->"
        "<td class=txt_base_b_l><font>&nbsp;&nbsp;Artigo 43.º-A<br> \r\nLicença </td><tr>"
        "<td valign=top class=txt_base_n_l>1 - São 28 dias.\r <BR> 2 - Depois, 7 dias.</td>"
    )
    assert parse_pgdl(pagina.encode("cp1252")) == [("43-A", "Licença", "1 - São 28 dias.\n2 - Depois, 7 dias.")]


def test_filtros_das_perguntas():
    assert le_json('Claro:\n["a", "b"]\nfim') == ["a", "b"]
    assert le_json("sem json") is None
    assert pergunta_boa("O senhorio quer subir-me a renda este ano, pode fazê-lo?")
    assert not pergunta_boa("O que diz o artigo 43 sobre a licença do pai?")
    assert not pergunta_boa("Você precisa usar o celular para abrir o aplicativo agora mesmo?")


def test_rejeicao_de_respostas_que_revelam_o_contexto():
    base = {"modo": "treino_fwd", "turnos": [{"fim": "stop"}], "teacher_reasoning": "a", "student_reasoning": "b"}
    assert motivo_de_rejeicao({**base, "response_text": "Tens direito a 28 dias de licença."}) is None
    assert motivo_de_rejeicao({**base, "response_text": "Segundo os textos oficiais, são 28 dias."}) == "fala_das_fontes"
    assert motivo_de_rejeicao({**base, "response_text": "São 28 dias.", "turnos": [{"fim": "length"}]}) == "cortada"
    assert motivo_de_rejeicao({**base, "response_text": "São 28 dias.", "student_reasoning": ""}) == "sem_raciocinio"
    assert not FUGA_DE_CONTEXTO.search("Podes ler o texto e a fonte da notícia.")


class _Cliente:
    """Regista os pedidos e devolve respostas numeradas."""

    def __init__(self) -> None:
        self.pedidos: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.pedidos.append(kwargs)
        n = len(self.pedidos)
        so = bool(kwargs["extra_body"].get("stop_token_ids"))
        msg = SimpleNamespace(content=None if so else f"resposta {n}", reasoning_content=f"raciocínio {n}", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=SimpleNamespace(completion_tokens=5))


def test_aluno_nunca_ve_as_fontes_e_a_revisao_so_existe_no_lado_do_professor():
    gen = Gerador(_Cliente(), "m", temperature=0.7, seed=1, teacher_effort="medium")
    job = {"id": "x", "modo": "treino_fwd", "user_turns": ["um", "dois"], "fontes": "TEXTO LEGAL", "revisao": True}
    out = gen.executa(job)
    assert all("TEXTO LEGAL" not in m["content"] and m["role"] != "system" for m in out["student_messages"])
    assert "TEXTO LEGAL" in out["teacher_messages"][0]["content"]
    assert [m["role"] for m in out["teacher_messages"]] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert out["student_messages"][-1] == {"role": "user", "content": "dois"}
    assert out["response_text"] == out["turnos"][-1]["texto"] and out["turnos"][-1]["rascunho"]
    assert out["student_reasoning"] != out["teacher_reasoning"]

    gen = Gerador(_Cliente(), "m", temperature=0.7, seed=1, teacher_effort="medium")
    out = gen.executa({"id": "y", "modo": "treino_rev", "user_turns": ["um"], "fontes": "TEXTO LEGAL"})
    assert "TEXTO LEGAL" not in str(gen.client.pedidos[0]["messages"]) and "TEXTO LEGAL" in str(gen.client.pedidos[1]["messages"])
    assert out["student_reasoning"] == "raciocínio 1" and out["teacher_reasoning"] == "raciocínio 2"


def test_destilacao_com_raciocinios_separados_treina_so_o_corpo(tmp_path):
    from test_cycle3_passo0 import _create_tiny_causal_lm
    from train_muse_opcd import render_opcd_example
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(_create_tiny_causal_lm(tmp_path / "tok")))
    linha = {
        "task_id": "t", "kind": "chat", "kl_mode": "forward_kl", "response_text": "verifica o contrato logo .",
        "student_messages": [{"role": "user", "content": "o pedido ?"}],
        "teacher_messages": [{"role": "system", "content": "verifica o contrato ."}, {"role": "user", "content": "o pedido ?"}],
        "student_reasoning": "o pedido", "teacher_reasoning": "o contrato logo",
    }
    ex = render_opcd_example(tok, linha, max_seq_len=256, teacher_max_seq_len=512)
    assert ex is not None and len(ex["teacher_ids"]) > len(ex["student_ids"])
    assert [ex["student_ids"][p + 1] for p in ex["s_pos"]] == ex["target_ids"] == [ex["teacher_ids"][p + 1] for p in ex["t_pos"]]
    comum = render_opcd_example(tok, {**{k: v for k, v in linha.items() if not k.endswith("_reasoning")}}, max_seq_len=256)
    assert ex["target_ids"] == comum["target_ids"]
