"""Aplicativo: analisa fotos e vídeos curtos, aponta quem está sem EPI e explica como o sistema funciona.

Rodar:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import os
import tempfile
from datetime import datetime
from functools import partial
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps

from epi import conteudo as T, paginas as P, visual as V
from epi.desenho import CORES, desenhar, linha
from epi.detector import Deteccao, Detector, filtrar
from epi.regras import avaliar_cena
from epi.relatorio import gerar
from epi.video import analisar_video

RAIZ = Path(__file__).parent
ITENS = ["capacete", "colete"]
SENSIBILIDADE = {"Muito menos alarmes": -0.2, "Menos alarmes": -0.1, "Calibrada": 0.0, "Mais faltas": 0.1, "Muito mais faltas": 0.2}
Image.MAX_IMAGE_PIXELS = 60_000_000

st.set_page_config(page_title="Detecção de EPI", page_icon="🦺", layout="wide")
V.aplicar()


@st.cache_resource(show_spinner="Carregando o modelo...")
def carregar():
    return Detector.do_pacote(RAIZ / "modelos")


@st.cache_data(show_spinner="Analisando a imagem...", max_entries=8)
def detectar(conteudo: bytes):
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(conteudo))).convert("RGB")
    im.thumbnail((2560, 2560))  # o modelo usa 576 px; guardar a foto inteira esgotaria a memória do plano gratuito
    # tuplas simples: o cache não depende da classe, que muda de identidade quando o app é atualizado no ar
    return im, [(d.classe, d.confianca, d.caixa) for d in carregar()[0].bruto(im, 0.1)]


def agora() -> datetime:
    return datetime.now(ZoneInfo("America/Sao_Paulo"))


def pct(v: float) -> str:
    return f"{100 * v:.0f}%"


def csv(linhas: list[dict]) -> bytes:
    return pd.DataFrame(linhas).to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")


def analisar() -> None:
    detector, meta = carregar()
    V.cabecalho("Capacete e colete: quem está sem?", "Envie uma foto ou um vídeo curto da obra. O sistema marca cada "
                "pessoa e aponta o que falta. Confirme cada ocorrência antes de qualquer medida.")

    with st.container(border=True, key="regras"):
        c1, c2 = st.columns(2, gap="large")
        exigidos = c1.pills("EPIs obrigatórios no local", ITENS, default=ITENS, selection_mode="multi",
                            format_func=str.capitalize)
        ajuste = SENSIBILIDADE[c2.select_slider(
            "Sensibilidade a faltas", list(SENSIBILIDADE), value="Calibrada",
            help="Para a direita, encontra mais faltas e gera mais alarmes falsos. Calibrada é o ponto usado nas medidas.")]
    limiares = {c: min(0.95, max(0.1, v - (ajuste if c.startswith("sem_") else 0)))
                for c, v in meta["limiares"].items()}
    st.caption("O app não guarda as imagens. O vídeo passa por um arquivo temporário, apagado ao fim da análise.")
    aba_foto, aba_video = st.tabs(["Foto", "Vídeo"])

    with aba_foto:
        if not exigidos:
            st.info("Escolha ao menos um EPI obrigatório.")
        exemplos = sorted((RAIZ / "exemplos").glob("*.jpg"))
        creditos = json.loads((RAIZ / "exemplos" / "creditos.json").read_text(encoding="utf-8")) if exemplos else {}
        c1, c2 = st.columns(2)
        with c1.container(border=True, height="stretch", key="envio_foto"):
            envio = st.file_uploader("Envie uma foto", type=["jpg", "jpeg", "png", "webp"])
        with c2.container(border=True, height="stretch", key="escolha_exemplo"):
            escolha = st.selectbox("Ou use um exemplo", [e.name for e in exemplos],
                                   format_func=lambda n: creditos.get(n, {}).get("titulo", n),
                                   index=[e.stem for e in exemplos].index("rua_sem_capacete") if exemplos else None,
                                   disabled=envio is not None)
            st.caption("Remova a foto enviada para voltar aos exemplos." if envio else
                       "Para baixar as fotos e testar o envio, abra Exemplos para testar.")
        conteudo = envio.getvalue() if envio else (RAIZ / "exemplos" / escolha).read_bytes() if escolha else None
        if conteudo and exigidos:
            try:
                imagem, dets = detectar(conteudo)
            except (OSError, Image.DecompressionBombError):
                st.error("Não consegui ler esta imagem. Envie um arquivo JPG, PNG ou WEBP.")
                st.stop()
            pessoas = avaliar_cena(filtrar([Deteccao(*d) for d in dets], limiares))
            res = [p.resultado(exigidos) for p in pessoas]
            anotada = desenhar(imagem, pessoas, exigidos)
            V.placas([("Não conformes", res.count("não conforme"), "falta" if "não conforme" in res else "neutra"),
                      ("Conformes", res.count("conforme"), "ok"),
                      ("A verificar", res.count("verificar"), "ver")])
            if "verificar" in res:
                st.caption("A verificar: cabeça ou tronco encobertos. O modelo não viu o EPI nem a falta dele.")
            st.image(anotada, width="stretch" if anotada.width > anotada.height else min(560, anotada.width))
            if not envio and escolha in creditos:
                st.caption(f"Foto: {creditos[escolha]['autor']}, {creditos[escolha]['licenca']}. "
                           f"[Origem]({creditos[escolha]['pagina']})")
            linhas = [linha(n, p, exigidos) for n, p in enumerate(pessoas, 1)]
            if linhas:
                V.tabela(linhas)
                resumo = {"não conformes": res.count("não conforme"), "conformes": res.count("conforme"),
                          "a verificar": res.count("verificar")}
                b1 = b2 = st.container(key="par_foto")
                b1.download_button("Baixar relatório", gerar("Relatório de EPI", resumo, linhas,
                                   [("Imagem analisada", anotada)], agora()),
                                   "relatorio_epi.html", "text/html", width="stretch")
                b2.download_button("Baixar tabela", csv(linhas), "relatorio_epi.csv", "text/csv", width="stretch")
            else:
                st.info("Nenhuma pessoa encontrada nesta foto.")

    with aba_video:
        st.write("Analisa 2 quadros por segundo, até 60 segundos. Uma falta só vira ocorrência se aparecer em "
                 "pelo menos dois quadros da mesma pessoa.")
        with st.container(key="envio_video"):
            video = st.file_uploader("Envie um vídeo", type=["mp4", "mov", "avi", "mkv", "webm"])
        if video and exigidos and st.button("Analisar vídeo", type="primary"):
            barra, previa = st.progress(0.0, "Analisando..."), st.empty()

            def andamento(f, quadro):
                barra.progress(f, f"Analisando... {pct(f)}")
                previa.image(quadro, width=560)

            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(video.name).suffix) as tmp:
                tmp.write(video.getbuffer())
            try:
                st.session_state["video"] = analisar_video(tmp.name, detector, limiares, exigidos, progresso=andamento)
                st.session_state["video_de"] = (video.file_id, tuple(exigidos), ajuste)
            except ValueError as erro:
                st.error(str(erro))
            finally:
                os.unlink(tmp.name)
            barra.empty()
            previa.empty()
        r = st.session_state.get("video")
        if r and video and st.session_state.get("video_de") == (video.file_id, tuple(exigidos), ajuste):
            if r["cortado"]:
                st.warning("O vídeo é maior que o limite do piloto. Só o começo foi analisado.")
            oc = r["ocorrencias"]
            V.placas([("Ocorrências", len(oc), "falta" if oc else "ok"),
                      ("Pessoas em falta", len({o.pessoa for o in oc}), "falta" if oc else "ok"),
                      ("Quadros analisados", r["quadros"], "neutra")])
            serie = pd.DataFrame(r["serie"])
            fig = go.Figure([go.Bar(x=serie["segundo"], y=serie[s], name=nome, marker_color=CORES[s])
                             for s, nome in (("não conforme", "Não conforme"), ("verificar", "A verificar"), ("conforme", "Conforme"))])
            fig.update_layout(barmode="stack", height=280, margin=dict(l=0, r=0, t=30, b=0), hovermode="x unified",
                              legend=dict(orientation="h", y=1.15), xaxis_title="segundo", yaxis_title="pessoas", separators=",.")
            fig.update_yaxes(dtick=max(1, int(serie["pessoas"].max()) // 5))
            st.plotly_chart(fig, width="stretch")
            linhas = [{"Pessoa": o.pessoa, "Falta": o.epi.capitalize(), "Início (s)": f"{o.inicio:.1f}".replace(".", ","),
                       "Fim (s)": f"{o.fim:.1f}".replace(".", ","), "Quadros": o.quadros} for o in oc]
            if linhas:
                V.tabela(linhas)
                fotos = list({o.pessoa: (f"Pessoa {o.pessoa}", o.foto) for o in oc if o.foto}.values())
                for n, col in enumerate(st.columns(3)):
                    for legenda, f in fotos[n:9:3]:
                        col.image(f, caption=legenda, width="stretch")
                b1 = b2 = st.container(key="par_video")
                b1.download_button("Baixar relatório do vídeo", gerar("Relatório de EPI em vídeo",
                                   {"ocorrências": len(oc), "quadros analisados": r["quadros"]}, linhas, fotos[:12], agora()),
                                   "relatorio_epi_video.html", "text/html", width="stretch")
                b2.download_button("Baixar ocorrências", csv(linhas), "ocorrencias_epi.csv", "text/csv", width="stretch")
            else:
                st.success("Nenhuma falta confirmada neste vídeo.")


if not (RAIZ / "modelos" / "epi.onnx").exists():
    st.error("Modelo não encontrado em modelos/epi.onnx. Rode as etapas 01 a 05 descritas no README.")
    st.stop()

SECOES = T.montar()
PG_ANALISAR = st.Page(analisar, title="Analisar imagens", icon=":material/photo_camera:", default=True)
grupos = {
    "": [PG_ANALISAR,
         st.Page(P.exemplos, title="Exemplos para testar", icon=":material/download:", url_path="exemplos"),
         st.Page(lambda: P.como_funciona(*carregar()), title="Como funciona", icon=":material/route:",
                 url_path="como-funciona")],
    "Documentação": [st.Page(partial(P.secao, SECOES[k]), title=SECOES[k]["titulo"], icon=f":material/{i}:",
                             url_path=k) for k, i in P.ICONES.items()] +
                    [st.Page(P.referencias, title="Referências", icon=":material/menu_book:", url_path="referencias")],
}
pagina_atual = st.navigation(grupos, position="sidebar", expanded=True)
with st.container(key="atalhos", horizontal=True, gap="small"):
    st.page_link(grupos[""][0], label="Analisar", width="stretch")
    st.page_link(grupos[""][1], label="Exemplos", width="stretch")
    st.page_link(grupos[""][2], label="Como funciona", width="stretch")
    st.page_link(grupos["Documentação"][0], label="Documentação", width="stretch")
capitulos = grupos["Documentação"]
if pagina_atual in capitulos:
    posicao = capitulos.index(pagina_atual)
    with st.container(key="capitulos"):
        destino = st.selectbox("Capítulo", range(len(capitulos)), index=posicao, key=f"capitulo_{posicao}",
                               format_func=lambda i: capitulos[i].title)
    if destino != posicao:
        st.switch_page(capitulos[destino])
if st.session_state.pop("ir_analisar", False):
    st.switch_page(PG_ANALISAR)
pagina_atual.run()
if pagina_atual in capitulos:
    with st.container(key="par_capitulos"):
        if posicao:
            st.page_link(capitulos[posicao - 1], label=f"Anterior: {capitulos[posicao - 1].title}",
                         icon=":material/arrow_back:", width="stretch")
        if posicao + 1 < len(capitulos):
            st.page_link(capitulos[posicao + 1], label=f"Próximo: {capitulos[posicao + 1].title}",
                         icon=":material/arrow_forward:", width="stretch")
