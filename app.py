"""App do piloto: envia foto ou vídeo curto, aponta quem está sem EPI e gera o relatório.

Rodar:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps

from epi.desenho import CORES, desenhar, linha
from epi.detector import Detector, filtrar
from epi.regras import avaliar_cena
from epi.relatorio import gerar
from epi.video import analisar_video

RAIZ = Path(__file__).parent
ITENS = ["capacete", "colete"]
Image.MAX_IMAGE_PIXELS = 60_000_000

st.set_page_config(page_title="Detecção de EPI", page_icon="🦺", layout="wide")


@st.cache_resource(show_spinner="Carregando o modelo...")
def carregar():
    return Detector.do_pacote(RAIZ / "modelos")


@st.cache_data(show_spinner="Analisando a imagem...", max_entries=8)
def detectar(conteudo: bytes):
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(conteudo))).convert("RGB")
    im.thumbnail((2560, 2560))  # o modelo usa 576 px; guardar a foto inteira esgotaria a memória do plano gratuito
    return im, carregar()[0].bruto(im, 0.1)


def agora() -> datetime:
    return datetime.now(ZoneInfo("America/Sao_Paulo"))


def pct(v: float) -> str:
    return f"{100 * v:.0f}%"


def csv(linhas: list[dict]) -> bytes:
    return pd.DataFrame(linhas).to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")


if not (RAIZ / "modelos" / "epi.onnx").exists():
    st.error("Modelo não encontrado em modelos/epi.onnx. Rode as etapas 01 a 05 descritas no README.")
    st.stop()
detector, meta = carregar()

st.title("Detecção de EPI")
st.caption("Aponta pessoas sem capacete ou sem colete em fotos e vídeos. Piloto: confirme cada ocorrência.")

with st.sidebar:
    st.header("Regras do local")
    exigidos = st.multiselect("EPIs obrigatórios", ITENS, default=ITENS)
    ajuste = st.slider("Sensibilidade a faltas", -0.2, 0.2, 0.0, 0.05,
                       help="Para a direita, encontra mais faltas e gera mais alarmes falsos. "
                            "O zero é o ponto calibrado na validação.")
    st.divider()
    st.caption("O app não guarda as imagens. O vídeo passa por um arquivo temporário, apagado ao fim da análise.")
limiares = {c: min(0.95, max(0.1, v - (ajuste if c.startswith("sem_") else 0))) for c, v in meta["limiares"].items()}

aba_foto, aba_video, aba_modelo = st.tabs(["Foto", "Vídeo", "Desempenho do modelo"])

with aba_foto:
    if not exigidos:
        st.info("Escolha ao menos um EPI obrigatório na barra lateral.")
    exemplos = sorted((RAIZ / "exemplos").glob("*.jpg"))
    creditos = json.loads((RAIZ / "exemplos" / "creditos.json").read_text(encoding="utf-8")) if exemplos else {}
    c1, c2 = st.columns(2)
    envio = c1.file_uploader("Envie uma foto", type=["jpg", "jpeg", "png", "webp"])
    escolha = c2.selectbox("Ou use um exemplo", [e.name for e in exemplos],
                           format_func=lambda n: creditos.get(n, {}).get("titulo", n),
                           index=0 if exemplos else None, disabled=envio is not None)
    conteudo = envio.getvalue() if envio else (RAIZ / "exemplos" / escolha).read_bytes() if escolha else None
    if conteudo and exigidos:
        try:
            imagem, dets = detectar(conteudo)
        except (OSError, Image.DecompressionBombError):
            st.error("Não consegui ler esta imagem. Envie um arquivo JPG, PNG ou WEBP.")
            st.stop()
        pessoas = avaliar_cena(filtrar(dets, limiares))
        res = [p.resultado(exigidos) for p in pessoas]
        anotada = desenhar(imagem, pessoas, exigidos)
        k = st.columns(3)
        k[0].metric("Não conformes", res.count("não conforme"))
        k[1].metric("Conformes", res.count("conforme"))
        k[2].metric("A verificar", res.count("verificar"),
                    help="Cabeça ou tronco encobertos: o modelo não viu o EPI nem a falta dele.")
        st.image(anotada, width=min(900, anotada.width))
        if not envio and escolha in creditos:
            st.caption(f"Foto: {creditos[escolha]['autor']}, {creditos[escolha]['licenca']}. "
                       f"[Origem]({creditos[escolha]['pagina']})")
        linhas = [linha(n, p, exigidos) for n, p in enumerate(pessoas, 1)]
        if linhas:
            st.dataframe(linhas, hide_index=True, width="stretch")
            resumo = {"não conformes": res.count("não conforme"), "conformes": res.count("conforme"),
                      "a verificar": res.count("verificar")}
            b1, b2 = st.columns(2)
            b1.download_button("Baixar relatório", gerar("Relatório de EPI", resumo, linhas,
                               [("Imagem analisada", anotada)], agora()),
                               "relatorio_epi.html", "text/html", width="stretch")
            b2.download_button("Baixar tabela", csv(linhas), "relatorio_epi.csv", "text/csv", width="stretch")
        else:
            st.info("Nenhuma pessoa encontrada nesta foto.")

with aba_video:
    st.write("Analisa 2 quadros por segundo, até 60 segundos. Uma falta só vira ocorrência se aparecer em "
             "pelo menos dois quadros da mesma pessoa.")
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
        k = st.columns(3)
        k[0].metric("Ocorrências", len(oc))
        k[1].metric("Pessoas em falta", len({o.pessoa for o in oc}))
        k[2].metric("Quadros analisados", r["quadros"])
        serie = pd.DataFrame(r["serie"])
        fig = go.Figure([go.Bar(x=serie["segundo"], y=serie[s], name=s, marker_color=CORES[s])
                         for s in ("não conforme", "verificar", "conforme")])
        fig.update_layout(barmode="stack", height=280, margin=dict(l=0, r=0, t=30, b=0), hovermode="x unified",
                          legend=dict(orientation="h", y=1.15), xaxis_title="segundo", yaxis_title="pessoas")
        fig.update_yaxes(dtick=max(1, int(serie["pessoas"].max()) // 5))
        st.plotly_chart(fig, width="stretch")
        linhas = [{"pessoa": o.pessoa, "falta": o.epi, "início (s)": round(o.inicio, 1), "fim (s)": round(o.fim, 1),
                   "quadros": o.quadros} for o in oc]
        if linhas:
            st.dataframe(linhas, hide_index=True, width="stretch")
            fotos = list({o.pessoa: (f"Pessoa {o.pessoa}", o.foto) for o in oc if o.foto}.values())
            for n, col in enumerate(st.columns(3)):
                for legenda, f in fotos[n:9:3]:
                    col.image(f, caption=legenda, width="stretch")
            b1, b2 = st.columns(2)
            b1.download_button("Baixar relatório do vídeo", gerar("Relatório de EPI em vídeo",
                               {"ocorrências": len(oc), "quadros analisados": r["quadros"]}, linhas, fotos[:12], agora()),
                               "relatorio_epi_video.html", "text/html", width="stretch")
            b2.download_button("Baixar ocorrências", csv(linhas), "ocorrencias_epi.csv", "text/csv", width="stretch")
        else:
            st.success("Nenhuma falta confirmada neste vídeo.")

with aba_modelo:
    t, x = meta["metricas"]["teste"], meta["metricas"]["externo"]
    st.write(f"Medido em **{t['fotos']} fotos reais** que não participaram do treino nem da calibração. "
             "Precisão: dos avisos dados, quantos estavam certos. Recall: das faltas existentes, quantas foram vistas.")
    nomes = {c: c.replace("_", " ") for c in meta["classes"]}

    def tabela(origem: dict) -> pd.DataFrame:
        return pd.DataFrame([{"": nomes.get(c, c), "precisão": pct(v["precisao"]), "recall": pct(v["recall"]),
                              "IC 95% do recall": " a ".join(pct(q) for q in v["ic95"]["recall"]),
                              "casos reais": v["acertos"] + v["perdidos"]} for c, v in origem.items()])

    st.subheader("Por classe")
    st.dataframe(tabela(t["por_classe"]), hide_index=True, width="stretch")
    st.subheader("Falta de EPI por pessoa")
    st.dataframe(tabela(t["falta_por_pessoa"]), hide_index=True, width="stretch")
    st.subheader("Prova em outra base de fotos")
    st.write(f"{x['fotos']} fotos reais de outra origem, com muito mais pessoas sem capacete.")
    st.dataframe(tabela(x["por_classe"]), hide_index=True, width="stretch")
    for arq, leg in (("curvas_pr.png", "Precisão e recall no teste. O ponto marca o limiar usado no app."),
                     ("matriz_confusao.png", "Matriz de confusão no teste."),
                     ("comparacao_treinos.png", "Comparação entre os três treinos.")):
        if (f := RAIZ / "relatorios" / arq).exists():
            st.image(str(f), caption=leg, width=900 if arq != "matriz_confusao.png" else 600)
    st.subheader("Limites")
    st.markdown("- Verifica capacete e colete. Luvas, óculos e botas ficaram de fora por falta de fotos reais para validar.\n"
                "- Pessoas pequenas, distantes ou encobertas são a principal fonte de erro.\n"
                "- Antes de um uso real, é preciso medir e ajustar com imagens das câmeras do local.")
