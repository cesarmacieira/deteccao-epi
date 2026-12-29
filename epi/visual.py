"""Identidade visual do aplicativo: sinalização de obra, com faixa zebrada, placas e amarelo de segurança."""
from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

CSS = """<style>
[data-testid="stMainBlockContainer"]{max-width:1360px;padding-top:4.6rem;padding-bottom:3rem}
[data-testid="stCaptionContainer"]{color:#5a5b57;opacity:1}
[data-testid="stCaptionContainer"] *{color:inherit}
[data-testid="stCaptionContainer"] a{color:#9a3800}
.faixa{height:14px;border-radius:3px;background:repeating-linear-gradient(-45deg,#ffc400 0 18px,#1d1f21 18px 36px)}
.painel{background:#1d1f21;color:#fff;border-radius:6px;overflow:hidden;margin:0 0 .6rem}
.painel .corpo{padding:1.5rem 1.8rem 1.6rem;border-left:10px solid #ffc400}
.painel h1{font-family:"Barlow Condensed",sans-serif;font-weight:700;font-size:clamp(2rem,4.4vw,3.1rem);line-height:1.04;
  text-wrap:balance;letter-spacing:.01em;color:#ffc400;margin:0;padding:0}
.painel p{font-size:1.08rem;line-height:1.5;max-width:62ch;margin:.7rem 0 0;color:#f1efe9}
.placas{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:.3rem 0 .6rem}
.placa{background:#fff;border:2px solid var(--c);border-radius:6px;display:flex;align-items:stretch;overflow:hidden}
.placa b{font-family:"Barlow Condensed",sans-serif;font-weight:700;font-size:2.5rem;line-height:1;background:var(--c);
  color:var(--t,#fff);flex:none;min-width:76px;padding:.7rem .7rem;display:grid;place-items:center}
.placa span{align-self:center;padding:.5rem .9rem;font-weight:600;line-height:1.25;color:#1d1f21}
.falta{--c:#c22026}.ok{--c:#1a7f37}.ver{--c:#8f6000}.neutra{--c:#1d1f21;--t:#ffc400}
.st-key-texto{max-width:860px}

/* Elementos lado a lado: mesma altura sempre, mesmo quando o texto de um deles quebra em mais linhas */
[class*="st-key-par_"]{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,290px),1fr));gap:1rem;align-items:stretch}
[class*="st-key-par_"] > div, [class*="st-key-par_"] > div > div, [class*="st-key-par_"] button{width:100%;height:100%}
.st-key-par_capitulos{max-width:860px;margin-top:1rem}
.st-key-par_capitulos a{height:100%;min-height:3rem;border:1px solid #cfcabb;border-radius:6px;background:#fff;padding:.5rem .9rem}
[class*="st-key-grade_"]{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,250px),1fr));gap:0 1rem}
[class*="st-key-grade_"] > div{display:grid;grid-row:span 5;grid-template-rows:subgrid;width:100%;height:auto;margin-bottom:1rem}
[class*="st-key-cartao_"]{display:grid;grid-row:1 / -1;grid-template-rows:subgrid;row-gap:.6rem;background:#fff;height:auto}
[class*="st-key-cartao_"] video{aspect-ratio:4/3;object-fit:contain;background:#1d1f21;border-radius:6px}

/* Área de envio em português: o texto original do componente é em inglês */
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p{font-size:0}
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::after{content:"Escolher arquivo";font-size:1rem}
[data-testid="stFileUploaderDropzoneInstructions"] span{font-size:0}
[data-testid="stFileUploaderDropzoneInstructions"] span::after{font-size:.875rem;color:#5a5b57}
.st-key-envio_foto [data-testid="stFileUploaderDropzoneInstructions"] span::after{content:"JPG, PNG ou WEBP, até 100 MB"}
.st-key-envio_video [data-testid="stFileUploaderDropzoneInstructions"] span::after{content:"MP4, MOV, AVI, MKV ou WEBM, até 100 MB"}

[data-testid="stSidebar"]{border-top:10px solid #ffc400}
[data-testid="stSidebarHeader"]::before{content:"Detecção de EPI";font:700 1.55rem "Barlow Condensed",sans-serif;color:#ffc400}
[data-testid="stSidebarNavLink"] *{color:#f1efe9}
[data-testid="stSidebarNavLink"][aria-current="page"]{font-weight:600;box-shadow:inset 4px 0 #ffc400}

@media (max-width:768px){
  .painel .corpo{padding:1rem;border-left-width:6px}
  .painel p{font-size:1rem;line-height:1.4;margin-top:.5rem}
  .placas{grid-template-columns:repeat(auto-fit,minmax(min(100%,210px),1fr))}
  .st-key-regras [data-testid="stHorizontalBlock"]{row-gap:.5rem}
  .st-key-atalhos{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.25rem;
    border-bottom:1px solid #cfcabb;padding-bottom:.5rem}
  .st-key-atalhos > div{width:100%}
  .st-key-atalhos p{white-space:normal;overflow-wrap:anywhere}
  .st-key-atalhos a{min-height:2.75rem;height:100%}
  body:has(.st-key-capitulos) .st-key-atalhos > div:last-child a{background:#e9e6dc;font-weight:600}
}
@media (min-width:769px){
  [data-testid="stSidebar"]{transition:none !important}
  [data-testid="stMainBlockContainer"]{padding-inline:clamp(1.5rem,3vw,3rem)}
  /* o invólucro também some: sozinho, ainda somaria espaço no topo e mudaria a altura do título entre páginas */
  [data-testid="stLayoutWrapper"]:has(> .st-key-atalhos), [data-testid="stLayoutWrapper"]:has(> .st-key-capitulos){display:none}
}
</style>"""


def aplicar() -> None:
    st.html(CSS)


def cabecalho(titulo: str, texto: str = "") -> None:
    p = f"<p>{escape(texto)}</p>" if texto else ""
    st.html(f'<div class="painel"><div class="faixa"></div><div class="corpo"><h1>{escape(titulo)}</h1>{p}</div></div>')


def placas(itens: list[tuple[str, object, str]]) -> None:
    """Números em formato de placa. O texto acompanha a cor, que nunca é a única pista."""
    st.html('<div class="placas">' + "".join(
        f'<div class="placa {cor}"><b>{escape(str(v))}</b><span>{escape(r)}</span></div>' for r, v, cor in itens) + "</div>")


COR_SITUACAO = {"Falta": "#c22026", "Não conforme": "#c22026", "Conforme": "#1a7f37", "Presente": "#1a7f37",
                "A verificar": "#8f6000", "Não visível": "#8f6000"}


def tabela(linhas: list[dict], largura: int | str = "stretch") -> None:
    """Tabela com a situação em destaque. A cor repete o que a palavra já diz."""
    def estilo(v):
        return f"color: {COR_SITUACAO[v]}; font-weight: 600" if isinstance(v, str) and v in COR_SITUACAO else ""

    colunas = [c for c in linhas[0] if c not in ("Falta", "Pessoa")]
    st.dataframe(pd.DataFrame(linhas).style.map(estilo, subset=colunas), hide_index=True, width=largura)


@st.cache_data
def recorte(caminho: str) -> Image.Image:
    """Miniatura 4:3, para os cartões ficarem alinhados."""
    return ImageOps.fit(Image.open(caminho).convert("RGB"), (640, 480), centering=(0.5, 0.4))
