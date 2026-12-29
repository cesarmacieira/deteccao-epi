"""Identidade visual do aplicativo: sinalização de obra, com faixa zebrada, placas e amarelo de segurança."""
from __future__ import annotations

from html import escape

import streamlit as st
from PIL import Image, ImageOps

CSS = """<style>
.faixa{height:14px;border-radius:3px;background:repeating-linear-gradient(-45deg,#ffc400 0 18px,#1d1f21 18px 36px)}
.painel{background:#1d1f21;color:#fff;border-radius:6px;overflow:hidden;margin:0 0 .6rem}
.painel .corpo{padding:1.5rem 1.8rem 1.6rem;border-left:10px solid #ffc400}
.painel h1{font-family:"Barlow Condensed",sans-serif;font-weight:700;font-size:clamp(2rem,4.4vw,3.1rem);line-height:1.04;
  letter-spacing:.01em;color:#ffc400;margin:0;padding:0}
.painel p{font-size:1.08rem;line-height:1.5;max-width:62ch;margin:.7rem 0 0;color:#f1efe9}
.placas{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:.3rem 0 .6rem}
.placa{background:#fff;border:2px solid var(--c);border-radius:6px;display:flex;align-items:stretch;overflow:hidden}
.placa b{font-family:"Barlow Condensed",sans-serif;font-weight:700;font-size:2.5rem;line-height:1;background:var(--c);
  color:var(--t,#fff);min-width:76px;padding:.7rem .7rem;display:grid;place-items:center}
.placa span{align-self:center;padding:.5rem .9rem;font-weight:600;line-height:1.25;color:#1d1f21}
.falta{--c:#c22026}.ok{--c:#1a7f37}.ver{--c:#8f6000}.neutra{--c:#1d1f21;--t:#ffc400}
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


@st.cache_data
def recorte(caminho: str) -> Image.Image:
    """Miniatura 4:3, para os cartões ficarem alinhados."""
    return ImageOps.fit(Image.open(caminho).convert("RGB"), (640, 480), centering=(0.5, 0.4))
