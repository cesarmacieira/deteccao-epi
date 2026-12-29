"""Relatório de não conformidades em HTML autônomo (abre em qualquer navegador e imprime em PDF)."""
from __future__ import annotations

import base64
import io
from datetime import datetime
from html import escape

from PIL import Image


def _img(im: Image.Image, lado: int = 1100) -> str:
    im = im.convert("RGB").copy()
    im.thumbnail((lado, lado))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=85)
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}" alt="Imagem analisada">'


def gerar(titulo: str, resumo: dict[str, object], linhas: list[dict], imagens: list[tuple[str, Image.Image]],
          quando: datetime) -> bytes:
    cab = "".join(f"<th>{escape(str(c))}</th>" for c in (linhas[0] if linhas else []))
    corpo = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in l.values()) + "</tr>" for l in linhas)
    tabela = f"<table><tr>{cab}</tr>{corpo}</table>" if linhas else "<p>Nenhum registro.</p>"
    itens = "".join(f"<li><b>{escape(str(v))}</b> {escape(k)}</li>" for k, v in resumo.items())
    figs = "".join(f"<figure>{_img(i)}<figcaption>{escape(l)}</figcaption></figure>" for l, i in imagens)
    return f"""<!doctype html><html lang="pt-BR"><meta charset="utf-8"><title>{escape(titulo)}</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:32px auto;padding:0 16px;color:#1f2328}}
ul{{list-style:none;padding:0;display:flex;gap:28px;flex-wrap:wrap}}li b{{font-size:24px;display:block}}
table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:6px 10px;border-bottom:1px solid #d1d9e0}}
img{{max-width:100%}}figure{{margin:24px 0}}figcaption,footer{{color:#59636e;font-size:13px}}</style>
<h1>{escape(titulo)}</h1><p>Gerado em {quando:%d/%m/%Y %H:%M}</p><ul>{itens}</ul>{tabela}{figs}
<footer>Resultado automático de um piloto. Confirme cada ocorrência antes de qualquer medida com o trabalhador.</footer>
</html>""".encode("utf-8")
