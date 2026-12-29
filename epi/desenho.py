"""Desenho das pessoas e das faltas sobre a imagem."""
from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from epi.regras import FALTA, NAO_VISIVEL, OK, Pessoa

CORES = {"conforme": "#1a7f37", "não conforme": "#cf222e", "verificar": "#9a6700"}
ROTULO = {OK: "Presente", FALTA: "Falta", NAO_VISIVEL: "Não visível"}
SIMBOLO = {"conforme": "OK", "não conforme": "FALTA", "verificar": "VER"}


def desenhar(imagem: Image.Image, pessoas: list[Pessoa], exigidos: list[str], ids: list[int] | None = None) -> Image.Image:
    im = imagem.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    esc = max(im.size) / 1000
    fonte, traco = ImageFont.load_default(size=max(12, round(17 * esc))), max(2, round(3 * esc))
    for n, p in enumerate(pessoas):
        res = p.resultado(exigidos)
        cor = CORES[res]
        d.rectangle(p.caixa, outline=cor, width=traco)
        for e in p.evidencias:
            if e.classe.startswith("sem_") and e.classe[4:] in exigidos and not p.so_evidencia:
                d.rectangle(e.caixa, outline=cor, width=traco)
        texto = f"{ids[n] if ids else n + 1} {SIMBOLO[res]}"
        if faltas := p.faltas(exigidos):
            texto += ": " + ", ".join(faltas)
        x, y = p.caixa[0], p.caixa[1]
        l, t, r, b = d.textbbox((0, 0), texto, font=fonte)
        alt, larg = b - t + 8 * esc, r - l + 10 * esc
        x = min(max(0, x), max(0, im.width - larg))
        y = y - alt if y >= alt else y
        d.rectangle([x, y, x + larg, y + alt], fill=cor)
        d.text((x + 5 * esc, y + 4 * esc - t), texto, fill="white", font=fonte)
    return im


def linha(n: int, p: Pessoa, exigidos: list[str]) -> dict:
    """Linha da tabela de resultados."""
    res = p.resultado(exigidos)
    return {"Pessoa": n, "Situação": "A verificar" if res == "verificar" else res.capitalize(),
            **{e.capitalize(): ROTULO[p.situacao[e]] for e in exigidos}, "Confiança": f"{100 * p.confianca:.0f}%"}
