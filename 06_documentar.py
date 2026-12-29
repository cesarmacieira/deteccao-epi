"""ETAPA 6 - Documentação: figuras do método, relatório técnico (DOCX e PDF) e README.

Todo o texto vem de epi/conteudo.py e todos os números, de relatorios/*.json.
O PDF é convertido pelo Microsoft Word (Windows). Sem ele, o script grava só o DOCX.

Uso:  python 06_documentar.py
"""
from __future__ import annotations

import re
import subprocess
from datetime import datetime
from pathlib import Path

import matplotlib
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image, ImageDraw

import config as C
from epi import conteudo as T
from epi.desenho import desenhar
from epi.detector import Detector
from epi.regras import avaliar_cena

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NOME = "relatorio_tecnico_epi"


# ------------------------------------------------------------------ figuras
def fig_aprendizado(destino: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.9), dpi=160)
    for n, cor, rot in (("misto", "#00b894", "reais + sintéticas"), ("real", "#257de0", "só fotos reais"),
                        ("sintetico", "#f47230", "só sintéticas")):
        d = pd.read_csv(C.RUNS / n / "metrics.csv").dropna(subset=["val/ema_mAP_50"])
        x, y = d["epoch"] + 1, d["val/ema_mAP_50"]
        k = d["val/ema_mAP_50_95"].idxmax()
        ax.plot(x, y, color=cor, lw=2, label=rot)
        ax.plot(x[k], y[k], "o", ms=9, color=cor, mec="white", mew=2)
    ax.set(xlabel="época", ylabel="mAP50 na validação", ylim=(0, 1))
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.tick_params(length=0, colors="#666666")
    for l in ("top", "right", "left"):
        ax.spines[l].set_visible(False)
    ax.spines["bottom"].set_color("#e5e5e5")
    ax.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    fig.savefig(destino)
    plt.close(fig)


def fig_passos(destino: Path) -> None:
    det, meta = Detector.do_pacote(C.MODELOS)
    foto = Image.open(C.RAIZ / "exemplos" / "betoneira_sem_colete.jpg").convert("RGB")
    dets = det.detectar(foto, meta["limiares"])
    cor = {"pessoa": "#666666", "capacete": "#1a7f37", "colete": "#1a7f37", "sem_capacete": "#cf222e", "sem_colete": "#cf222e"}
    meio = foto.copy()
    d = ImageDraw.Draw(meio)
    for i in dets:
        d.rectangle(i.caixa, outline=cor[i.classe], width=max(3, foto.width // 250))
    quadros = [foto, meio, desenhar(foto, avaliar_cena(dets), ["capacete", "colete"])]
    larg, vao = 760, 20
    quadros = [q.resize((larg, round(q.height * larg / q.width)), Image.Resampling.LANCZOS) for q in quadros]
    tela = Image.new("RGB", (3 * larg + 2 * vao, quadros[0].height), "white")
    for k, q in enumerate(quadros):
        tela.paste(q, (k * (larg + vao), 0))
    tela.save(destino, quality=88)


# ------------------------------------------------------------------ DOCX
def runs(p, texto: str, tam: float | None = None, negrito: bool = False) -> None:
    for parte in re.split(r"(\*\*.+?\*\*|\*.+?\*)", texto):
        if not parte:
            continue
        n = parte.strip("*") if parte.startswith("*") else parte
        r = p.add_run(n)
        r.bold = negrito or parte.startswith("**") or None
        r.italic = (parte.startswith("*") and not parte.startswith("**")) or None
        if tam:
            r.font.size = Pt(tam)


def par(doc, texto="", al=AL.JUSTIFY, recuo=0.0, linha=1.5, tam=None, negrito=False, antes=0, depois=0, prox=False):
    p = doc.add_paragraph()
    f = p.paragraph_format
    p.alignment, f.first_line_indent, f.line_spacing = al, Cm(recuo), linha
    f.space_before, f.space_after, f.keep_with_next = Pt(antes), Pt(depois), prox
    runs(p, texto, tam, negrito)
    return p


def campo(p, codigo: str, provisorio: str = "") -> None:
    for tipo, txt in (("begin", None), (None, codigo), ("separate", None), ("t", provisorio), ("end", None)):
        r = p.add_run()
        if tipo in ("begin", "separate", "end"):
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), tipo)
        else:
            e = OxmlElement("w:t" if tipo == "t" else "w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = txt
        r._r.append(e)


def bordas(alvo, **lados) -> None:
    """Bordas de tabela ou de célula. Tabela aberta nas laterais; quadro fechado."""
    pr = alvo._tbl.tblPr if hasattr(alvo, "_tbl") else alvo._tc.get_or_add_tcPr()
    b = OxmlElement("w:tblBorders" if hasattr(alvo, "_tbl") else "w:tcBorders")
    for lado in ("top", "left", "bottom", "right", "insideH", "insideV"):
        if lado in lados:
            e = OxmlElement(f"w:{lado}")
            for k, v in (("val", "single" if lados[lado] else "nil"), ("sz", "6"), ("space", "0"), ("color", "000000")):
                e.set(qn(f"w:{k}"), v)
            b.append(e)
    pr.append(b)


def grade(doc, bloco) -> None:
    tipo, rotulo, titulo, cab, linhas, fonte = bloco
    par(doc, f"{rotulo} – {titulo}", AL.CENTER, linha=1, tam=10, negrito=True, antes=10, depois=4, prox=True)
    t = doc.add_table(rows=1 + len(linhas), cols=len(cab))
    t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    quadro = tipo == "quadro"
    bordas(t, top=True, bottom=True, left=quadro, right=quadro, insideH=quadro, insideV=quadro)
    if quadro:
        pesos = [max(max(len(str(l[k])) for l in [cab, *linhas]) ** 0.5, 3.2) for k in range(len(cab))]
    else:
        pesos = [2.2, *[1] * (len(cab) - 1)] if len(cab) < 6 else [1.9 if len(cab) == 7 else 1.5, *[1] * (len(cab) - 1)]
    larguras = [16 * p / sum(pesos) for p in pesos]
    for i, l in enumerate([cab, *linhas]):
        tr = t.rows[i]._tr.get_or_add_trPr()
        for tag in ("w:cantSplit", *(["w:tblHeader"] if i == 0 else [])):
            tr.append(OxmlElement(tag))
        for k, v in enumerate(l):
            cel = t.cell(i, k)
            cel.width = Cm(larguras[k])
            p = cel.paragraphs[0]
            p.alignment = AL.LEFT if quadro or k == 0 else AL.CENTER
            f = p.paragraph_format
            f.line_spacing, f.space_before, f.space_after = 1, Pt(2), Pt(2)
            f.keep_with_next = True
            runs(p, v, 10, negrito=i == 0)
            if i == 0 and not quadro:
                bordas(cel, bottom=True)
    par(doc, f"Fonte: {fonte}.", AL.LEFT, linha=1, tam=10, antes=4, depois=12)


def figura(doc, bloco) -> None:
    _, rotulo, titulo, arq, fonte, nota = bloco
    par(doc, f"{rotulo} – {titulo}", AL.CENTER, linha=1, tam=10, negrito=True, antes=10, depois=4, prox=True)
    p = par(doc, al=AL.CENTER, linha=1, prox=True)
    p.add_run().add_picture(str(T.REL / arq), width=Cm(11 if "confusao" in arq else 16))
    img = p._p.find(".//" + qn("wp:docPr"))
    img.set("descr", f"{titulo}. {nota}")
    par(doc, f"Fonte: {fonte}.", AL.LEFT, linha=1, tam=10, antes=4, depois=0 if nota else 12, prox=bool(nota))
    if nota:
        par(doc, f"Nota: {nota}", AL.LEFT, linha=1, tam=10, depois=12)


def titulo_livre(doc, texto: str, no_sumario: bool = False):
    if no_sumario:
        p = doc.add_heading(texto, 1)
        p.alignment = AL.CENTER
        p.paragraph_format.page_break_before = True
        return p
    p = par(doc, texto, AL.CENTER, negrito=True, depois=12)
    p.paragraph_format.page_break_before = True
    return p


def relatorio(destino: Path) -> None:
    doc = Document()
    cp = doc.core_properties
    cp.author = cp.last_modified_by = T.AUTOR
    cp.created = datetime.now()
    cp.title, cp.subject, cp.comments, cp.keywords, cp.language = T.TITULO, T.SUBTITULO, "", T.resumo()[1], "pt-BR"
    base = doc.styles["Normal"]
    base.font.name, base.font.size = "Arial", Pt(12)
    base.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    idioma = OxmlElement("w:lang")
    idioma.set(qn("w:val"), "pt-BR")
    base.element.rPr.append(idioma)
    for n in (1, 2):
        e = doc.styles[f"Heading {n}"]
        e.font.name, e.font.size, e.font.color.rgb = "Arial", Pt(12), RGBColor(0, 0, 0)
        e.font.bold = n == 1
        for k in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            e.element.rPr.rFonts.attrib.pop(qn(f"w:{k}"), None)
        f = e.paragraph_format
        f.space_before, f.space_after, f.line_spacing, f.keep_with_next = Pt(18), Pt(12), 1.5, True
    s = doc.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.top_margin = Cm(3)
    s.right_margin = s.bottom_margin = Cm(2)
    s.header_distance = Cm(2)
    conta = OxmlElement("w:pgNumType")  # a capa não entra na contagem de páginas
    conta.set(qn("w:start"), "0")
    s._sectPr.append(conta)

    # Capa e folha de rosto
    par(doc, T.AUTOR.upper(), AL.CENTER, negrito=True)
    par(doc, f"{T.TITULO.upper()}:", AL.CENTER, negrito=True, antes=230)
    par(doc, T.SUBTITULO, AL.CENTER)
    par(doc, T.LOCAL, AL.CENTER, antes=300)
    par(doc, T.ANO, AL.CENTER)
    p = par(doc, T.AUTOR.upper(), AL.CENTER)
    p.paragraph_format.page_break_before = True
    par(doc, f"{T.TITULO.upper()}:", AL.CENTER, negrito=True, antes=170)
    par(doc, T.SUBTITULO, AL.CENTER)
    p = par(doc, "Relatório técnico do projeto-piloto de detecção de capacete e colete, com dados, método, validação, "
                 "resultados e limitações.", linha=1, antes=50)
    p.paragraph_format.left_indent = Cm(8)
    par(doc, T.LOCAL, AL.CENTER, antes=250)
    par(doc, T.ANO, AL.CENTER)

    # Resumo, listas e sumário
    texto, chaves = T.resumo()
    titulo_livre(doc, "RESUMO")
    par(doc, texto, linha=1.5, depois=12)
    par(doc, f"**Palavras-chave**: {chaves}", AL.LEFT)
    sec = T.montar()
    for tipo, cabecalho in (("figura", "LISTA DE FIGURAS"), ("quadro", "LISTA DE QUADROS"), ("tabela", "LISTA DE TABELAS")):
        titulo_livre(doc, cabecalho)
        for b in (b for x in sec.values() for b in x["blocos"] if b[0] == tipo):
            p = par(doc, f"{b[1]} – {b[2]}", AL.LEFT, linha=1.5)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(16), 2, 1)
            p.add_run("\t")
            campo(p, f"PAGEREF {b[1].replace(' ', '_')}", "0")
    titulo_livre(doc, "SUMÁRIO")
    campo(par(doc, al=AL.LEFT), 'TOC \\o "1-2" \\h \\z', "")

    # Texto: a numeração aparece a partir daqui, contada desde a folha de rosto
    nova = doc.add_section(WD_SECTION.NEW_PAGE)
    for e in nova._sectPr.findall(qn("w:pgNumType")):
        nova._sectPr.remove(e)
    nova.header.is_linked_to_previous = False
    h = nova.header.paragraphs[0]
    h.alignment = AL.RIGHT
    campo(h, "PAGE", "")
    for r in h.runs:
        r.font.size = Pt(10)
    marca = 0
    for n, x in enumerate(sec.values()):
        doc.add_heading(f"{x['numero']} {x['titulo'].upper()}", 1).paragraph_format.page_break_before = n > 0
        for b in x["blocos"]:
            antes = len(doc.element.body)
            if b[0] == "h":
                doc.add_heading(f"{b[2]} {b[1]}", 2)
            elif b[0] == "p":
                par(doc, b[1], recuo=1.25)
            elif b[0] == "lista":
                for k, i in enumerate(b[1]):
                    p = par(doc, f"{chr(97 + k)}) {i}")
                    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(1.9), Cm(-0.65)
            elif b[0] == "codigo":
                for l in b[1].splitlines():
                    p = par(doc, al=AL.LEFT, linha=1, recuo=1.25)
                    r = p.add_run(l)
                    r.font.name, r.font.size = "Courier New", Pt(10)
                par(doc, linha=1)
            else:
                (figura if b[0] == "figura" else grade)(doc, b)
                titulo = doc.element.body[antes - 1]  # o último filho do corpo é sempre sectPr
                marca += 1
                for tag in ("bookmarkStart", "bookmarkEnd"):
                    e = OxmlElement(f"w:{tag}")
                    e.set(qn("w:id"), str(marca))
                    if tag.endswith("Start"):
                        e.set(qn("w:name"), b[1].replace(" ", "_"))
                    titulo.append(e)
    titulo_livre(doc, "REFERÊNCIAS", no_sumario=True)
    for ref in T.referencias():
        par(doc, ref, AL.LEFT, linha=1, depois=12)
    doc.save(destino)


def pdf(docx: Path) -> bool:
    """Atualiza sumário e páginas no Word e exporta. Usa uma instância própria, sem tocar em documentos abertos."""
    alvo = docx.with_suffix(".pdf")
    ps = f"""$ErrorActionPreference='Stop'; $w=New-Object -ComObject Word.Application
try {{ $w.Visible=$false; $w.DisplayAlerts=0; $d=$w.Documents.Open('{docx}')
foreach($e in -20,-21){{$f=$d.Styles.Item($e).ParagraphFormat; $f.LineSpacingRule=0; $f.SpaceAfter=4}}
foreach($t in $d.TablesOfContents){{$t.Update()}}; [void]$d.Fields.Update(); foreach($t in $d.TablesOfContents){{$t.UpdatePageNumbers()}}
$d.Save(); $d.ExportAsFixedFormat('{alvo}',17,$false,0,0,1,1,0,$true,$true,1); $d.Close($false) }} finally {{ $w.Quit() }}"""
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=100)
    except (OSError, subprocess.TimeoutExpired) as e:
        print("PDF não gerado:", e)
        return False
    if r.returncode:
        print("PDF não gerado:", r.stderr[:400])
    return r.returncode == 0


# ------------------------------------------------------------------ README
def readme(destino: Path) -> None:
    sec = T.montar()
    tabela = lambda cab, linhas: "\n".join(["| " + " | ".join(cab) + " |", "|" + "---|" * len(cab),
                                            *("| " + " | ".join(l) + " |" for l in linhas)])
    ancora = lambda t: re.sub(r"[^\w\- ]", "", t.lower()).replace(" ", "-")
    titulos = [f"{x['numero']} {x['titulo']}" for x in sec.values()] + ["Referências"]
    s = [f"# {T.TITULO}", T.resumo()[0].replace("Este relatório descreve", "Este projeto traz"),
         f"- **Aplicativo:** {T.APP}\n- **Relatório técnico:** [PDF](relatorios/{NOME}.pdf) e [DOCX](relatorios/{NOME}.docx)",
         "![Exemplos analisados](relatorios/exemplos_analisados.jpg)",
         "Fotos de exemplo em domínio público ou CC0. Créditos em [creditos.json](exemplos/creditos.json).",
         "## Sumário", "\n".join(f"- [{t}](#{ancora(t)})" for t in titulos)]
    for x in sec.values():
        s.append(f"## {x['numero']} {x['titulo']}")
        for b in x["blocos"]:
            if b[0] == "h":
                s.append(f"### {b[2]} {b[1]}")
            elif b[0] == "p":
                s.append(b[1])
            elif b[0] == "lista":
                s.append("\n".join(f"- {i}" for i in b[1]))
            elif b[0] == "codigo":
                s.append(f"```\n{b[1]}\n```")
            elif b[0] == "figura":
                s += [f"**{b[1]} – {b[2]}**", f"![{b[2]}](relatorios/{b[3]})", f"Fonte: {b[4]}." + (f" {b[5]}" if b[5] else "")]
            else:
                s += [f"**{b[1]} – {b[2]}**", tabela(b[3], b[4]), f"Fonte: {b[5]}."]
    s += ["## Referências", *T.referencias(), "## Licenças de terceiros",
          "Os pesos em `modelos/` são uma versão modificada do [RF-DETR Medium](https://github.com/roboflow/rf-detr), ajustada com "
          "as bases da seção 2. A licença Apache 2.0 do modelo está em [licencas/](licencas/RF-DETR-Apache-2.0.txt)."]
    destino.write_text("\n\n".join(s) + "\n", encoding="utf-8")


if __name__ == "__main__":
    fig_aprendizado(T.REL / "aprendizado.png")
    fig_passos(T.REL / "passo_a_passo.jpg")
    arq = (T.REL / f"{NOME}.docx").resolve()
    relatorio(arq)
    ok = pdf(arq)
    readme(C.RAIZ / "README.md")
    print("relatório:", arq.name, "e PDF" if ok else "(sem PDF)")
