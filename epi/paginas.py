"""Páginas de documentação do aplicativo. O texto vem de epi/conteudo.py, o mesmo do relatório e do README."""
from __future__ import annotations

import io
import json
import re
import zipfile

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from epi import conteudo as T, visual as V
from epi.desenho import desenhar, linha
from epi.regras import avaliar_cena

ICONES = {"introducao": "flag", "dados": "database", "metodo": "account_tree", "validacao": "fact_check",
          "resultados": "monitoring", "limitacoes": "warning", "reproducao": "terminal", "conclusao": "task_alt"}
LARGURA = 860
PDF, DOCX = T.REL / "relatorio_tecnico_epi.pdf", T.REL / "relatorio_tecnico_epi.docx"


def baixar_relatorio() -> None:
    par = st.container(key="par_relatorio")
    for arq, tipo in ((PDF, "application/pdf"),
                      (DOCX, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")):
        if arq.exists():
            par.download_button(f"Baixar relatório técnico ({arq.suffix[1:].upper()})", arq.read_bytes(), arq.name, tipo,
                                width="stretch", icon=":material/download:")


def tabela(cab: list[str], linhas: list[list[str]]) -> None:
    st.table(pd.DataFrame(linhas, columns=[c or " " for c in cab]).set_index(cab[0] or " "))


def blocos(lista: list) -> None:
    for b in lista:
        if b[0] == "h":
            st.subheader(f"{b[2]} {b[1]}")
        elif b[0] == "p":
            st.markdown(b[1])
        elif b[0] == "lista":
            st.markdown("\n".join(f"- {i}" for i in b[1]))
        elif b[0] == "codigo":
            st.code(b[1], language="bash")
        elif b[0] == "figura":
            st.markdown(f"**{b[1]} – {b[2]}**")
            st.image(str(T.REL / b[3]), width=560 if "confusao" in b[3] else LARGURA)
            st.caption(f"Fonte: {b[4]}." + (f" {b[5]}" if b[5] else ""))
        else:
            st.markdown(f"**{b[1]} – {b[2]}**")
            tabela(b[3], b[4])
            st.caption(f"Fonte: {b[5]}.")


def ler_creditos() -> dict:
    return json.loads((T.RAIZ / "exemplos" / "creditos.json").read_text(encoding="utf-8"))


@st.cache_data
def _pacote() -> bytes:
    """ZIP com as fotos, o vídeo e um texto com os créditos."""
    b, cred = io.BytesIO(), ler_creditos()
    with zipfile.ZipFile(b, "w") as z:
        for arq in cred:
            z.write(T.RAIZ / "exemplos" / arq, arq)
        z.writestr("creditos.txt", "\n\n".join(f"{k}\n{c['titulo']}\nAutor: {c['autor']}\nLicença: {c['licenca']}\n{c['pagina']}"
                                               for k, c in cred.items()))
    return b.getvalue()


def exemplos() -> None:
    V.cabecalho("Exemplos para testar", "Baixe uma imagem e envie-a na página Analisar imagens para ver o caminho completo. "
                "Nenhum dos exemplos foi usado no treino.")
    a = b = st.container(key="par_exemplos")
    a.download_button("Baixar tudo (ZIP)", _pacote(), "exemplos_epi.zip", "application/zip", type="primary",
                      width="stretch", icon=":material/folder_zip:")
    if b.button("Ir para Analisar imagens", width="stretch", icon=":material/photo_camera:"):
        st.session_state["ir_analisar"] = True
        st.rerun()
    cred = ler_creditos()
    grupos = (("falta", "Com alguma falta"), ("conforme", "Tudo conforme"),
              ("erro", "Onde o modelo erra"))
    for tipo, nome in grupos:
        st.subheader(nome)
        if tipo == "erro":
            st.write("Estes casos mostram por que uma pessoa precisa confirmar o resultado.")
        itens = [k for k in cred if cred[k]["tipo"] == tipo]
        with st.container(key=f"grade_{tipo}"):
            for k in itens:
                c, arq = cred[k], T.RAIZ / "exemplos" / k
                with st.container(border=True, key=f"cartao_{k.split('.')[0]}"):
                    if k.endswith(".mp4"):
                        st.video(str(arq), muted=True)
                    else:
                        st.image(V.recorte(str(arq)), width="stretch")
                    st.markdown(f"**{c['titulo']}**")
                    st.write(c["observe"])
                    st.caption(f"{c['autor']}. {c['licenca'][0].upper() + c['licenca'][1:]}. [Origem]({c['pagina']})")
                    st.download_button("Baixar vídeo" if k.endswith(".mp4") else "Baixar foto", arq.read_bytes(), k,
                                       "video/mp4" if k.endswith(".mp4") else "image/jpeg", key=f"baixar_{k}",
                                       width="stretch", icon=":material/download:")


def secao(s: dict) -> None:
    V.cabecalho(f"{s['numero']} {s['titulo']}")
    with st.container(key="texto"):
        if s["numero"] == "1":
            baixar_relatorio()
        blocos(s["blocos"])


def referencias() -> None:
    V.cabecalho("Referências")
    with st.container(key="texto"):
        st.write("As referências e as citações seguem a ABNT NBR 6023 e a ABNT NBR 10520.")
        for r in T.referencias():
            # sem isto, o _ dos endereços vira itálico no Markdown
            st.markdown(re.sub(r"https?://\S+?(?=\.? |$)", lambda m: f"<{m.group(0)}>", r))
        baixar_relatorio()


@st.cache_data(show_spinner="Preparando o exemplo...")
def _etapas(_det, limiares: dict, arquivo: str):
    foto = Image.open(T.RAIZ / "exemplos" / arquivo).convert("RGB")
    foto.thumbnail((1400, 1400))
    dets = _det.detectar(foto, limiares)
    caixas = foto.copy()
    d = ImageDraw.Draw(caixas)
    for i in dets:
        cor = "#666666" if i.classe == "pessoa" else "#cf222e" if i.classe.startswith("sem_") else "#1a7f37"
        d.rectangle(i.caixa, outline=cor, width=max(3, foto.width // 280))
    pessoas, exig = avaliar_cena(dets), ["capacete", "colete"]
    return (foto, caixas, [{"Objeto": T.nome(i.classe).capitalize(), "Confiança": f"{100 * i.confianca:.0f}%",
                            "Limiar": f"{100 * limiares[i.classe]:.0f}%"} for i in dets],
            desenhar(foto, pessoas, exig), [linha(n, p, exig) for n, p in enumerate(pessoas, 1)])


def como_funciona(det, meta: dict) -> None:
    a = T.ler("avaliacao.json")
    V.cabecalho("Como funciona", "O sistema encontra pessoas, capacetes e coletes, liga cada item a uma pessoa e diz quem "
                "está conforme. Veja o caminho completo em uma foto de exemplo.")
    creditos = ler_creditos()
    fotos = [k for k in creditos if k.endswith(".jpg")]
    arq = st.selectbox("Foto de exemplo", fotos, format_func=lambda n: creditos[n]["titulo"])
    foto, caixas, objetos, final, pessoas = _etapas(det, meta["limiares"], arq)

    st.subheader("1. A foto entra")
    st.write("A imagem é reduzida para 576 × 576 pixels, o tamanho que o modelo espera. Ela não é guardada.")
    st.image(foto, width=620)
    st.caption(f"Foto: {creditos[arq]['autor']}, {creditos[arq]['licenca']}. [Origem]({creditos[arq]['pagina']})")

    st.subheader("2. O modelo encontra os objetos")
    st.write("Uma rede neural treinada com fotos de obras procura cinco coisas: pessoa, capacete, cabeça sem capacete, "
             "colete e tronco sem colete. Cada achado tem uma confiança, e só passa quem supera o limiar da classe. "
             "Cinza marca pessoa, verde marca EPI presente e vermelho marca falta.")
    st.image(caixas, width=620)
    V.tabela(objetos, 620)

    st.subheader("3. A regra decide a situação de cada pessoa")
    st.write("Cada item é ligado à pessoa mais compatível pela posição no corpo. Só há falta quando a cabeça ou o tronco "
             "descoberto aparece. Se a região está encoberta, a situação é \"a verificar\".")
    st.image(final, width=620)
    if pessoas:
        V.tabela(pessoas, 620)

    st.subheader("4. Em vídeo, a falta precisa se repetir")
    st.write("O app analisa 2 quadros por segundo e acompanha cada pessoa. A falta só vira ocorrência se aparecer em pelo "
             "menos dois quadros e na maioria das vezes em que a pessoa foi avaliada.")

    st.subheader("5. Uma pessoa confirma")
    st.write("O resultado sai em relatório e tabela para revisão. O sistema apoia a conferência e não deve decidir sozinho.")

    st.subheader("Quanto ele acerta")
    f, x = a["teste"]["alerta_por_foto"], a["externo"]["por_classe"]["sem_capacete"]
    V.placas([("das fotos com falta foram encontradas", T.pct(f["recall"]), "neutra"),
              ("dos alertas de foto estavam corretos", T.pct(f["precisao"]), "neutra"),
              ("das cabeças descobertas foram encontradas, em outra base", T.pct(x["recall"]), "neutra")])
    st.write("Os detalhes estão em Resultados, e os cuidados de uso, em Limitações e uso responsável.")
    baixar_relatorio()
