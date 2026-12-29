"""ETAPA 5 - Validação: compara os treinos, calibra, mede no teste e publica o melhor modelo.

Protocolo, nesta ordem:
  1. VALIDAÇÃO (fotos reais): escolhe o treino vencedor pelo mAP50 e calibra o limiar de cada classe.
     Os limiares de capacete usam também metade da base externa, porque a validação tem poucos casos de falta.
  2. TESTE (fotos reais nunca usadas em decisão): métricas por classe, por pessoa e por foto, com IC de 95%.
  3. TESTE EXTERNO (a outra metade da base externa, sem fotos parecidas com a primeira): só capacete / sem capacete.
  4. Grava relatorios/ e o pacote do app em modelos/ (ONNX com pesos em 16 bits, abaixo de 100 MB).

Usa o mesmo ONNX e o mesmo código de inferência do app, então o número medido é o do produto.

Uso:  python 05_avaliar.py [--refazer]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickle
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
import matplotlib
import numpy as np
from PIL import Image, ImageDraw

import config as C
from epi import metricas as M
from epi.detector import Deteccao, Detector, filtrar, iou
from epi.regras import FALTA, ITENS, avaliar_cena

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TINTA, TINTA2, GRADE = "#191919", "#666666", "#e5e5e5"
COR = {"real": "#257de0", "sintetico": "#f47230", "misto": "#00b894"}
ROTULO = {"real": "só fotos reais", "sintetico": "só sintéticas", "misto": "reais + sintéticas"}
IOU_EXTERNO = 0.3  # a base externa marca a cabeça inteira; a nossa marca só o capacete


# ------------------------------------------------------------------ dados e previsões
def ler_conjunto(nome: str) -> list[dict]:
    base = C.PROCESSADO / "real" / nome
    d = json.loads((base / "_annotations.coco.json").read_text(encoding="utf-8"))
    fotos = {i["id"]: {"nome": i["file_name"], "abrir": base / i["file_name"], "reais": []} for i in d["images"]}
    for a in d["annotations"]:
        x, y, w, h = a["bbox"]
        fotos[a["image_id"]]["reais"].append(Deteccao(C.CLASSES[a["category_id"]], 1.0, (x, y, x + w, y + h)))
    return list(fotos.values())


def ler_externo(n_sem_cabeca: int = 200) -> list[dict]:
    """Todas as fotos com cabeça descoberta + um sorteio das demais, sem as parecidas com treino/validação."""
    import pyarrow.parquet as pq

    arq = C.BRUTO / "hardhat-test.parquet"
    if not arq.exists():
        raise SystemExit("Falta a base externa. Rode antes: python 01_obter_dados.py --fonte externa")
    linhas = pq.read_table(arq).to_pylist()
    com = [l for l in linhas if "head" in l["objects"]["category"]]
    sem = [l for l in linhas if "head" not in l["objects"]["category"]]
    linhas = com + random.Random(C.SEMENTE).sample(sem, n_sem_cabeca)
    with ThreadPoolExecutor(12) as ex:
        hash_de = lambda f: imagehash.phash(Image.open(f).convert("RGB").resize((640, 640))).hash.flatten()
        usados = np.array(list(ex.map(hash_de, [f for s in ("train", "valid") for f in
                                               (C.PROCESSADO / "misto" / s).glob("*.jpg")])))
        h = np.array(list(ex.map(hash_de, [io.BytesIO(l["image"]["bytes"]) for l in linhas])))
    nova = (h[:, None] != usados[None]).sum(-1).min(1) > 8
    # grupos de fotos quase iguais, para nenhuma cair ao mesmo tempo na calibração e na medida
    perto, grupo = (h[:, None] != h[None]).sum(-1) <= 8, np.arange(len(h))
    for _ in range(len(h)):
        novo = np.array([grupo[v].min() for v in perto])
        if (novo == grupo).all():
            break
        grupo = novo
    print(f"externo: {len(linhas)} fotos, {int((~nova).sum())} retiradas por semelhança com treino/validação")
    mapa, saida = {"helmet": "capacete", "head": "sem_capacete"}, []
    for l, ok, g in zip(linhas, nova, grupo):
        if ok:
            reais = [Deteccao(mapa[c], 1.0, (b[0], b[1], b[0] + b[2], b[1] + b[3]))
                     for b, c in zip(l["objects"]["bbox"], l["objects"]["category"]) if c in mapa]
            saida.append({"nome": str(l["image_id"]), "abrir": l["image"]["bytes"], "reais": reais, "grupo": int(g)})
    return saida


def abrir(f: dict) -> Image.Image:
    return Image.open(io.BytesIO(f["abrir"]) if isinstance(f["abrir"], bytes) else f["abrir"]).convert("RGB")


def prever(modelo: Path, fotos: list[dict], chave: str, refazer: bool) -> list[list[Deteccao]]:
    """Roda o detector em todas as fotos, com cache por conteúdo do modelo e lista de fotos."""
    ident = hashlib.sha256(modelo.read_bytes() + "|".join(f["nome"] for f in fotos).encode()).hexdigest()[:16]
    (C.RUNS / "cache").mkdir(parents=True, exist_ok=True)
    cache = C.RUNS / "cache" / f"{chave}_{ident}.pkl"  # gerado aqui mesmo; não abra .pkl de terceiros
    if cache.exists() and not refazer:
        return pickle.loads(cache.read_bytes())
    det = Detector(modelo, C.CLASSES, threads=4)
    with ThreadPoolExecutor(6) as ex:
        saida = list(ex.map(lambda f: det.bruto(abrir(f)), fotos))
    cache.write_bytes(pickle.dumps(saida))
    return saida


# ------------------------------------------------------------------ medidas
def casar_classe(prev, fotos, classe, iou_min=0.5):
    return [M.casar([(d.confianca, d.caixa) for d in p if d.classe == classe],
                    [r.caixa for r in f["reais"] if r.classe == classe], iou_min) for p, f in zip(prev, fotos)]


def map50(prev, fotos) -> dict[str, float]:
    a = {c: M.ap(casar_classe(prev, fotos, c)) for c in C.CLASSES}
    return a | {"media": float(np.mean(list(a.values())))}


def map50_95(prev, fotos) -> float:
    return float(np.mean([M.ap(casar_classe(prev, fotos, c, t)) for c in C.CLASSES
                          for t in np.arange(0.5, 1.0, 0.05)]))


def por_pessoa(filtradas, fotos) -> dict[str, np.ndarray]:
    """Compara a falta de cada EPI por pessoa: a mesma regra aplicada ao gabarito e à previsão."""
    cont = {e: [] for e in ITENS}
    foto = []
    for p, f in zip(filtradas, fotos):
        reais, prev = avaliar_cena(f["reais"]), avaliar_cena(p)
        for e in ITENS:
            r = [x.caixa for x in reais if x.situacao[e] == FALTA]
            q = [(x.confianca, x.caixa) for x in prev if x.situacao[e] == FALTA]
            casados, n = M.casar(q, r)
            ok = sum(a for _, a in casados)
            cont[e].append((ok, len(q) - ok, n - ok))
        r, q = any(x.faltas(ITENS) for x in reais), any(x.faltas(ITENS) for x in prev)
        foto.append((r and q, q and not r, r and not q))
    return {e: np.array(v, float) for e, v in cont.items()} | {"foto": np.array(foto, float)}


def confusao(filtradas, fotos) -> np.ndarray:
    """Linhas = classe real (última: nada ali); colunas = classe prevista (última: não detectado)."""
    n = len(C.CLASSES)
    m = np.zeros((n + 1, n + 1), int)
    for p, f in zip(filtradas, fotos):
        pares = sorted(((iou(d.caixa, r.caixa), i, j) for i, d in enumerate(p) for j, r in enumerate(f["reais"])
                        if (d.classe == "pessoa") == (r.classe == "pessoa")), reverse=True)
        ui, uj = set(), set()
        for v, i, j in pares:
            if v >= 0.5 and i not in ui and j not in uj:
                ui.add(i)
                uj.add(j)
                m[C.CLASSES.index(f["reais"][j].classe), C.CLASSES.index(p[i].classe)] += 1
        for i, d in enumerate(p):
            m[n, C.CLASSES.index(d.classe)] += i not in ui
        for j, r in enumerate(f["reais"]):
            m[C.CLASSES.index(r.classe), n] += j not in uj
    return m


# ------------------------------------------------------------------ figuras
def eixo(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRADE)
    ax.tick_params(length=0, colors=TINTA2)
    ax.set_axisbelow(True)


def fig_comparacao(ap_teste: dict, destino: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=160)
    grupos = [*C.CLASSES, "media"]
    larg = 0.8 / len(ap_teste)
    for k, (nome, v) in enumerate(ap_teste.items()):
        x = np.arange(len(grupos)) + (k - (len(ap_teste) - 1) / 2) * larg
        ax.bar(x, [v[g] for g in grupos], larg * 0.9, color=COR[nome], label=ROTULO[nome])
        for a, g in zip(x, grupos):
            ax.text(a, v[g] + 0.012, f"{v[g]:.2f}".replace(".", ","), ha="center", fontsize=8, color=TINTA2)
    ax.set_xticks(range(len(grupos)), [g.replace("_", " ").replace("media", "média") for g in grupos], color=TINTA)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([])
    eixo(ax)
    ax.set_title("AP50 no teste com fotos reais, por tipo de treino", loc="left", color=TINTA, pad=28)
    ax.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    fig.tight_layout()
    fig.savefig(destino)
    plt.close(fig)


def fig_pr(prev, fotos, limiares, destino: Path) -> None:
    fig, axs = plt.subplots(1, len(C.CLASSES), figsize=(14, 3.3), dpi=160, sharey=True)
    for ax, c in zip(axs, C.CLASSES):
        conf, p, r = M.curva_pr(casar_classe(prev, fotos, c))
        ax.plot(r, p, color="#257de0", lw=2)
        if len(conf):
            k = max(0, int((conf >= limiares[c]).sum()) - 1)
            ax.plot(r[k], p[k], "o", ms=9, color="#257de0", mec="white", mew=2)
            ax.annotate(f"limiar {limiares[c]:.2f}".replace(".", ","), (r[k], p[k]), xytext=(-8, -16),
                        textcoords="offset points", ha="right", fontsize=8, color=TINTA2)
        ax.set(xlim=(0, 1.02), ylim=(0, 1.05), xlabel="recall")
        ax.set_title(c.replace("_", " "), loc="left", fontsize=10, color=TINTA)
        ax.grid(color=GRADE, lw=0.6)
        eixo(ax)
    axs[0].set_ylabel("precisão")
    fig.tight_layout()
    fig.savefig(destino)
    plt.close(fig)


def fig_confusao(m: np.ndarray, destino: Path) -> None:
    n = len(C.CLASSES)
    frac = m / np.maximum(m.sum(1, keepdims=True), 1)
    frac[n] = 0  # a linha "nada ali" não tem total comparável; mostra só a contagem
    fig, ax = plt.subplots(figsize=(7, 5.6), dpi=160)
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    for i in range(n + 1):
        for j in range(n + 1):
            if (i, j) != (n, n):
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=10,
                        color="white" if frac[i, j] > 0.55 else TINTA)
    nomes = [c.replace("_", " ") for c in C.CLASSES]
    ax.set_xticks(range(n + 1), [*nomes, "não detectado"], rotation=30, ha="right")
    ax.set_yticks(range(n + 1), [*nomes, "nada ali"])
    ax.set(xlabel="previsto", ylabel="real")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Matriz de confusão no teste (contagem de caixas)", loc="left", color=TINTA)
    fig.tight_layout()
    fig.savefig(destino)
    plt.close(fig)


def fig_erros(filtradas, fotos, destino: Path) -> int:
    """Fotos com mais erros nas classes de infração. Vermelho = previsto; preto tracejado em cima = gabarito."""
    notas = []
    for k, (p, f) in enumerate(zip(filtradas, fotos)):
        e = sum(M.contar([M.casar([(d.confianca, d.caixa) for d in p if d.classe == c],
                                  [r.caixa for r in f["reais"] if r.classe == c])], 0)[0, 1:].sum()
                for c in ("sem_capacete", "sem_colete"))
        notas.append((e, k))
    piores = [k for e, k in sorted(notas, reverse=True)[:12] if e]
    tela = Image.new("RGB", (4 * 480, 3 * 480), "white")
    for n, k in enumerate(piores):
        im = abrir(fotos[k])
        d = ImageDraw.Draw(im)
        for lista, cor in ((fotos[k]["reais"], "#191919"), (filtradas[k], "#ec4647")):
            for o in lista:
                if o.classe.startswith("sem_"):
                    d.rectangle(o.caixa, outline=cor, width=3)
                    d.text((o.caixa[0] + 4, o.caixa[1] + (3 if cor == "#191919" else 15)), o.classe, fill=cor)
        im.thumbnail((480, 480))
        tela.paste(im, ((n % 4) * 480, (n // 4) * 480))
    tela.save(destino, quality=88)
    return len(piores)


# ------------------------------------------------------------------ pacote do app
def compactar(origem: Path, destino: Path) -> None:
    """Guarda os pesos em float16 e os converte para float32 ao carregar: metade do arquivo, mesmo cálculo."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(str(origem))
    casts = []
    for t in list(m.graph.initializer):
        if t.data_type != TensorProto.FLOAT or np.prod(t.dims) < 1024:
            continue
        a = numpy_helper.to_array(t)
        if np.abs(a).max() > 65000:
            continue
        nome = t.name
        t.CopyFrom(numpy_helper.from_array(a.astype(np.float16), nome + "_fp16"))
        casts.append(helper.make_node("Cast", [nome + "_fp16"], [nome], to=TensorProto.FLOAT))
    nos = list(m.graph.node)
    del m.graph.node[:]
    m.graph.node.extend(casts + nos)
    onnx.checker.check_model(m)
    onnx.save(m, str(destino))


def arred(o):
    if isinstance(o, dict):
        return {k: arred(v) for k, v in o.items()}
    return round(o, 4) if isinstance(o, float) else o


def main(refazer: bool) -> None:
    modelos = {n: C.RUNS / n / "modelo.onnx" for n in C.EXPERIMENTOS if (C.RUNS / n / "modelo.onnx").exists()}
    if not modelos:
        raise SystemExit("Nenhum modelo exportado. Rode antes: python 04_exportar.py")
    val, teste, ext = ler_conjunto("valid"), ler_conjunto("test"), ler_externo()
    C.RELATORIOS.mkdir(exist_ok=True)
    C.MODELOS.mkdir(exist_ok=True)

    comp = {}
    for n, m in modelos.items():
        t0 = time.time()
        pv, pt = prever(m, val, "valid", refazer), prever(m, teste, "test", refazer)
        comp[n] = {"validacao": map50(pv, val), "teste": map50(pt, teste)}
        print(f"{n:10s} mAP50 validação {comp[n]['validacao']['media']:.3f} | "
              f"teste {comp[n]['teste']['media']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    vencedor = max(comp, key=lambda n: comp[n]["validacao"]["media"])

    pv = prever(modelos[vencedor], val, "valid", refazer)
    compactar(modelos[vencedor], C.MODELOS / "epi.onnx")
    final = C.MODELOS / "epi.onnx"  # daqui em diante mede o arquivo que vai para o app
    pt, pe = prever(final, teste, "test", refazer), prever(final, ext, "externo", refazer)

    # Metade dos grupos da base externa calibra; a outra metade só mede.
    grupos = sorted({f["grupo"] for f in ext})
    calibra = set(random.Random(C.SEMENTE).sample(grupos, len(grupos) // 2))
    ec = [k for k, f in enumerate(ext) if f["grupo"] in calibra]
    em = [k for k, f in enumerate(ext) if f["grupo"] not in calibra]
    pcal, fcal = [pe[k] for k in ec], [ext[k] for k in ec]
    pe, ext = [pe[k] for k in em], [ext[k] for k in em]
    limiares = {}
    for c in C.CLASSES:
        casos = casar_classe(pv, val, c)
        if c in ("capacete", "sem_capacete"):  # a validação tem só 19 cabeças descobertas, pouco para calibrar
            casos = casos + casar_classe(pcal, fcal, c, IOU_EXTERNO)
        limiares[c] = round(M.melhor_limiar(casos)[0], 3)
    ft = [filtrar(p, limiares) for p in pt]
    det = Detector(final, C.CLASSES)
    tempos = []
    for f in teste[:15]:
        im, t0 = abrir(f), time.perf_counter()
        det.bruto(im)
        tempos.append((time.perf_counter() - t0) * 1000)

    pessoa = por_pessoa(ft, teste)
    fe = [filtrar(p, limiares) for p in pe]
    rel = {
        "vencedor": vencedor,
        "criterio": "maior mAP50 na validação (fotos reais)",
        "comparacao_mAP50": comp,
        "limiares": limiares,
        "teste": {
            "fotos": len(teste), "mAP50": map50(pt, teste)["media"], "mAP50_95": map50_95(pt, teste),
            "por_classe": {c: {"AP50": M.ap(casar_classe(pt, teste, c))} |
                           M.com_intervalo(M.contar(casar_classe(ft, teste, c), 0)) for c in C.CLASSES},
            "falta_por_pessoa": {e: M.com_intervalo(pessoa[e]) for e in ITENS},
            "alerta_por_foto": M.com_intervalo(pessoa["foto"]),
        },
        "externo": {"fotos": len(ext), "fotos_calibracao": len(ec), "iou_minimo": IOU_EXTERNO, "por_classe": {
            c: {"AP": M.ap(casar_classe(pe, ext, c, IOU_EXTERNO))} |
            M.com_intervalo(M.contar(casar_classe(fe, ext, c, IOU_EXTERNO), 0))
            for c in ("capacete", "sem_capacete")}},
        "latencia_cpu_ms": round(float(np.median(tempos[3:])), 0),
        "tamanho_mb": round(final.stat().st_size / 1e6, 1),
    }
    rel = arred(rel)
    (C.RELATORIOS / "avaliacao.json").write_text(json.dumps(rel, indent=2, ensure_ascii=False), encoding="utf-8")
    (C.MODELOS / "epi.json").write_text(json.dumps(
        {"classes": C.CLASSES, "limiares": limiares, "modelo": "RF-DETR Medium", "treino": vencedor,
         "metricas": {k: rel[k] for k in ("teste", "externo", "latencia_cpu_ms")}},
        indent=2, ensure_ascii=False), encoding="utf-8")
    fig_comparacao({n: comp[n]["teste"] for n in comp}, C.RELATORIOS / "comparacao_treinos.png")
    fig_pr(pt, teste, limiares, C.RELATORIOS / "curvas_pr.png")
    fig_confusao(confusao(ft, teste), C.RELATORIOS / "matriz_confusao.png")
    fig_erros(ft, teste, C.RELATORIOS / "piores_erros.jpg")
    print(json.dumps(rel, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refazer", action="store_true", help="ignora o cache de previsões")
    main(ap.parse_args().refazer)
