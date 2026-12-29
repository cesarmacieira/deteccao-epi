"""ETAPA 2 - Validação dos dados e separação treino / validação / teste.

O que faz:
  1. Lê as anotações das duas fontes (COCO e YOLO), converte para as 5 classes do piloto e descarta linhas inválidas.
  2. Acha fotos repetidas ou quase iguais (hash perceptual) e as mantém no MESMO conjunto, para o teste
     não conter "gêmeas" do treino. Cópias idênticas são removidas.
  3. Separa as fotos REAIS em 70/15/15, equilibrando as classes. Validação e teste só têm fotos reais.
  4. Monta três treinos em formato COCO: real, sintetico e misto (mesma validação e mesmo teste).
  5. Grava relatorios/dados.json e uma folha de amostras anotadas para conferência visual.

Uso:  python 02_preparar_dados.py
"""
from __future__ import annotations

import json
import os
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageOps

import config as C

PROPORCAO = {"train": 0.70, "valid": 0.15, "test": 0.15}
DISTANCIA_HASH = 8   # bits diferentes (de 64) para considerar duas fotos quase iguais
LADO_MAX = 1280      # as imagens sintéticas têm 2048 px; reduzir acelera a leitura no treino
CORES = {"capacete": "#1a9850", "sem_capacete": "#d73027", "colete": "#4575b4",
         "sem_colete": "#f46d43", "pessoa": "#888888"}


def ler_nomes(yaml: Path) -> list[str]:
    """Lê a lista `names` do data.yaml (aceita os dois formatos usados pelas fontes)."""
    nomes, dentro = [], False
    for linha in yaml.read_text(encoding="utf-8").splitlines():
        if linha.startswith("names:"):
            dentro = True
        elif dentro and linha.strip().startswith("- "):
            nomes.append(linha.strip()[2:].strip())
        elif dentro and linha.startswith(" ") and ":" in linha:
            nomes.append(linha.split(":", 1)[1].strip())
        elif dentro:
            break
    return nomes


def limpar(caixas: list[tuple[str, list[float]]], mapa: dict, prob: Counter) -> list[tuple[int, list[float]]]:
    """Recebe [(nome, [x1, y1, x2, y2] normalizado)] e devolve só caixas válidas, nas classes do piloto."""
    saida, vistos = [], set()
    for nome, caixa in caixas:
        if nome not in mapa:
            continue
        x1, y1, x2, y2 = (min(1.0, max(0.0, k)) for k in caixa)
        if x2 - x1 < 0.002 or y2 - y1 < 0.002:
            prob["caixa_degenerada"] += 1
            continue
        chave = (nome, *(round(k, 3) for k in (x1, y1, x2, y2)))
        if chave in vistos:
            prob["caixa_repetida"] += 1
            continue
        vistos.add(chave)
        saida.append((C.CLASSES.index(mapa[nome]), [x1, y1, x2, y2]))
    return saida


def rotulos_real(base: Path) -> dict[Path, list]:
    """Anotações COCO: {foto: [(nome, caixa normalizada)]}."""
    saida: dict[Path, list] = {}
    for js in base.glob("*/_annotations.coco.json"):
        d = json.loads(js.read_text(encoding="utf-8"))
        nome = {c["id"]: c["name"] for c in d["categories"]}
        img = {i["id"]: i for i in d["images"]}
        for i in d["images"]:
            saida[js.parent / i["file_name"]] = []
        for a in d["annotations"]:
            i, (x, y, w, h) = img[a["image_id"]], a["bbox"]
            W, H = i["width"], i["height"]
            saida[js.parent / i["file_name"]].append(
                (nome[a["category_id"]], [x / W, y / H, (x + w) / W, (y + h) / H]))
    return saida


def rotulos_sintetico(base: Path, prob: Counter) -> dict[Path, list]:
    """Anotações YOLO: uma linha por caixa, `classe cx cy w h` normalizado."""
    nomes, saida = ler_nomes(base / "data.yaml"), {}
    for f in base.glob("images/*/*.jpg"):
        saida[f] = []
        for linha in (base / "labels" / f.parent.name / (f.stem + ".txt")).read_text().splitlines():
            if not linha.strip():
                continue
            try:
                c, cx, cy, w, h = linha.split()
                cx, cy, w, h = map(float, (cx, cy, w, h))
                saida[f].append((nomes[int(c)], [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
            except (ValueError, IndexError):
                prob["linha_ilegivel"] += 1
    return saida


def carregar(fonte: str, prob: Counter) -> list[dict]:
    if fonte == "real":
        mapa, rot = C.MAPA_REAL, rotulos_real(C.BRUTO / "real")
    else:
        mapa, rot = C.MAPA_SINTETICA, rotulos_sintetico(C.BRUTO / "sintetica" / "construction-ppe", prob)
    if not rot:
        raise SystemExit(f"Nenhuma imagem da fonte '{fonte}'. Rode antes: python 01_obter_dados.py")
    fotos = sorted(rot)
    if faltam := set(mapa) - {n for v in rot.values() for n, _ in v}:
        raise SystemExit(f"Classes sem nenhuma anotação na fonte '{fonte}': {faltam}")

    def um(f: Path) -> dict | None:
        try:
            with Image.open(f) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                return {"arq": f, "tam": im.size, "hash": imagehash.phash(im).hash.flatten(), "fonte": fonte}
        except OSError:
            return None

    with ThreadPoolExecutor(12) as ex:
        itens = list(ex.map(um, fotos))
    prob["imagem_corrompida"] += itens.count(None)
    itens = [i for i in itens if i]
    for i in itens:
        i["caixas"] = limpar(rot[i["arq"]], mapa, prob)
        prob["imagem_sem_caixas"] += not i["caixas"]
    return itens


def agrupar(itens: list[dict]) -> list[list[dict]]:
    """Junta fotos quase iguais (union-find sobre a distância de Hamming entre hashes)."""
    h = np.array([i["hash"] for i in itens], dtype=np.int16)
    dist = (h[:, None, :] != h[None, :, :]).sum(-1)
    pai = list(range(len(itens)))

    def raiz(a: int) -> int:
        while pai[a] != a:
            pai[a] = pai[pai[a]]
            a = pai[a]
        return a

    for a, b in zip(*np.where(np.triu(dist <= DISTANCIA_HASH, 1))):
        pai[raiz(int(a))] = raiz(int(b))
    grupos = defaultdict(list)
    for k, i in enumerate(itens):
        grupos[raiz(k)].append(i)
    return list(grupos.values())


def separar(grupos: list[list[dict]]) -> dict[str, list[dict]]:
    """Entre 3.000 sorteios por grupo, fica com o que melhor respeita as proporções de cada classe."""
    cont = np.array([[len(g)] + [sum(c == k for i in g for c, _ in i["caixas"]) for k in range(len(C.CLASSES))]
                     for g in grupos], dtype=float)
    total, alvo = cont.sum(0), np.array(list(PROPORCAO.values()))
    rng, melhor = np.random.default_rng(C.SEMENTE), (np.inf, None)
    for _ in range(3000):
        s = rng.choice(3, len(grupos), p=alvo)
        frac = np.array([cont[s == k].sum(0) for k in range(3)]) / total
        erro = np.abs(frac / alvo[:, None] - 1).max()
        if erro < melhor[0]:
            melhor = (erro, s)
    return {nome: [i for g, k in zip(grupos, melhor[1]) if k == n for i in g]
            for n, nome in enumerate(PROPORCAO)}


def gravar_imagem(i: dict) -> Path:
    """Grava a imagem uma vez em processado/imagens; os três treinos apontam para ela por hardlink."""
    alvo = C.PROCESSADO / "imagens" / f"{i['fonte']}_{i['arq'].stem}.jpg"
    if not alvo.exists():
        if max(i["tam"]) <= LADO_MAX:
            shutil.copyfile(i["arq"], alvo)
        else:
            with Image.open(i["arq"]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((LADO_MAX, LADO_MAX), Image.Resampling.LANCZOS)
                im.save(alvo, quality=93)
    with Image.open(alvo) as im:
        i["final"], i["tam_final"] = alvo, im.size
    return alvo


def gravar_coco(pasta: Path, itens: list[dict]) -> None:
    pasta.mkdir(parents=True)
    imagens, anot = [], []
    for n, i in enumerate(itens, 1):
        w, h = i["tam_final"]
        os.link(i["final"], pasta / i["final"].name)
        imagens.append({"id": n, "file_name": i["final"].name, "width": w, "height": h})
        for c, (x1, y1, x2, y2) in i["caixas"]:
            bb = [x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h]
            anot.append({"id": len(anot) + 1, "image_id": n, "category_id": c, "iscrowd": 0,
                         "bbox": [round(v, 2) for v in bb], "area": round(bb[2] * bb[3], 2)})
    cats = [{"id": k, "name": nome, "supercategory": "epi"} for k, nome in enumerate(C.CLASSES)]
    (pasta / "_annotations.coco.json").write_text(json.dumps(
        {"info": {"description": "Piloto EPI"}, "licenses": [], "images": imagens,
         "categories": cats, "annotations": anot}), encoding="utf-8")


def folha(itens: list[dict], destino: Path) -> None:
    amostra = random.Random(C.SEMENTE).sample(itens, 12)
    tela = Image.new("RGB", (4 * 480, 3 * 480), "white")
    for k, i in enumerate(amostra):
        im = Image.open(i["final"]).convert("RGB")
        im.thumbnail((480, 480))
        d = ImageDraw.Draw(im)
        for c, b in i["caixas"]:
            cor = CORES[C.CLASSES[c]]
            d.rectangle([b[0] * im.width, b[1] * im.height, b[2] * im.width, b[3] * im.height], outline=cor, width=2)
            d.text((b[0] * im.width + 3, b[1] * im.height + 1), C.CLASSES[c], fill=cor)
        tela.paste(im, ((k % 4) * 480, (k // 4) * 480))
    tela.save(destino, quality=88)


def resumo(itens: list[dict]) -> dict:
    c = Counter(C.CLASSES[k] for i in itens for k, _ in i["caixas"])
    return {"imagens": len(itens), "caixas": {n: c[n] for n in C.CLASSES}}


def main() -> None:
    prob = {"real": Counter(), "sintetico": Counter()}
    real, sint = carregar("real", prob["real"]), carregar("sintetico", prob["sintetico"])
    grupos = agrupar(real)
    unicos = []
    for g in grupos:  # cópias com hash idêntico: fica a que tem mais caixas anotadas
        por_hash = {}
        for i in sorted(g, key=lambda i: -len(i["caixas"])):
            por_hash.setdefault(i["hash"].tobytes(), i)
        unicos.append(list(por_hash.values()))
    prob["real"]["copias_removidas"] = len(real) - sum(map(len, unicos))
    prob["real"]["fotos_em_grupos_quase_iguais"] = sum(len(g) for g in unicos if len(g) > 1)
    partes = separar(unicos)

    if C.PROCESSADO.exists():
        shutil.rmtree(C.PROCESSADO)  # pasta 100% derivada, recriada por este script
    (C.PROCESSADO / "imagens").mkdir(parents=True)
    C.RELATORIOS.mkdir(exist_ok=True)
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(gravar_imagem, [*sint, *(i for p in partes.values() for i in p)]))
    treinos = {"real": partes["train"], "sintetico": sint, "misto": partes["train"] + sint}
    for nome, tr in treinos.items():
        gravar_coco(C.PROCESSADO / nome / "train", tr)
        gravar_coco(C.PROCESSADO / nome / "valid", partes["valid"])
        gravar_coco(C.PROCESSADO / nome / "test", partes["test"])
    folha(partes["train"], C.RELATORIOS / "amostras_reais.jpg")
    folha(sint, C.RELATORIOS / "amostras_sinteticas.jpg")

    rel = {"problemas_encontrados": {k: dict(v) for k, v in prob.items()},
           "conjuntos": {"treino_real": resumo(partes["train"]), "treino_sintetico": resumo(sint),
                         "validacao": resumo(partes["valid"]), "teste": resumo(partes["test"])}}
    (C.RELATORIOS / "dados.json").write_text(json.dumps(rel, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rel, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
