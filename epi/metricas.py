"""Métricas de detecção e de decisão, em numpy puro (testadas em tests/)."""
from __future__ import annotations

import numpy as np

from epi.detector import iou


def casar(preds, reais, iou_min: float = 0.5):
    """Casa previsões [(confiança, caixa)] com caixas reais, da maior confiança para a menor.

    Devolve (lista [(confiança, acertou)], quantidade de reais).
    """
    livres, saida = set(range(len(reais))), []
    for conf, caixa in sorted(preds, key=lambda p: -p[0]):
        nota, k = max(((iou(caixa, reais[k]), k) for k in livres), default=(0.0, -1))
        if nota >= iou_min:
            livres.discard(k)
        saida.append((conf, nota >= iou_min))
    return saida, len(reais)


def curva_pr(por_imagem):
    """Recebe a saída de `casar` de cada imagem; devolve confiança, precisão e recall acumulados."""
    total = sum(n for _, n in por_imagem)
    linhas = sorted((x for l, _ in por_imagem for x in l), key=lambda x: -x[0])
    if not linhas or not total:
        return np.array([]), np.array([]), np.array([])
    conf, ok = np.array([l[0] for l in linhas]), np.array([l[1] for l in linhas], dtype=float)
    vp = ok.cumsum()
    return conf, vp / np.arange(1, len(ok) + 1), vp / total


def ap(por_imagem) -> float:
    """Average precision com interpolação de 101 pontos (padrão COCO)."""
    _, p, r = curva_pr(por_imagem)
    if not len(p):
        return 0.0
    envelope = np.maximum.accumulate(p[::-1])[::-1]
    idx = np.searchsorted(r, np.linspace(0, 1, 101), side="left")
    return float(np.where(idx < len(p), envelope[np.minimum(idx, len(p) - 1)], 0).mean())


def melhor_limiar(por_imagem, minimo: float = 0.15) -> tuple[float, float]:
    """Confiança que maximiza o F1. Devolve (limiar, F1)."""
    conf, p, r = curva_pr(por_imagem)
    if not len(conf):
        return 0.5, 0.0
    f1 = np.where(conf >= minimo, 2 * p * r / np.maximum(p + r, 1e-9), 0)
    k = int(f1.argmax())
    proximo = conf[k + 1] if k + 1 < len(conf) else 0.0
    return float(max((conf[k] + proximo) / 2, minimo)), float(f1[k])  # meio do intervalo, menos sensível a ruído


def contar(por_imagem, limiar: float) -> np.ndarray:
    """Matriz (imagens x 3) com acertos, alarmes falsos e perdidos."""
    linhas = []
    for l, n in por_imagem:
        ok = [a for c, a in l if c >= limiar]
        linhas.append((sum(ok), len(ok) - sum(ok), n - sum(ok)))
    return np.array(linhas, dtype=float).reshape(-1, 3)


def prf(cont: np.ndarray) -> dict[str, float]:
    vp, fp, fn = cont.reshape(-1, 3).sum(0)
    p, r = vp / max(vp + fp, 1), vp / max(vp + fn, 1)
    return {"precisao": float(p), "recall": float(r), "f1": float(2 * p * r / max(p + r, 1e-9)),
            "acertos": int(vp), "alarmes_falsos": int(fp), "perdidos": int(fn)}


def com_intervalo(cont: np.ndarray, n: int = 2000, semente: int = 42) -> dict:
    """prf + intervalo de 95% por bootstrap de imagens (fotos, não caixas, são independentes)."""
    base = prf(cont)
    rng = np.random.default_rng(semente)
    s = cont[rng.integers(0, len(cont), (n, len(cont)))].sum(1)
    vp, fp, fn = s.T
    p, r = vp / np.maximum(vp + fp, 1), vp / np.maximum(vp + fn, 1)
    f = 2 * p * r / np.maximum(p + r, 1e-9)
    base["ic95"] = {k: [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])]
                    for k, v in (("precisao", p), ("recall", r), ("f1", f))}
    return base
