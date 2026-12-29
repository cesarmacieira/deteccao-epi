"""Análise de vídeo curto: amostra quadros, segue as pessoas e consolida ocorrências."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from epi.desenho import desenhar
from epi.detector import Detector, iou
from epi.regras import FALTA, OK, Pessoa, avaliar_cena


@dataclass
class Trilha:
    id: int
    caixa: tuple
    visto: float
    votos: dict[str, list[tuple[float, str]]] = field(default_factory=dict)
    foto: Image.Image | None = None
    area_foto: float = 0.0


@dataclass
class Ocorrencia:
    pessoa: int
    epi: str
    inicio: float
    fim: float
    quadros: int
    foto: Image.Image | None


def _proximidade(a, b) -> float:
    """IoU, ou uma nota menor se os centros estiverem perto (amostragem de poucos quadros por segundo)."""
    v = iou(a, b)
    if v > 0.2:
        return v
    dist = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
    tam = min(a[3] - a[1], b[3] - b[1])
    prop = tam / max(a[3] - a[1], b[3] - b[1], 1e-6)
    return 0.2 * (1 - dist / (0.6 * tam)) if prop > 0.6 and dist < 0.6 * tam else 0.0


class Rastreador:
    def __init__(self, tolerancia_s: float = 2.0):
        self.trilhas: list[Trilha] = []
        self.tolerancia = tolerancia_s

    def atualizar(self, t: float, pessoas: list[Pessoa]) -> list[Trilha]:
        ativas = [k for k in self.trilhas if t - k.visto <= self.tolerancia]
        pares = sorted(((_proximidade(k.caixa, p.caixa), i, j) for i, k in enumerate(ativas)
                        for j, p in enumerate(pessoas)), reverse=True)
        dono: dict[int, Trilha] = {}
        usadas = set()
        for nota, i, j in pares:
            if nota > 0 and i not in usadas and j not in dono:
                usadas.add(i)
                dono[j] = ativas[i]
        for j, p in enumerate(pessoas):
            if j not in dono:
                dono[j] = Trilha(len(self.trilhas) + 1, p.caixa, t)
                self.trilhas.append(dono[j])
            k = dono[j]
            k.caixa, k.visto = p.caixa, t
            for e, s in p.situacao.items():
                if s in (OK, FALTA):
                    k.votos.setdefault(e, []).append((t, s))
        return [dono[j] for j in range(len(pessoas))]

    def ocorrencias(self, exigidos: list[str], minimo: int = 2) -> list[Ocorrencia]:
        """Só vira ocorrência a falta vista em pelo menos `minimo` quadros e na maioria dos votos da pessoa."""
        saida = []
        for k in self.trilhas:
            for e in exigidos:
                votos = k.votos.get(e, [])
                faltas = [t for t, s in votos if s == FALTA]
                if len(faltas) >= minimo and len(faltas) > len(votos) / 2:
                    saida.append(Ocorrencia(k.id, e, faltas[0], faltas[-1], len(faltas), k.foto))
        return sorted(saida, key=lambda o: o.inicio)


def analisar_video(caminho: str, det: Detector, limiares: dict[str, float], exigidos: list[str],
                   por_segundo: float = 2.0, max_quadros: int = 120,
                   progresso: Callable[[float, Image.Image], None] | None = None) -> dict:
    cap = cv2.VideoCapture(caminho)
    try:
        if not cap.isOpened():
            raise ValueError("Não consegui abrir este vídeo. Tente um arquivo MP4 (H.264).")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 240 else 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        passo = max(1, round(fps / por_segundo))
        previstos = min(max_quadros, max(1, total // passo)) if total > 0 else max_quadros
        rastro, serie, n, lidos = Rastreador(), [], -1, 0
        while lidos < max_quadros and cap.grab():
            n += 1
            if n % passo:
                continue
            ok, bgr = cap.retrieve()
            if not ok:
                continue
            quadro = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            t = n / fps
            pessoas = avaliar_cena(det.detectar(quadro, limiares))
            trilhas = rastro.atualizar(t, pessoas)
            anotado = desenhar(quadro, pessoas, exigidos, [k.id for k in trilhas])
            anotado.thumbnail((960, 960))
            for k, p in zip(trilhas, pessoas):  # guarda o quadro em que a pessoa em falta aparece maior
                area = (p.caixa[2] - p.caixa[0]) * (p.caixa[3] - p.caixa[1])
                if p.faltas(exigidos) and area > k.area_foto:
                    k.foto, k.area_foto = anotado, area
            res = [p.resultado(exigidos) for p in pessoas]
            serie.append({"segundo": round(t, 1), "pessoas": len(pessoas), "conforme": res.count("conforme"),
                          "não conforme": res.count("não conforme"), "verificar": res.count("verificar")})
            lidos += 1
            if progresso:
                progresso(min(1.0, lidos / previstos), anotado)
        if not serie:
            raise ValueError("O vídeo não tem quadros legíveis.")
        return {"serie": serie, "ocorrencias": rastro.ocorrencias(exigidos), "quadros": lidos,
                "cortado": lidos >= max_quadros and cap.grab()}
    finally:
        cap.release()
