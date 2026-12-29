"""Inferência do detector em ONNX Runtime. Não depende de PyTorch, para o app ficar leve."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DESVIO = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class Deteccao:
    classe: str
    confianca: float
    caixa: tuple[float, float, float, float]  # x1, y1, x2, y2 em pixels da imagem original


class Detector:
    def __init__(self, onnx: Path, classes: list[str], threads: int | None = None):
        op = ort.SessionOptions()
        op.intra_op_num_threads = threads or min(8, os.cpu_count() or 1)  # mais que isso piora em CPU híbrida
        self.sessao = ort.InferenceSession(str(onnx), op, providers=["CPUExecutionProvider"])
        ent = self.sessao.get_inputs()[0]
        self.entrada, self.lado = ent.name, int(ent.shape[2])
        self.classes = classes

    @classmethod
    def do_pacote(cls, pasta: Path) -> tuple["Detector", dict]:
        """Carrega modelos/epi.onnx e modelos/epi.json (classes, limiares e métricas)."""
        meta = json.loads((pasta / "epi.json").read_text(encoding="utf-8"))
        return cls(pasta / "epi.onnx", meta["classes"]), meta

    def bruto(self, imagem: Image.Image, minimo: float = 0.01) -> list[Deteccao]:
        """Todas as detecções acima de `minimo`, da maior para a menor confiança."""
        im = ImageOps.exif_transpose(imagem).convert("RGB")
        larg, alt = im.size
        x = np.asarray(im.resize((self.lado, self.lado), Image.Resampling.BILINEAR), dtype=np.float32) / 255
        x = ((x - MEDIA) / DESVIO).transpose(2, 0, 1)[None]
        saidas = dict(zip([s.name for s in self.sessao.get_outputs()], self.sessao.run(None, {self.entrada: x})))
        caixas, logits = saidas["dets"][0], saidas["labels"][0][:, : len(self.classes)]
        notas = 1 / (1 + np.exp(-logits))
        q, c = np.where(notas >= minimo)
        ordem = np.argsort(-notas[q, c])[:300]
        saida = []
        for k in ordem:
            cx, cy, w, h = caixas[q[k]]
            x1, x2 = np.clip([(cx - w / 2) * larg, (cx + w / 2) * larg], 0, larg)
            y1, y2 = np.clip([(cy - h / 2) * alt, (cy + h / 2) * alt], 0, alt)
            saida.append(Deteccao(self.classes[c[k]], float(notas[q[k], c[k]]),
                                  (float(x1), float(y1), float(x2), float(y2))))
        return saida

    def detectar(self, imagem: Image.Image, limiares: dict[str, float]) -> list[Deteccao]:
        return filtrar(self.bruto(imagem, min(limiares.values())), limiares)


def iou(a, b) -> float:
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return iw * ih / (area(a) + area(b) - iw * ih)


def contido(a, b) -> float:
    """Fração da menor caixa coberta pela outra. Pega a duplicata menor dentro da maior, que o IoU deixa passar."""
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return max(0, iw) * max(0, ih) / max(min(area(a), area(b)), 1e-6)


# "com" e "sem" do mesmo EPI disputam a mesma região do corpo: só um dos dois pode valer.
RIVAIS = {"capacete": "sem_capacete", "sem_capacete": "capacete", "colete": "sem_colete", "sem_colete": "colete"}


def filtrar(dets: list[Deteccao], limiares: dict[str, float], iou_max: float = 0.6) -> list[Deteccao]:
    """Aplica o limiar de cada classe e tira duplicatas, inclusive a contradição com/sem no mesmo lugar."""
    fica: list[Deteccao] = []
    for d in sorted(dets, key=lambda d: -d.confianca):
        if d.confianca < limiares[d.classe]:
            continue
        if any(o.classe in (d.classe, RIVAIS.get(d.classe)) and
               (iou(o.caixa, d.caixa) > iou_max or (d.classe != "pessoa" and contido(o.caixa, d.caixa) > 0.85))
               for o in fica):
            continue
        fica.append(d)
    return fica
