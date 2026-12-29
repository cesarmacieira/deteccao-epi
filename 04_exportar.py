"""ETAPA 4 - Exporta a melhor época de cada treino para ONNX e confere contra o PyTorch.

Uso:  python 04_exportar.py                # todos os treinos encontrados em runs/
"""
from __future__ import annotations

import shutil

import numpy as np

import config as C


def exportar(nome: str) -> None:
    from PIL import Image
    from rfdetr import RFDETRMedium

    from epi.detector import Detector, iou

    pasta = C.RUNS / nome
    modelo = RFDETRMedium(pretrain_weights=str(pasta / "checkpoint_best_total.pth"), num_classes=len(C.CLASSES))
    gerado = modelo.export(output_dir=str(pasta / "onnx"), format="onnx", verbose=False)
    destino = pasta / "modelo.onnx"
    shutil.copyfile(gerado, destino)

    det, difs, perdidas, total = Detector(destino, C.CLASSES), [], 0, 0
    for f in sorted((C.PROCESSADO / "real" / "valid").glob("*.jpg"))[:20]:
        im = Image.open(f).convert("RGB")
        onnx = det.bruto(im, 0.3)
        ref = modelo.predict(im, threshold=0.4, antialias=True)
        for caixa, c, s in zip(ref.xyxy, ref.class_id, ref.confidence):
            total += 1
            pares = [d for d in onnx if d.classe == C.CLASSES[c] and iou(d.caixa, caixa) > 0.9]
            if pares:
                difs.append(min(abs(d.confianca - s) for d in pares))
            else:
                perdidas += 1
    print(f"{nome}: {destino.stat().st_size / 1e6:.0f} MB | {total} detecções comparadas, {perdidas} sem par, "
          f"diferença média de confiança {np.mean(difs):.4f}")
    if perdidas > 0.03 * total:
        raise SystemExit("O ONNX diverge do PyTorch. Não publique este arquivo.")


if __name__ == "__main__":
    achados = [n for n in C.EXPERIMENTOS if (C.RUNS / n / "checkpoint_best_total.pth").exists()]
    if not achados:
        raise SystemExit("Nenhum treino concluído em runs/. Rode antes: python 03_treinar.py")
    for n in achados:
        exportar(n)
