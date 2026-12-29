"""ETAPA 3 - Ajuste fino do RF-DETR Medium (Apache 2.0) nas classes do piloto.

Uso:
    python 03_treinar.py --treino misto            # treina com fotos reais + sintéticas
    python 03_treinar.py --treino todos            # os três experimentos, um após o outro
    python 03_treinar.py --treino misto --retomar  # continua de runs/misto/last.ckpt

Todos os experimentos usam a mesma validação (fotos reais) para parada antecipada e escolha da melhor
época. O conjunto de teste não é lido aqui. Precisa de GPU NVIDIA (cerca de 12 GB com lote 8).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import config as C

AUMENTO = {  # variações plausíveis de câmera de obra: luz, desfoque, ruído e compressão
    "HorizontalFlip": {"p": 0.5},
    "RandomBrightnessContrast": {"brightness_limit": 0.25, "contrast_limit": 0.25, "p": 0.5},
    "HueSaturationValue": {"hue_shift_limit": 8, "sat_shift_limit": 25, "val_shift_limit": 15, "p": 0.4},
    "GaussianBlur": {"blur_limit": (3, 5), "p": 0.15},
    "GaussNoise": {"p": 0.15},
    "ImageCompression": {"quality_range": (45, 90), "p": 0.3},
}


def treinar(nome: str, a: argparse.Namespace) -> None:
    import torch
    from rfdetr import RFDETRMedium

    if not torch.cuda.is_available():
        raise SystemExit("GPU CUDA não encontrada. O treino em CPU levaria dias.")
    dados, saida = C.PROCESSADO / nome, C.RUNS / nome
    if not (dados / "train" / "_annotations.coco.json").exists():
        raise SystemExit("Dados não preparados. Rode antes: python 02_preparar_dados.py")
    inicio = time.time()
    RFDETRMedium(num_classes=len(C.CLASSES)).train(
        dataset_dir=str(dados), output_dir=str(saida), class_names=C.CLASSES,
        epochs=a.epocas, batch_size=a.lote, grad_accum_steps=max(1, 16 // a.lote),
        lr=1e-4, lr_encoder=1.5e-4, warmup_epochs=1, lr_scheduler="cosine",
        early_stopping=True, early_stopping_patience=a.paciencia, early_stopping_use_ema=True,
        aug_config=AUMENTO, num_workers=a.processos, seed=C.SEMENTE,
        log_per_class_metrics=True, tensorboard=False, run_test=False,
        persistent_workers=True,
        checkpoint_interval=1000,  # guarda só a melhor época e a última
        resume=str(saida / "last.ckpt") if a.retomar else None,
    )
    (saida / "treino.json").write_text(json.dumps({
        "modelo": "RF-DETR Medium", "treino": nome, "epocas_max": a.epocas, "lote": a.lote,
        "minutos": round((time.time() - inicio) / 60, 1), "gpu": torch.cuda.get_device_name(),
        "vram_pico_gb": round(torch.cuda.max_memory_reserved() / 2**30, 1), "semente": C.SEMENTE,
    }, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":  # obrigatório no Windows: os processos de leitura reimportam este arquivo
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--treino", choices=[*C.EXPERIMENTOS, "todos"], default="misto")
    ap.add_argument("--epocas", type=int, default=40)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--paciencia", type=int, default=10)
    ap.add_argument("--processos", type=int, default=4, help="processos de leitura de imagens")
    ap.add_argument("--retomar", action="store_true")
    a = ap.parse_args()
    if a.treino == "todos":  # um processo por experimento libera a memória da GPU entre eles
        args = [x for x in sys.argv[1:] if x not in ("--treino", "todos")]
        for nome in C.EXPERIMENTOS:
            subprocess.run([sys.executable, __file__, "--treino", nome, *args], check=True)
    else:
        treinar(a.treino, a)
