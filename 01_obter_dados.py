"""ETAPA 1 - Extração dos dados públicos. Só baixa e confere; não treina nada.

Fontes (detalhes e licenças em README.md):
  real       RF100 construction-safety-gsnvb, 1.206 fotos reais, 5 classes, CC BY 4.0 declarada
  sintetica  Construction-PPE (Ultralytics, nov/2026), 1.000 imagens, 12 classes, CC BY 4.0
  externa    Hard Hat Workers (parte de teste), 1.766 fotos reais, só para avaliar capacete

Uso:
    python 01_obter_dados.py                  # todas as fontes
    python 01_obter_dados.py --fonte real     # só uma

Pode interromper e rodar de novo: o que já foi baixado é aproveitado.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

import config as C

UA = {"User-Agent": "python-dataset-downloader"}


def abrir(url: str, cabecalhos: dict | None = None, tentativas: int = 5):
    for t in range(tentativas):
        try:
            return urllib.request.urlopen(
                urllib.request.Request(url, headers={**UA, **(cabecalhos or {})}), timeout=60)
        except OSError:
            if t == tentativas - 1:
                raise
            time.sleep(2 ** t)


def sha256(p: Path) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def caminho_seguro(base: Path, nome: str) -> Path:
    """Junta base + nome vindo da fonte, recusando nomes que escapem da pasta."""
    alvo = Path(os.path.abspath(base / nome))
    if not alvo.is_relative_to(os.path.abspath(base)):
        raise ValueError(f"Caminho inesperado na fonte: {nome}")
    return alvo


def baixar(url: str, destino: Path, esperado: str) -> None:
    """Baixa com retomada e só aceita o arquivo se o SHA-256 for o registrado em config.py."""
    if destino.exists() and sha256(destino) == esperado:
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_name(destino.name + ".part")
    inicio = parcial.stat().st_size if parcial.exists() else 0
    print(f"  baixando {destino.name}...", flush=True)
    with abrir(url, {"Range": f"bytes={inicio}-"} if inicio else None) as r:
        retomou = inicio and r.status == 206
        with open(parcial, "ab" if retomou else "wb") as f:
            while bloco := r.read(4 << 20):
                f.write(bloco)
    if sha256(parcial) != esperado:
        parcial.unlink()
        raise SystemExit(f"SHA-256 de {destino.name} não confere. A fonte pode ter mudado; revise antes de usar.")
    parcial.replace(destino)


def baixar_real() -> None:
    pacote, destino = C.BRUTO / "construction-safety-gsnvb.tar.gz", C.BRUTO / "real"
    baixar(C.REAL_URL, pacote, C.REAL_SHA256)
    if not (destino / "ok").exists():
        with tarfile.open(pacote) as arq:
            for m in arq:
                if m.isfile():  # o pacote traz o caminho da máquina do autor; fica só <conjunto>/<arquivo>
                    alvo = caminho_seguro(destino, m.name.split("construction-safety-gsnvb/", 1)[1])
                    alvo.parent.mkdir(parents=True, exist_ok=True)
                    alvo.write_bytes(arq.extractfile(m).read())
        (destino / "ok").touch()
    print(f"real: {len(list(destino.glob('*/*.jpg')))} fotos (SHA-256 conferido)")


def baixar_sintetica() -> None:
    pacote, destino = C.BRUTO / "construction-ppe.zip", C.BRUTO / "sintetica"
    baixar(C.PPE_URL, pacote, C.PPE_SHA256)
    if not (destino / "ok").exists():
        with zipfile.ZipFile(pacote) as arq:
            for nome in arq.namelist():
                caminho_seguro(destino, nome)
            arq.extractall(destino)
        (destino / "ok").touch()
    print(f"sintetica: {len(list(destino.glob('*/images/*/*.jpg')))} imagens (SHA-256 conferido)")


def baixar_externa() -> None:
    pacote = C.BRUTO / "hardhat-test.parquet"
    baixar(C.HARDHAT_URL, pacote, C.HARDHAT_SHA256)
    print("externa: 1.766 fotos (SHA-256 conferido)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fonte", choices=["real", "sintetica", "externa", "todas"], default="todas")
    a = ap.parse_args()
    for nome, funcao in (("real", baixar_real), ("sintetica", baixar_sintetica), ("externa", baixar_externa)):
        if a.fonte in (nome, "todas"):
            funcao()
