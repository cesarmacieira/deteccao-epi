"""Configuração única do projeto: caminhos, classes e fontes de dados."""
from __future__ import annotations

from pathlib import Path

RAIZ = Path(__file__).resolve().parent
BRUTO = RAIZ / "data" / "bruto"
PROCESSADO = RAIZ / "data" / "processado"
RUNS = RAIZ / "runs"
MODELOS = RAIZ / "modelos"
RELATORIOS = RAIZ / "relatorios"

# Classes do piloto. A ordem define o índice de saída do modelo: não mude sem treinar de novo.
CLASSES = ["capacete", "sem_capacete", "colete", "sem_colete", "pessoa"]

# Nome da classe em cada fonte -> classe do piloto. O que não está aqui é descartado
# (luvas, óculos, botas e empilhadeira só existem na base sintética, sem foto real para validar).
MAPA_REAL = {
    "helmet": "capacete",
    "no-helmet": "sem_capacete",
    "vest": "colete",
    "no-vest": "sem_colete",
    "person": "pessoa",
}
MAPA_SINTETICA = {
    "helmet": "capacete",
    "no_helmet": "sem_capacete",
    "vest": "colete",
    "no_vest": "sem_colete",
    "Person": "pessoa",
}

# Fonte 1: fotos reais. RF100 "construction-safety-gsnvb", CC BY 4.0 declarada na origem.
REAL_URL = ("https://huggingface.co/datasets/Francesco/construction-safety-gsnvb/resolve/"
            "cd92c83884cc7c0ba1a3fda584784f550321e16f/dataset.tar.gz")
REAL_SHA256 = "70e7b0c3f597f8e6b45e41fb22259de96feba8d763a93305a273384b13842763"
# Fonte 2: Construction-PPE (nov/2026), CC BY 4.0, "human-collected and generated images".
PPE_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
PPE_SHA256 = "e5817aa9c73f33e525d76ca6bc6af4e4eac9dcea9bcfef1cfd1a71c09fbc1232"
# Fonte 3: Hard Hat Workers, parte de teste. Fotos reais de OUTRA origem, usadas só na avaliação externa.
HARDHAT_URL = ("https://huggingface.co/datasets/hf-vision/hardhat/resolve/"
               "a4892bfed9687a37c704527a05e57e90e94cc091/data/test-00000-of-00001-9fc2e7e45a21ae43.parquet")
HARDHAT_SHA256 = "79bda9157ec8f0a164b48fccd0149baa144e965a8fae429c3824007a85be350c"

# Conjuntos de treino comparados no experimento. Validação e teste são SEMPRE só de fotos reais.
EXPERIMENTOS = ("real", "sintetico", "misto")
SEMENTE = 42
