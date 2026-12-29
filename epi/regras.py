"""Regra de conformidade: liga cada EPI a uma pessoa e decide a situação dela.

Só há "sem EPI" quando o modelo VÊ a cabeça ou o tronco descobertos (classes sem_*). Quando a região está
encoberta ou fora do quadro, a situação é "não visível", nunca infração.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from epi.detector import Deteccao

OK, FALTA, NAO_VISIVEL = "com", "sem", "não visível"
ITENS = {"capacete": ("capacete", "sem_capacete"), "colete": ("colete", "sem_colete")}
# Onde o centro do item deve estar na altura da pessoa (0 = topo da caixa, 1 = pés). Folgado, para agachados.
FAIXA = {"capacete": (-0.15, 0.55), "colete": (0.0, 0.85)}


@dataclass
class Pessoa:
    caixa: tuple[float, float, float, float]
    confianca: float
    situacao: dict[str, str] = field(default_factory=dict)
    evidencias: list[Deteccao] = field(default_factory=list)
    so_evidencia: bool = False  # a falta foi vista, mas o corpo não foi detectado

    def faltas(self, exigidos) -> list[str]:
        return [e for e in exigidos if self.situacao.get(e) == FALTA]

    def resultado(self, exigidos) -> str:
        if self.faltas(exigidos):
            return "não conforme"
        return "conforme" if all(self.situacao.get(e) == OK for e in exigidos) else "verificar"


def _afinidade(p, item, epi: str) -> float:
    """Fração do item dentro da pessoa; 0 se o centro estiver fora dela ou em altura incompatível."""
    x1, y1, x2, y2 = item
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    alt, larg = max(p[3] - p[1], 1e-6), p[2] - p[0]
    pos = (cy - p[1]) / alt
    if not (p[0] - 0.05 * larg <= cx <= p[2] + 0.05 * larg and FAIXA[epi][0] <= pos <= FAIXA[epi][1]):
        return 0.0
    inter = max(0, min(x2, p[2]) - max(x1, p[0])) * max(0, min(y2, p[3]) - max(y1, p[1]))
    dentro = inter / max((x2 - x1) * (y2 - y1), 1e-6)
    # Entre duas pessoas sobrepostas, prefere a de cabeça mais próxima do item e de largura compatível.
    alvo = 0.08 if epi == "capacete" else 0.35
    return max(1e-6, dentro - 0.5 * abs(pos - alvo) - 0.3 * abs(cx - (p[0] + p[2]) / 2) / max(larg, 1e-6))


def avaliar_cena(dets: list[Deteccao]) -> list[Pessoa]:
    pessoas = [Pessoa(d.caixa, d.confianca, {e: NAO_VISIVEL for e in ITENS}) for d in dets if d.classe == "pessoa"]
    for epi, (com, sem) in ITENS.items():
        itens = [d for d in dets if d.classe in (com, sem)]
        pares = sorted(((_afinidade(p.caixa, i.caixa, epi), n, m) for n, p in enumerate(pessoas)
                        for m, i in enumerate(itens)), reverse=True)
        usados_p, usados_i = set(), set()
        for nota, n, m in pares:  # um item por pessoa, do par mais provável ao menos provável
            if nota <= 0 or n in usados_p or m in usados_i:
                continue
            usados_p.add(n)
            usados_i.add(m)
            pessoas[n].situacao[epi] = OK if itens[m].classe == com else FALTA
            pessoas[n].evidencias.append(itens[m])
        for m, i in enumerate(itens):  # falta vista sem corpo detectado (ex.: só a cabeça aparece)
            if m not in usados_i and i.classe == sem:
                pessoas.append(Pessoa(i.caixa, i.confianca, {e: NAO_VISIVEL for e in ITENS} | {epi: FALTA},
                                      [i], so_evidencia=True))
    return pessoas
