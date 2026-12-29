import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from epi import metricas as M  # noqa: E402
from epi.detector import Deteccao, filtrar, iou  # noqa: E402
from epi.regras import FALTA, NAO_VISIVEL, OK, avaliar_cena  # noqa: E402

EXIGE = ["capacete", "colete"]
D = lambda c, *cx, s=0.9: Deteccao(c, s, cx)


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_pessoa_conforme_e_nao_conforme():
    cena = avaliar_cena([D("pessoa", 0, 0, 100, 300), D("capacete", 35, 0, 65, 30), D("colete", 20, 60, 80, 150),
                         D("pessoa", 200, 0, 300, 300), D("sem_capacete", 235, 5, 265, 40), D("colete", 220, 60, 280, 150)])
    assert [p.resultado(EXIGE) for p in cena] == ["conforme", "não conforme"]
    assert cena[1].faltas(EXIGE) == ["capacete"]


def test_regiao_encoberta_nao_vira_infracao():
    p, = avaliar_cena([D("pessoa", 0, 0, 100, 300), D("capacete", 35, 0, 65, 30)])
    assert p.situacao == {"capacete": OK, "colete": NAO_VISIVEL}
    assert p.resultado(EXIGE) == "verificar"
    assert p.resultado(["capacete"]) == "conforme"


def test_capacete_na_mao_nao_conta():
    p, = avaliar_cena([D("pessoa", 0, 0, 100, 300), D("capacete", 0, 200, 30, 230)])
    assert p.situacao["capacete"] == NAO_VISIVEL


def test_um_capacete_nao_serve_a_duas_pessoas():
    cena = avaliar_cena([D("pessoa", 0, 0, 100, 300), D("pessoa", 60, 0, 160, 300), D("capacete", 95, 0, 125, 30)])
    assert [p.situacao["capacete"] for p in cena] == [NAO_VISIVEL, OK]


def test_falta_sem_corpo_detectado_e_reportada():
    p, = avaliar_cena([D("sem_capacete", 10, 10, 40, 50)])
    assert p.so_evidencia and p.situacao["capacete"] == FALTA


def test_filtro_resolve_contradicao_e_limiar():
    lim = dict.fromkeys(["capacete", "sem_capacete", "colete", "sem_colete", "pessoa"], 0.5)
    r = filtrar([D("capacete", 0, 0, 30, 30, s=0.8), D("sem_capacete", 1, 1, 31, 31, s=0.6),
                 D("pessoa", 0, 0, 100, 300, s=0.4)], lim)
    assert [d.classe for d in r] == ["capacete"]


def test_caixa_dupla_na_mesma_cabeca_vira_uma():
    lim = dict.fromkeys(["capacete", "sem_capacete", "colete", "sem_colete", "pessoa"], 0.4)
    r = filtrar([D("sem_capacete", 532, 280, 635, 416, s=0.46), D("sem_capacete", 537, 280, 635, 333, s=0.43),
                 D("pessoa", 0, 0, 300, 300), D("pessoa", 10, 10, 60, 120, s=0.8)], lim)
    assert [d.classe for d in r] == ["pessoa", "pessoa", "sem_capacete"]


def test_ap_e_limiar():
    perfeito = [([(0.9, True)], 1), ([(0.8, True)], 1)]
    assert M.ap(perfeito) == pytest.approx(1)
    assert M.ap([([(0.9, False)], 1)]) == 0
    lim, f1 = M.melhor_limiar([([(0.9, True), (0.3, False)], 1)])
    assert 0.3 < lim < 0.9 and f1 == pytest.approx(1)


def test_ap_igual_ao_cocoeval():
    pytest.importorskip("pycocotools")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    rng = np.random.default_rng(0)
    imgs, anns, dets, nossos = [], [], [], []
    for i in range(1, 41):
        reais = [(x, y, x + 40, y + 40) for x, y in rng.integers(0, 400, (4, 2)).tolist()]
        prev = [(float(rng.random()), tuple(v + rng.normal(0, 6) for v in r)) for r in reais[:3]]
        prev += [(float(rng.random()), (x, y, x + 40, y + 40)) for x, y in rng.integers(0, 400, (2, 2)).tolist()]
        imgs.append({"id": i})
        box = lambda b: [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]
        anns += [{"id": len(anns) + k + 1, "image_id": i, "category_id": 1, "bbox": box(b), "area": 1600.0,
                  "iscrowd": 0} for k, b in enumerate(reais)]
        dets += [{"image_id": i, "category_id": 1, "bbox": box(b), "score": s} for s, b in prev]
        nossos.append(M.casar(prev, reais))
    gt = COCO()
    gt.dataset = {"images": imgs, "annotations": anns, "categories": [{"id": 1, "name": "x"}], "info": {}}
    gt.createIndex()
    e = COCOeval(gt, gt.loadRes(dets), "bbox")
    e.evaluate(), e.accumulate(), e.summarize()
    assert M.ap(nossos) == pytest.approx(e.stats[1], abs=0.01)


def test_conteudo_resolve_referencias_cruzadas_e_figuras_existem():
    from epi import conteudo as T
    s = T.montar()
    assert [x["numero"] for x in s.values()] == [str(n) for n in range(1, 9)]
    assert "{" not in str([x["blocos"] for x in s.values()]).replace("{}", "")
    for x in s.values():
        for b in x["blocos"]:
            if b[0] == "figura":
                assert (T.REL / b[3]).exists(), b[3]


def test_citacoes_e_referencias_batem():
    import re
    from epi import conteudo as T
    texto = " ".join(str(b) for x in T.montar().values() for b in x["blocos"]).replace("*", "")
    citados = {a.strip().split(";")[0].replace(" et al.", "").upper()
               for g in re.findall(r"\(([^()]*?\d{4}\]?)\)", texto) for a in re.findall(r"([A-Z][\w ]+?(?: et al\.)?(?:; \w+)?), \[?\d{4}", g)}
    entradas = [r.replace("*", "") for r in T.referencias()]
    for c in citados:
        assert any(r.upper().startswith(c) for r in entradas), c
    for r in entradas:
        assert any(r.upper().startswith(c) for c in citados), r[:60]
    autores = [r.split(". ")[0].upper() for r in entradas]
    assert autores == sorted(autores)
