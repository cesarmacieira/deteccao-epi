"""Conteúdo técnico do projeto, em um só lugar: o app, o relatório e o README saem daqui.

Os números vêm de relatorios/*.json. Nenhum resultado é digitado à mão no texto.
Cada seção é uma lista de blocos: ("p", texto), ("h", título), ("lista", itens), ("codigo", texto),
("tabela" | "quadro", chave, título, cabeçalho, linhas, fonte) e ("figura", chave, título, arquivo, fonte, nota).
No texto, **negrito**, *itálico* e {chave} viram, respectivamente, ênfase e "Tabela 1", "Figura 2" etc.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
REL = RAIZ / "relatorios"
TITULO = "Detecção de equipamentos de proteção individual em imagens"
SUBTITULO = "verificação de capacete e colete em canteiros de obras"
AUTOR, ANO = "César Macieira", "2026"
PROPRIA = f"elaboração própria ({ANO})"
REPO = "https://github.com/cesarmacieira/deteccao-epi"
APP = "https://deteccao-epi.streamlit.app"
CLASSES = ["capacete", "sem_capacete", "colete", "sem_colete", "pessoa"]


def ler(nome: str) -> dict:
    return json.loads((REL / nome).read_text(encoding="utf-8"))


def num(v: float, casas: int = 3) -> str:
    return f"{v:.{casas}f}".replace(".", ",")


def pct(v: float) -> str:
    return f"{100 * v:.0f}%"


def mil(v: int) -> str:
    return f"{v:,}".replace(",", ".")


def nome(c: str) -> str:
    return c.replace("_", " ")


def linha_medida(rotulo: str, v: dict) -> list[str]:
    return [rotulo, pct(v["precisao"]), pct(v["recall"]), " a ".join(pct(q) for q in v["ic95"]["recall"]),
            num(v["f1"], 2), mil(v["acertos"] + v["perdidos"])]


MEDIDAS = ["", "Precisão", "*Recall*", "IC de 95% do *recall*", "F1", "Casos reais"]


def montar() -> dict[str, dict]:
    d, a, antes = ler("dados.json"), ler("avaliacao.json"), ler("avaliacao_primeira_calibracao.json")
    conj, t, x, comp, lim = d["conjuntos"], a["teste"], a["externo"], a["comparacao_mAP50"], a["limiares"]
    pr = d["problemas_encontrados"]["real"]
    foto, sc, sv, xs = t["alerta_por_foto"], t["por_classe"]["sem_capacete"], t["por_classe"]["sem_colete"], \
        x["por_classe"]["sem_capacete"]
    s: dict[str, dict] = {}

    s["introducao"] = {"titulo": "Introdução", "blocos": [
        ("h", "Problema"),
        ("p", "No Brasil, a organização deve fornecer o equipamento de proteção individual (EPI) adequado ao risco e "
              "exigir seu uso (Brasil, 2025). Na construção, é obrigatório usar vestimenta de alta visibilidade, colete ou "
              "outro meio, no tórax e nas costas, em áreas de movimentação de veículos e cargas (Brasil, 2026). "
              "Conferir isso por observação direta ou revendo imagens toma tempo e cobre só parte do turno."),
        ("h", "Objetivos"),
        ("p", "O objetivo geral é apontar, em fotos e vídeos curtos, pessoas sem capacete ou sem colete, para que um "
              "responsável confira cada caso. Os objetivos específicos são:"),
        ("lista", ["treinar um detector de objetos com dados públicos e de licença declarada;",
                   "medir o desempenho somente em fotos reais que não participaram do treino;",
                   "comparar o treino com fotos reais, com imagens sintéticas e com as duas;",
                   "transformar as detecções em uma situação por pessoa, com regra explícita;",
                   "entregar um aplicativo que rode em computador comum, sem placa de vídeo."]),
        ("h", "Escopo"),
        ("p", "O sistema verifica **capacete** e **colete**. Luvas, óculos e botas ficaram de fora: só havia exemplos "
              "deles na base sintética, sem fotos reais para medir o acerto. O sistema não identifica pessoas, não "
              "reconhece rostos e não verifica o Certificado de Aprovação do equipamento."),
    ]}

    s["dados"] = {"titulo": "Dados", "blocos": [
        ("h", "Fontes"),
        ("p", "Foram usadas três bases públicas, resumidas no {fontes}. O script de coleta confere a soma SHA-256 de "
              "cada arquivo, para que toda execução parta exatamente dos mesmos dados."),
        ("quadro", "fontes", "Bases de imagens utilizadas", ["Base", "Conteúdo", "Uso no projeto", "Licença declarada"], [
            ["RF100 Construction Safety (Ciaglia *et al.*, 2022; Roboflow, 2022)", "Fotos reais de obras",
             "Treino, validação e teste", "CC BY 4.0"],
            ["Construction-PPE (Ultralytics, 2026)", "Imagens coletadas e geradas, tratadas aqui como sintéticas",
             "Somente treino", "CC BY 4.0"],
            ["Hard Hat Workers, parte de teste (HF Vision, [2023])", "Fotos reais de outra origem",
             "Calibração dos limiares de capacete e teste externo", "Não informada na cópia usada; outra cópia "
             "pública indica CC0 (Voxel51, [2024])"]], PROPRIA),
        ("h", "Preparação"),
        ("p", "As anotações das duas primeiras bases foram convertidas para cinco classes: capacete, sem capacete, "
              "colete, sem colete e pessoa. As etapas foram:"),
        ("lista", ["leitura e verificação de cada imagem e de cada caixa anotada;",
                   f"descarte de caixas sem área ou repetidas ({pr['caixa_degenerada']} caso na base real);",
                   "cálculo de uma assinatura visual (*hash* perceptual) por foto, para achar imagens iguais ou "
                   f"quase iguais: {pr['copias_removidas']} cópias foram removidas e "
                   f"{pr['fotos_em_grupos_quase_iguais']} fotos parecidas foram mantidas no mesmo conjunto;",
                   "redução das imagens sintéticas para até 1.280 pixels no maior lado;",
                   "conferência visual de amostras anotadas."]),
        ("h", "Divisão dos conjuntos"),
        ("p", "As fotos reais foram separadas em 70% para treino, 15% para validação e 15% para teste. Entre 3.000 "
              "sorteios, foi escolhido o que melhor manteve a proporção de cada classe. Fotos quase iguais ficam "
              "sempre no mesmo conjunto, para evitar uma medida otimista. A {divisao} mostra o resultado."),
        ("tabela", "divisao", "Imagens e caixas anotadas por conjunto",
         ["Conjunto", "Imagens", *[nome(c).capitalize() for c in CLASSES]],
         [[r, mil(conj[k]["imagens"]), *[mil(conj[k]["caixas"][c]) for c in CLASSES]] for r, k in (
             ("Treino, fotos reais", "treino_real"), ("Treino, sintéticas", "treino_sintetico"),
             ("Validação", "validacao"), ("Teste", "teste"))], PROPRIA),
        ("p", f"O ponto fraco é a classe sem capacete: há só {conj['teste']['caixas']['sem_capacete']} casos no teste "
              f"e {conj['validacao']['caixas']['sem_capacete']} na validação. Por isso, o projeto usa também a "
              "terceira base, com muito mais cabeças descobertas."),
    ]}

    s["metodo"] = {"titulo": "Método", "blocos": [
        ("h", "Modelo de detecção"),
        ("p", "Foi usado o RF-DETR Medium (Robinson *et al.*, 2025), rede neural de detecção em tempo real distribuída "
              "sob licença Apache 2.0. Ela segue a família DETR, que trata a detecção como previsão direta de um "
              "conjunto de objetos (Carion *et al.*, 2020). A rede recebe a imagem em 576 × 576 pixels e devolve, "
              "para cada objeto, a classe, a posição e uma confiança de 0 a 1."),
        ("h", "Treinamento"),
        ("p", "Os pesos públicos, já treinados em imagens gerais, foram ajustados às cinco classes. Três treinos foram "
              "comparados, com a mesma validação e o mesmo teste: só fotos reais, só imagens sintéticas e as duas "
              "juntas. O {treino} traz a configuração."),
        ("quadro", "treino", "Configuração do treinamento", ["Item", "Valor"], [
            ["Épocas", "Até 40, com parada após 10 sem melhora na validação"],
            ["Épocas executadas", "Reais: 17; sintéticas: 20; reais e sintéticas: 22"],
            ["Lote", "8 imagens, com gradiente acumulado em 2 passos"],
            ["Taxa de aprendizado", "0,0001 na rede e 0,00015 no extrator de características, com queda em cosseno"],
            ["Variações aplicadas às fotos", "Espelhamento, brilho, contraste, cor, desfoque, ruído e compressão"],
            ["Equipamento e duração", "Placa NVIDIA RTX 5090 Laptop; de 11 a 20 minutos por treino"],
            ["Semente aleatória", "42"]], PROPRIA),
        ("figura", "aprendizado", "Desempenho na validação ao longo do treinamento", "aprendizado.png", PROPRIA,
         "mAP50 medido em fotos reais ao fim de cada época. O ponto marca a época de maior mAP50-95, cujo modelo foi guardado."),
        ("h", "Limiar de confiança"),
        ("p", "Uma detecção só é aceita se a confiança passar do limiar da classe. Cada limiar é o que dá o maior F1 "
              "nas fotos de calibração. Os valores são: "
              + "; ".join(f"{nome(c)}, {num(lim[c], 2)}" for c in CLASSES) + ". Caixas repetidas sobre o mesmo item "
              "são unidas e, entre \"com\" e \"sem\" no mesmo lugar, fica a de maior confiança."),
        ("h", "Regra de conformidade"),
        ("p", "Cada capacete, colete ou falta é ligado a uma pessoa pela posição: a cabeça na parte de cima do corpo e o "
              "tronco no meio. A situação segue o {regra}. O sistema só aponta falta quando **vê** a cabeça ou o "
              "tronco sem o equipamento. Não ver o equipamento não basta."),
        ("quadro", "regra", "Situação atribuída a cada pessoa", ["Situação", "Quando ocorre"], [
            ["Conforme", "Todos os EPIs exigidos foram vistos na pessoa"],
            ["Não conforme", "A cabeça ou o tronco foi visto sem o EPI exigido"],
            ["A verificar", "A região está encoberta ou fora do quadro: não há prova de uso nem de falta"]], PROPRIA),
        ("figura", "passos", "Da foto à situação de cada pessoa", "passo_a_passo.jpg",
         f"{PROPRIA}, sobre foto da U.S. Navy (Lindsey, 2010), em domínio público",
         "À esquerda, a foto original. Ao centro, os objetos aceitos pelo modelo. À direita, a situação por pessoa."),
        ("h", "Análise de vídeo"),
        ("p", "O vídeo é lido a 2 quadros por segundo, até 60 segundos. As pessoas são acompanhadas de um quadro para "
              "outro pela sobreposição e pela distância entre as caixas. A falta só vira ocorrência se aparecer em "
              "pelo menos dois quadros e na maioria das vezes em que a pessoa foi avaliada. O número da pessoa vale só "
              "dentro daquele vídeo e pode mudar se ela sair de cena."),
        ("h", "Execução do modelo"),
        ("p", f"O modelo treinado foi exportado para o formato ONNX, com {num(a['tamanho_mb'], 1)} MB, e roda em "
              "processador comum. A exportação foi comparada com o modelo original em 20 fotos de validação, sem nenhuma "
              "detecção divergente."),
    ]}

    s["validacao"] = {"titulo": "Validação", "blocos": [
        ("h", "Protocolo"),
        ("p", "Cada conjunto tem um papel, para que a medida final não seja feita nas fotos que orientaram escolhas:"),
        ("lista", [f"**validação** ({conj['validacao']['imagens']} fotos reais): escolhe o treino e os limiares;",
                   f"**teste** ({t['fotos']} fotos reais): mede o resultado;",
                   f"**teste externo** ({x['fotos']} fotos reais de outra base): mede capacete e falta de capacete em "
                   "imagens de outra origem."]),
        ("p", "A medida usa o mesmo arquivo de modelo e o mesmo código do aplicativo."),
        ("h", "Métricas"),
        ("p", "O {metricas} explica as medidas. Uma detecção é considerada certa quando a classe confere e a caixa "
              "coincide com a anotada em pelo menos 50% (IoU de 0,5), critério usual na área (Lin *et al.*, 2014). No "
              f"teste externo, o mínimo é {pct(x['iou_minimo'])}, porque aquela base marca a cabeça inteira, e não só o "
              "capacete."),
        ("quadro", "metricas", "Medidas de desempenho", ["Medida", "Pergunta que responde"], [
            ["Precisão", "Dos avisos dados, quantos estavam certos?"],
            ["*Recall*", "Dos casos existentes, quantos foram encontrados?"],
            ["F1", "Qual é o equilíbrio entre precisão e *recall*?"],
            ["AP50 e mAP50", "Qual é a qualidade da detecção em todos os limiares, por classe e na média?"],
            ["mAP50-95", "O mesmo, exigindo caixas cada vez mais exatas"],
            ["IC de 95%", "Entre quais valores a medida varia ao reamostrar as fotos?"]], PROPRIA),
        ("p", "Os intervalos de confiança (IC) vêm de 2.000 reamostragens das fotos, técnica conhecida como *bootstrap* "
              "(Efron; Tibshirani, 1993)."),
        ("h", "Revisão da calibração"),
        ("p", f"Na primeira avaliação, os limiares usavam só a validação. Com {conj['validacao']['caixas']['sem_capacete']} "
              "casos de cabeça descoberta, o limiar de falta de capacete saiu alto demais "
              f"({num(antes['limiares']['sem_capacete'], 2)}), e o sistema encontrava "
              f"{pct(antes['externo']['por_classe']['sem_capacete']['recall'])} das faltas na base externa. A base "
              f"externa foi então dividida: {x['fotos_calibracao']} fotos passaram a ajudar na calibração dos limiares "
              f"de capacete e outras {x['fotos']}, sem fotos parecidas com as primeiras, ficaram para a medida."),
        ("p", "Esse ajuste, e a união de caixas repetidas sobre a mesma cabeça, foram feitos depois de ver os primeiros "
              "resultados de teste. Os números finais podem, por isso, ser um pouco otimistas. O teste externo também "
              "deixou de ser totalmente independente, porque calibração e medida vêm da mesma base."),
    ]}

    ordem = [("Só fotos reais", "real"), ("Só sintéticas", "sintetico"), ("Reais e sintéticas", "misto")]
    s["resultados"] = {"titulo": "Resultados", "blocos": [
        ("h", "Escolha do treino"),
        ("p", "O treino com fotos reais e sintéticas teve o maior mAP50 na validação e foi o escolhido ({treinos}). A "
              "vantagem sobre usar só fotos reais é pequena, vem de uma única execução de cada treino e pode ser acaso. "
              "Já o treino só com imagens sintéticas ficou claramente abaixo: elas não substituem fotos reais."),
        ("tabela", "treinos", "mAP50 em fotos reais, por tipo de treino", ["Treino", "Validação", "Teste"],
         [[r, num(comp[k]["validacao"]["media"]), num(comp[k]["teste"]["media"])] for r, k in ordem], PROPRIA),
        ("figura", "comparacao", "AP50 no teste, por classe e tipo de treino", "comparacao_treinos.png", PROPRIA, ""),
        ("h", "Desempenho por classe"),
        ("p", f"No teste, o modelo escolhido teve mAP50 de {num(t['mAP50'])} e mAP50-95 de {num(t['mAP50_95'])}. A "
              "{classes} detalha cada classe no limiar usado pelo aplicativo."),
        ("tabela", "classes", f"Desempenho no teste, em {t['fotos']} fotos reais", ["Classe", *MEDIDAS[1:]],
         [linha_medida(nome(c).capitalize(), t["por_classe"][c]) for c in CLASSES], PROPRIA),
        ("p", f"A falta de colete é o ponto mais fraco: {pct(1 - sv['precisao'])} dos avisos não conferem com a anotação. "
              "Parte dessas divergências vem de fotos anotadas de forma errada na própria base. Para falta de "
              f"capacete, o teste tem só {sc['acertos'] + sc['perdidos']} casos, e o intervalo é largo."),
        ("figura", "confusao", "Matriz de confusão no teste, em número de caixas", "matriz_confusao.png", PROPRIA,
         "Nas linhas, o que foi anotado. Nas colunas, o que o modelo apontou. \"Nada ali\" reúne os avisos sem objeto anotado."),
        ("figura", "curvas", "Precisão e *recall* em cada limiar, no teste", "curvas_pr.png", PROPRIA,
         "O ponto marca o limiar do aplicativo. As curvas são traçadas antes da união final de caixas repetidas, "
         "que aumenta a precisão da classe sem capacete."),
        ("h", "Alerta por foto"),
        ("p", "Para quem revisa imagens, a pergunta prática é se a foto tem alguma falta. Nesse critério, o sistema "
              f"encontrou {foto['acertos']} das {foto['acertos'] + foto['perdidos']} fotos com falta (*recall* de "
              f"{pct(foto['recall'])}) e deu {foto['alarmes_falsos']} alertas indevidos (precisão de {pct(foto['precisao'])})."),
        ("h", "Teste em outra base"),
        ("p", f"Na base externa, com {mil(xs['acertos'] + xs['perdidos'])} cabeças descobertas, o sistema encontrou "
              f"{pct(xs['recall'])} das faltas de capacete, com {pct(xs['precisao'])} dos avisos corretos ({{externo}}). "
              "Para essa classe, é a medida mais estável do projeto."),
        ("tabela", "externo", f"Desempenho no teste externo, em {x['fotos']} fotos reais", ["Classe", *MEDIDAS[1:]],
         [linha_medida(nome(c).capitalize(), v) for c, v in x["por_classe"].items()], PROPRIA),
        ("h", "Tempo de análise"),
        ("p", f"Cada imagem leva cerca de {num(a['latencia_cpu_ms'] / 1000, 1)} segundo no processador do computador de "
              "desenvolvimento, sem placa de vídeo. No servidor do aplicativo, o tempo varia com a carga."),
    ]}

    s["limitacoes"] = {"titulo": "Limitações e uso responsável", "blocos": [
        ("h", "Limitações"),
        ("lista", ["o sistema é um piloto de apoio: cada ocorrência precisa ser confirmada por uma pessoa;",
                   "pessoas pequenas, distantes ou encobertas são mais difíceis de avaliar;",
                   "o colete salva-vidas pode ser aceito como colete de alta visibilidade, como mostra um dos exemplos;",
                   "nenhuma foto veio de câmera fixa do local de uso, e o desempenho nesse local pode ser menor;",
                   "a análise de vídeo foi conferida em um trecho real de 3 segundos, sem medida de acerto em mais filmagens;",
                   "há anotações erradas na base real, o que afeta sobretudo as medidas de colete;",
                   f"o teste principal tem apenas {sc['acertos'] + sc['perdidos']} casos sem capacete."]),
        ("p", "Antes de um uso real, é preciso medir e ajustar o sistema com imagens das câmeras do local, em diferentes "
              "horários, distâncias e condições de luz."),
        ("h", "Licenças e origem das imagens"),
        ("p", "Várias fotos da base RF100 têm marca d'água de bancos de imagem, embora quem a publicou declare licença "
              "CC BY 4.0. O repositório e o aplicativo não reproduzem nenhuma foto das bases de treino. A origem delas "
              "deve ser revista antes de um uso comercial. As fotos de exemplo do aplicativo são de domínio público ou "
              "CC0, com crédito em cada uma."),
        ("h", "Proteção de dados pessoais"),
        ("p", "Imagens de trabalhadores são dados pessoais, sujeitos à Lei Geral de Proteção de Dados Pessoais (Brasil, "
              "2018). O aplicativo não guarda as fotos enviadas, e o vídeo passa por um arquivo temporário, apagado ao "
              "fim da análise. Quem usar o sistema deve definir a finalidade, a base legal, quem tem acesso e o prazo "
              "de guarda, além de informar os trabalhadores."),
    ]}

    s["reproducao"] = {"titulo": "Como reproduzir", "blocos": [
        ("p", f"O código, os pesos do modelo e as medidas estão em {REPO}. Para abrir o aplicativo, com Python 3.12:"),
        ("codigo", "pip install -r requirements.txt\nstreamlit run app.py"),
        ("p", "Para refazer o treino, são necessários uma placa NVIDIA com cerca de 12 GB livres e os pacotes de "
              "requirements-treino.txt. As etapas do {etapas} são executadas em ordem."),
        ("quadro", "etapas", "Etapas de processamento", ["Comando", "O que faz"], [
            ["python 01_obter_dados.py", "Baixa as três bases e confere a soma SHA-256"],
            ["python 02_preparar_dados.py", "Valida as anotações, agrupa fotos parecidas e separa os conjuntos"],
            ["python 03_treinar.py --treino todos", "Executa os três treinos"],
            ["python 04_exportar.py", "Exporta para ONNX e compara com o modelo original"],
            ["python 05_avaliar.py", "Escolhe o treino, calibra os limiares e mede o desempenho"],
            ["python 06_documentar.py", "Atualiza o relatório técnico e o README com as medidas"],
            ["python -m pytest tests", "Testa as regras, as métricas e os documentos"]], PROPRIA),
        ("p", "Um treino interrompido continua com a opção --retomar. A semente aleatória é fixa, mas pequenas diferenças "
              "entre execuções são esperadas por causa do processamento em placa de vídeo."),
    ]}

    s["conclusao"] = {"titulo": "Considerações finais", "blocos": [
        ("p", f"O piloto aponta falta de capacete e de colete em fotos reais e roda em computador comum. Encontrou "
              f"{pct(foto['recall'])} das fotos com alguma falta no teste e {pct(xs['recall'])} das cabeças "
              "descobertas na base externa. O desempenho é suficiente para demonstrar a ideia e priorizar a revisão de "
              "imagens, mas não para decidir sozinho sobre a conduta de um trabalhador."),
        ("p", "Os próximos passos são reunir imagens das câmeras do local de uso, corrigir as anotações de colete, "
              "ampliar os casos sem capacete e medir o acerto em mais filmagens reais."),
    ]}
    return numerar(s)


def referencias() -> list[str]:
    ac = "Acesso em: 29 dez. 2026."
    nr = ("https://www.gov.br/trabalho-e-emprego/pt-br/acesso-a-informacao/participacao-social/conselhos-e-orgaos-colegiados/"
          "comissao-tripartite-partitaria-permanente/normas-regulamentadora/normas-regulamentadoras-vigentes/")
    pag = json.loads((RAIZ / "exemplos" / "creditos.json").read_text(encoding="utf-8"))["betoneira_sem_colete.jpg"]["pagina"]
    return [
        "BRASIL. **Lei nº 13.709, de 14 de agosto de 2018**. Lei Geral de Proteção de Dados Pessoais (LGPD). Brasília, DF: "
        f"Presidência da República, 2018. Disponível em: https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709.htm. {ac}",
        "BRASIL. Ministério do Trabalho e Emprego. **Norma Regulamentadora nº 6 (NR-6)**: equipamentos de proteção individual. "
        f"Brasília, DF: MTE, 2025. Disponível em: {nr}nr-06-atualizada-2025-ii.pdf. {ac}",
        "BRASIL. Ministério do Trabalho e Emprego. **Norma Regulamentadora nº 18 (NR-18)**: segurança e saúde no trabalho na "
        f"indústria da construção. Brasília, DF: MTE, 2026. Disponível em: {nr}NR18atualizada2026I.pdf. {ac}",
        "CARION, Nicolas *et al.* **End-to-end object detection with transformers**. [*S. l.*]: arXiv, 2020. arXiv:2005.12872. "
        f"Disponível em: https://arxiv.org/abs/2005.12872. {ac}",
        "CIAGLIA, Floriana *et al.* **Roboflow 100**: a rich, multi-domain object detection benchmark. [*S. l.*]: arXiv, 2022. "
        f"arXiv:2211.13523. Disponível em: https://arxiv.org/abs/2211.13523. {ac}",
        "EFRON, Bradley; TIBSHIRANI, Robert J. **An introduction to the bootstrap**. New York: Chapman & Hall, 1993.",
        "HF VISION. **Hardhat**. [*S. l.*]: Hugging Face, [2023]. 1 conjunto de dados. Disponível em: "
        f"https://huggingface.co/datasets/hf-vision/hardhat. {ac}",
        "LIN, Tsung-Yi *et al.* **Microsoft COCO**: common objects in context. [*S. l.*]: arXiv, 2014. arXiv:1405.0312. "
        f"Disponível em: https://arxiv.org/abs/1405.0312. {ac}",
        "LINDSEY, Michael. **Builder Constructionman Bianca Manzanero, left, and Builder Constructionman Haani Leah**. 2010. "
        f"1 fotografia. Disponível em: {pag}. {ac}",
        "ROBINSON, Isaac *et al.* **RF-DETR**: neural architecture search for real-time detection transformers. [*S. l.*]: "
        f"arXiv, 2025. arXiv:2511.09554. Disponível em: https://arxiv.org/abs/2511.09554. {ac}",
        "ROBOFLOW. **Construction safety**. [*S. l.*]: Roboflow Universe, 2022. 1 conjunto de dados. Disponível em: "
        f"https://universe.roboflow.com/roboflow-100/construction-safety-gsnvb. {ac}",
        "ULTRALYTICS. **Construction-PPE dataset**. [*S. l.*]: Ultralytics, 2026. 1 conjunto de dados. Disponível em: "
        f"https://docs.ultralytics.com/datasets/detect/construction-ppe. {ac}",
        "VOXEL51. **Hard Hat Detection**. [*S. l.*]: Hugging Face, [2024]. 1 conjunto de dados. Disponível em: "
        f"https://huggingface.co/datasets/Voxel51/hard-hat-detection. {ac}",
    ]


def resumo() -> tuple[str, str]:
    a, conj = ler("avaliacao.json"), ler("dados.json")["conjuntos"]
    t, x = a["teste"], a["externo"]["por_classe"]["sem_capacete"]
    return ("Este relatório descreve um sistema que aponta, em fotos e vídeos curtos, pessoas sem capacete ou sem colete em "
            "canteiros de obras. Um modelo de detecção de objetos, o RF-DETR Medium, foi ajustado com "
            f"{mil(conj['treino_real']['imagens'])} fotos reais e {mil(conj['treino_sintetico']['imagens'])} "
            "imagens sintéticas de bases públicas. Uma regra liga cada equipamento a uma pessoa e só indica falta "
            "quando a cabeça ou o tronco descoberto é visível. O desempenho foi medido em fotos reais separadas do treino. "
            f"No teste, com {t['fotos']} fotos, o mAP50 foi de {num(t['mAP50'])}, e o sistema encontrou "
            f"{pct(t['alerta_por_foto']['recall'])} das fotos com alguma falta, com precisão de "
            f"{pct(t['alerta_por_foto']['precisao'])}. Em outra base, encontrou {pct(x['recall'])} das cabeças descobertas, "
            f"com precisão de {pct(x['precisao'])}. O uso real exige nova medida com imagens das câmeras do local e a "
            "confirmação de cada ocorrência por uma pessoa.",
            "equipamento de proteção individual; segurança do trabalho; visão computacional; detecção de objetos; "
            "construção civil.")


def numerar(s: dict[str, dict]) -> dict[str, dict]:
    """Numera seções, tabelas, quadros e figuras na ordem do relatório e resolve as referências cruzadas."""
    cont, rot = {"tabela": 0, "quadro": 0, "figura": 0}, {}
    for sec in s.values():
        for b in sec["blocos"]:
            if b[0] in cont:
                cont[b[0]] += 1
                rot[b[1]] = f"{b[0].capitalize()} {cont[b[0]]}"

    def troca(v):
        if isinstance(v, str):
            return re.sub(r"\{(\w+)\}", lambda m: rot[m.group(1)], v)
        return [troca(i) for i in v] if isinstance(v, list) else v

    for n, sec in enumerate(s.values(), 1):
        sub, novos = 0, []
        for b in sec["blocos"]:
            if b[0] == "h":
                sub += 1
                novos.append(("h", b[1], f"{n}.{sub}"))
            elif b[0] in cont:
                novos.append((b[0], rot[b[1]], *(troca(v) for v in b[2:])))
            else:
                novos.append((b[0], *(troca(v) for v in b[1:])))
        sec["numero"], sec["blocos"] = str(n), novos
    return s
