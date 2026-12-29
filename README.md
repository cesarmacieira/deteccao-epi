# Detecção de equipamentos de proteção individual em imagens

Este projeto traz um sistema que aponta, em fotos e vídeos curtos, pessoas sem capacete ou sem colete em canteiros de obras. Um modelo de detecção de objetos, o RF-DETR Medium, foi ajustado com 845 fotos reais e 1.000 imagens sintéticas de bases públicas. Uma regra liga cada equipamento a uma pessoa e só indica falta quando a cabeça ou o tronco descoberto é visível. O desempenho foi medido em fotos reais separadas do treino. No teste, com 175 fotos, o mAP50 foi de 0,890, e o sistema encontrou 86% das fotos com alguma falta, com precisão de 78%. Em outra base, encontrou 84% das cabeças descobertas, com precisão de 97%. O uso real exige nova medida com imagens das câmeras do local e a confirmação de cada ocorrência por uma pessoa.

- **Aplicativo:** https://deteccao-epi.streamlit.app
- **Relatório técnico:** [PDF](relatorios/relatorio_tecnico_epi.pdf) e [DOCX](relatorios/relatorio_tecnico_epi.docx)

![Exemplos analisados](relatorios/exemplos_analisados.jpg)

Fotos de exemplo em domínio público ou CC0. Créditos em [creditos.json](exemplos/creditos.json).

## Sumário

- [1 Introdução](#1-introdução)
- [2 Dados](#2-dados)
- [3 Método](#3-método)
- [4 Validação](#4-validação)
- [5 Resultados](#5-resultados)
- [6 Limitações e uso responsável](#6-limitações-e-uso-responsável)
- [7 Como reproduzir](#7-como-reproduzir)
- [8 Considerações finais](#8-considerações-finais)
- [Referências](#referências)

## 1 Introdução

### 1.1 Problema

No Brasil, a organização deve fornecer o equipamento de proteção individual (EPI) adequado ao risco e exigir seu uso (Brasil, 2025). Na construção, é obrigatório usar vestimenta de alta visibilidade, colete ou outro meio, no tórax e nas costas, em áreas de movimentação de veículos e cargas (Brasil, 2026). Conferir isso por observação direta ou revendo imagens toma tempo e cobre só parte do turno.

### 1.2 Objetivos

O objetivo geral é apontar, em fotos e vídeos curtos, pessoas sem capacete ou sem colete, para que um responsável confira cada caso. Os objetivos específicos são:

- treinar um detector de objetos com dados públicos e de licença declarada;
- medir o desempenho somente em fotos reais que não participaram do treino;
- comparar o treino com fotos reais, com imagens sintéticas e com as duas;
- transformar as detecções em uma situação por pessoa, com regra explícita;
- entregar um aplicativo que rode em computador comum, sem placa de vídeo.

### 1.3 Escopo

O sistema verifica **capacete** e **colete**. Luvas, óculos e botas ficaram de fora: só havia exemplos deles na base sintética, sem fotos reais para medir o acerto. O sistema não identifica pessoas, não reconhece rostos e não verifica o Certificado de Aprovação do equipamento.

## 2 Dados

### 2.1 Fontes

Foram usadas três bases públicas, resumidas no Quadro 1. O script de coleta confere a soma SHA-256 de cada arquivo, para que toda execução parta exatamente dos mesmos dados.

**Quadro 1 – Bases de imagens utilizadas**

| Base | Conteúdo | Uso no projeto | Licença declarada |
|---|---|---|---|
| RF100 Construction Safety (Ciaglia *et al.*, 2022; Roboflow, 2022) | Fotos reais de obras | Treino, validação e teste | CC BY 4.0 |
| Construction-PPE (Ultralytics, 2026) | Imagens coletadas e geradas, tratadas aqui como sintéticas | Somente treino | CC BY 4.0 |
| Hard Hat Workers, parte de teste (HF Vision, [2023]) | Fotos reais de outra origem | Calibração dos limiares de capacete e teste externo | Não informada na cópia usada; outra cópia pública indica CC0 (Voxel51, [2024]) |

Fonte: elaboração própria (2026).

### 2.2 Preparação

As anotações das duas primeiras bases foram convertidas para cinco classes: capacete, sem capacete, colete, sem colete e pessoa. As etapas foram:

- leitura e verificação de cada imagem e de cada caixa anotada;
- descarte de caixas sem área ou repetidas (1 caso na base real);
- cálculo de uma assinatura visual (*hash* perceptual) por foto, para achar imagens iguais ou quase iguais: 7 cópias foram removidas e 19 fotos parecidas foram mantidas no mesmo conjunto;
- redução das imagens sintéticas para até 1.280 pixels no maior lado;
- conferência visual de amostras anotadas.

### 2.3 Divisão dos conjuntos

As fotos reais foram separadas em 70% para treino, 15% para validação e 15% para teste. Entre 3.000 sorteios, foi escolhido o que melhor manteve a proporção de cada classe. Fotos quase iguais ficam sempre no mesmo conjunto, para evitar uma medida otimista. A Tabela 1 mostra o resultado.

**Tabela 1 – Imagens e caixas anotadas por conjunto**

| Conjunto | Imagens | Capacete | Sem capacete | Colete | Sem colete | Pessoa |
|---|---|---|---|---|---|---|
| Treino, fotos reais | 845 | 1.763 | 91 | 951 | 625 | 1.956 |
| Treino, sintéticas | 1.000 | 1.576 | 813 | 1.816 | 567 | 2.443 |
| Validação | 179 | 387 | 19 | 195 | 135 | 429 |
| Teste | 175 | 380 | 19 | 191 | 128 | 413 |

Fonte: elaboração própria (2026).

O ponto fraco é a classe sem capacete: há só 19 casos no teste e 19 na validação. Por isso, o projeto usa também a terceira base, com muito mais cabeças descobertas.

## 3 Método

### 3.1 Modelo de detecção

Foi usado o RF-DETR Medium (Robinson *et al.*, 2025), rede neural de detecção em tempo real distribuída sob licença Apache 2.0. Ela segue a família DETR, que trata a detecção como previsão direta de um conjunto de objetos (Carion *et al.*, 2020). A rede recebe a imagem em 576 × 576 pixels e devolve, para cada objeto, a classe, a posição e uma confiança de 0 a 1.

### 3.2 Treinamento

Os pesos públicos, já treinados em imagens gerais, foram ajustados às cinco classes. Três treinos foram comparados, com a mesma validação e o mesmo teste: só fotos reais, só imagens sintéticas e as duas juntas. O Quadro 2 traz a configuração.

**Quadro 2 – Configuração do treinamento**

| Item | Valor |
|---|---|
| Épocas | Até 40, com parada após 10 sem melhora na validação |
| Épocas executadas | Reais: 17; sintéticas: 20; reais e sintéticas: 22 |
| Lote | 8 imagens, com gradiente acumulado em 2 passos |
| Taxa de aprendizado | 0,0001 na rede e 0,00015 no extrator de características, com queda em cosseno |
| Variações aplicadas às fotos | Espelhamento, brilho, contraste, cor, desfoque, ruído e compressão |
| Equipamento e duração | Placa NVIDIA RTX 5090 Laptop; de 11 a 20 minutos por treino |
| Semente aleatória | 42 |

Fonte: elaboração própria (2026).

**Figura 1 – Desempenho na validação ao longo do treinamento**

![Desempenho na validação ao longo do treinamento](relatorios/aprendizado.png)

Fonte: elaboração própria (2026). mAP50 medido em fotos reais ao fim de cada época. O ponto marca a época de maior mAP50-95, cujo modelo foi guardado.

### 3.3 Limiar de confiança

Uma detecção só é aceita se a confiança passar do limiar da classe. Cada limiar é o que dá o maior F1 nas fotos de calibração. Os valores são: capacete, 0,24; sem capacete, 0,34; colete, 0,37; sem colete, 0,42; pessoa, 0,60. Caixas repetidas sobre o mesmo item são unidas e, entre "com" e "sem" no mesmo lugar, fica a de maior confiança.

### 3.4 Regra de conformidade

Cada capacete, colete ou falta é ligado a uma pessoa pela posição: a cabeça na parte de cima do corpo e o tronco no meio. A situação segue o Quadro 3. O sistema só aponta falta quando **vê** a cabeça ou o tronco sem o equipamento. Não ver o equipamento não basta.

**Quadro 3 – Situação atribuída a cada pessoa**

| Situação | Quando ocorre |
|---|---|
| Conforme | Todos os EPIs exigidos foram vistos na pessoa |
| Não conforme | A cabeça ou o tronco foi visto sem o EPI exigido |
| A verificar | A região está encoberta ou fora do quadro: não há prova de uso nem de falta |

Fonte: elaboração própria (2026).

**Figura 2 – Da foto à situação de cada pessoa**

![Da foto à situação de cada pessoa](relatorios/passo_a_passo.jpg)

Fonte: elaboração própria (2026), sobre foto da U.S. Navy (Lindsey, 2010), em domínio público. À esquerda, a foto original. Ao centro, os objetos aceitos pelo modelo. À direita, a situação por pessoa.

### 3.5 Análise de vídeo

O vídeo é lido a 2 quadros por segundo, até 60 segundos. As pessoas são acompanhadas de um quadro para outro pela sobreposição e pela distância entre as caixas. A falta só vira ocorrência se aparecer em pelo menos dois quadros e na maioria das vezes em que a pessoa foi avaliada. O número da pessoa vale só dentro daquele vídeo e pode mudar se ela sair de cena.

### 3.6 Execução do modelo

O modelo treinado foi exportado para o formato ONNX, com 60,7 MB, e roda em processador comum. A exportação foi comparada com o modelo original em 20 fotos de validação, sem nenhuma detecção divergente.

## 4 Validação

### 4.1 Protocolo

Cada conjunto tem um papel, para que a medida final não seja feita nas fotos que orientaram escolhas:

- **validação** (179 fotos reais): escolhe o treino e os limiares;
- **teste** (175 fotos reais): mede o resultado;
- **teste externo** (266 fotos reais de outra base): mede capacete e falta de capacete em imagens de outra origem.

A medida usa o mesmo arquivo de modelo e o mesmo código do aplicativo.

### 4.2 Métricas

O Quadro 4 explica as medidas. Uma detecção é considerada certa quando a classe confere e a caixa coincide com a anotada em pelo menos 50% (IoU de 0,5), critério usual na área (Lin *et al.*, 2014). No teste externo, o mínimo é 30%, porque aquela base marca a cabeça inteira, e não só o capacete.

**Quadro 4 – Medidas de desempenho**

| Medida | Pergunta que responde |
|---|---|
| Precisão | Dos avisos dados, quantos estavam certos? |
| *Recall* | Dos casos existentes, quantos foram encontrados? |
| F1 | Qual é o equilíbrio entre precisão e *recall*? |
| AP50 e mAP50 | Qual é a qualidade da detecção em todos os limiares, por classe e na média? |
| mAP50-95 | O mesmo, exigindo caixas cada vez mais exatas |
| IC de 95% | Entre quais valores a medida varia ao reamostrar as fotos? |

Fonte: elaboração própria (2026).

Os intervalos de confiança (IC) vêm de 2.000 reamostragens das fotos, técnica conhecida como *bootstrap* (Efron; Tibshirani, 1993).

### 4.3 Revisão da calibração

Na primeira avaliação, os limiares usavam só a validação. Com 19 casos de cabeça descoberta, o limiar de falta de capacete saiu alto demais (0,56), e o sistema encontrava 48% das faltas na base externa. A base externa foi então dividida: 266 fotos passaram a ajudar na calibração dos limiares de capacete e outras 266, sem fotos parecidas com as primeiras, ficaram para a medida.

Esse ajuste, e a união de caixas repetidas sobre a mesma cabeça, foram feitos depois de ver os primeiros resultados de teste. Os números finais podem, por isso, ser um pouco otimistas. O teste externo também deixou de ser totalmente independente, porque calibração e medida vêm da mesma base.

## 5 Resultados

### 5.1 Escolha do treino

O treino com fotos reais e sintéticas teve o maior mAP50 na validação e foi o escolhido (Tabela 2). A vantagem sobre usar só fotos reais é pequena, vem de uma única execução de cada treino e pode ser acaso. Já o treino só com imagens sintéticas ficou claramente abaixo: elas não substituem fotos reais.

**Tabela 2 – mAP50 em fotos reais, por tipo de treino**

| Treino | Validação | Teste |
|---|---|---|
| Só fotos reais | 0,876 | 0,883 |
| Só sintéticas | 0,754 | 0,762 |
| Reais e sintéticas | 0,883 | 0,890 |

Fonte: elaboração própria (2026).

**Figura 3 – AP50 no teste, por classe e tipo de treino**

![AP50 no teste, por classe e tipo de treino](relatorios/comparacao_treinos.png)

Fonte: elaboração própria (2026).

### 5.2 Desempenho por classe

No teste, o modelo escolhido teve mAP50 de 0,890 e mAP50-95 de 0,518. A Tabela 3 detalha cada classe no limiar usado pelo aplicativo.

**Tabela 3 – Desempenho no teste, em 175 fotos reais**

| Classe | Precisão | *Recall* | IC de 95% do *recall* | F1 | Casos reais |
|---|---|---|---|---|---|
| Capacete | 83% | 99% | 99% a 100% | 0,91 | 380 |
| Sem capacete | 79% | 79% | 50% a 95% | 0,79 | 19 |
| Colete | 81% | 93% | 89% a 97% | 0,86 | 191 |
| Sem colete | 69% | 80% | 72% a 88% | 0,74 | 128 |
| Pessoa | 94% | 91% | 88% a 94% | 0,93 | 413 |

Fonte: elaboração própria (2026).

A falta de colete é o ponto mais fraco: 31% dos avisos não conferem com a anotação. Parte dessas divergências vem de fotos anotadas de forma errada na própria base. Para falta de capacete, o teste tem só 19 casos, e o intervalo é largo.

**Figura 4 – Matriz de confusão no teste, em número de caixas**

![Matriz de confusão no teste, em número de caixas](relatorios/matriz_confusao.png)

Fonte: elaboração própria (2026). Nas linhas, o que foi anotado. Nas colunas, o que o modelo apontou. "Nada ali" reúne os avisos sem objeto anotado.

**Figura 5 – Precisão e *recall* em cada limiar, no teste**

![Precisão e recall em cada limiar, no teste](relatorios/curvas_pr.png)

Fonte: elaboração própria (2026). O ponto marca o limiar do aplicativo. As curvas são traçadas antes da união final de caixas repetidas, que aumenta a precisão da classe sem capacete.

### 5.3 Alerta por foto

Para quem revisa imagens, a pergunta prática é se a foto tem alguma falta. Nesse critério, o sistema encontrou 71 das 83 fotos com falta (*recall* de 86%) e deu 20 alertas indevidos (precisão de 78%).

### 5.4 Teste em outra base

Na base externa, com 923 cabeças descobertas, o sistema encontrou 84% das faltas de capacete, com 97% dos avisos corretos (Tabela 4). Para essa classe, é a medida mais estável do projeto.

**Tabela 4 – Desempenho no teste externo, em 266 fotos reais**

| Classe | Precisão | *Recall* | IC de 95% do *recall* | F1 | Casos reais |
|---|---|---|---|---|---|
| Capacete | 94% | 87% | 84% a 90% | 0,91 | 597 |
| Sem capacete | 97% | 84% | 80% a 87% | 0,90 | 923 |

Fonte: elaboração própria (2026).

### 5.5 Tempo de análise

Cada imagem leva cerca de 0,2 segundo no processador do computador de desenvolvimento, sem placa de vídeo. No servidor do aplicativo, o tempo varia com a carga.

## 6 Limitações e uso responsável

### 6.1 Limitações

- o sistema é um piloto de apoio: cada ocorrência precisa ser confirmada por uma pessoa;
- pessoas pequenas, distantes ou encobertas são mais difíceis de avaliar;
- o colete salva-vidas pode ser aceito como colete de alta visibilidade, como mostra um dos exemplos;
- nenhuma foto veio de câmera fixa do local de uso, e o desempenho nesse local pode ser menor;
- a análise de vídeo foi conferida em um trecho real de 3 segundos, sem medida de acerto em mais filmagens;
- há anotações erradas na base real, o que afeta sobretudo as medidas de colete;
- o teste principal tem apenas 19 casos sem capacete.

Antes de um uso real, é preciso medir e ajustar o sistema com imagens das câmeras do local, em diferentes horários, distâncias e condições de luz.

### 6.2 Licenças e origem das imagens

Várias fotos da base RF100 têm marca d'água de bancos de imagem, embora quem a publicou declare licença CC BY 4.0. O repositório e o aplicativo não reproduzem nenhuma foto das bases de treino. A origem delas deve ser revista antes de um uso comercial. As fotos de exemplo do aplicativo são de domínio público ou CC0, com crédito em cada uma.

### 6.3 Proteção de dados pessoais

Imagens de trabalhadores são dados pessoais, sujeitos à Lei Geral de Proteção de Dados Pessoais (Brasil, 2018). O aplicativo não guarda as fotos enviadas, e o vídeo passa por um arquivo temporário, apagado ao fim da análise. Quem usar o sistema deve definir a finalidade, a base legal, quem tem acesso e o prazo de guarda, além de informar os trabalhadores.

## 7 Como reproduzir

O código, os pesos do modelo e as medidas estão em https://github.com/cesarmacieira/deteccao-epi. Para abrir o aplicativo, com Python 3.12:

```
pip install -r requirements.txt
streamlit run app.py
```

Para refazer o treino, são necessários uma placa NVIDIA com cerca de 12 GB livres e os pacotes de requirements-treino.txt. As etapas do Quadro 5 são executadas em ordem.

**Quadro 5 – Etapas de processamento**

| Comando | O que faz |
|---|---|
| python 01_obter_dados.py | Baixa as três bases e confere a soma SHA-256 |
| python 02_preparar_dados.py | Valida as anotações, agrupa fotos parecidas e separa os conjuntos |
| python 03_treinar.py --treino todos | Executa os três treinos |
| python 04_exportar.py | Exporta para ONNX e compara com o modelo original |
| python 05_avaliar.py | Escolhe o treino, calibra os limiares e mede o desempenho |
| python 06_documentar.py | Atualiza o relatório técnico e o README com as medidas |
| python -m pytest tests | Testa as regras, as métricas e os documentos |

Fonte: elaboração própria (2026).

Um treino interrompido continua com a opção --retomar. A semente aleatória é fixa, mas pequenas diferenças entre execuções são esperadas por causa do processamento em placa de vídeo.

## 8 Considerações finais

O piloto aponta falta de capacete e de colete em fotos reais e roda em computador comum. Encontrou 86% das fotos com alguma falta no teste e 84% das cabeças descobertas na base externa. O desempenho é suficiente para demonstrar a ideia e priorizar a revisão de imagens, mas não para decidir sozinho sobre a conduta de um trabalhador.

Os próximos passos são reunir imagens das câmeras do local de uso, corrigir as anotações de colete, ampliar os casos sem capacete e medir o acerto em mais filmagens reais.

## Referências

BRASIL. **Lei nº 13.709, de 14 de agosto de 2018**. Lei Geral de Proteção de Dados Pessoais (LGPD). Brasília, DF: Presidência da República, 2018. Disponível em: https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709.htm. Acesso em: 29 dez. 2026.

BRASIL. Ministério do Trabalho e Emprego. **Norma Regulamentadora nº 6 (NR-6)**: equipamentos de proteção individual. Brasília, DF: MTE, 2025. Disponível em: https://www.gov.br/trabalho-e-emprego/pt-br/acesso-a-informacao/participacao-social/conselhos-e-orgaos-colegiados/comissao-tripartite-partitaria-permanente/normas-regulamentadora/normas-regulamentadoras-vigentes/nr-06-atualizada-2025-ii.pdf. Acesso em: 29 dez. 2026.

BRASIL. Ministério do Trabalho e Emprego. **Norma Regulamentadora nº 18 (NR-18)**: segurança e saúde no trabalho na indústria da construção. Brasília, DF: MTE, 2026. Disponível em: https://www.gov.br/trabalho-e-emprego/pt-br/acesso-a-informacao/participacao-social/conselhos-e-orgaos-colegiados/comissao-tripartite-partitaria-permanente/normas-regulamentadora/normas-regulamentadoras-vigentes/NR18atualizada2026I.pdf. Acesso em: 29 dez. 2026.

CARION, Nicolas *et al.* **End-to-end object detection with transformers**. [*S. l.*]: arXiv, 2020. arXiv:2005.12872. Disponível em: https://arxiv.org/abs/2005.12872. Acesso em: 29 dez. 2026.

CIAGLIA, Floriana *et al.* **Roboflow 100**: a rich, multi-domain object detection benchmark. [*S. l.*]: arXiv, 2022. arXiv:2211.13523. Disponível em: https://arxiv.org/abs/2211.13523. Acesso em: 29 dez. 2026.

EFRON, Bradley; TIBSHIRANI, Robert J. **An introduction to the bootstrap**. New York: Chapman & Hall, 1993.

HF VISION. **Hardhat**. [*S. l.*]: Hugging Face, [2023]. 1 conjunto de dados. Disponível em: https://huggingface.co/datasets/hf-vision/hardhat. Acesso em: 29 dez. 2026.

LIN, Tsung-Yi *et al.* **Microsoft COCO**: common objects in context. [*S. l.*]: arXiv, 2014. arXiv:1405.0312. Disponível em: https://arxiv.org/abs/1405.0312. Acesso em: 29 dez. 2026.

LINDSEY, Michael. **Builder Constructionman Bianca Manzanero, left, and Builder Constructionman Haani Leah**. 2010. 1 fotografia. Disponível em: https://commons.wikimedia.org/wiki/File:US_Navy_101211-N-4440L-025_Builder_Constructionman_Bianca_Manzanero,_left,_and_Builder_Constructionman_Haani_Leah.jpg. Acesso em: 29 dez. 2026.

ROBINSON, Isaac *et al.* **RF-DETR**: neural architecture search for real-time detection transformers. [*S. l.*]: arXiv, 2025. arXiv:2511.09554. Disponível em: https://arxiv.org/abs/2511.09554. Acesso em: 29 dez. 2026.

ROBOFLOW. **Construction safety**. [*S. l.*]: Roboflow Universe, 2022. 1 conjunto de dados. Disponível em: https://universe.roboflow.com/roboflow-100/construction-safety-gsnvb. Acesso em: 29 dez. 2026.

ULTRALYTICS. **Construction-PPE dataset**. [*S. l.*]: Ultralytics, 2026. 1 conjunto de dados. Disponível em: https://docs.ultralytics.com/datasets/detect/construction-ppe. Acesso em: 29 dez. 2026.

VOXEL51. **Hard Hat Detection**. [*S. l.*]: Hugging Face, [2024]. 1 conjunto de dados. Disponível em: https://huggingface.co/datasets/Voxel51/hard-hat-detection. Acesso em: 29 dez. 2026.

## Licenças de terceiros

Os pesos em `modelos/` são uma versão modificada do [RF-DETR Medium](https://github.com/roboflow/rf-detr), ajustada com as bases da seção 2. A licença Apache 2.0 do modelo está em [licencas/](licencas/RF-DETR-Apache-2.0.txt).
