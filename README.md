# Detecção de EPI (piloto)

Aponta, em fotos e vídeos curtos, quem está sem capacete ou sem colete refletivo e gera um relatório.
App no ar: https://deteccao-epi.streamlit.app

Usa um RF-DETR Medium ajustado com dados públicos. O app roda em CPU, sem PyTorch.

## Resultados

| Fotos reais nunca usadas no treino | Precisão | Recall | IC 95% do recall | Casos |
|---|---|---|---|---|
| Sem capacete, outra base | 97% | 84% | 80% a 87% | 923 |
| Sem capacete, teste | 79% | 79% | 50% a 95% | 19 |
| Sem colete, teste | 69% | 80% | 72% a 88% | 128 |
| Foto com alguma falta, teste | 78% | 86% | 78% a 93% | 83 |

mAP50 no teste: 0,890. mAP50-95: 0,518. Cerca de 0,2 s por imagem na CPU do notebook de treino.

mAP50 no teste por tipo de treino: só sintéticas 0,762, só reais 0,883, as duas 0,890. O app usa o treino com as duas, vencedor na validação. A vantagem sobre "só reais" é pequena, de uma única rodada de cada, e pode ser acaso.

Detalhes em `relatorios/`.

## Rodar o app

Com Python 3.12:

```
pip install -r requirements.txt
streamlit run app.py
```

## Refazer o treino

Precisa de GPU NVIDIA com cerca de 12 GB livres e das dependências de `requirements-treino.txt`.

| Etapa | Comando | O que faz |
|---|---|---|
| 1 | `python 01_obter_dados.py` | Baixa as três bases e confere o SHA-256 |
| 2 | `python 02_preparar_dados.py` | Valida as anotações, agrupa fotos quase iguais e separa treino, validação e teste |
| 3 | `python 03_treinar.py --treino todos` | Treina com fotos reais, com sintéticas e com as duas |
| 4 | `python 04_exportar.py` | Exporta para ONNX e compara com o PyTorch |
| 5 | `python 05_avaliar.py` | Escolhe o modelo, calibra os limiares, mede no teste e grava `modelos/` |
| Testes | `python -m pytest tests` | Regras de conformidade e métricas |

Se o treino for interrompido: `python 03_treinar.py --treino misto --retomar`.

## Como a validação funciona

1. **Validação (179 fotos reais):** escolhe o treino vencedor e o limiar de cada classe.
2. **Teste (175 fotos reais):** só mede. Nenhuma decisão usa estas fotos. Fotos quase iguais ficam sempre no mesmo conjunto.
3. **Teste externo (266 fotos reais de outra base):** mede capacete e falta de capacete em imagens de outra origem.

Os limiares de capacete usam também outras 266 fotos da base externa. Isso foi decidido depois da primeira avaliação: com só
19 cabeças descobertas na validação, o limiar saiu alto demais e o modelo achava 48% das faltas de capacete na base externa.
As fotos que calibram e as que medem são diferentes, mas vêm da mesma base.

Os intervalos de 95% vêm de bootstrap por foto. As medidas usam o mesmo arquivo ONNX e o mesmo código do app.

## Regra de conformidade

Cada item detectado é ligado a uma pessoa pela posição no corpo. Só há "não conforme" quando o modelo **vê** a cabeça
ou o tronco sem o EPI. Se a região está encoberta, a situação é "verificar". Em vídeo, a falta precisa aparecer em pelo
menos dois quadros e na maioria das vezes em que a pessoa foi avaliada.

## Dados e licenças

| Base | Uso | Licença declarada |
|---|---|---|
| [RF100 construction-safety-gsnvb](https://universe.roboflow.com/roboflow-100/construction-safety-gsnvb) | Fotos reais: treino, validação e teste | CC BY 4.0 |
| [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe), Ultralytics, nov/2026 | Só treino. A página informa imagens coletadas e geradas | CC BY 4.0 |
| [Hard Hat Workers](https://huggingface.co/datasets/hf-vision/hardhat), parte de teste | Calibração dos limiares de capacete e avaliação externa | A cópia usada não informa; [outra cópia](https://huggingface.co/datasets/Voxel51/hard-hat-detection) indica CC0 |
| `exemplos/` | Demonstração no app | Domínio público e CC0, créditos em `creditos.json` |

O [RF-DETR Medium](https://github.com/roboflow/rf-detr) é Apache 2.0. Os pesos em `modelos/` são uma versão modificada dele,
ajustada com as bases acima. A cópia da licença está em `licencas/`.

**Atenção à origem das fotos:** várias imagens da base RF100 têm marca d'água de bancos de imagem, apesar da licença CC BY 4.0
declarada por quem a publicou. Este repositório não inclui nenhuma foto das bases. Reveja a origem delas antes de um uso comercial.

## Limites

- Cobre capacete e colete. Luvas, óculos e botas só existem na base sintética e não teriam prova em foto real.
- O teste tem só 19 casos de falta de capacete. Para essa classe, o teste externo é a medida mais confiável.
- Algumas anotações da base real estão erradas, como coletes marcados como ausentes. Isso afeta as métricas de colete.
- Nenhuma foto é de câmera fixa do local de uso. Meça e ajuste com imagens de lá antes de qualquer uso real.
- Imagens de trabalhadores são dados pessoais (LGPD). O app não grava os envios, mas quem o usa precisa definir base legal e acesso.
