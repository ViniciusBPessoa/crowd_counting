# WAFNet — Contagem de Multidões

Reprodução da WAFNet, uma rede de aprendizado profundo para estimar o número de pessoas em imagens de multidão. O método foi proposto por Zhou e Hu (2025) e publicado na revista Image and Vision Computing.

A ideia central é dividir o problema em dois estágios: primeiro a rede aprende a separar as pessoas do fundo (mapa de peso), e só depois estima a densidade de pessoas em cada região. Isso torna o aprendizado mais estável do que mapear direto da imagem para a contagem.

## Como funciona

Cada cabeça anotada no dataset vira um borrão gaussiano no ground-truth. A rede aprende a prever esse mapa, e a contagem final é só a soma de todos os pixels — sem pós-processamento.

O modelo tem dois sub-módulos encadeados:
- **WGN** — gera o mapa de peso separando pessoas do fundo
- **DRN** — recebe esse mapa e regride o mapa de densidade final

## Dataset

Treinado no **ShanghaiTech Part A** (300 imagens de treino / 182 de teste), um benchmark de alta densidade com cerca de 240 mil cabeças anotadas.

## Resultados

| Método | MAE |
|---|---|
| WAFNet (artigo) | 57,2 |
| Esta reprodução (época 60) | 175,5 |

O melhor resultado foi na época 60. Depois disso o erro voltou a subir, padrão típico de overfitting leve.

## Instalação

O projeto usa o [uv](https://docs.astral.sh/uv/) e Python 3.13:

```bash
uv sync
```

O dataset (`data/`) e os checkpoints (`*.pth`) não são versionados. Baixe o ShanghaiTech e coloque em `data/ShanghaiTech`, mantendo a estrutura original (`part_A_final/train_data` e `part_A_final/test_data`).

## Uso

```bash
# Gerar ground-truth (rode uma vez antes de treinar)
uv run python scripts/generate_gt.py --dataset shanghaitech --part A

# Treinar
uv run python main.py train --part A --epochs 200

# Avaliar
uv run python main.py eval --part A --checkpoint checkpoints/partA_best.pth

# Inferência em imagem avulsa
uv run python main.py infer --image foto.jpg --checkpoint checkpoints/partA_best.pth
```

Também há os comandos `train-qnrf` e `eval-qnrf` para a base UCF-QNRF (`data/UCF-QNRF_ECCV18`). Os resultados detalhados de cada etapa do treino estão em `resultados_treino.txt`.

## Estrutura

```
crowd-counting/
├── main.py                 # CLI: train, eval, infer, train-qnrf, eval-qnrf
├── src/
│   ├── models/             # WAFNet, WGN, DRN e módulos auxiliares
│   ├── losses.py           # funções de perda
│   ├── train.py            # laço de treino
│   └── evaluate.py         # cálculo de MAE e MSE
├── scripts/
│   ├── generate_gt.py      # gera os mapas de densidade ground-truth
│   └── infer.py            # inferência em uma imagem
└── resultados_treino.txt   # histórico dos resultados
```

## Referência

Zhou, L., Hu, Z. (2025). Enhanced crowd counting with weighted attention network and multi-scale feature integration. *Image and Vision Computing*, 163, 105750.
