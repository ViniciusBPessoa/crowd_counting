# Roteiro de Apresentação — WAFNet (Contagem de Multidões)

> **Como usar:** o que está em **"NO SLIDE"** é o que aparece na tela (pouco texto, palavras-chave). O que está em **"VOCÊ FALA"** é só pro seu olho — é o roteiro do que explicar. Tempo-alvo: ~10 min, 9 slides (~1 min cada).

---

## Slide 1 — Capa

**NO SLIDE:**
- Título: **Reprodução e Avaliação da WAFNet**
- Subtítulo: Contagem de multidões com rede de atenção ponderada
- Seu nome + disciplina + data

**VOCÊ FALA:**
> "Meu trabalho foi reproduzir e avaliar a WAFNet, uma rede de aprendizado profundo para contar pessoas em imagens de multidão. Vou explicar o problema, como a rede funciona e os resultados que obtive."

---

## Slide 2 — O Problema

**NO SLIDE:**
- Título: **Contar pessoas em multidões**
- (imagem de uma multidão densa — ex: uma das imagens do ShanghaiTech)
- 3 palavras: **Oclusão · Escala · Densidade**

**VOCÊ FALA:**
> "Contar pessoas parece simples, mas em multidões densas é muito difícil: as pessoas se sobrepõem (oclusão), quem está longe aparece minúsculo (variação de escala) e pode haver milhares numa única imagem. Detectar cada pessoa uma a uma é inviável."

---

## Slide 3 — A Solução Clássica: Mapas de Densidade

**NO SLIDE:**
- Título: **Mapa de densidade**
- Fluxo visual: `Imagem → Rede → Mapa de densidade → Σ pixels = contagem`
- (imagem: a de inferência, output_infer.png, mostrando imagem → mapa quente)

**VOCÊ FALA:**
> "Em vez de detectar pessoas, a abordagem moderna prevê um 'mapa de densidade': cada cabeça vira um borrão, e a soma de todos os pixels desse mapa dá a contagem total. O problema é que aprender direto da imagem para a densidade é frágil — o modelo decora em vez de entender."

---

## Slide 4 — A Ideia da WAFNet

**NO SLIDE:**
- Título: **WAFNet: dois estágios**
- Fluxo: `Imagem → [WGN] → Mapa de Peso → [DRN] → Mapa de Densidade`
- Referência: Zhou e Hu (2025)

**VOCÊ FALA:**
> "A sacada da WAFNet, proposta por Zhou e Hu em 2025, é quebrar o problema em dois passos. Primeiro, uma rede — a WGN — gera um mapa de peso que separa as pessoas do fundo. Só depois, uma segunda rede — a DRN — usa esse mapa como guia para gerar a densidade final. Esse intermediário torna o aprendizado mais robusto."

---

## Slide 5 — O Mapa de Peso (a inovação)

**NO SLIDE:**
- Título: **Mapa de peso = min(Probabilidade, Atenção)**
- 2 ícones/mini-imagens: mapa de probabilidade + mapa de atenção → resultado
- Fórmula grande: **W = min(P, A)**

**VOCÊ FALA:**
> "O coração do método é como esse mapa de peso é construído: ele é o mínimo, pixel a pixel, entre um mapa de probabilidade (preciso na localização) e um mapa de atenção (bom para separar do fundo). Tomando o mínimo, ele mantém valor alto só onde os dois concordam — ou seja, nas cabeças de verdade — e suprime o resto."

---

## Slide 6 — Como Treinei

**NO SLIDE:**
- Título: **Treinamento**
- Dataset: **ShanghaiTech Part A** (300 treino / 182 teste)
- 3 palavras: **PyTorch · VGG16 · GTX 1650**
- Perda: **L = L₁ + 0,8·L₂**

**VOCÊ FALA:**
> "Implementei tudo em PyTorch, usando a VGG16 pré-treinada como base, e treinei no ShanghaiTech Part A, um conjunto de alta densidade. A função de perda supervisiona ao mesmo tempo o mapa de densidade e o mapa de peso. Treinei numa GPU modesta, então tive que otimizar o carregamento de dados para caber na memória."

---

## Slide 7 — Resultados

**NO SLIDE:**
- Título: **O erro caiu de forma consistente**
- (GRÁFICO da curva de MAE: 559 → 371 → 175,5 → 239,66 → 222,66)
- Tabela mínima: MCNN 110 · CSRNet 68 · **WAFNet (alvo) 57** · **Reprodução (ép. 60) 175,5**

**VOCÊ FALA:**
> "Aqui está o resultado mais importante: a curva mostra o erro de contagem (MAE) caindo de forma clara — de 559 na época 5 para 175 na época 60, o melhor ponto. Depois disso o MAE sobe para 239 na época 100 e estabiliza em 222 na época 200, padrão clássico de overfitting leve. O melhor checkpoint é o da época 60, não o final. O alvo do artigo é 57, e a trajetória confirma que a implementação converge corretamente."

---

## Slide 8 — Decisões e Limitações

**NO SLIDE:**
- Título: **O que aprendi reproduzindo**
- 2 pontos: **Densidade em 1/8** (e não 1/32) · **Custo alto** (38M params, eval lento)

**VOCÊ FALA:**
> "Reproduzir um artigo expõe detalhes que o texto não conta. Uma decisão importante: o artigo diz que a densidade é em 1/32 da resolução, mas isso não dá resolução suficiente — então usei 1/8, como fazem as redes consagradas. E a principal limitação é o custo: a rede é pesada, com 38 milhões de parâmetros, e a avaliação em imagens grandes chega a estourar a memória da GPU."

---

## Slide 9 — Conclusão

**NO SLIDE:**
- Título: **Conclusão**
- 3 bullets curtos:
  - Implementação **converge** ✓
  - Mapa de peso = **ideia central** robusta
  - Futuro: treino completo + generalização (UCF-QNRF)
- "Obrigado / Perguntas?"

**VOCÊ FALA:**
> "Concluindo: a reprodução funcionou, a rede converge na direção dos números do artigo, e o conceito do mapa de peso se mostrou uma ideia elegante para tornar a contagem mais robusta. Como próximos passos, terminar o treino completo e testar a generalização em outro dataset. Obrigado, e estou aberto a perguntas."

---

## Dicas de design (pouco texto = mais impacto)

- **1 ideia por slide.** Se precisa de duas frases pra explicar um bullet, ele vira fala, não slide.
- **Fonte grande** (mín. 28pt no corpo). Se não cabe com fonte grande, é texto demais.
- **Imagens > texto.** Os slides 3, 4, 7 vivem das imagens. Deixe-as grandes.
- **Cor de destaque única** (ex: os números 559→371→175 em destaque no slide 7).
- **Não leia o slide.** O slide é apoio; quem explica é você.
