1. Preparação dos Dados

Com esses valores, normalizei todos os conjuntos usando Z-score e criei DataLoaders com mini-batches de tamanho 64, embaralhando apenas o conjunto de treino.


2. Topologia da CNN

A rede convolucional foi implementada no PyTorch recebendo tensores 3x64x64 e passando por três blocos convolucionais (filtros 3x3, passo 1, padding 1 para manter o tamanho espacial e ativação ReLU), cada um seguido de Max Pooling 2x2 com passo 2:
- Camada Conv 1: 32 filtros (saída 32x32x32 após o pooling)
- Camada Conv 2: 64 filtros (saída 64x16x16 após o pooling)
- Camada Conv 3: 128 filtros (saída 128x8x8 após o pooling)

Depois do terceiro pooling, os mapas foram achatados em um vetor, ligado a uma camada totalmente conectada de 128 neurônios com ReLU e à camada de saída com 10 neurônios sem função de ativação, utilizando o otimizador Adam (taxa 0.001) e a função de perda CrossEntropyLoss.


3. Treinamento, Overfitting e Parada Antecipada (Sem Data Augmentation)

Treinei a rede por 30 épocas acompanhando a loss e a acurácia no treino e na validação.

Analisando a evolução das métricas, ficou claro um forte indício de sobreajuste (overfitting) a partir da época 10: a loss de treino continuou caindo até chegar em 0.0143 na época 30 (com acurácia de treino batendo 99,52%), enquanto a loss de validação atingiu o seu mínimo na época 9 (0.3162, com 89,68% de acurácia) e depois começou a subir de forma instável até chegar em 0.6548 na última época.

Por causa disso, a parada antecipada (salvando os pesos da época com menor loss de validação) foi essencial: ela segurou o modelo exatamente na época 9, antes de a rede começar a decorar o conjunto de treino e piorar sua capacidade de generalização.


4. Avaliação no Conjunto de Teste (Sem Data Augmentation)

Carregando os pesos da época 9, avaliei o modelo nas 4.050 imagens do conjunto de teste:
- Acurácia Global: 90,25% (0.9025)
- Precisão Macro: 90,09% (0.9009)
- Recall Macro: 90,03% (0.9003)
- F1-Score Macro: 89,96% (0.8996)

Desempenho por classe (Precisão / Recall / F1-Score):
- AnnualCrop: 0.8869 / 0.8889 / 0.8879
- Forest: 0.9522 / 0.9733 / 0.9626
- HerbaceousVegetation: 0.8627 / 0.8800 / 0.8713
- Highway: 0.8994 / 0.7627 / 0.8254
- Industrial: 0.9179 / 0.9547 / 0.9359
- Pasture: 0.8867 / 0.9133 / 0.8998
- PermanentCrop: 0.8198 / 0.8373 / 0.8285
- Residential: 0.9885 / 0.9511 / 0.9694
- River: 0.8086 / 0.9013 / 0.8525
- SeaLake: 0.9860 / 0.9400 / 0.9625

Os 3 pares de classes mais confundidos entre si na matriz de confusão foram:
1. HerbaceousVegetation e PermanentCrop (49 erros totais: 22 de HerbaceousVegetation classificados como PermanentCrop e 27 no sentido inverso). Isso acontece porque ambas apresentam cobertura vegetal em tons parecidos de verde e marrom, com texturas irregulares vistas de cima.
2. Highway e River (48 erros totais: 38 de Highway classificados como River e 10 de River como Highway). Como as imagens têm resolução de 10 metros por pixel (64x64), tanto rodovias quanto rios aparecem como faixas finas e alongadas atravessando a cena, confundindo a rede quando a cor do asfalto e da água escura se parecem.
3. Highway e PermanentCrop (29 erros totais: 23 de Highway como PermanentCrop e 6 no sentido inverso). Ocorre principalmente quando estradas estreitas cortam áreas agrícolas e o padrão geométrico dos talhões acaba dominando a imagem.


5. Resultados com Data Augmentation e Comparação

Treinei novamente a mesma rede aplicando espelhamento horizontal aleatório, espelhamento vertical aleatório e rotação aleatória (até 90 graus) apenas nas imagens de treino.

Métricas no teste com Data Augmentation:
- Acurácia Global: 93,36% (0.9336)
- Precisão Macro: 93,20% (0.9320)
- Recall Macro: 93,44% (0.9344)
- F1-Score Macro: 93,23% (0.9323)

Desempenho por classe com Data Augmentation (Precisão / Recall / F1-Score):
- AnnualCrop: 0.9022 / 0.9222 / 0.9121
- Forest: 0.9835 / 0.9289 / 0.9554
- HerbaceousVegetation: 0.9341 / 0.8822 / 0.9074
- Highway: 0.9392 / 0.9067 / 0.9227
- Industrial: 0.9478 / 0.9680 / 0.9578
- Pasture: 0.8588 / 0.9933 / 0.9212
- PermanentCrop: 0.8582 / 0.9040 / 0.8805
- Residential: 0.9735 / 0.9800 / 0.9767
- River: 0.9511 / 0.8827 / 0.9156
- SeaLake: 0.9712 / 0.9756 / 0.9734

Comparação entre os modelos (sem vs. com Data Augmentation):
- Distância entre treino e validação: Sem augmentation, a distância abriu rapidamente após a época 9 (treino chegou a 99,5% e validação estagnou perto de 89%). Com augmentation, as duas curvas caminharam muito próximas durante todas as 30 épocas (treino terminou em 95,01% e validação em 93,60%), reduzindo bastante o overfitting.
- Época selecionada pela parada antecipada: Passou da época 9 (val loss 0.3162) para a época 28 (val loss 0.1936), mostrando que a rede conseguiu continuar aprendendo padrões úteis por quase todo o treinamento sem decorar os dados.
- Acurácia e F1-Score Macro no teste: A acurácia subiu de 90,25% para 93,36% (ganho de +3,11 pontos percentuais) e o F1-Score Macro subiu de 89,96% para 93,23%.
- Pares mais confundidos: A confusão entre Highway e River caiu drasticamente (saiu do top 3 de erros, com o F1 de Highway subindo de 0.8254 para 0.9227 e o de River de 0.8525 para 0.9156), pois as rotações ajudaram a rede a reconhecer melhor estradas e rios em diferentes orientações. A confusão entre HerbaceousVegetation e PermanentCrop também diminuiu (caiu de 49 para 37 erros totais).

Por que essas transformações servem para imagens de satélite e não devem ser usadas na validação/teste?
Imagens de satélite são capturadas de cima para baixo (visão de topo) e não possuem uma orientação única "para cima" ou "para baixo" como fotos comuns do dia a dia: um rio, uma floresta ou uma plantação continua sendo exatamente a mesma classe se a imagem for girada ou espelhada. Já nos conjuntos de validação e teste não se deve aplicar data augmentation porque eles precisam representar os dados reais de forma fixa e determinística, garantindo uma avaliação justa e reproduzível do desempenho do modelo.