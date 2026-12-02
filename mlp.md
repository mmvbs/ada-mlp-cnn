1. Preparação dos Dados
Primeiro, descartei a última coluna (difficulty_level). Depois, transformei o problema em classificação binária usando a coluna attack_type: tudo que era "normal" virou 0 e qualquer tipo de ataque virou 1.

Em seguida, separei os atributos numéricos dos categóricos (protocol_type, service e flag):
- Nos 38 atributos numéricos, apliquei a padronização Z-score ajustando a média e o desvio padrão apenas nos dados de treino (fit_transform) e depois aplicando no teste (transform) para evitar vazamento de dados.
- Nos 3 atributos categóricos, apliquei o One-Hot Encoding (get_dummies) e alinhei as colunas entre treino e teste preenchendo com zero caso alguma categoria não aparecesse nos dois conjuntos. No final, cada conexão ficou representada por 122 colunas de entrada.


2. Implementação da MLP em PyTorch

Implementei a rede criando uma classe MLP herdando de nn.Module. Na camada de saída deixei apenas 1 neurônio linear sem função de ativação, pois a função de perda BCEWithLogitsLoss já aplica a sigmoide internamente durante o cálculo do erro.

Para o treinamento, usei o otimizador Adam com taxa de aprendizagem de 0.001, encapsulei os tensores em TensorDataset e criei os DataLoaders.


3.

Treinei três topologias diferentes durante 50 épocas, salvando sempre os pesos da época com menor erro de validação:

- Topologia 1: 1 camada oculta com 64 neurônios e ativação ReLU. Atingiu a menor loss de validação de 0.0126 na época 45 (terminando a época 50 em 0.0137).
- Topologia 2: 2 camadas ocultas (128 e 64 neurônios) com ativação ReLU. Atingiu a menor loss de validação de 0.0104 logo na época 15 e depois começou a subir levemente até 0.0114 na época 50.
- Topologia 3: 3 camadas ocultas (128, 64 e 32 neurônios) com ativação Tanh. Foi a melhor arquitetura, atingindo a menor loss de validação de 0.0095 na época 47 (terminando em 0.0099 na época 50).

Necessidade de parada antecipada (Early Stopping):
Observando os gráficos de treino e validação, a parada antecipada se mostrou importante, principalmente na Topologia 2, onde a perda de validação atingiu o mínimo na época 15 e depois passou a subir enquanto a perda de treino continuava caindo (sinal de início de overfitting). Mesmo na Topologia 3, salvar os pesos da época 47 garantiu o melhor ponto antes da leve subida até a época 50.


4. Avaliação Final no Conjunto de Teste (KDDTest+)

Utilizando a Topologia 3 (128, 64, 32 com Tanh) restaurada nos pesos da época 47, fiz a predição nas 22.544 amostras do arquivo KDDTest+.txt aplicando a função sigmoide na saída da rede e usando o limiar de 0,5 para classificar entre normal (0) e ataque (1).

Matriz de Confusão:
- Verdadeiros Negativos (era normal e previu normal): 9039
- Falsos Positivos (era normal e previu ataque): 672
- Falsos Negativos (era ataque e previu normal): 4542
- Verdadeiros Positivos (era ataque e previu ataque): 8291

Métricas obtidas no teste:
- Acurácia: 76,87% (0.7687)
- Precisão: 92,50% (0.9250)
- Recall: 64,61% (0.6461)
- F1-Score: 76,08% (0.7608)

Nota-se que o modelo teve precisão bem alta (92,50%), errando pouco quando aponta um ataque, mas teve um recall mais baixo (64,61%), deixando passar 4.542 ataques como conexões normais (o que é comum no KDDTest+ porque ele contém tipos de ataques novos que não aparecem no treino).

Qual erro é mais crítico em produção e como ajustar o limiar?
Em um sistema real de detecção de intrusão (IDS) rodando em produção, o Falso Negativo (classificar um ataque como tráfego normal) é muito mais crítico do que o Falso Positivo.
Isso porque um Falso Positivo gera apenas um alerta falso para a equipe de segurança investigar ou bloqueia temporariamente uma conexão legítima, enquanto um Falso Negativo significa que um invasor ou ataque DoS conseguiu passar despercebido pela defesa, podendo derrubar o serviço ou comprometer dados sensíveis da rede.
Como o Falso Negativo é mais grave, na prática devemos diminuir o limiar de decisão (por exemplo, baixar de 0,5 para 0,3 ou 0,2). Reduzindo esse limiar, a rede passa a classificar conexões suspeitas como ataque com mais facilidade, o que aumenta o Recall (capturando muito mais ataques reais), mesmo que isso aumente um pouco os Falsos Positivos e reduza a precisão.