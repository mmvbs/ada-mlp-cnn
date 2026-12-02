Relatório - Problema 1: Rede Adaline (Dataset Ionosphere)

1. Preparação dos Dados

Primeiro, converti as classes para valores numéricos bipolares: "g" (good) virou +1 (225 amostras) e "b" (bad) virou -1 (126 amostras). Depois verifiquei se havia valores vazios e não encontrei nenhum. Porém, percebi que a segunda coluna (Attribute2) era constante. Removi essa coluna

Em seguida, separei os dados em 80% para treino (280 amostras) e 20% para teste (71 amostras) mantendo a proporção das classes. Apliquei a padronização Z-score calculando a média e o desvio padrão apenas no treino e depois transformando o teste, para não vazar dados do teste para o treinamento.

Justificativa da normalização para a Regra Delta:
Na rede Adaline, a atualização dos pesos pela Regra Delta depende diretamente dos valores das entradas (da matriz X transposta vezes X). Se os atributos tiverem escalas muito diferentes ou médias longe de zero, a superfície de erro fica muito alongada e desbalanceada. Com isso, se usarmos uma taxa de aprendizagem um pouco maior, os pesos oscilam e divergem; se usarmos uma taxa muito pequena para não divergir, o treinamento fica extremamente lento. Colocando todos os atributos com média 0 e desvio padrão 1 pelo Z-score, o passo do gradiente fica equilibrado em todas as direções e o treino converge de forma estável.


2. Testes com a Taxa de Aprendizagem (eta)

- eta = 0.0001: MSE final de 0.3813. Caiu de forma bem lisa, mas muito devagar para o limite de 200 épocas.
- eta = 0.001: MSE final de 0.3701. Convergiu bem e estabilizou num erro baixo sem oscilar muito.
- eta = 0.01: MSE final de 0.4503. Desceu bem rápido logo nas primeiras épocas e se manteve estável até o final.
- eta = 0.05: MSE final de 4.80e+23.
- eta = 0.1: MSE final de 3.66e+24.
Escolha do melhor eta:
Escolhi o valor eta = 0.01 para treinar o modelo final

3. Resultados no Conjunto de Teste

Métricas obtidas (para a classe good / +1):
- Acurácia global: 88,73% (0.8873)
- Precisão: 88,00% (0.8800)
- Recall: 95,65% (0.9565)
- F1-Score: 91,67% (0.9167)

No total, o modelo acertou 63 das 71 amostras de teste, conseguindo identificar quase todos os retornos bons (recall de 95,65%), mas errando 6 amostras da classe bad.


4. Qual erro é mais crítico na aplicação real?

Em um sistema real monitorando a ionosfera, o erro mais crítico é o Falso Positivo, ou seja, quando o modelo classifica um retorno bad (-1) como se fosse good (+1).

Isso acontece porque:
- Se ocorrer um Falso Negativo (classificar good como bad), o sistema vai achar que houve interferência ou falha no sinal quando na verdade estava tudo normal. Isso gera apenas um alarme falso, fazendo o sistema checar de novo ou trocar a frequência de rádio por precaução.
- Já no Falso Positivo (classificar bad como good), o sinal atravessou a ionosfera sem refletir ou sofreu interferência, mas o sistema indica que o canal está estável. Na prática, o rádio HF continua transmitindo numa frequência que não funciona (perdendo comunicação sem avisar) e os sistemas de GPS e previsão de tempestades geomagnéticas deixam de detectar falhas importantes na ionosfera.