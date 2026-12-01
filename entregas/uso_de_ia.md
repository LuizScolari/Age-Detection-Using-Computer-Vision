# Uso de IA generativa no trabalho

**Ferramenta:** Claude (Anthropic), modelo Claude Opus, usado como assistente de programação no Claude Code.
**Período:** planejamento inicial e, depois, uma sessão de implementação entre 09/09/2026 e 01/12/2026.

Abaixo estão o prompt de planejamento, na íntegra, e os principais prompts da fase de implementação, em ordem cronológica. Os prompts da implementação foram revisados na forma, sem mudar o que foi pedido. Pedidos operacionais (acompanhar downloads, fazer commit e push, abrir pastas) foram omitidos. A seção 3 separa o que o grupo definiu do que a IA propôs.

---

## 1. Prompt de planejamento

> Você é um especialista em Visão Computacional e Aprendizado de Máquina, com experiência acadêmica e prática em análise facial. Vou desenvolver um trabalho de visao computacional da graduação cujo tema é ESTIMATIVA DE IDADE A PARTIR DE FOTOS DE ROSTO, o objetivo é determinar se a pessoa tem >= 18 anos ou <18 anos. Preciso da sua ajuda para planejar, implementar e documentar o trabalho.
>
> ## Objetivo
> Construir e comparar duas soluções para estimar a idade de uma pessoa a partir de uma imagem do rosto:
> 1. Uma solução baseada em VISÃO COMPUTACIONAL CLÁSSICA (extração manual de características + classificador/regressor tradicional).
> 2. Uma solução baseada em REDES NEURAIS (deep learning).
> As duas devem ser avaliadas no mesmo conjunto de dados e com a mesma divisão treino/validação/teste, para que a comparação seja justa.
>
> ## Restrições e ambiente
> - Linguagem: Python
> - Bibliotecas permitidas: OpenCV, scikit-image, scikit-learn, NumPy, Matplotlib, qualquer que achar necessária e facilitar
> - Hardware disponível: pc normal com 8 GB de ram 256 de ssd
> - Prazo: razoável, nao queremos muito trabalho
>
> ## O que preciso que você faça
>
> ### 1. Definição do problema
> - Discuta se o problema deve ser tratado como regressão (idade exata), classificação por faixas etárias (ex.: 0–12, 13–19, 20–29, 30–39, 40–49, 50–59, 60+) ou ambos. Recomende uma abordagem e justifique. Mas, o objetivo final é determinar a partir do rosto da pessoa, uma foto próxima, como uma foto 3x4 (por exemplo), determinar se a pessoa é maior ou igual a 18 anos ou menor que 18 anos
>
> ### 2. Dataset
> - Sugira datasets públicos adequados (ex.: UTKFace, FG-NET, Adience, APPA-REAL), comparando tamanho, faixa de idades, rótulos disponíveis e licença de uso.
> - Indique como fazer a divisão treino/validação/teste e como lidar com o desbalanceamento entre faixas etárias.
> - A partir de uma busca, decidimos utilizar o IMDB e LAGENDA do paper MiVOLO
>
> ### 3. Pré-processamento (comum às duas soluções)
> - Detecção de rosto, recorte, alinhamento pelos olhos/landmarks, redimensionamento, conversão de cor e normalização.
> - Explique cada etapa e mostre o código.
>
> ### 4. Solução A — Visão clássica
> - Extração de características, testando e comparando pelo menos duas destas:
>   - LBP (Local Binary Patterns) em grade de regiões, para textura e rugas;
>   - HOG (Histogram of Oriented Gradients);
>   - Filtros de Gabor;
>   - Características geométricas a partir de landmarks faciais (razões entre distâncias).
> - Redução de dimensionalidade (ex.: PCA) quando necessário.
> - Modelos: SVM/SVR, Random Forest e/ou k-NN, com busca de hiperparâmetros (GridSearchCV ou similar).
> - Explique a intuição de por que cada característica se relaciona com o envelhecimento.
>
> ### 5. Solução B — Redes neurais
> - Uma CNN simples treinada do zero, como baseline.
> - Transfer learning com uma arquitetura pré-treinada (ex.: ResNet50, EfficientNet, MobileNetV2 ou VGG-Face), explicando a estratégia de fine-tuning (quais camadas congelar/descongelar).
> - Discuta a abordagem DEX (classificação em 101 classes de idade + valor esperado da distribuição) em comparação com a regressão direta.
> - Data augmentation adequado para rostos, função de perda, otimizador, learning rate scheduler, early stopping.
> - Curvas de treinamento (loss e métrica por época).
>
> ### 6. Avaliação e comparação
> - Métricas: MAE (erro absoluto médio), RMSE, Cumulative Score CS(5) e, para faixas etárias, acurácia, F1-score e matriz de confusão.
> - Tabela comparativa entre as soluções: desempenho, tempo de treino, tempo de inferência por imagem, tamanho do modelo.
> - Análise de erros: em quais faixas etárias cada modelo erra mais, com exemplos visuais de acertos e erros.
> - Análise de viés: desempenho por gênero e etnia (se o dataset tiver esses rótulos).
>
> ### 7. Discussão
> - Vantagens e limitações de cada abordagem (dados necessários, interpretabilidade, custo computacional, robustez a iluminação, pose e oclusão).
> - Considerações éticas: privacidade, consentimento, uso de dados biométricos (LGPD) e riscos de vieses demográficos.
>
> ## Formato da resposta
> 1. Comece com um plano de trabalho resumido, dividido em etapas e com estimativa de tempo. Faça um README para a implementação, organizando nele os passos a serem feitos e implementados, discussao sobre a abordagem clássica e por redes neurais, o motivo de uma ser pior ou melhor (explicar). Esse README deve ser para a organizacao da implementacao, deve ser bem estruturado e organizado. O objetivo é ter um plano bem estruturado do que será feito e implementado. O porque de uma abordagem e o porque de nao escolher outra abordagem.

---

## 2. Prompts da fase de implementação

1. Rode o pipeline inteiro, de ponta a ponta, com a abordagem que definimos no planejamento. O problema é a decisão maior (≥ 18) ou menor (< 18) de idade a partir de uma foto de rosto próxima, tipo 3x4. Os dados são o IMDB-clean e o LAGENDA, os datasets do artigo do MiVOLO, com uma única divisão treino/validação/teste para as duas soluções, para a comparação ser justa, e tratamento do desbalanceamento entre as faixas de idade. O pré-processamento é comum às duas: detecção do rosto, alinhamento pelos landmarks dos olhos, recorte, redimensionamento, conversão de cor e normalização. Na Solução A, a clássica, extraia LBP em grade, HOG e Gabor, reduza com PCA e treine SVM/SVR, Random Forest e k-NN, com busca de hiperparâmetros. Na Solução B, treine uma CNN do zero como baseline e faça transfer learning com fine-tuning em fases, comparando a regressão direta com o DEX (101 classes de idade e valor esperado da distribuição), com data augmentation para rostos e early stopping. Avalie com MAE, RMSE, CS(5), acurácia e F1, com análise de erros por faixa e de viés por gênero. Antes de rodar, confira se a implementação do repositório segue esse plano. Use o dataset completo, e o treino da rede tem que rodar na minha GPU NVIDIA, com CUDA.

2. Pesquise trabalhos parecidos e levante melhorias para aproximar o trabalho do estado da arte, dentro do escopo da disciplina de Visão Computacional, e implemente as cinco principais. A rede tem que rodar direto no navegador do usuário, com WebGPU, sem mandar a foto nem dado nenhum dele para a nuvem.

3. Procure no Hugging Face um modelo base pequeno, que dê para treinar na minha GPU e rodar no navegador. O modelo tem que ser de propósito geral, nada de modelo pronto de estimativa de idade: a especialização em idade tem que vir do nosso fine-tuning. A abordagem continua a mesma (entradas, cabeças, perdas, fases do fine-tuning e avaliação); muda só o modelo base.

4. Troque a MobileNet pelo DINOv2, retreine e atualize o relatório. Tire o que ficou sem sentido com a troca, como a tabela de custos em CPU e os números do modo rápido antigo, e registre a mudança como desvio do plano original.

5. Suba a demo em localhost, com a opção de usar a abordagem clássica, a rede neural ou comparar as duas. Tudo tem que rodar local. Quero o front minimalista e moderno, com modo claro e escuro, e sem cara de site genérico feito por IA.

6. Com a câmera aberta, a estimativa não pode ficar mudando a cada quadro. Faça, tanto na rede neural quanto na clássica, uma estimativa final de idade que estabilize.

7. Ajuste os pesos do DINOv2 já fine-tunado, sem retreinar nada, para o modelo ficar menor e melhor na tarefa. As escolhas têm que ser feitas só na validação, para não quebrar o protocolo de avaliação, e o teste roda uma vez só no fim.

8. Documente esses ajustes como feitos pelo Claude Opus, separados das tabelas oficiais, e coloque na demo, na opção da rede neural, a versão original e a versão ajustada, para o usuário escolher.
