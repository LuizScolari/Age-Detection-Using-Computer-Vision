# Estimativa de idade facial: maior (≥ 18) ou menor (< 18) de idade

*An age classification system that estimates, from a face photo, whether a person is 18 or older. Documentation in Portuguese.*

Trabalho da disciplina de Reconhecimento de Padrões (UFSC). Dada uma foto de rosto, como uma foto 3×4, o sistema decide se a pessoa tem **18 anos ou mais**. Comparamos duas abordagens com os mesmos dados, a mesma divisão treino/validação/teste e o mesmo pré-processamento:

- **Solução A, visão computacional clássica:** características calculadas por fórmulas fixas (LBP, HOG e filtros de Gabor), seguidas de um classificador tradicional (SVM, Random Forest ou k-NN).
- **Solução B, redes neurais:** uma CNN treinada do zero e o DINOv2 (rede pré-treinada em 142 milhões de imagens) ajustado para estimar idade.

O relatório completo, os slides e o pôster estão em [`entregas/`](entregas/).

## Checkpoints da rede neural

Repositório: <https://github.com/LuizScolari/Age-Detection-Using-Computer-Vision>. Os modelos treinados estão nas pastas abaixo; cada arquivo tem menos de 100 MB e pode ser baixado pelo botão de download do GitHub.

**[`models/`](https://github.com/LuizScolari/Age-Detection-Using-Computer-Vision/tree/main/models)**: checkpoints do PyTorch e da Solução A.

| Arquivo | O que é |
|---|---|
| `B2-dex.pt` | **rede principal**: DINOv2 ViT-S/14 com cabeça DEX, semente 42 (resultados oficiais) |
| `B2-reg.pt` | DINOv2 ViT-S/14 com cabeça de regressão |
| `B2-dex-aj.pt` | B2-dex com os pesos ajustados sem retreino (versão "ajustada" da demo) |
| `B1.pt` | CNN treinada do zero (baseline) |
| `A1`–`A6` `-bin` / `-reg` `.joblib` | Solução A: scaler + PCA + classificador (`-bin`) ou regressor de idade (`-reg`) |
| `face_detection_yunet_2026may.onnx` | detector de rostos YuNet (OpenCV Zoo) |

**[`demo/models/`](https://github.com/LuizScolari/Age-Detection-Using-Computer-Vision/tree/main/demo/models)**: as redes exportadas em ONNX para o navegador, com pré-processamento e softmax dentro do grafo. `age-original.onnx` é a B2-dex, `age-ajustado.onnx` é a B2-dex-aj em 8 bits, e `config.json` guarda os limiares de cada uma.

O `.zip` do código enviado no Moodle não traz os checkpoints `.pt` e `.joblib` nem o `age-original.onnx`, por causa do limite de tamanho. Para rodar tudo, baixe-os dos links acima para as mesmas pastas, ou clone o repositório.

## O problema

Verificar a maioridade pelo rosto é difícil justamente perto dos 18 anos: entre 16 e 20 anos o rosto muda pouco, e os rótulos de idade têm ruído. Por isso, todos os modelos estimam a **idade** (ou a probabilidade de ser maior) e a decisão vem de um **limiar calibrado só na validação**. Além da decisão simples, há uma **decisão em três saídas**: o modelo responde "maior" ou "menor" só quando está seguro e, no meio, responde "inconclusivo", caso em que um uso real pediria um documento.

## Dados

- **IMDB-clean** (atores, idade real) e **LAGENDA** (pessoas comuns, idade aparente), as bases usadas pelo MiVOLO.
- Amostra de **24.751 rostos** (24,8% de menores), com mais exemplos entre 13 e 25 anos.
- Divisão por identidade (a mesma pessoa nunca aparece em dois conjuntos): 17.675 de treino, 3.528 de validação e 3.548 de teste.
- Pré-processamento comum: o detector YuNet encontra o rosto e 5 pontos, e uma transformação de similaridade alinha o rosto em 128×128 px.

As imagens não estão no repositório (licença dos datasets e LGPD). Links: [IMDB-clean](https://github.com/yiminglin-ai/imdb-clean), [IMDB-WIKI](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/), [LAGENDA](https://wildchlamydia.github.io/lagenda/) (imagens dos espelhos [uaebn/lagenda](https://huggingface.co/datasets/uaebn/lagenda) e [uaebn/lagenda_split](https://huggingface.co/datasets/uaebn/lagenda_split)).

## Soluções

| ID | Solução | O que faz |
|---|---|---|
| A1–A6 | Clássica | Seis combinações de características (LBP, HOG, LBP + HOG, + Gabor) e classificadores (SVM, Random Forest, k-NN), reduzidas por PCA. A melhor foi a **A6**: LBP + HOG + Gabor com SVM |
| B1 | Rede neural | CNN pequena treinada do zero só com os nossos rostos |
| B2-reg | Rede neural | DINOv2 ViT-S/14 ajustado para prever a idade diretamente |
| B2-dex | Rede neural | DINOv2 com a cabeça DEX: uma probabilidade para cada idade de 0 a 100; a soma das idades ≥ 18 dá a chance de ser maior |

## Resultados

No teste (3.548 rostos, avaliado uma única vez):

| Modelo | Erro médio da idade (MAE) | AUC | Acurácia balanceada | Adultos barrados* |
|---|---|---|---|---|
| A6 (clássica) | 10,2 anos | 0,860 | 77,1% | 54,0% |
| B1 (CNN do zero) | 6,2 anos | 0,914 | 82,9% | 39,7% |
| B2-reg (DINOv2) | 5,1 anos | 0,940 | 85,7% | 32,7% |
| B2-dex (DINOv2 + DEX) | 5,1 anos | 0,941 | 84,8% | 31,3% |

\* Ajustando o modelo para aceitar no máximo 5% dos menores.

- **A visão clássica não atingiu o critério** fixado antes do treino (acurácia balanceada ≥ 80% e no máximo 30% de adultos barrados). LBP e HOG medem rugas e textura, que quase não mudam entre 16 e 20 anos.
- **As redes erram a idade pela metade**, e a diferença é estatisticamente significativa (teste de McNemar, p = 8,6·10⁻³²).
- Na **decisão em três saídas**, a B2-dex decide sozinha 73% dos rostos, com cerca de 5% de erro em cada sentido; a A6 decide 52%.

## Como rodar (sem treinar e sem baixar dados)

O repositório já traz os modelos treinados (`models/`), as redes exportadas para o navegador (`demo/models/`) e as bibliotecas da demo (`demo/vendor/`).

**Requisitos:** Python 3.14, ~1,5 GB livres e um navegador recente (Chrome, Edge ou Firefox). GPU não é necessária. Os modelos clássicos (`.joblib`) exigem o scikit-learn 1.9.1 do `requirements.txt`.

```bash
git clone https://github.com/LuizScolari/Age-Detection-Using-Computer-Vision.git
cd Age-Detection-Using-Computer-Vision
make setup         # cria .venv e instala PyTorch (CPU) e o requirements.txt
make serve-demo    # abre a demo em http://localhost:8000 (Ctrl+C para parar)
```

Na demo, solte uma foto de rosto ou use a câmera e escolha **Rede neural**, **Clássica** ou **Comparar**. A rede roda no próprio navegador; a parte clássica roda num servidor Python local (só em 127.0.0.1). A foto não sai do computador nem é salva.

Pela linha de comando:

```bash
.venv/bin/python -m src.predict foto.jpg                    # melhor modelo clássico e melhor rede
.venv/bin/python -m src.predict foto.jpg --tres             # decisão em três saídas
.venv/bin/python -m src.predict foto.jpg --model B2-reg A6-reg
```

Sem `make` (por exemplo, no Windows): crie o ambiente com `python -m venv .venv`, instale `torch==2.15.0 torchvision==0.29.2` (índice `https://download.pytorch.org/whl/cpu`) e o `requirements.txt`, e rode `python -m src.web.server --port 8000`. Rode os comandos sempre a partir da raiz do repositório.

**Problemas comuns:**

| Sintoma | Solução |
|---|---|
| `Address already in use` | a porta 8000 está ocupada: `python -m src.web.server --port 8080` |
| Botões "Clássica" e "Comparar" desativados | a página precisa ser servida pelo `src.web.server`, não por um servidor estático |
| "nenhum rosto detectado" | use uma foto de frente, bem iluminada e com o rosto grande |
| Câmera não abre | o navegador só libera a câmera em `localhost` ou HTTPS |
| Erro ao carregar `.joblib` | scikit-learn diferente de 1.9.1: `pip install -r requirements.txt` |

## Reproduzir do zero (opcional)

Só é necessário para refazer os experimentos. Baixa cerca de 7 GB das fontes originais e sobrescreve `models/`, `reports/` e `demo/models/`.

```bash
make setup TORCH_INDEX=cu132   # com GPU NVIDIA (o índice deve corresponder à versão de CUDA)
make data                      # baixa os dados e prepara rostos e características (~30–45 min)
make train                     # Solução A (~45 min em CPU) e Solução B (~26 min numa GPU de notebook)
make eval                      # métricas, figuras e tempos em reports/
make web                       # reexporta as redes para a demo
make -C entregas               # relatório, slides e pôster (LaTeX)
```

## Estrutura

```
src/data/        download, amostragem, divisão e pré-processamento dos rostos
src/classical/   Solução A: características (LBP, HOG, Gabor) e treino
src/deep/        Solução B: CNN, DINOv2, treino e ajuste de pesos
src/eval/        métricas, limiares, figuras, tempos e mapas de oclusão
src/web/         servidor da demo e exportação para o navegador
demo/            demo no navegador
models/          modelos treinados
reports/         predições, métricas e figuras
entregas/        relatório, slides e pôster
configs/         parâmetros do pipeline (default.yaml)
```

## Ética e limitações

É um protótipo didático, não um verificador de idade. O rosto é dado biométrico sensível (LGPD), e os erros recaem sobre pessoas: a melhor rede barra adultas 2,7 vezes mais que adultos, e entre 14 e 17 anos todos os modelos aceitam parte dos menores. Um uso real exigiria verificação com documento, revisão humana e direito de contestar. Nenhuma imagem dos datasets está no repositório, as figuras só mostram agregados (como o rosto médio), e os modelos, derivados de dados de uso acadêmico, não devem ser usados fora desse contexto.

## Uso de IA generativa

O código foi implementado com o Claude Code, assistente de programação com IA da Anthropic (modelo Claude Opus). Os prompts usados estão em [`entregas/uso_de_ia.md`](entregas/uso_de_ia.md). O ajuste de pesos sem retreino da B2-dex (versão "ajustada" da demo) foi feito pelo Claude Opus, a pedido do grupo. Os resultados oficiais usam a rede treinada, sem esse ajuste.

## Referências principais

- Rothe, R.; Timofte, R.; Van Gool, L. *Deep expectation of real and apparent age from a single image without facial landmarks*. IJCV, 2018 (DEX e IMDB-WIKI).
- Oquab, M. et al. *DINOv2: learning robust visual features without supervision*. TMLR, 2024.
- Kuprashevich, M.; Tolstykh, I. *MiVOLO: multi-input transformer for age and gender estimation*. arXiv:2307.04616, 2023 (LAGENDA).
- Lin, Y. et al. *FP-Age: leveraging face parsing attention for facial age estimation in the wild*. arXiv:2106.11145, 2021 (IMDB-clean).
- Ojala, T. et al. *Multiresolution gray-scale and rotation invariant texture classification with local binary patterns*. IEEE TPAMI, 2002.
- Dalal, N.; Triggs, B. *Histograms of oriented gradients for human detection*. CVPR, 2005.
- Ren, S. et al. *Out of the box age estimation through facial imagery*. arXiv:2602.07815, 2026.
- Athar, S. et al. *Facial age estimation for age fraud detection in national ID systems*. arXiv:2609.05638, 2026.

A lista completa está no [relatório](entregas/relatorio/relatorio.pdf).
