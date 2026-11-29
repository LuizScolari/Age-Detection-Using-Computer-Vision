# Estimativa de idade facial: maior (≥ 18) ou menor (< 18) de idade

*An age identification and classification system using computer vision to estimate whether a person is 18 years or older (≥ 18) or under 18 (< 18) by analyzing facial images. Documentation in Portuguese.*

Trabalho de graduação em Visão Computacional. Dada uma foto de rosto próxima (por exemplo, uma foto 3x4), o sistema decide se a pessoa tem **18 anos ou mais** ou **menos de 18 anos**. Vamos construir e comparar duas soluções, avaliadas com os mesmos dados e a mesma divisão treino/validação/teste:

- **Solução A, visão computacional clássica:** características extraídas manualmente (LBP, HOG) seguidas de um classificador/regressor tradicional (SVM, Random Forest, k-NN).
- **Solução B, redes neurais:** uma CNN treinada do zero e transfer learning (fine-tuning) de um backbone genérico, o DINOv2 ViT-S/14, comparando regressão direta e DEX.

> **Para só usar os modelos (sem treinar nem baixar dados), vá direto ao §0:** `make setup && make serve-demo` e abra <http://localhost:8000>.

> **Status: implementado e executado com os dados completos.** Todo o pipeline está em `src/` e rodou de ponta a ponta com os 24.751 rostos (etapas 0–7): Solução A (A1–A6), Solução B (B1, B2-reg, B2-dex, com 3 sementes cada), avaliação, benchmark, mapas de oclusão e exportação para a demo no navegador. Resultados em §8.3 e §16; desvios em relação ao plano original em §4.7. Versões: Python 3.14, OpenCV 5.1, scikit-image 0.26, scikit-learn 1.9, PyTorch 2.15 (CUDA 13.2), timm 1.0. Máquina da execução: Ryzen 7 6800H (8 núcleos), 14 GB de RAM, RTX 3060 Laptop (6 GB). A Solução A roda só em CPU; a B treinou na GPU. O pipeline completo (A em paralelo com as 9 redes, mais avaliação e exportação) levou **1h36**.

## Sumário

0. [Como rodar (sem treinar e sem baixar dados)](#0-como-rodar-sem-treinar-e-sem-baixar-dados)
1. [Resumo do projeto](#1-resumo-do-projeto)
2. [Plano de trabalho](#2-plano-de-trabalho)
3. [Definição do problema](#3-definição-do-problema)
4. [Dados](#4-dados)
5. [Pré-processamento comum](#5-pré-processamento-comum)
6. [Solução A: visão computacional clássica](#6-solução-a-visão-computacional-clássica)
7. [Solução B: redes neurais](#7-solução-b-redes-neurais)
8. [Avaliação e comparação](#8-avaliação-e-comparação)
9. [Discussão: clássica vs. redes neurais](#9-discussão-clássica-vs-redes-neurais)
10. [Registro de decisões](#10-registro-de-decisões)
11. [Ética, privacidade e LGPD](#11-ética-privacidade-e-lgpd)
12. [Relação com o conteúdo da disciplina](#12-relação-com-o-conteúdo-da-disciplina)
13. [Estrutura do repositório e execução](#13-estrutura-do-repositório-e-execução)
14. [Checklist de implementação](#14-checklist-de-implementação)
15. [Referências](#15-referências)
16. [Conclusão: a abordagem clássica deu certo?](#16-conclusão-a-abordagem-clássica-deu-certo)

---

## 0. Como rodar (sem treinar e sem baixar dados)

O repositório já traz **todos os modelos treinados**, o **modelo exportado para o navegador** e as **bibliotecas da demo**. Quem clona não precisa baixar o dataset, treinar nem rodar `npm`: basta instalar os pacotes Python (uma vez) e usar.

### 0.1 O que vem no clone

| Pasta | Conteúdo | Tamanho |
|---|---|---|
| `models/` | Solução A: `A1`–`A6`, `-bin` (classificador) e `-reg` (idade), cada um com scaler + PCA + modelo em `.joblib`. Solução B: `B1.pt`, `B2-reg.pt`, `B2-dex.pt` (semente 42) e `B2-dex-aj.pt` (pesos ajustados sem retreino, §7.9). Detector `face_detection_yunet_2026may.onnx` | ~555 MB |
| `demo/models/` | Duas versões da rede, com pré-processamento e softmax dentro do grafo: `age-original.onnx` (B2-dex como saiu do treino, 32 bits) e `age-ajustado.onnx` (B2-dex-aj, pesos ajustados pelo Claude Opus sem retreino, 8 bits, §7.9). Mais `yunet.onnx` e `config.json` (limiares τ e erro médio de cada versão) | 111 MB |
| `demo/vendor/` | `onnxruntime-web` 1.31.1 (bundle WebGPU + WASM), `three.js` 0.187.0 e a fonte Roboto, copiados do `npm` pelo `make web` | 30 MB |
| `reports/` | predições de todos os modelos, métricas, limiares (`results/test_metrics.csv`), logs de treino e figuras | 12 MB |

O clone tem ~620 MB (a pasta de trabalho; o histórico do git guarda também o `age.onnx` anterior, de 85 MB). Nenhum arquivo passa de 100 MB, então é git comum, **sem Git LFS**. Os `.pt` de 84 MB geram um aviso do GitHub ("larger than 50 MB") no push, que pode ser ignorado.

Ficam **fora** do repositório: as imagens (`data/`, licença e LGPD, §11), as sementes extras da Solução B (`models/seeds/`, 342 MB, que só servem para refazer a tabela de média ± desvio) e o `demo/node_modules/`.

### 0.2 Requisitos

- **Python 3.14** (as versões do `requirements.txt` foram testadas nele). Os `.joblib` exigem o **mesmo scikit-learn (1.9.1)**: com outra versão, o carregamento pode falhar ou mudar o resultado.
- ~1,5 GB livres para o ambiente virtual com PyTorch de CPU (ou vários GB com CUDA).
- Para a demo: Chrome, Edge ou Firefox recentes. Com WebGPU, a rede usa a GPU; sem ela, usa WASM na CPU (~150–200 ms por foto).
- GPU **não** é necessária para usar os modelos; só ajuda a retreinar a Solução B.

### 0.3 Passo a passo (Linux, macOS ou WSL)

```bash
git clone git@github.com:LuizScolari/Age-Detection-Using-Computer-Vision.git
cd Age-Detection-Using-Computer-Vision
make setup              # cria .venv e instala PyTorch (CPU) + requirements.txt; só pacotes Python
make serve-demo         # sobe a demo em http://localhost:8000 (Ctrl+C para parar)
```

Abra **<http://localhost:8000>**, solte uma foto de rosto (ou clique em "Usar câmera") e escolha **Rede neural**, **Clássica** ou **Comparar**. Para usar a GPU NVIDIA no retreino, troque o primeiro passo por `make setup TORCH_INDEX=cu132` (o índice deve corresponder à versão de CUDA do driver).

Pela linha de comando, sem navegador:

```bash
.venv/bin/python -m src.predict caminho/da/foto.jpg            # melhor A (A6-bin) e melhor B (B2-dex), limiar τ_bal
.venv/bin/python -m src.predict foto.jpg --tres                # três saídas: maior / menor / inconclusivo
.venv/bin/python -m src.predict foto.jpg --model B2-reg A6-reg # qualquer modelo de models/
.venv/bin/python -m src.predict foto.jpg --seguro              # limiar τ_seg (≤ 5% de menores aceitos)
```

Exemplo de saída (foto de teste de uma pessoa de 30 anos; o aviso `[ WARN … setPreferableTarget ]` do OpenCV pode ser ignorado):

```
A6-bin: P(≥18) = 0.59 -> MAIOR de idade (limiar 0.572 sobre p_adult)
B2-dex: idade estimada 32.3 anos, P(≥18) = 1.00 -> MAIOR de idade (limiar 0.742 sobre p_adult)
```

### 0.4 Sem `make` (por exemplo, Windows)

```bash
python -m venv .venv
.venv/bin/pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.web.server --port 8000
```

No Windows (PowerShell), troque `.venv/bin/` por `.venv\Scripts\` (ex.: `.venv\Scripts\python -m src.web.server --port 8000`). Rode sempre **a partir da raiz do repositório**, porque os caminhos de `configs/default.yaml` são relativos a ela.

### 0.5 Como a demo funciona

- `src/web/server.py` serve a pasta `demo/` **só em 127.0.0.1** (não aceita conexões de outras máquinas) e expõe `POST /api/classical`.
- No navegador, o YuNet detecta o rosto, a página alinha pelos 5 pontos e a rede roda com `onnxruntime-web`. No modo **Rede neural** dá para escolher a versão: **Original** (B2-dex como saiu do treino, 88 MB) ou **Ajustada pelo Claude Opus** (pesos ajustados sem retreino e guardados em 8 bits, 23 MB, §7.9). No modo **Comparar**, a versão escolhida é comparada com a clássica. A foto **não sai do navegador**.
- No modo **Clássica** ou **Comparar**, o navegador envia ao servidor local apenas o rosto alinhado de 128×128. O servidor roda A6-bin (decisão) e A6-reg (idade) e não salva nada. O resultado é idêntico ao do `src.predict`.
- O fundo animado é um shader de `three.js` (manchas que fluem e orbitam, na cor da última decisão) em resolução reduzida e a ~30 quadros/s. As caixas são de "vidro líquido" (`backdrop-filter` moderado, borda iluminada e luz fixa vinda do alto); com "reduzir transparência" no sistema, ficam opacas. Sem WebGL, fica um gradiente em CSS; com "reduzir movimento" no sistema, um quadro parado. O layout cabe numa tela sem rolagem.
- Servir `demo/` com qualquer servidor estático (ex.: `python -m http.server -d demo`) também funciona, mas só no modo rede neural: os botões da abordagem clássica ficam desativados.

### 0.6 Problemas comuns

| Sintoma | Causa e solução |
|---|---|
| `Address already in use` | a porta 8000 está ocupada: `python -m src.web.server --port 8080` |
| Botões "Clássica" e "Comparar" desativados | a página não foi servida pelo `src.web.server` (ou ele caiu); veja o terminal |
| "nenhum rosto detectado" | rosto pequeno, de perfil ou escuro; use uma foto de frente e bem iluminada |
| Página em branco ao abrir `demo/index.html` direto | `file://` não carrega módulos nem WASM; abra por `http://localhost:8000` |
| Câmera não abre | o navegador só libera a câmera em `localhost` ou HTTPS e pede permissão na primeira vez |
| `InconsistentVersionWarning` ou erro ao carregar `.joblib` | scikit-learn diferente de 1.9.1; reinstale com `pip install -r requirements.txt` |
| `ModuleNotFoundError: src` | o comando foi rodado fora da raiz do repositório |

### 0.7 Reproduzir tudo do zero (opcional)

Só é necessário para refazer os experimentos: baixa ~7 GB das fontes originais e treina tudo de novo (~1h36 com GPU). O passo a passo completo está em §13.3–§13.6; em resumo, `make data && make train && make eval && make web`. Os resultados sobrescrevem `models/`, `reports/` e `demo/models/`; o `make web` também recopia `demo/vendor/` a partir do `npm`.

---

## 1. Resumo do projeto

| | Decisão |
|---|---|
| **Pergunta** | A pessoa da foto tem 18 anos ou mais? |
| **Formulação** | Estimar a idade (regressão e DEX) e decidir *maior/menor* com um limiar τ calibrado na validação (§3) |
| **Dados** | IMDB-clean ([rótulos](https://github.com/yiminglin-ai/imdb-clean), [imagens `imdb_crop`](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/)) + LAGENDA ([rótulos](https://wildchlamydia.github.io/lagenda/); imagens dos espelhos [uaebn/lagenda](https://huggingface.co/datasets/uaebn/lagenda) e [uaebn/lagenda_split](https://huggingface.co/datasets/uaebn/lagenda_split), §4.7). Subconjunto de 24.751 rostos com cotas por idade; divisão por identidade em 71% / 14% / 14% (§4) |
| **Pré-processamento** | Comum às duas soluções: detector YuNet (OpenCV), alinhamento por 5 landmarks, rosto 128×128 (§5) |
| **Solução A** | LBP, HOG e LBP+HOG (Gabor como extra), depois PCA, depois SVM / Random Forest / k-NN (§6) |
| **Solução B** | B1: CNN do zero. B2: DINOv2 ViT-S/14 genérico (pré-treino auto-supervisionado, sem rótulos de idade) com fine-tuning, com cabeça de regressão e com cabeça DEX (§7) |
| **Métricas** | MAE, RMSE, CS(5); acurácia balanceada, F1, ROC-AUC, % de menores aceitos e % de adultos barrados; matriz de confusão binária e por faixa; tempo de treino, tempo de inferência e tamanho (§8) |
| **Hardware** | A Solução A roda em CPU (~45 min com a busca de hiperparâmetros). A B treina numa GPU NVIDIA modesta (RTX 3060 Laptop, 6 GB: 4 min a B1, ~11 min cada B2); em CPU também roda, mas leva horas (§7.7). Inferência em CPU: 3–13 ms por rosto na B, 9–16 ms no SVM da A |

```mermaid
flowchart LR
    F["Foto (ex.: 3x4)"] --> P["Pré-processamento comum<br/>YuNet + alinhamento<br/>rosto 128x128"]
    P --> A["Solução A<br/>cinza + CLAHE<br/>LBP / HOG + PCA<br/>SVM, RF, k-NN"]
    P --> B["Solução B<br/>RGB normalizado<br/>CNN do zero, DINOv2<br/>regressão, DEX"]
    A --> S["Idade estimada"]
    B --> S
    S --> D{"idade ≥ τ ?"}
    D -->|sim| M["Maior de idade"]
    D -->|não| N["Menor de idade"]
```

---

## 2. Plano de trabalho

### 2.1 Etapas e estimativas de tempo

| # | Etapa | Principais tarefas | Entregável | Esforço | Tempo de máquina |
|---|---|---|---|---|---|
| 0 | Ambiente | venv, `requirements.txt`, pastas, `.gitignore`, baixar o YuNet | ambiente funcionando | 1–2 h | — |
| 1 | Aquisição dos dados | CSVs do IMDB-clean, `imdb_crop` (7 GB), LAGENDA (≈ 47 GB) | `data/raw/` | 1–2 h | downloads em segundo plano (horas) |
| 2 | Metadados, amostragem e divisão | CSV unificado, análise exploratória, cotas por idade, split por identidade | `metadata.csv` + histogramas | 3–4 h | minutos |
| 3 | Pré-processamento | detecção, alinhamento e recorte; inspeção visual; taxa de descarte | `faces128/` (~29 mil JPEGs, ~200 MB) | 3–5 h | ~20–40 min |
| 4 | Avaliação comum | `metrics.py`, formato único de predições, gráficos, baselines triviais | `evaluate.py` | 3–4 h | — |
| 5 | Solução A | LBP/HOG, PCA, SVM/RF/k-NN, busca de hiperparâmetros | predições + tabela de validação | 6–8 h | ~45 min (medido, CPU) |
| 6 | Solução B | CNN do zero; DINOv2 com regressão e DEX; curvas | checkpoints, curvas, predições | 8–10 h | ~26 min por semente (medido, GPU) |
| 7 | Comparação e análises | tabela final, erros por faixa, exemplos, viés, tempos | figuras e tabelas | 4–6 h | minutos |
| 8 | Relatório e demo | discussão, ética, slides, `predict.py` | relatório + demo | 5–7 h | — |
| | **Total** | | | **≈ 35–50 h** | **≈ 1h36 do treino à exportação** (3 sementes na B; sem contar o download) |

### 2.2 Cronograma sugerido (5 semanas, ~8–10 h por semana)

| Semana | Etapas | Marco ao final |
|---|---|---|
| 1 | 0, 1, 2 | dados baixados e `metadata.csv` congelado |
| 2 | 3, 4 | rostos alinhados; `evaluate.py` rodando com o baseline trivial (prever sempre a idade média) |
| 3 | 5 e início da 6 (B1 treinando em segundo plano) | primeira tabela de resultados |
| 4 | 6 (B2 regressão e B2 DEX) | todos os modelos com predições no teste |
| 5 | 7, 8 | relatório e apresentação prontos |

**Caminho crítico:** 1 → 2 → 3 → 4. Depois da etapa 4 as soluções A e B são independentes e podem ser divididas entre membros do grupo.

### 2.3 Escopo: mínimo obrigatório vs. extras

| Mínimo (MVP) | Extras, só se sobrar tempo |
|---|---|
| LBP, HOG e LBP+HOG com SVM; Random Forest e k-NN com a melhor característica | Filtros de Gabor (A6); características geométricas com MediaPipe (A7) |
| CNN do zero (B1); DINOv2 com regressão (B2-reg) e com DEX (B2-dex) | Fine-tuning total; resolução 224 px |
| Todas as métricas, matrizes de confusão e curvas de treino | Zona de incerteza (3 saídas) com curva cobertura × erro |
| Análise de erros por faixa e por fonte; viés por gênero | Teste externo no UTKFace (generalização e viés por etnia) |
| Tempo de treino, tempo de inferência e tamanho dos modelos | Grad-CAM; subconjunto frontal; demo com webcam |

---

## 3. Definição do problema

### 3.1 Formulações possíveis

| Formulação | Saída | Vantagens | Desvantagens |
|---|---|---|---|
| Classificação binária direta | P(maior) | otimiza exatamente a decisão final; simples | descarta a idade (um rosto de 17 e um de 5 anos viram a mesma classe); a ambiguidade e o ruído de rótulo se concentram justamente na fronteira (16–20 anos); mudar a política exige retreinar; não gera MAE nem CS(5) |
| Classificação por faixas (0–12, 13–19, 20–29, …) | faixa | intuitiva; usa métricas de classificação | faixas arbitrárias; **a faixa 13–19 contém os 18**; ignora a ordem (errar de 13–19 para 20–29 custa o mesmo que errar para 60+) |
| Regressão da idade | idade em anos | usa toda a informação; respeita a ordem; gera MAE; qualquer limiar pode ser aplicado depois | perda L2 é sensível a rótulos ruidosos; sofre de "regressão à média" (superestima jovens, subestima idosos) |
| DEX: 101 classes + valor esperado | distribuição p(idade) | treino estável; mede incerteza; **P(≥ 18) = soma de p(k) para k ≥ 18** | 101 saídas; precisa de rótulo suave para respeitar a ordem das idades |

### 3.2 Decisão: estimar a idade e aplicar um limiar

Todos os modelos estimam a **idade**. A resposta *maior/menor* sai de um limiar τ sobre a idade estimada (ou sobre P(≥ 18), no caso do DEX), e as métricas por faixa etária saem da mesma predição, discretizada.

Por quê:

1. **Mais informação por exemplo.** A idade exata ensina ao modelo que 17 está perto de 18 e longe de 5. Com ~21 mil rostos de treino, isso faz diferença.
2. **Separa o modelo da política de decisão.** O mesmo modelo serve para um ponto de equilíbrio (τ que maximiza a acurácia balanceada) ou para um ponto de segurança (τ mais alto). É o mesmo princípio do *Challenge 25* do varejo britânico: quem aparenta menos de 25 anos precisa mostrar documento para comprar bebida alcoólica.
3. **Uma única predição atende todas as métricas pedidas:** MAE, RMSE, CS(5), faixas e decisão binária.
4. **Saída interpretável.** "Idade estimada: 23 anos, logo maior de idade" é mais fácil de auditar que "escore 0,71".

O classificador binário direto não é descartado: na Solução A ele também é treinado (um SVC custa pouco), para testar empiricamente se "regressão + limiar" ganha de "binário direto" (§6.6).

**Faixas usadas na análise:** 0–12, 13–17, 18–24, 25–39, 40–59, 60+. Ao contrário da divisão 13–19 / 20–29, nenhuma faixa atravessa os 18, então a matriz de confusão por faixa mostra diretamente os erros que importam para o problema.

### 3.3 Regra de decisão e ponto de operação

- **Escore `s`:** idade prevista (regressão e DEX) ou P(≥ 18) (DEX e classificadores binários).
- **τ_bal:** limiar que maximiza a acurácia balanceada **na validação**. Para modelos de regressão esperamos τ_bal > 18, porque eles superestimam a idade de jovens (regressão à média).
- **τ_seg (ponto de segurança):** menor limiar que mantém no máximo 5% dos menores classificados como maiores na validação. Reportamos quanto isso custa em adultos barrados.
- **Decisão em três saídas (implementada):** "maior" se `s ≥ τ_seg`; "menor" se `s < τ_inf`; senão "inconclusivo, pedir documento". τ_inf é o maior limiar que barra no máximo 5% dos adultos **na validação** (`decision.max_adults_blocked`). É como sistemas reais operam (a "idade de desafio" de serviços comerciais): o modelo decide sozinho só os casos claros. O `evaluate.py` reporta, no teste, a fração decidida, os menores aceitos e os adultos barrados (em % de cada classe) e o acerto entre os decididos; a figura `decisao_tres_saidas.png` mostra a decisão por idade real. Na demo: `python -m src.predict foto.jpg --tres`.
- O conjunto de teste **nunca** é usado para escolher τ.

### 3.4 Por que perto dos 18 é difícil, e o que esperar

- **Poucas pistas visuais.** O crescimento craniofacial termina por volta dos 16–20 anos e os sinais de envelhecimento da pele (rugas, manchas) aparecem bem depois. Entre 16 e 20 anos o rosto muda pouco.
- **Rótulos imperfeitos.** No IMDB-clean, idade = ano da foto − ano de nascimento, com erro de ±1 ano justamente na fronteira. No LAGENDA a idade é *aparente*: média ponderada de 10 votos de anotadores.
- **Referências de desempenho.** Anotadores humanos erram em média ~7,2 anos (MAE individual em fotos do IMDB-clean, segundo o artigo do MiVOLO). O MiVOLO, estado da arte, usando só o rosto, tem MAE 4,11 e CS@5 de 70,1% no LAGENDA.
- **Consequência.** Acertar 100% é impossível. O objetivo é um bom compromisso entre os dois tipos de erro, com o erro medido idade a idade, principalmente entre 10 e 30 anos.

---

## 4. Dados

### 4.1 Comparação de datasets públicos

| Dataset | Tamanho | Idades | Rótulos | Tipo de idade | Uso / licença | Para o nosso problema |
|---|---|---|---|---|---|---|
| **IMDB-clean** (escolhido) | 285.946 rostos de 7.041 celebridades (CSVs públicos) | 0–97 | idade, gênero, caixa do rosto, pose da cabeça (yaw/pitch/roll) | real (ano da foto − nascimento), limpa por clustering | anotações MIT; imagens do IMDB-WIKI (só pesquisa acadêmica) | muitos adultos jovens; só 3,3% < 18 (9.434 rostos de 774 pessoas) |
| **LAGENDA** (escolhido) | 84.192 pessoas em 67.159 imagens | 0–95 | idade, gênero, caixas do rosto e do corpo | aparente (10 votos por pessoa) | imagens do Open Images (CC BY 2.0, por imagem); anotações sem licença explícita, então uso acadêmico citando o MiVOLO | 22,9% < 18 (19.299 rostos); idades e gêneros balanceados; pessoas comuns, cenas variadas |
| IMDB-WIKI | 523.051 imagens (460.723 do IMDb, de 20.284 celebridades, + 62.328 da Wikipédia) | 0–100 | idade, gênero | real, **muito ruidosa** | só pesquisa acadêmica | substituído pela versão limpa |
| UTKFace | > 20 mil | 0–116 | idade, gênero, etnia (5 grupos) | estimada pelo DEX e conferida por um humano | não comercial | bom para teste externo e viés por etnia |
| APPA-REAL | 7.591 | 0–95 | idade real e aparente (+ atributos) | ambas | pesquisa | pequeno para treinar |
| FG-NET | 1.002 imagens de 82 pessoas | 0–69 | idade | real | pesquisa | pequeno demais |
| Adience | 26.580 imagens de 2.284 pessoas | 8 grupos | grupo de idade, gênero | grupo | Flickr (CC) | grupos 0–2, 4–6, 8–13, **15–20**, 25–32…: o grupo 15–20 contém os 18 e há buracos (14, 21–24), então é inviável |

### 4.2 Escolha: IMDB-clean + LAGENDA

**Por que esses dois:**

- **Grandes e "in the wild":** variação de pose, iluminação, expressão e qualidade, o que favorece a robustez.
- **Complementares.** O LAGENDA traz crianças e adolescentes de contextos variados (não celebridades), com idades e gêneros balanceados. O IMDB-clean traz muitos adolescentes (atores mirins) e adultos jovens, idade real, splits oficiais sem sobreposição de identidade e a pose da cabeça de cada rosto.
- **Referência do estado da arte:** são os datasets do MiVOLO, então temos números de comparação.

**Ressalvas, que entram no relatório:**

1. Tipos de rótulo diferentes: idade real (IMDB) e aparente (LAGENDA).
2. Celebridades não representam a população (maquiagem, fotos profissionais).
3. Fotos "in the wild" não são fotos 3x4. O nosso caso de uso é mais fácil (frontal, bem iluminado), então avaliamos também um subconjunto frontal (§8.4).
4. **Risco de atalho de domínio:** se quase todos os menores viessem do LAGENDA e os adultos do IMDB, o modelo poderia aprender a *fonte* da foto (amadora vs. celebridade) em vez da idade. As cotas por fonte (§4.4) evitam isso, e as métricas são reportadas separadas por fonte.
5. O LAGENDA público é o *benchmark* do MiVOLO (o conjunto de treino deles é privado). Nós o dividimos em treino, validação e teste.

### 4.3 Como obter as imagens com 256 GB de SSD

| Fonte | O que baixar | Tamanho | Como |
|---|---|---|---|
| IMDB-clean, rótulos | `csvs/imdb_{train,valid,test}_new.csv` do repositório [yiminglin-ai/imdb-clean](https://github.com/yiminglin-ai/imdb-clean) | ~50 MB | download direto |
| IMDB, imagens, **caminho leve (recomendado)** | `imdb_crop.tar` ("faces only") + metadados `imdb.mat`, da [página do IMDB-WIKI](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/) | 7 GB | cruzar pelo nome do arquivo e manter só os rostos cuja caixa do IMDB-clean coincide com a `face_location` do IMDB-WIKI (IoU ≥ 0,5). Isso garante que o recorte é da pessoa rotulada |
| IMDB, imagens, caminho oficial | `imdb_0.tar` … `imdb_9.tar` + `run_all.sh` do IMDB-clean | 10 × 24–29 GB ≈ 265 GB | **não cabe no SSD**; só funciona processando um `.tar` por vez (baixar, recortar, apagar) |
| LAGENDA, rótulos | `lagenda_annotation.csv` (link no [README do MiVOLO](https://github.com/WildChlamydia/MiVOLO)) | 25 MB | Google Drive |
| LAGENDA, imagens (plano original) | `lagenda_benchmark_images.zip` (mesmo README) | ≈ 47 GB | `gdown` ou navegador. **Bloqueado por cota do Google Drive** quando tentamos |
| **LAGENDA, imagens (usado)** | só as imagens amostradas, dos espelhos [uaebn/lagenda](https://huggingface.co/datasets/uaebn/lagenda) e [uaebn/lagenda_split](https://huggingface.co/datasets/uaebn/lagenda_split) no Hugging Face (CC BY 2.0) | 6,5 GB | `python -m src.data.download images` (16 downloads em paralelo, ~15 min) |
| IMDB, metadados | `imdb_meta.tar` (contém `imdb/imdb.mat`), da [página do IMDB-WIKI](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/) | 23 MB | `python -m src.data.download meta` |
| **IMDB, imagens (usado)** | só os 14.235 rostos amostrados, lidos **de dentro** do `imdb_crop.tar` remoto por requisições HTTP Range | 218 MB | `python -m src.data.download images` (8 conexões). Os offsets de cada arquivo no `.tar` estão em `configs/imdb_crop_index.csv.gz` (só nomes e posições, sem imagens) |

Disco necessário com esse caminho: ~8 GB (imagens do LAGENDA + rostos do IMDB + saídas). O `.tar` inteiro (`--full-imdb`) só é necessário se as cotas mudarem; nesse caso, o servidor da ETH entrega de ~0,3 a 10 MB/s, e o download leva de 15 min a algumas horas.

**Formato das anotações** (conferido nos arquivos):

- IMDB-clean: `filename, age, gender, x_min, y_min, x_max, y_max, head_roll, head_yaw, head_pitch`. O `filename` é o caminho original do IMDB-WIKI (ex.: `01/nm0000001_rm124825600_1899-5-10_1968.jpg`), e `nm…` identifica a pessoa. A caixa está em coordenadas da imagem original.
- LAGENDA: `img_name, age, gender, face_x0, face_y0, face_x1, face_y1, person_x0, …, person_y1`. São 347.509 linhas, mas só 84.192 têm idade: filtrar `age != -1` e `face_x0 != -1` (−1 marca pessoa sem rótulo ou sem rosto visível).
- Downloads grandes do Google Drive às vezes são bloqueados temporariamente por cota ("quota exceeded"). Nesse caso, tente mais tarde.

<details>
<summary><b>Código: caminho leve do IMDB e leitura do LAGENDA sem extrair o zip</b></summary>

```python
import zipfile
import cv2
import numpy as np
import pandas as pd
from scipy.io import loadmat

# --- IMDB: imdb_crop + rótulos do IMDB-clean (conferir a estrutura do .mat no primeiro uso) ---
m = loadmat("data/raw/imdb_crop/imdb.mat")["imdb"][0, 0]
paths = [p[0] for p in m["full_path"][0]]                              # '01/nm0000001_rm..._1968.jpg'
face_loc = {p: l[0] for p, l in zip(paths, m["face_location"][0])}     # [x1, y1, x2, y2], imagem ORIGINAL

def iou_xyxy(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)

clean = pd.concat(pd.read_csv(f"data/raw/imdb_clean/imdb_{s}_new.csv") for s in ["train", "valid", "test"])
boxes = clean[["filename", "x_min", "y_min", "x_max", "y_max"]].itertuples(index=False)
clean = clean[[fn in face_loc and iou_xyxy(face_loc[fn], (x0, y0, x1, y1)) >= 0.5
               for fn, x0, y0, x1, y1 in boxes]]

# --- LAGENDA: ler a imagem direto do zip (conferir com zf.namelist()[:3] se o prefixo bate com img_name) ---
zf = zipfile.ZipFile("data/raw/lagenda/lagenda_benchmark_images.zip")
img = cv2.imdecode(np.frombuffer(zf.read("lag_benchmark/fbdead3926ba65c4.jpg"), np.uint8), cv2.IMREAD_COLOR)
```

</details>

### 4.4 Amostragem e desbalanceamento

Para caber em CPU com 8 GB de RAM e equilibrar as idades, usamos um subconjunto com **cotas por (fonte, ano de idade)**, só com rostos de pelo menos 40 px de largura:

| Idade | Cota por ano de idade, por fonte | Motivo |
|---|---|---|
| 0–12 | 150 | crianças são relativamente fáceis de separar de adultos |
| 13–25 | 600 | **zona crítica**: o máximo possível perto da fronteira |
| 26+ | 100 | adultos precisam cobrir a faixa (para o MAE e para o modelo não confundi-los com jovens) |

Simulação com os CSVs reais (antes dos descartes da detecção):

| | IMDB-clean | LAGENDA | Total |
|---|---|---|---|
| Rostos | 14.938 | 14.359 | **29.297** |
| Menores (< 18) | 3.975 | 4.136 | 8.111 (27,7%) |
| Zona crítica (13–22 anos) | 6.000 | 5.287 | 11.287 |
| Gênero (M / F) | | | 14.855 / 14.442 |

O número de menores ficou parecido nas duas fontes, o que reduz o risco de atalho de domínio descrito em §4.2.

**Como lidamos com o desbalanceamento** (27,7% de menores; poucos exemplos por ano acima dos 26):

- cotas por idade (acima);
- `class_weight="balanced"` nos classificadores binários (SVC, Random Forest);
- métricas que não dependem da proporção entre classes: acurácia balanceada, F1 macro, ROC-AUC e MAE por faixa;
- limiar τ calibrado na validação (§3.3).

O LAGENDA tem "amontoamento" em idades redondas (ex.: 20 anos tem 2.260 rostos; 23 anos tem 276), típico de idade aparente estimada por pessoas. As cotas atenuam esse efeito.

**Por que não usar os ~370 mil rostos?** O custo do SVM cresce com o quadrado do número de exemplos e cada época da CNN ficaria 10× mais longa. Além disso, a distribuição natural é dominada por adultos de 25–45 anos, o que piora justamente a zona crítica. As cotas ficam em `configs/default.yaml` e podem ser aumentadas depois.

### 4.5 Divisão treino/validação/teste

- **Proporção 5:1:1** com `StratifiedGroupKFold(n_splits=7)`: fold 0 vira teste, fold 1 vira validação, o resto é treino.
- **Grupo = identidade no IMDB** (o código `nm…` do arquivo) **e imagem no LAGENDA** (pessoas da mesma foto ficam juntas). Assim, a mesma pessoa nunca aparece em treino e teste ao mesmo tempo. Vazamento de identidade infla as métricas.
- **Estrato = fonte × faixa etária:** treino, validação e teste ficam com a mesma mistura.
- **Congelado:** o split é salvo na coluna `split` do `metadata.csv`, e as duas soluções usam exatamente as mesmas imagens.
- **Uso de cada parte:** treino para ajustar os modelos; validação para hiperparâmetros, early stopping e τ; teste para uma única avaliação, no fim.
- Resultado da simulação: 20.926 / 4.186 / 4.185 rostos, com 27,7% de menores em cada parte e nenhum grupo em mais de uma parte.
- **Limitação:** o LAGENDA não informa identidade, então a mesma pessoa pode aparecer em fotos diferentes (ex.: um álbum de família). O risco é pequeno e será citado.

<details>
<summary><b>Código: split estratificado por grupo (testado)</b></summary>

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

df = pd.read_csv("data/interim/sampled.csv")            # 1 linha por rosto: source, age, group_id, ...
band = pd.cut(df.age, [-1, 12, 17, 25, 39, 59, 200], labels=False)
strata = df.source + "_" + band.astype(str)

fold = np.empty(len(df), int)
sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
for k, (_, idx) in enumerate(sgkf.split(df, strata, groups=df.group_id)):
    fold[idx] = k
df["split"] = np.select([fold == 0, fold == 1], ["test", "val"], "train")

assert df.groupby("group_id").split.nunique().max() == 1   # nenhuma pessoa em dois splits
df.to_csv("data/processed/metadata.csv", index=False)
```

</details>

### 4.6 Esquema do `metadata.csv`

| Coluna | Exemplo | Descrição |
|---|---|---|
| `face_id` | `lag_000123` | identificador único do rosto |
| `source` | `imdb` ou `lagenda` | fonte |
| `src_path` | `lag_benchmark/fbdead3926ba65c4.jpg` | arquivo original |
| `x0, y0, x1, y1` | `342, 583, 420, 663` | caixa anotada do rosto (coordenadas originais) |
| `age` | `10` | idade em anos (inteira) |
| `gender` | `F` | M/F |
| `group_id` | `lagenda:fbdead3926ba65c4.jpg` | grupo usado no split (pessoa ou imagem) |
| `yaw` | `-14.6` | pose da cabeça (só IMDB), para o subconjunto frontal |
| `split` | `train`, `val` ou `test` | divisão congelada |
| `face_path` | `faces128/lag_000123.jpg` | rosto alinhado (preenchido na etapa 3) |
| `det_score` | `0.93` | confiança do YuNet |
| `status` | `ok`, `no_face` ou `missing` | resultado do pré-processamento (etapa 3) |
| `det_w` | `87.5` | largura do rosto detectado, em px da imagem original |

### 4.7 O que mudou em relação ao plano (dados reais)

| Item | Plano | Implementado | Motivo |
|---|---|---|---|
| Imagens do LAGENDA | zip oficial de 47 GB (Google Drive) | **espelhos comunitários no Hugging Face** ([uaebn/lagenda](https://huggingface.co/datasets/uaebn/lagenda) + [uaebn/lagenda_split](https://huggingface.co/datasets/uaebn/lagenda_split)), baixando só as 9.142 imagens amostradas (6,5 GB) com `src/data/download.py`. Revisões fixadas em `configs/default.yaml`; o `lagenda_annotation.csv` do espelho é idêntico ao oficial (MD5 conferido) | o Google Drive bloqueou o download por cota. Os espelhos têm 22.085 das 67.159 imagens (mesmos nomes de arquivo) |
| Metadados do IMDB | `imdb.mat` de dentro do `imdb_crop.tar` | `imdb_meta.tar` (23 MB) da mesma página | permite montar o `metadata.csv` antes de baixar imagens |
| Imagens do IMDB | `imdb_crop.tar` inteiro (7 GB) | só os rostos amostrados (218 MB), por faixas de bytes do `.tar` remoto | 30× menos dados; arquivos idênticos byte a byte aos extraídos do `.tar` (conferido) |
| Filtro de IoU do IMDB | IoU ≥ 0,5 | igual: 178.147 de 285.946 rostos passam; com largura ≥ 40 px, 162.756 | — |
| Rostos do LAGENDA disponíveis | 84.192 rotulados | 27.583 nas imagens do espelho; 24.355 com largura ≥ 40 px | cobertura de ~33% |

**Amostra final** (cotas de §4.4, depois do pré-processamento):

| | IMDB-clean | LAGENDA | Total | Plano (§4.4) |
|---|---|---|---|---|
| Rostos | 14.233 | 10.518 | **24.751** | 29.297 |
| Menores (< 18) | 3.476 | 2.666 | 6.142 (24,8%) | 8.111 (27,7%) |
| 13–17 anos | 2.670 | **1.016** | 3.686 | — |
| Treino / validação / teste | | | 17.675 / 3.528 / 3.548 | 20.926 / 4.186 / 4.185 |

- A proporção de menores ficou parecida nas duas fontes (24,4% e 25,3%), então o controle do atalho de domínio (§4.2) continua valendo.
- **Limitação principal:** o LAGENDA do espelho tem poucos adolescentes. Nas idades 14, 16 e 17 há ~100 rostos por ano, contra a cota de 600 (ver `reports/figures/histograma_idades.png`, gerado por `src/data/eda.py`). A zona crítica fica mais dependente do IMDB (atores, idade real).
- Gênero: 51% / 49% (F / M), equilibrado em todos os splits (`reports/results/eda_resumo.csv`).

---

## 5. Pré-processamento comum

### 5.1 Visão geral

O pré-processamento é **idêntico para A e B**. Assim, diferenças de desempenho vêm do extrator de características e do modelo, e não de recortes diferentes.

```mermaid
flowchart LR
    O["Imagem original"] --> R["Região de 2x a<br/>caixa anotada"]
    R --> Y["YuNet: caixa +<br/>5 landmarks"]
    Y --> T["Similaridade até<br/>o template"]
    T --> F["Rosto alinhado<br/>128x128 (JPEG)"]
    F --> A["A: cinza + CLAHE"]
    F --> B["B: RGB normalizado<br/>+ augmentation"]
```

### 5.2 Detecção: YuNet

- **O que é:** detector CNN leve que já vem no OpenCV (`cv2.FaceDetectorYN`, arquivo ONNX de ~230 KB). Devolve a caixa e 5 landmarks (os dois olhos, a ponta do nariz e os cantos da boca), exatamente o necessário para alinhar. Detecção + alinhamento levam ~5 ms por imagem na CPU.
- **Tamanho dos rostos:** o YuNet detecta bem rostos de ~10 a ~300 px. Por isso:
  - **no dataset**, recortamos antes uma região de 2× o tamanho da caixa anotada. Testamos uma cena de 2056×1056 px com um rosto de 45 px: na imagem inteira a detecção falha, na região funciona;
  - **na foto 3x4**, reduzimos a imagem para o lado maior ≤ 320 px antes de detectar e levamos os landmarks de volta à resolução original.
- **Qual rosto usar:** no dataset, a detecção de maior IoU com a caixa anotada (mínimo 0,3); no `imdb_crop` e na foto 3x4, o maior rosto.
- **Sem detecção:** o exemplo é descartado e registrado (por fonte e idade). Isso também funciona como filtro de qualidade (perfil extremo, oclusão).
- **Modelo:** `face_detection_yunet_2026may.onnx` (entrada dinâmica, recomendado para OpenCV 5.x) ou `face_detection_yunet_2023mar.onnx` (OpenCV 4.x), ambos do [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). Os dois funcionaram no teste com OpenCV 5.0.

**Por que não outro detector:** Haar/Viola-Jones é clássico, mas não dá landmarks e tem muitos falsos positivos. O dlib (HOG + SVM, 68 landmarks) exige compilação e é mais lento. MTCNN e RetinaFace são bons, mas trazem dependências pesadas. O MediaPipe (478 landmarks) só vale a pena se fizermos as características geométricas.

### 5.3 Alinhamento por 5 landmarks

- **Transformação de similaridade** (rotação + escala uniforme + translação, 4 graus de liberdade), estimada por mínimos quadrados robustos (`cv2.estimateAffinePartial2D` com LMEDS) entre os 5 landmarks detectados e um template.
- **Template:** os 5 pontos padrão do ArcFace (112×112), reduzidos a 75% e deslocados 5% para cima dentro de 128×128. O recorte inclui a **testa** (rugas horizontais), os **olhos** (pés de galinha), os **sulcos nasolabiais** e o **contorno do queixo e da mandíbula**, que são as regiões onde a idade aparece.
- **Por que alinhar:** depois do alinhamento, cada pixel (e cada célula da grade de LBP/HOG) corresponde à mesma região do rosto em todas as imagens. Sem isso, a célula "testa" de uma foto inclinada pegaria cabelo ou olho.
- **Por que não uma transformação afim completa ou uma homografia:** elas deformariam as proporções do rosto, que são justamente pistas de idade (sobretudo em crianças).
- **Anti-serrilhado:** se o rosto for muito maior que o template (foto 3x4 em alta resolução), a imagem é reduzida com `INTER_AREA` antes do `warpAffine`.

### 5.4 Redimensionamento, cor e normalização

| | Solução A (clássica) | Solução B (redes neurais) |
|---|---|---|
| Tamanho | 128×128 | 112×112 (recorte aleatório do 128 no treino; redimensionamento no teste) |
| Cor | **cinza**: as características são de textura e forma; reduz a dependência do tom de pele e da cor da luz | **RGB**: os pesos do ImageNet esperam 3 canais em RGB (o OpenCV lê em BGR, então é preciso converter) |
| Fotometria | **CLAHE** (clip 2,0, grade 8×8): equalização local de histograma contra sombras e baixo contraste | variação de brilho e contraste por augmentation (§7.4) |
| Normalização | características padronizadas com `StandardScaler`, ajustado só no treino | pixels ÷ 255, depois (x − μ) / σ com μ e σ do ImageNet |

### 5.5 Código

<details>
<summary><b>Código: <code>src/common/face_align.py</code> (testado)</b></summary>

```python
import cv2
import numpy as np

# Template de 5 pontos do ArcFace (imagem 112x112), na MESMA ordem da saída do YuNet:
# olho direito*, olho esquerdo*, ponta do nariz, canto direito* e esquerdo* da boca
# (*da pessoa: o "direito" aparece à ESQUERDA na imagem)
ARCFACE_5PTS = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                         [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def make_template(size=128, scale=0.75, shift_y=-0.05):
    """Template com margem: scale < 1 'afasta a câmera' (entram testa, queixo e contorno do rosto);
    shift_y < 0 sobe o rosto (mais testa, onde aparecem rugas horizontais)."""
    t = (ARCFACE_5PTS - 56.0) / 112.0                       # coordenadas normalizadas, centro em 0
    t = t * scale + np.array([0.5, 0.5 + shift_y], np.float32)
    return (t * size).astype(np.float32)


def iou_xywh(a, b):
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    iw = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    ih = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = iw * ih
    return inter / (aw * ah + bw * bh - inter + 1e-9)


class FaceAligner:
    def __init__(self, model_path, size=128, score_threshold=0.7, max_side=320):
        self.det = cv2.FaceDetectorYN.create(model_path, "", (320, 320), score_threshold, 0.3, 5000)
        self.size, self.max_side = size, max_side
        self.template = make_template(size)

    def detect(self, img):
        """(N, 15): x, y, w, h, 5 landmarks (x, y), score, em coordenadas da imagem ORIGINAL.
        O YuNet detecta bem rostos de ~10 a ~300 px, por isso a imagem é reduzida antes."""
        h, w = img.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
        self.det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.det.detect(small)
        if faces is None:
            return np.empty((0, 15), np.float32)
        faces[:, :14] /= s
        return faces

    def align(self, img, lm5):
        """Similaridade (rotação + escala uniforme + translação) que leva os 5 landmarks
        detectados ao template; devolve o recorte size x size já alinhado."""
        lm5 = lm5.reshape(5, 2).astype(np.float32)
        iod = np.linalg.norm(lm5[0] - lm5[1])
        iod_t = np.linalg.norm(self.template[0] - self.template[1])
        if iod > 2 * iod_t:                                   # rosto muito grande: reduz antes (anti-serrilhado)
            f = 2 * iod_t / iod
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            lm5 = lm5 * f
        M, _ = cv2.estimateAffinePartial2D(lm5, self.template, method=cv2.LMEDS)
        return cv2.warpAffine(img, M, (self.size, self.size), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

    def __call__(self, img, ref_box=None, min_iou=0.3):
        """Devolve (rosto_alinhado, deteccao) ou (None, None).
        ref_box (x, y, w, h): caixa anotada no dataset; escolhe a detecção de maior IoU com ela.
        Sem ref_box (foto 3x4 na inferência): escolhe o maior rosto."""
        faces = self.detect(img)
        if len(faces) == 0:
            return None, None
        if ref_box is None:
            i = int(np.argmax(faces[:, 2] * faces[:, 3]))
        else:
            ious = [iou_xywh(f[:4], ref_box) for f in faces]
            i = int(np.argmax(ious))
            if ious[i] < min_iou:
                return None, None
        return self.align(img, faces[i, 4:14]), faces[i]
```

</details>

<details>
<summary><b>Código: esboço de <code>src/data/preprocess_faces.py</code></b></summary>

```python
import zipfile
import cv2
import numpy as np
import pandas as pd
from src.common.face_align import FaceAligner


def crop_region(img, box, pad=1.0):
    """Quadrado de lado (1+pad)*max(w,h) em volta da caixa anotada (x0, y0, x1, y1).
    Devolve o recorte e a caixa em coordenadas do recorte, no formato (x, y, w, h)."""
    x0, y0, x1, y1 = box
    cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * (1 + pad)
    X0, Y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    X1, Y1 = int(min(img.shape[1], cx + s / 2)), int(min(img.shape[0], cy + s / 2))
    return img[Y0:Y1, X0:X1], (x0 - X0, y0 - Y0, x1 - x0, y1 - y0)


meta = pd.read_csv("data/processed/metadata.csv")
aligner = FaceAligner("models/face_detection_yunet_2026may.onnx", size=128)
zf = zipfile.ZipFile("data/raw/lagenda/lagenda_benchmark_images.zip")

paths, scores = [], []
for row in meta.itertuples():
    if row.source == "lagenda":                       # lido direto do zip; rosto pequeno em cena grande
        img = cv2.imdecode(np.frombuffer(zf.read(row.src_path), np.uint8), cv2.IMREAD_COLOR)
        region, ref = crop_region(img, (row.x0, row.y0, row.x1, row.y1))
        face, det = aligner(region, ref_box=ref)
    else:                                              # imdb_crop já é um recorte centrado no rosto
        face, det = aligner(cv2.imread(f"data/raw/imdb_crop/{row.src_path}"))
    if face is None:                                   # descarte: registrar fonte e idade
        paths.append(None)
        scores.append(np.nan)
        continue
    out = f"data/processed/faces128/{row.face_id}.jpg"
    cv2.imwrite(out, face, [cv2.IMWRITE_JPEG_QUALITY, 95])
    paths.append(out)
    scores.append(float(det[-1]))

meta["face_path"], meta["det_score"] = paths, scores
meta.to_csv("data/processed/metadata.csv", index=False)
```

</details>

### 5.6 Controle de qualidade

- Montar um mosaico com 100 rostos alinhados aleatórios por fonte e conferir: olhos na mesma altura, enquadramento parecido.
- Medir a taxa de descarte por fonte e por faixa etária. Se crianças forem mais descartadas, o balanceamento muda.
- Rostos de 40–60 px ficam borrados quando ampliados para 128 px, o que prejudica principalmente o LBP. Guardar a largura original para analisar o erro por tamanho do rosto (extra).
- Saída esperada: ~29 mil JPEGs de 128×128 (~200 MB), que cabem tranquilamente no SSD e na RAM.

**Resultado real** (`python -m src.data.preprocess_faces`, 14 processos, 46 s para 24.984 rostos):

| Taxa de descarte (%) | 0–12 | 13–17 | 18–24 | 25–39 | 40–59 | 60+ |
|---|---|---|---|---|---|---|
| IMDB | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 | 0,1 |
| LAGENDA | 2,0 | 2,1 | 2,6 | 2,3 | 1,0 | 2,7 |

- 233 descartes no total (2 no IMDB, 231 no LAGENDA), sem viés por faixa etária: o balanceamento da amostra não muda.
- Os mosaicos (`reports/figures/mosaico_*.jpg`, fora do git por conterem rostos) mostram olhos alinhados e enquadramento consistente nas duas fontes. Há raros falsos positivos do YuNet (ex.: um recorte de textura sem rosto no IMDB), mantidos como ruído de rótulo.

---

## 6. Solução A: visão computacional clássica

### 6.1 Pipeline

```
rosto 128x128 -> cinza + CLAHE -> características (LBP, HOG, LBP+HOG; Gabor como extra)
              -> StandardScaler -> PCA (128 ou 256 componentes, ajustado no treino)
              -> SVM / Random Forest / k-NN -> idade (regressão) ou classe (binário direto)
```

### 6.2 Características e sua relação com o envelhecimento

| Característica | Como funciona | Por que se relaciona com a idade | Dimensão | Custo medido |
|---|---|---|---|---|
| **LBP** (grade 8×8, P = 8, R = 1, padrões uniformes) | compara cada pixel com seus 8 vizinhos e forma um código de 8 bits; os padrões "uniformes" representam bordas, cantos, pontos e regiões lisas; um histograma de 59 bins por célula de 16×16 px | a idade aparece na **textura da pele**: lisa e uniforme na criança; linhas finas, rugas, manchas, poros e barba no adulto mudam a distribuição dos padrões. A grade guarda **onde** cada textura está (testa, olhos, boca). É invariante a mudanças monotônicas de brilho | 64 × 59 = 3.776 | 5,6 ms |
| **HOG** (células 8×8, blocos 2×2, 9 orientações) | histograma da orientação do gradiente em cada célula, normalizado por bloco | captura **forma e bordas fortes**: contorno do rosto (redondo na infância, mandíbula marcada no adulto), tamanho relativo dos olhos, sulcos e rugas profundas como bordas orientadas, barba. A normalização por bloco dá robustez à iluminação | 15 × 15 × 36 = 8.100 | 3,3 ms |
| **Gabor** (extra; 4 escalas × 8 orientações) | filtros passa-banda orientados, como as células simples do córtex visual; média e desvio da magnitude da resposta numa grade 4×4 | rugas são linhas com orientação e frequência típicas (horizontais na testa, radiais nos cantos dos olhos); pele jovem tem pouca energia em alta frequência. É a base dos *bio-inspired features* de Guo et al. (2009) | 32 × 16 × 2 = 1.024 | 19 ms |
| **Geométricas** (extra) | razões entre distâncias de landmarks (MediaPipe, 478 pontos) | **crescimento craniofacial**: na infância o crânio é grande em relação à face e o terço inferior do rosto cresce até a adolescência (Kwon & Lobo, 1994; Ramanathan & Chellappa, 2006). Razões não dependem da escala | ~10–20 | — |

**Limitações de cada característica:**

- **LBP** some com baixa resolução e compressão JPEG, porque a micro-textura é a primeira a se perder.
- **HOG** é sensível a pose e expressão.
- **Gabor** é a mais cara.
- **Geométricas** só ajudam até ~18–20 anos (os ossos param de crescer), mudam com sorriso e pose e exigem landmarks densos.

Por isso o MVP usa **LBP + HOG**: são complementares (textura + forma), baratas e diretas no scikit-image.

**Por que não SIFT/SURF** (da tabela da disciplina): foram feitos para pontos-chave esparsos e invariantes a rotação e escala, úteis para casar imagens. Em rostos já alinhados queremos descritores densos em posições fixas (SIFT denso é praticamente HOG), e o SURF é patenteado (fica no módulo *nonfree* do OpenCV). **Por que não pixels crus + PCA (Eigenfaces):** são muito sensíveis à iluminação. Podem servir como baseline de 5 minutos, se sobrar tempo.

<details>
<summary><b>Código: <code>src/classical/features.py</code> (testado)</b></summary>

```python
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def to_gray(face_bgr, size=128):
    """Cinza + CLAHE (equalização local de histograma): reduz o efeito da iluminação."""
    g = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    if g.shape[0] != size:
        g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
    return _CLAHE.apply(g)


def lbp_grid(gray, P=8, R=1, grid=8):
    """Histogramas de LBP uniforme (59 padrões para P=8) numa grade grid x grid: 64*59 = 3776 dims."""
    codes = local_binary_pattern(gray, P, R, method="nri_uniform")
    n_bins = P * (P - 1) + 3
    ch, cw = gray.shape[0] // grid, gray.shape[1] // grid
    hists = []
    for i in range(grid):
        for j in range(grid):
            cell = codes[i * ch:(i + 1) * ch, j * cw:(j + 1) * cw]
            h, _ = np.histogram(cell, bins=n_bins, range=(0, n_bins))
            hists.append(h / (h.sum() + 1e-7))
    return np.sqrt(np.concatenate(hists)).astype(np.float32)   # raiz (Hellinger): ajuda SVM e PCA em histogramas


def hog_feat(gray, cell=8):
    """HOG: 9 orientações, células cell x cell, blocos 2x2 (norma L2-Hys). 128 px com cell=8: 8100 dims."""
    return hog(gray, orientations=9, pixels_per_cell=(cell, cell), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True).astype(np.float32)


def gabor_bank(sigmas=(2, 3, 4, 6), n_theta=8, ksize=31):
    """Pares (par, ímpar) de filtros de Gabor: 4 escalas x 8 orientações."""
    bank = []
    for s in sigmas:
        lambd = s / 0.56                                  # ~1 oitava de largura de banda
        for k in range(n_theta):
            th = np.pi * k / n_theta
            even = cv2.getGaborKernel((ksize, ksize), s, th, lambd, 0.5, 0)
            odd = cv2.getGaborKernel((ksize, ksize), s, th, lambd, 0.5, np.pi / 2)
            bank.append((even - even.mean(), odd))
    return bank


def gabor_feat(gray, bank, grid=4):
    """Magnitude da resposta de cada filtro; média e desvio numa grade 4x4: 32*16*2 = 1024 dims."""
    g = gray.astype(np.float32) / 255.0
    ch, cw = g.shape[0] // grid, g.shape[1] // grid
    feats = []
    for even, odd in bank:
        mag = cv2.magnitude(cv2.filter2D(g, cv2.CV_32F, even), cv2.filter2D(g, cv2.CV_32F, odd))
        blocks = mag[:grid * ch, :grid * cw].reshape(grid, ch, grid, cw)
        feats += [blocks.mean(axis=(1, 3)).ravel(), blocks.std(axis=(1, 3)).ravel()]
    return np.concatenate(feats).astype(np.float32)
```

</details>

### 6.3 Normalização e redução de dimensionalidade (PCA)

- `StandardScaler`, depois PCA randomizado com 128 ou 256 componentes. **Ambos ajustados só no treino** e aplicados à validação e ao teste.
- **Por que reduzir:** são 3.776 a 11.876 dimensões para ~21 mil exemplos.
  - O k-NN sofre com a maldição da dimensionalidade: as distâncias ficam todas parecidas.
  - O custo do SVM RBF cresce com a dimensão.
  - Células vizinhas são muito correlacionadas, e parte das dimensões é só ruído.
- **Memória:** 21 mil × 11.876 floats ≈ 1 GB. Usar `float32` e PCA randomizado (ou `IncrementalPCA`, se faltar RAM).
- **Fluxo:** ajustar scaler + PCA uma vez por conjunto de características e salvar o resultado em `.npy`. A busca de hiperparâmetros fica só no modelo, o que é bem mais barato que refazer o PCA a cada combinação dentro de um `GridSearchCV`.
- **Extra:** LDA (discriminante de Fisher) depois do PCA ("Fisherfaces") como baseline linear, ligado ao capítulo de análise discriminante.

### 6.4 Modelos e busca de hiperparâmetros

| Modelo | Idade (regressão) | Binário direto | Grade sugerida | Intuição |
|---|---|---|---|---|
| **SVM (kernel RBF)** | `SVR` | `SVC(class_weight="balanced")` | C ∈ {1, 10, 100}; γ ∈ {⅓, 1, 3} × γ_scale; ε ∈ {1, 3} (só SVR) | margem máxima; o kernel RBF cria fronteiras não lineares; funciona bem em alta dimensão |
| **Random Forest** | `RandomForestRegressor` | `RandomForestClassifier(class_weight="balanced_subsample")` | 300 árvores; max_depth ∈ {None, 20}; min_samples_leaf ∈ {1, 5} | média de muitas árvores; robusto; dá a importância de cada característica |
| **k-NN** (IBL) | `KNeighborsRegressor` | `KNeighborsClassifier` | k ∈ {5, 15, 31, 61}; pesos uniformes ou por distância | "a idade é a média dos rostos mais parecidos"; explicável mostrando os vizinhos (liga com IBL e RBC da disciplina) |

**Procedimento:**

- Validação **fixa**: o mesmo split da Solução B, sem validação cruzada. É mais justo para a comparação e mais barato.
- Para cada combinação: treinar no treino, medir na validação (MAE na regressão, acurácia balanceada no binário) e salvar uma linha em `reports/results/val_classical.csv`, com o tempo de ajuste.
- A melhor combinação faz **uma** predição no teste, salva em `reports/predictions/<modelo>.csv` (§13.4).
- **Custo medido** com dados sintéticos de 20 mil × 256: SVC ~41 s por ajuste, SVR ~47 s, Random Forest (300 árvores) ~13 s, k-NN 0,1 ms por predição. Em dados reais o SVM pode levar alguns minutos por ajuste. Se a grade ficar lenta, faça a busca em 8 mil amostras do treino (o custo cresce com ~n²) e retreine só a melhor combinação no treino completo.

<details>
<summary><b>Código: esboço de <code>src/classical/train.py</code></b></summary>

```python
import time
import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def reduce(Xtr, Xva, Xte, n_comp=256, seed=42):
    """Padronização + PCA ajustados SÓ no treino e aplicados em validação e teste."""
    sc = StandardScaler().fit(Xtr)
    pca = PCA(n_comp, svd_solver="randomized", random_state=seed).fit(sc.transform(Xtr))
    f = lambda X: pca.transform(sc.transform(X)).astype(np.float32)
    return f(Xtr), f(Xva), f(Xte), (sc, pca)


Ztr, Zva, Zte, prep = reduce(Xtr, Xva, Xte)          # X*: features de data/processed/features/*.npy
g0 = 1.0 / (Ztr.shape[1] * Ztr.var())                  # igual ao gamma="scale" do scikit-learn
results, best = [], None
for p in ParameterGrid({"C": [1, 10, 100], "gamma": [g0 / 3, g0, 3 * g0], "epsilon": [1, 3]}):
    t = time.perf_counter()
    model = SVR(cache_size=1000, **p).fit(Ztr, age_tr)
    mae = np.abs(model.predict(Zva) - age_va).mean()
    results.append({**p, "val_MAE": mae, "fit_s": time.perf_counter() - t})
    if best is None or mae < best[0]:
        best = (mae, model)
age_pred_test = best[1].predict(Zte)                   # usado UMA vez, no fim
```

</details>

### 6.5 Experimentos da Solução A

| ID | Características | Modelo | Pergunta que responde |
|---|---|---|---|
| A1 | LBP | SVR + SVC | qual característica funciona melhor? |
| A2 | HOG | SVR + SVC | qual característica funciona melhor? |
| A3 | LBP + HOG | SVR + SVC | a fusão ajuda? |
| A4 | a melhor entre A1–A3 | Random Forest | qual classificador funciona melhor? |
| A5 | a melhor entre A1–A3 | k-NN | qual classificador funciona melhor? |
| A6 (extra) | melhor + Gabor | SVR + SVC | textura em frequência acrescenta algo? |
| A7 (extra) | melhor + geométricas | SVR + SVC | proporções ajudam nos menores? |

### 6.6 Regressão + limiar vs. binário direto

Cada experimento gera as duas versões: a regressão, com limiar τ, e o classificador binário direto. Comparar as duas pela AUC e pela acurácia balanceada responde empiricamente à pergunta de §3.2.

### 6.7 Notas de implementação (`src/classical/`)

- **Extração:** `extract_features.py` gera `lbp.npy` (24.751 × 3.776), `hog.npy` (× 8.100) e `gabor.npy` (× 1.024) em ~2,5 min com 14 processos.
- **PCA:** ajustado uma vez por conjunto de características com 256 componentes; a versão de 128 usa os 128 primeiros (os componentes são ordenados por variância), o que corta o custo pela metade. O número de componentes entra na busca como hiperparâmetro.
- **Busca do SVM** em 8.000 amostras de treino (`--search-n`), re-treino da melhor combinação no treino completo. RF e k-NN buscam no treino completo.
- **Seleção:** regressão pelo MAE de validação; binário pela acurácia balanceada de validação. A4, A5 e A6 usam a característica de menor MAE de validação em A1–A3.
- **Escore do SVC binário:** sigmoide da margem (`decision_function`). Não é uma probabilidade calibrada, mas é monotônica, o que basta para AUC e para o limiar τ calibrado na validação. RF e k-NN usam `predict_proba`.
- **Random Forest:** `max_features` = 1/3 (regressão) e √d (classificação), os padrões usuais de cada tarefa.
- **Saídas:** `reports/results/val_classical.csv` (toda a grade), `classical_best.csv` (melhor de cada experimento, tempo de re-treino, vetores de suporte), `models/<ID>-{reg,bin}.joblib` (scaler + PCA + modelo) e `reports/predictions/<ID>-{reg,bin}.csv`.
- A6 (Gabor) foi implementado; A7 (geométricas com MediaPipe) e LDA ficaram de fora.

---

## 7. Solução B: redes neurais

### 7.1 B1: CNN treinada do zero (baseline)

- **Arquitetura:** 5 blocos de [conv 3×3 → BatchNorm → ReLU] × 2 + max-pooling (16 → 32 → 64 → 128 → 256 canais), seguidos de pooling global, dropout 0,3 e uma camada linear com 1 saída (idade). São 1,2 M de parâmetros, com entrada 112×112.
- **Papel:** mostrar o que uma CNN aprende com ~21 mil rostos e nenhum conhecimento prévio. Esperamos que seja mais robusta que a Solução A, mas pior que o transfer learning e com mais overfitting.
- **Custo medido:** na GPU (RTX 3060 Laptop), ~8 s por época de 17,7 mil rostos, 30 épocas em ~4 min. Em CPU, ~2,3 min por época (~1h10 no total).
- **Por que canais estreitos no início:** uma versão com 4 blocos de 32 → 256 canais foi 3,6× mais lenta (24 ms por imagem). As primeiras camadas, em resolução cheia, dominam o custo.

### 7.2 B2: transfer learning com DINOv2 ViT-S/14

**O que é:** um backbone **genérico** de visão, o Vision Transformer pequeno (ViT-S, patch de 14 px) do DINOv2 (Oquab et al., 2024; pesos `timm/vit_small_patch14_dinov2.lvd142m`, Apache-2.0). Foi pré-treinado de forma **auto-supervisionada** (sem rótulos) em 142 M de imagens comuns; **não sabe nada de idade**. O fine-tuning com os nossos rostos é o que o especializa na tarefa. É o mesmo princípio de transfer learning de qualquer backbone pré-treinado (ImageNet, por exemplo); não usamos nenhum modelo pronto de estimativa de idade.

**Por que DINOv2 (e não MobileNetV3, a escolha original):** o plano inicial usava a MobileNetV3-Large porque tudo rodaria em CPU (§7.7). Com uma GPU disponível (RTX 3060, 6 GB), o custo deixou de ser o gargalo e trocamos o backbone por um de representação mais forte: as características auto-supervisionadas do DINOv2 transferem melhor para tarefas visuais finas, como diferenças sutis de textura e forma do rosto. Ele ainda é pequeno (~22 M de parâmetros, ~86 MB em fp32) e pode rodar no navegador (WebGPU). **A abordagem não muda:** mesmas entradas, augmentation, cabeças, perdas, fases de fine-tuning, early stopping e avaliação; muda só o backbone.

**Entrada:** 126×126 (múltiplo do patch de 14 px: 9×9 = 81 patches), a partir dos rostos alinhados de 128 px. Normalização do ImageNet, a mesma do pré-treino.

**Nova cabeça:** sobre o token de classe (384 dims): Linear(384 → 512) → GELU → Dropout(0,3) → Linear(512 → 101) no DEX, ou → 1 na regressão.

**Estratégia de fine-tuning:**

| Fase | O que treina | Taxa de aprendizado | Épocas | Por quê |
|---|---|---|---|---|
| 1. Aquecimento da cabeça | só a cabeça; backbone congelado | 1e-3 | 3 | uma cabeça aleatória gera gradientes grandes que destruiriam os pesos pré-treinados se tudo treinasse junto |
| 2. Fine-tuning parcial | os 6 últimos dos 12 blocos do transformer + LayerNorm final + cabeça (10,9 M de 21,8 M de parâmetros) | backbone 3e-5; cabeça 1e-3 | até 20, com early stopping | os blocos iniciais codificam padrões genéricos (bordas, texturas, partes) e já servem; os finais precisam se adaptar a "idade". ViTs pedem taxa menor que CNNs no ajuste fino |
| 3. Opcional | todas as camadas | 1e-5 | 3–5 | ganho marginal |

**Detalhe:** o ViT usa LayerNorm, que não tem médias móveis; a função `train_mode` (que mantém as BatchNorms congeladas em modo `eval`) continua necessária para a B1.

**Por que não outras arquiteturas:**

| Arquitetura | Motivo para não usar |
|---|---|
| MobileNetV3-Large | escolha original para CPU (§7.7); representação mais fraca que a do DINOv2 |
| ResNet-50 | mais pesada (24 M) sem ganho esperado sobre o DINOv2 |
| VGG-Face | ~140 M de parâmetros. Foi treinada para reconhecer a **mesma pessoa em idades diferentes**, ou seja, para ser parcialmente invariante à idade |
| MiVOLO e outros modelos de idade prontos | já são estimadores de idade treinados por terceiros (e com licença não comercial); usar um deles não seria o nosso modelo. O MiVOLO usa também o recorte do corpo, que uma foto 3x4 não tem |

### 7.3 DEX vs. regressão direta

| | Regressão direta (B2-reg) | DEX (B2-dex) |
|---|---|---|
| Saída | 1 número | 101 probabilidades (0 a 100 anos) |
| Predição | o próprio número | **valor esperado**: soma de k · p(k), que usa a distribuição inteira e dá precisão abaixo de 1 ano (melhor que o argmax) |
| Perda | L1, robusta a rótulos ruidosos e igual ao MAE | entropia cruzada com rótulo gaussiano (σ = 2 anos) + 0,1 · L1 no valor esperado |
| Ordem das idades | natural | garantida pelo rótulo suave: prever 17 para quem tem 18 custa menos que prever 60 |
| Incerteza | não tem | o espalhamento da distribuição; **P(≥ 18) = soma de p(k) para k ≥ 18** dá a decisão binária diretamente |
| Problemas | regressão à média; começa prevendo ~0 se o bias não for iniciado com a idade média do treino | classes raras nos extremos (90+ anos) |

- **Origem:** o DEX (Rothe, Timofte e Van Gool, 2015) venceu o ChaLearn LAP 2015 de idade aparente. Classificar em 101 classes e tirar o valor esperado foi mais estável que regredir direto. A versão com rótulo suave vem do *label distribution learning* (DLDL, Gao et al., 2017).
- **Experimento:** B2-reg e B2-dex usam o mesmo backbone, a mesma augmentation e o mesmo número de épocas. Só muda a cabeça, então a diferença mede o efeito da formulação.

<details>
<summary><b>Código: <code>src/deep/models.py</code> com CNN, DINOv2, congelamento e DEX (testado)</b></summary>

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

N_AGES = 101                                   # DEX: classes de 0 a 100 anos
AGES = torch.arange(N_AGES, dtype=torch.float32)


class SimpleCNN(nn.Module):
    """B1: 5 blocos [conv-BN-ReLU x2 + maxpool] (16..256 canais) + pooling global + FC."""
    def __init__(self, out_dim=1):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))
        chans = [3, 16, 32, 64, 128, 256]
        self.features = nn.Sequential(*[block(a, b) for a, b in zip(chans, chans[1:])])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, out_dim))

    def forward(self, x):
        return self.head(self.features(x))


class DinoV2Age(nn.Module):
    """B2: DINOv2 ViT-S/14 genérico (auto-supervisionado, sem rótulos de idade) + nova cabeça."""
    def __init__(self, head="dex", pretrained=True, img_size=126):
        super().__init__()
        import timm
        self.features = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=pretrained,
                                          num_classes=0, img_size=img_size)
        self.stages = self.features.blocks                  # 12 blocos do transformer
        self.stage_extras = [self.features.norm]             # LayerNorm final: liberada junto com os blocos
        out = N_AGES if head == "dex" else 1
        self.classifier = nn.Sequential(nn.Linear(self.features.num_features, 512), nn.GELU(), nn.Dropout(0.3),
                                        nn.Linear(512, out))

    def forward(self, x):
        return self.classifier(self.features(x))
# Regressão: iniciar o bias da última camada com a idade média do treino, ex.:
# nn.init.constant_(m.classifier[-1].bias, float(train_ages.mean()))


def freeze_backbone(m, n_trainable_blocks=0):
    """Fase 1: n=0 (só a cabeça treina). Fase 2: libera os n últimos blocos do backbone (m.stages)."""
    for p in m.features.parameters():
        p.requires_grad = False
    if n_trainable_blocks > 0:
        stages = getattr(m, "stages", m.features)
        for blk in list(stages[-n_trainable_blocks:]) + list(getattr(m, "stage_extras", [])):
            for p in blk.parameters():
                p.requires_grad = True


def train_mode(m):
    """Chamar no início de cada época: BatchNorm de camadas congeladas fica em eval
    (requires_grad=False não impede a atualização das médias móveis da BN)."""
    m.train()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d) and not mod.weight.requires_grad:
            mod.eval()


def dex_loss(logits, age, sigma=2.0, lam=0.1):
    """Entropia cruzada com rótulo gaussiano (σ anos) + λ·L1 no valor esperado."""
    ages = AGES.to(logits.device)
    target = torch.softmax(-(ages[None] - age[:, None]) ** 2 / (2 * sigma ** 2), dim=1)
    logp = F.log_softmax(logits, dim=1)
    ce = -(target * logp).sum(1).mean()
    expected = (logp.exp() * ages).sum(1)
    return ce + lam * F.l1_loss(expected, age)


@torch.no_grad()
def dex_predict(logits):
    p = logits.softmax(1)
    age = (p * AGES.to(p.device)).sum(1)       # valor esperado (DEX)
    p_adult = p[:, 18:].sum(1)                  # P(idade >= 18), direto da distribuição
    return age, p_adult
```

</details>

### 7.4 Data augmentation (só no treino)

| Transformação | Parâmetros | Motivo |
|---|---|---|
| `RandomResizedCrop` | 112 px, escala 0,8–1,0, proporção 0,9–1,1 | pequenas variações de enquadramento, escala e erros de alinhamento |
| `RandomHorizontalFlip` | p = 0,5 | o rosto é aproximadamente simétrico e a idade não muda |
| `RandomRotation` | ±10°, p = 0,5 | inclinação residual da cabeça |
| `ColorJitter` | brilho 0,3, contraste 0,3, saturação 0,2, **sem matiz** | variações de iluminação |
| `RandomGrayscale` | p = 0,1 | fotos em preto e branco |
| `GaussianBlur` | kernel 3, σ entre 0,1 e 1,0, p = 0,2 | fotos de baixa qualidade |

**O que evitar e por quê:**

- **Flip vertical e rotações grandes:** geram rostos que não existem.
- **Mudança de matiz:** altera o tom de pele, o que pode criar viés.
- **Recortes agressivos:** cortam testa e queixo, que são pistas de idade.
- **Blur ou ruído fortes:** apagam rugas e textura, ou seja, o próprio sinal.
- **Mixup/CutMix:** misturam rostos de idades diferentes, e o rótulo fica ambíguo.

<details>
<summary><b>Código: transforms (testado)</b></summary>

```python
import torch
from torchvision.transforms import v2 as T

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]     # ImageNet
train_tf = T.Compose([
    T.ToImage(),
    T.RandomResizedCrop(112, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
    T.RandomHorizontalFlip(),
    T.RandomApply([T.RandomRotation(10)], p=0.5),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    T.RandomGrayscale(p=0.1),
    T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
    T.ToDtype(torch.float32, scale=True),
    T.Normalize(MEAN, STD),
])
eval_tf = T.Compose([T.ToImage(), T.Resize(112, antialias=True),
                     T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
# As imagens devem entrar em RGB (ex.: PIL.Image.open(path).convert("RGB")), não em BGR do OpenCV.
```

</details>

### 7.5 Perda, otimizador, scheduler e early stopping

| Item | Escolha | Motivo |
|---|---|---|
| Perda | L1 (regressão); entropia cruzada com rótulo suave + 0,1 · L1 (DEX) | robustas a rótulos ruidosos; L1 otimiza diretamente o MAE |
| Otimizador | AdamW, weight decay 1e-4 | converge rápido e com pouco ajuste; decaimento de pesos desacoplado |
| Taxa de aprendizado | 1e-3 (cabeça e CNN do zero); 1e-4 (backbone pré-treinado) | taxas diferentes por grupo: o backbone pré-treinado só precisa de ajustes finos |
| Scheduler | `ReduceLROnPlateau(factor=0.3, patience=2)` sobre o MAE de validação | simples e coerente com o early stopping |
| Early stopping | paciência de 5 épocas sem melhora do MAE de validação; guarda o melhor checkpoint | evita overfitting e economiza CPU |
| Batch, épocas | 64; até 30 (B1) e 3 + 20 (B2) | cabe em 8 GB de RAM |
| DataLoader | `num_workers=4`, `persistent_workers=True` | decodificação de JPEG em paralelo |
| Reprodutibilidade | sementes fixas (`random`, `numpy`, `torch`) | resultados repetíveis |

<details>
<summary><b>Código: laço de treino com duas fases e early stopping (testado)</b></summary>

```python
import csv
import time
import torch
from src.deep.models import DinoV2Age, freeze_backbone, train_mode, dex_loss, dex_predict


def run_epoch(model, loader, loss_fn, opt=None):
    training = opt is not None
    train_mode(model) if training else model.eval()
    total, preds, ages = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, age in loader:
            out = model(x)
            loss = loss_fn(out, age)
            if training:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += loss.item() * len(x)
            preds.append(dex_predict(out)[0] if out.shape[1] > 1 else out.detach().squeeze(1))
            ages.append(age)
    preds, ages = torch.cat(preds), torch.cat(ages)
    return total / len(ages), (preds - ages).abs().mean().item()


def fit(model, train_dl, val_dl, loss_fn, param_groups, max_epochs, ckpt, log_csv, patience=5):
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.3, patience=2)
    best, bad = float("inf"), 0
    with open(log_csv, "a", newline="") as f:
        log = csv.writer(f)                    # epoch, lr, train_loss, val_loss, train_mae, val_mae, s
        for epoch in range(max_epochs):
            t0 = time.time()
            tr_loss, tr_mae = run_epoch(model, train_dl, loss_fn, opt)
            va_loss, va_mae = run_epoch(model, val_dl, loss_fn)
            sched.step(va_mae)
            log.writerow([epoch, opt.param_groups[0]["lr"], tr_loss, va_loss, tr_mae, va_mae, time.time() - t0])
            if va_mae < best - 0.01:
                best, bad = va_mae, 0
                torch.save(model.state_dict(), ckpt)
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(torch.load(ckpt))
    return best


model = DinoV2Age("dex")
freeze_backbone(model, 0)                                     # fase 1: só a cabeça
fit(model, train_dl, val_dl, dex_loss, [{"params": model.classifier.parameters(), "lr": 1e-3}],
    max_epochs=3, ckpt="models/b2_dex.pt", log_csv="reports/results/log_b2_dex.csv", patience=99)
freeze_backbone(model, 6)                                     # fase 2: 6 últimos blocos + cabeça
fit(model, train_dl, val_dl, dex_loss,
    [{"params": model.classifier.parameters(), "lr": 1e-3},
     {"params": [p for p in model.features.parameters() if p.requires_grad], "lr": 3e-5}],
    max_epochs=20, ckpt="models/b2_dex.pt", log_csv="reports/results/log_b2_dex.csv")
```

</details>

### 7.6 Curvas de treinamento

- O `fit` grava uma linha por época: época, taxa de aprendizado, perda de treino e validação, MAE de treino e validação, tempo.
- Para cada modelo, gerar `curvas_<modelo>.png` com dois painéis: perda e MAE por época (treino vs. validação), marcando as reduções da taxa de aprendizado e a época escolhida.
- **Como ler:** distância crescente entre treino e validação indica overfitting; um platô seguido de queda depois da redução da taxa mostra o scheduler funcionando; MAE de validação subindo dispara o early stopping.

### 7.7 Custo medido

**Execução completa (RTX 3060 Laptop, 6 GB; Ryzen 7 6800H).** Tempos tirados dos logs `reports/results/log_<modelo>.csv` e `train_<modelo>_s<semente>.out`, com a Solução A rodando ao mesmo tempo na CPU. Inferência em CPU, batch 1, mediana de 200 rostos do teste (`benchmark.csv`).

| Modelo | Entrada | Época (fase 1 / fase 2) | Épocas usadas | Treino total (3 sementes) | Inferência CPU (ms/rosto) | Parâmetros | Tamanho |
|---|---|---|---|---|---|---|---|
| B1: CNN do zero | 112 | 8 s | 30 | 4,0–4,1 min | 2,4 | 1,2 M | 4,8 MB |
| B2-reg: DINOv2 ViT-S/14 + regressão | 126 | 16 s / 29 s | 3 + 20 | 10,5–11,0 min | 12,3 | 21,8 M | 87 MB |
| B2-dex: DINOv2 ViT-S/14 + DEX | 126 | 16 s / 30 s | 3 + 19–20 | 10,3–10,8 min | 12,3 | 21,8 M | 87 MB |

Uma semente das três redes leva ~26 min; as 3 sementes, ~1h18. A fase 2 do DINOv2 usa ~1,1 GB de memória de vídeo (batch 64, fp32), então cabe em GPUs bem menores que a usada. Detecção + alinhamento custam mais 1,1 ms por imagem nas duas soluções. Na Solução A, a extração de características + SVM custam 8–16 ms por rosto, e a busca de hiperparâmetros de A1–A6 inteira levou ~45 min em CPU (4 threads); o re-treino final de cada SVM, 30–47 s.

**Planejamento original (CPU).** A tabela abaixo é a medição em CPU (Ryzen 7 7735HS, 8 threads, batch 64, dados sintéticos, sem contar a leitura das imagens) que motivou a MobileNetV3 no plano original, quando não havia GPU. Ficou como registro: com GPU, o custo deixou de ser o gargalo e a MobileNetV3 foi trocada pelo DINOv2 (§7.2, §10). Sem GPU, o código roda igual com `--device cpu`; a B2 levaria horas.

| Modelo | Resolução | Treino (ms/img) | Minutos por época (21 mil imagens) | Inferência, batch 1 (ms/img) | Parâmetros | Tamanho |
|---|---|---|---|---|---|---|
| B1: CNN do zero (5 blocos) | 112 | 6,8 | ~2,3 | ~4 | 1,2 M | 5 MB |
| MobileNetV3-L (plano original), fase 2 | 112 | 4,3 | ~1,4 | ~9 | 3,5 M | 14 MB |
| ResNet-50, total | 112 | 33,4 | ~11 | ~21 | 23,7 M | 95 MB |
| ResNet-50, total | 224 | 124 | ~41 | ~42 | 23,7 M | 95 MB |

### 7.8 Notas de implementação (`src/deep/`)

- Os 24.751 rostos são decodificados uma vez para a RAM (~1,2 GB, ~10 s) em vez de ler JPEG a cada época; a augmentation continua nos 4 workers do `DataLoader`.
- B1 usa regressão L1 com o bias iniciado na idade média do treino. B2 roda a fase 1 (3 épocas, só a cabeça) e a fase 2 (até 20 épocas, 6 últimos blocos do transformer), com o log das duas no mesmo `reports/results/log_<modelo>.csv` (coluna `phase`).
- O DEX salva `age_pred` (valor esperado) e `p_adult` (P(≥ 18)); na avaliação, a decisão usa `p_adult`.
- Não implementado: fine-tuning total (fase 3), Grad-CAM.
- **GPU:** `src.deep.train` usa CUDA automaticamente quando disponível (`--device cpu` força a CPU). Os workers do `DataLoader` usam `fork` no Linux para compartilhar as imagens decodificadas (o padrão do Python 3.14, `forkserver`, copiaria ~1 GB por worker).

### 7.9 Ajustes do Claude Opus nos pesos do modelo (sem retreino) e compressão

> **Autoria e uso de IA.** Os ajustes desta seção foram **propostos, implementados e executados pelo Claude Opus 5.5** (modelo de IA da Anthropic, usado como assistente de programação no Claude Code), a pedido do grupo, que pediu para a IA "ajustar os pesos do DINOv2 sem retreinar para ele ficar menor e melhor". O código (`src/deep/weight_surgery.py`, opção `--int8` de `src/web/export.py`), as escolhas de operações e os números abaixo vêm dessa sessão; a decisão de incluir o resultado no trabalho foi do grupo. Isso faz parte da **declaração de uso de IA generativa** do trabalho. O modelo resultante aparece na demo como **"Ajustada pelo Claude Opus"**, ao lado da versão **"Original"**.

Depois do treino, testamos se dava para **melhorar e encolher o B2-dex mexendo diretamente nos pesos, sem nenhuma época a mais**. Mudar valores "à mão", um a um, não funciona: são ~22 M de números e nenhum tem significado isolado. O que funciona são operações matemáticas sobre o conjunto dos pesos, cada uma escolhida **só na validação** (critério: maior AUC de P(≥ 18) sem piorar o MAE além de 0,02 ano, ou o contrário). O teste rodou uma vez, no fim. Código: `src/deep/weight_surgery.py`; tabela completa: `reports/results/ajuste_pesos.csv`.

| Operação nos pesos | O que faz | Resultado na validação |
|---|---|---|
| **Média uniforme das 3 sementes** ("model soup") | soma os pesos das sementes 42, 43 e 44 e divide por 3 | **quebra a rede**: AUC 0,935 → 0,876, MAE 4,9 → 15,0 anos. As cabeças novas partiram de sorteios diferentes, então as redes não estão "alinhadas" e a média cai fora delas. A versão gulosa (só entra quem melhora a validação) ficou com uma semente só |
| **Melhor semente na validação** | troca a semente 42 pela 44 | AUC 0,9351 → 0,9390; MAE 4,92 → 4,85 |
| **WiSE-FT** (interpolar com o DINOv2 original) | backbone = α·ajustado + (1 − α)·pré-treino, α ∈ {0,97 … 0,8} | melhor em α = 0,9: AUC 0,9407, MAE 4,82. Recuar mais (α = 0,8) melhora o AUC, mas piora a idade |
| **Reescrita da última camada** | W′ = W/T e b′ᵢ = bᵢ/T + β·i (T: temperatura; β: inclina a distribuição de idades) | T = 1,5 e β = −0,01: AUC 0,9410, MAE 4,82 |
| **Quantização em 8 bits** (`onnxruntime`, dinâmica) | pesos das camadas lineares em int8; τ recalibrados na validação com a saída quantizada | arquivo 88 → **23 MB**, mesmo AUC |

**No teste, pelo mesmo caminho da demo (ONNX, rosto 128 px):**

| | B2-dex (demo anterior) | B2-dex-aj, 8 bits (demo atual) |
|---|---|---|
| Tamanho do `age.onnx` | 88 MB | **23 MB** |
| Tempo por rosto (CPU, onnxruntime) | 8,2 ms | **5,6 ms** |
| AUC | 0,941 | **0,946** |
| Acurácia balanceada (τ_bal) | 85,0% | **85,5%** |
| Decididos na decisão em três saídas | 72,8% | **75,3%** |
| Menores aceitos / adultos barrados (três saídas) | 3,5% / 4,6% | 3,5% / 4,7% |
| Acerto entre os decididos | 94,0% | 94,2% |
| MAE | 5,13 | 5,12 |

McNemar na decisão binária (τ_bal): 247 rostos corrigidos contra 109 que pioraram, p = 2e-13. O ganho é **modesto, mas real**, e veio quase todo de escolher a melhor semente e recuar 10% em direção ao pré-treino; a reescrita da última camada quase não mudou nada. A quantização custa pouco em média, mas mexe nos casos de borda: contra o PyTorch, |Δ idade| médio de 1,1 ano (máx. 12 anos num rosto) e mesma decisão em 97,3% das imagens originais (era 99,3% em 32 bits).

As tabelas oficiais (§8.3, §16) continuam com o **B2-dex (semente 42)**, que é o resultado do protocolo de treino; o **B2-dex-aj** (`models/B2-dex-aj.pt`) é um pós-processamento feito pelo Claude Opus. **Na demo, as duas versões ficam disponíveis** no modo Rede neural (seletor "Versão da rede"): a página abre na ajustada (23 MB) e carrega a original (88 MB) só quando ela é escolhida; a escolha fica salva no navegador. Para regerar: `python -m src.deep.weight_surgery` (precisa de `models/seeds/` e `data/processed/`, que não estão no repositório) e `python -m src.web.export --model B2-dex-aj --int8`.

---

## 8. Avaliação e comparação

### 8.1 Protocolo para uma comparação justa

- Mesmo `metadata.csv`, mesmos rostos alinhados, mesmo conjunto de teste, avaliado **uma única vez**.
- Hiperparâmetros, épocas e limiares τ são escolhidos **só na validação**.
- Todos os modelos exportam predições no mesmo formato (§13.4), e um único `evaluate.py` calcula todas as métricas da mesma forma.
- Tempos medidos na mesma máquina e nas mesmas condições: CPU, batch 1, 200 imagens do teste depois de 10 de aquecimento, mediana em ms. São reportados separados (detecção + alinhamento; características + modelo) e somados.
- **Baselines triviais** dão a referência mínima: prever sempre a idade média do treino (MAE) e sempre a classe majoritária (binário).

### 8.2 Métricas

| Grupo | Métrica | Definição | Por que usar |
|---|---|---|---|
| Idade | **MAE** | média de \|ŷ − y\| | métrica padrão em estimativa de idade |
| Idade | **RMSE** | raiz da média de (ŷ − y)² | penaliza erros grandes |
| Idade | **CS(5)** | % de rostos com \|ŷ − y\| ≤ 5 anos | padrão da literatura (*cumulative score*) |
| Binária | **Acurácia balanceada** | média entre a taxa de acerto em menores e em maiores | as classes são desbalanceadas (27,7% de menores) |
| Binária | Acurácia, **F1** por classe e F1 macro | — | pedido no enunciado |
| Binária | **ROC-AUC** | não depende do limiar | compara modelos de forma justa |
| Binária | **% de menores aceitos** | menores classificados como maiores | **erro crítico** para o uso real |
| Binária | **% de adultos barrados** | maiores classificados como menores | custo de usabilidade |
| Binária | Matriz de confusão 2×2 | em τ_bal e em τ_seg | — |
| Faixas | Acurácia, F1 macro, matriz de confusão 6×6 | ŷ discretizado em 0–12, 13–17, 18–24, 25–39, 40–59, 60+ | mostra para onde vão os erros |
| Custo | Tempo de treino, ms por imagem, MB, número de parâmetros (ou de vetores de suporte) | — | viabilidade prática |

Atenção: o SVM guarda os vetores de suporte e o PCA guarda uma matriz de 256 × 11.876. O modelo clássico **não é necessariamente menor** que a rede; é preciso medir.

### 8.3 Tabelas comparativas

Copiadas de `reports/results/resultados.md` e `benchmark.csv` (semente 42; a tabela completa, com todos os A e os subgrupos, está no arquivo). Melhor A e melhor B escolhidos pela validação: **A6-bin** e **B2-dex**.

**Qualidade, no conjunto de teste (3.548 rostos), com IC de 95%:**

| ID | Modelo | MAE ↓ | RMSE ↓ | CS(5) ↑ | AUC ↑ | Acur. bal. em τ_bal ↑ | Menores aceitos em τ_bal ↓ | Adultos barrados em τ_seg ↓ |
|---|---|---|---|---|---|---|---|---|
| — | Baseline trivial | 19,30 | 22,43 | 7,1% | 0,500 | 50,0% | 100% | 0% |
| A1-reg | LBP → PCA → SVR | 10,95 | 14,40 | 31,5% | 0,817 | 73,6% | 19,5% | 58,9% |
| A2-reg | HOG → PCA → SVR | 11,23 | 14,52 | 29,7% | 0,797 | 71,8% | 24,5% | 57,5% |
| A3-reg | LBP + HOG → PCA → SVR | 10,34 [10,06; 10,63] | 13,56 | 32,9% | 0,824 | 73,4% [72,0; 75,0] | 14,6% | 56,2% |
| A3-bin | LBP + HOG → PCA → SVC | — | — | — | 0,856 | 77,4% [75,9; 78,9] | 21,3% | 55,8% |
| A4-reg | … → Random Forest | 15,05 | 18,42 | 17,5% | 0,717 | 64,9% | 35,5% | 72,0% |
| A5-reg | … → k-NN | 15,13 | 18,36 | 19,0% | 0,692 | 63,8% | 26,7% | 71,2% |
| A6-reg | LBP + HOG + Gabor → SVR | 10,16 [9,87; 10,45] | 13,36 | 33,4% | 0,827 | 74,0% [72,4; 75,6] | 18,2% | 54,7% |
| **A6-bin** | LBP + HOG + Gabor → SVC (melhor A) | — | — | — | 0,860 | 77,1% [75,7; 78,6] | 16,9% | 54,0% |
| B1 | CNN do zero (L1) | 6,17 [5,94; 6,39] | 9,01 | 57,6% | 0,914 | 82,9% [81,5; 84,3] | 14,1% | 39,7% |
| B2-reg | DINOv2 + regressão L1 | **5,11** [4,93; 5,29] | **7,51** | **64,4%** | 0,940 | **85,7%** [84,3; 87,1] | 14,9% | 32,7% |
| **B2-dex** | DINOv2 + DEX (melhor B) | 5,12 [4,93; 5,30] | 7,58 | **64,4%** | **0,941** | 84,8% [83,5; 86,1] | **12,4%** | **31,3%** |

**McNemar** (decisão em τ_bal, mesmos rostos): só A6-bin acerta em 234 rostos, só B2-dex acerta em 561; p = 8,6 × 10⁻³². A diferença entre as soluções é significativa.

**Estabilidade (Solução B, 3 sementes: 42, 43, 44; média ± desvio no teste):**

| Modelo | MAE | AUC | Acur. bal. em τ_bal | Adultos barrados em τ_seg | Decididos (3 saídas) |
|---|---|---|---|---|---|
| B1 | 6,17 ± 0,03 | 0,917 ± 0,003 | 83,0 ± 0,3% | 40,1 ± 0,5% | 64,6 ± 1,0% |
| B2-reg | 5,12 ± 0,06 | 0,941 ± 0,001 | 85,9 ± 0,2% | 33,5 ± 1,4% | 72,0 ± 0,9% |
| B2-dex | 5,07 ± 0,04 | 0,943 ± 0,002 | 85,3 ± 0,5% | 31,3 ± 2,1% | 74,2 ± 1,6% |

B2-reg e B2-dex empatam: as diferenças entre as duas cabeças são menores que a variação entre sementes. As duas superam a B1 com folga em todas as sementes.

**Decisão em três saídas (§3.3; τ_inf barra ≤ 5% dos adultos e τ_seg aceita ≤ 5% dos menores na validação):**

| Modelo | Decididos ↑ | Menores aceitos ↓ | Adultos barrados ↓ | Acerto entre os decididos ↑ |
|---|---|---|---|---|
| A6-bin | 51,6% | 4,4% | 5,7% | 89,5% |
| B1 | 65,6% | 5,0% | 5,2% | 92,1% |
| B2-reg | 72,6% | 4,7% | 4,3% | 93,9% |
| B2-dex | 73,4% | 3,5% | 4,7% | 94,0% |

Com a mesma margem de erro (~5% em cada sentido), a B2 resolve sozinha ~3 de cada 4 pessoas e manda o resto para verificação com documento; a melhor A resolve só metade.

**Custo** (inferência em CPU, batch 1; "total" soma 1,1 ms de detecção + alinhamento; treino da A = re-treino final, sem a busca):

| ID | Tempo de treino | Inferência (ms/img), modelo | Inferência (ms/img), total | Tamanho (MB) | Parâmetros ou vetores de suporte |
|---|---|---|---|---|---|
| A3-reg | 41 s | 15,3 | 16,5 | 28,0 | 14.121 VS |
| A4-reg | 16 s | 33,7 | 34,8 | 34,7 | — |
| A5-reg | 0 s | 92,5 | 93,6 | 20,1 | — |
| A6-bin | 31 s | 35,8 | 36,9 | 26,5 | 11.957 VS |
| B1 | 4,1 min (GPU) | 2,4 | 3,5 | 4,8 | 1,18 M |
| B2-reg | 10,6 min (GPU) | 12,3 | 13,4 | 87,1 | 21,76 M |
| B2-dex | 10,3 min (GPU) | 12,3 | 13,4 | 87,3 | 21,81 M |

O modelo clássico **não é menor nem mais rápido** que a rede: os SVMs guardam 12–17 mil vetores de suporte (20–28 MB), e o A6 gasta ~25 ms só nos filtros de Gabor. A B1 é a mais leve de todas.

Os números do teste vêm com **intervalo de confiança de 95% por bootstrap** (1.000 reamostragens). A diferença entre a melhor solução A e a melhor B na decisão binária é testada com o **teste de McNemar** (decisões pareadas nos mesmos rostos).

**Como as tabelas são geradas:** `python -m src.eval.evaluate` lê todos os `reports/predictions/*.csv`, acrescenta o baseline trivial e escreve:

- `reports/results/resultados.md`: as duas tabelas acima já preenchidas, o McNemar e o veredito do critério de sucesso de §16;
- `test_metrics.csv` (todas as métricas, incluindo F1 por classe e acurácia por faixa) e `test_subgroups.csv` (fonte, gênero, subconjunto frontal);
- as figuras de §8.4 em `reports/figures/`.

`python -m src.eval.benchmark` preenche a tabela de custo (`benchmark.csv`).

Detalhes: os limiares candidatos são os quantis do escore de validação (2.001 pontos), o que serve tanto para idade quanto para probabilidade. O "melhor A" e o "melhor B" são escolhidos pela acurácia balanceada **de validação** em τ_bal, nunca pelo teste.

### 8.4 Análise de erros

| Figura | O que mostra |
|---|---|
| `mae_por_faixa.png` | MAE por faixa etária, uma barra por modelo: onde cada modelo erra mais |
| `predito_vs_real.png` | dispersão de ŷ contra y com a reta identidade: regressão à média |
| `aceitacao_por_idade.png` | **% classificados como maiores em cada idade real (5–35 anos)**, uma curva por modelo e linha vertical nos 18. O ideal é um degrau nos 18; é o gráfico mais importante do trabalho |
| `confusao_binaria.png`, `confusao_faixas.png` | matrizes de confusão 2×2 (em τ_bal e τ_seg) e 6×6 |
| `roc.png` | curvas ROC de todos os modelos |
| `exemplos.png` | grade com acertos e piores erros (menores aceitos, adultos barrados), com idade real e prevista; investigar causas (pose, maquiagem, barba, borrão, rótulo errado) |
| `curvas_<modelo>.png` | curvas de treino (§7.6) |
| `decisao_tres_saidas.png` | decisão em três saídas (maior / inconclusivo / menor) por idade real, melhor A e melhor B (§3.3) |
| `mapa_oclusao.png` | **onde cada solução olha**: um quadrado cinza percorre o rosto alinhado e mede-se quanto o escore muda; média sobre 200 rostos de teste de 10–30 anos, sobre o rosto médio (não identifica ninguém). O método é o mesmo para A e B, então a comparação é justa (`src/eval/explain.py`) |

**O que o mapa de oclusão mostrou:** as duas soluções dependem mais da região central (olhos, nariz e boca). Na A6-bin a sensibilidade é concentrada entre os olhos e espalha-se pelas bordas (cabelo, fundo), coerente com características fixas numa grade. Na B2-dex ela forma uma faixa vertical do meio da testa ao queixo (olhos, nariz e boca) e quase ignora o fundo: a rede aprendeu a olhar para o rosto, não para o contexto.

Também entram:

- métricas **por fonte** (IMDB vs. LAGENDA), para detectar atalho de domínio;
- um **subconjunto frontal** (IMDB com \|yaw\| ≤ 15° e \|pitch\| ≤ 15°), que aproxima a foto 3x4;
- para a Solução A, os vizinhos mais próximos do k-NN dos casos de erro;
- para a Solução B, Grad-CAM (extra).

<details>
<summary><b>Código: <code>src/common/metrics.py</code> (testado)</b></summary>

```python
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

GROUP_EDGES = [13, 18, 25, 40, 60]                     # 0–12 | 13–17 | 18–24 | 25–39 | 40–59 | 60+
GROUP_NAMES = ["0–12", "13–17", "18–24", "25–39", "40–59", "60+"]


def age_group(age):
    return np.digitize(age, GROUP_EDGES)                # 0..5


def regression_metrics(age, pred):
    err = np.abs(pred - age)
    return {"MAE": err.mean(), "RMSE": np.sqrt(np.mean((pred - age) ** 2)), "CS5_%": 100 * np.mean(err <= 5)}


def binary_metrics(age, score, tau):
    """score = idade prevista (ou P(idade>=18)); decide 'maior' se score >= tau."""
    y, yhat = (age >= 18).astype(int), (score >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"acc_%": 100 * (tp + tn) / len(y),
            "bal_acc_%": 100 * balanced_accuracy_score(y, yhat),
            "f1_macro": f1_score(y, yhat, average="macro"),
            "auc": roc_auc_score(y, score),
            "menores_aceitos_%": 100 * fp / max(fp + tn, 1),     # erro crítico: menor -> "maior"
            "adultos_barrados_%": 100 * fn / max(fn + tp, 1)}


def tune_threshold(age, score, grid, max_minors_accepted=None):
    """Escolhe τ NA VALIDAÇÃO. Sem restrição: maximiza a acurácia balanceada.
    Com restrição (ex.: 0.05): menor τ com no máximo 5% de menores aceitos (barra menos adultos)."""
    y = age >= 18
    if max_minors_accepted is not None:
        for t in np.sort(grid):
            if np.mean(score[~y] >= t) <= max_minors_accepted:
                return float(t)
        return float(np.max(grid))
    return float(max(grid, key=lambda t: balanced_accuracy_score(y, score >= t)))


def bootstrap_ci(age, pred, metric, n=1000, seed=0):
    """IC de 95% por bootstrap no teste, ex.: metric=lambda a, p: np.abs(p - a).mean()."""
    rng = np.random.default_rng(seed)
    vals = [metric(age[i], pred[i]) for i in (rng.integers(0, len(age), len(age)) for _ in range(n))]
    return np.percentile(vals, [2.5, 97.5])

# Uso: grid = np.arange(10, 35.01, 0.25) para idade; np.linspace(0, 1, 201) para P(>=18).
# tau_bal = tune_threshold(age_val, pred_val, grid); tau_seg = tune_threshold(age_val, pred_val, grid, 0.05)
```

</details>

### 8.5 Análise de viés

- **Gênero:** os dois datasets têm M/F. Para cada modelo e gênero: MAE, acurácia balanceada, % de menores aceitos e % de adultos barrados, com IC por bootstrap. O NIST (IR 8525, 2024) encontrou, em geral, erros maiores para rostos femininos nos algoritmos comerciais avaliados; vamos verificar se o mesmo acontece aqui.
- **Fonte / domínio:** IMDB (celebridades, fotos profissionais) vs. LAGENDA (pessoas comuns).
- **Etnia:** nem o IMDB-clean nem o LAGENDA têm esse rótulo. **Extra:** usar o UTKFace como teste externo, que tem 5 grupos étnicos e também mede a generalização para outro dataset. Ressalva: os rótulos do UTKFace foram estimados pelo DEX e conferidos por uma pessoa.
- **Leitura cuidadosa:** grupos pequenos têm IC largo. Diferenças só são afirmadas quando os intervalos não se sobrepõem (ou com teste apropriado).

---

## 9. Discussão: clássica vs. redes neurais

### 9.1 Por que esperamos que as redes neurais sejam melhores

1. **Representação aprendida, não projetada.** LBP, HOG e Gabor medem pistas definidas por nós, em escalas fixas. Uma CNN aprende, a partir dos dados, quais combinações de bordas, texturas e partes do rosto se relacionam com a idade, numa hierarquia (bordas, depois texturas, depois partes). As primeiras camadas de uma CNN aprendem filtros parecidos com Gabor e detectores de borda: a rede "contém" as características clássicas e vai além delas.
2. **Invariâncias aprendidas.** Com profundidade, pooling e augmentation, a rede aprende a ignorar pose, iluminação, expressão e maquiagem. As características clássicas são invariantes só ao que foram desenhadas para ignorar: o LBP, a mudanças monotônicas de brilho; o HOG, a pequenas deformações.
3. **Escala com os dados.** O treino do SVM RBF custa de O(n²) a O(n³) e limita o tamanho do conjunto. A CNN treina com SGD em O(n) por época e continua melhorando com mais dados.
4. **Conhecimento prévio.** O transfer learning traz o que o DINOv2 aprendeu, sem rótulos, em 142 milhões de imagens comuns.
5. **Otimização de ponta a ponta.** Na Solução A só o classificador é otimizado; as características são fixas. Na B, tudo é ajustado para o objetivo (idade).
6. **Literatura.** Todo o estado da arte em idade "in the wild" é de redes profundas (DEX, MiVOLO). Os métodos manuais (BIF, AAM) tiveram bons resultados em bases controladas como FG-NET e MORPH, mas não em fotos "in the wild".

### 9.2 Onde a abordagem clássica tem vantagens

- **Pouco dado e pouca computação:** treina em minutos em CPU e funciona com centenas de exemplos.
- **Interpretabilidade:** sabemos o que cada característica mede (textura de cada região); o k-NN explica a decisão mostrando rostos parecidos; a importância de características do Random Forest mostra quais regiões pesam. Isso facilita auditoria.
- **Menos hiperparâmetros**, treino determinístico e fácil de reproduzir.
- **Didática:** liga diretamente com processamento de imagens (filtros, gradientes, histogramas).
- **Fotos controladas:** em fotos frontais e bem iluminadas (o caso 3x4), a diferença para as redes deve diminuir (hipótese H5).

### 9.3 Quadro comparativo

| Critério | Clássica (LBP/HOG + SVM) | Redes neurais (DINOv2 + DEX) |
|---|---|---|
| Dados necessários | centenas a milhares de exemplos | milhares a milhões (o transfer learning reduz a necessidade) |
| Custo de treino (medido) | ~45 min em CPU com a busca de hiperparâmetros; 30–47 s o re-treino final de cada SVM, que cresce com ~n² | 4 min (B1) e ~11 min (B2) numa GPU de notebook; horas em CPU |
| Custo de inferência em CPU (+ 1,1 ms de detecção e alinhamento em ambas) | 8–16 ms (características + SVM); 36 ms com Gabor (A6) | 2,4 ms (B1) e 12,3 ms (B2, DINOv2 ViT-S) |
| Interpretabilidade | alta | baixa (Grad-CAM ajuda) |
| Iluminação | LBP invariante a mudanças monotônicas e CLAHE ajuda, mas sombras laterais fortes atrapalham | aprende a robustez se os dados e a augmentation variarem |
| Pose | sensível: a grade assume rosto frontal alinhado | mais robusta, aprende com exemplos variados |
| Oclusão (óculos, máscara, cabelo) | estraga diretamente as células ocluídas | parcialmente robusta, depende dos dados |
| Baixa resolução e compressão | o LBP sofre muito, porque a micro-textura some | degrada, mas menos |
| Risco de atalho | menor capacidade, menos atalhos sofisticados | pode aprender atalhos (fundo, fonte da imagem, maquiagem) |

### 9.4 Hipóteses a verificar

| # | Hipótese | Como verificar |
|---|---|---|
| H1 | B2 < B1 < A em MAE; ordem inversa em AUC | tabela de §8.3 com IC por bootstrap e teste de McNemar |
| H2 | Os erros da decisão se concentram entre 13 e 25 anos; os de MAE, em 60+ (regressão à média) | `aceitacao_por_idade.png`, `mae_por_faixa.png` |
| H3 | DEX ≥ regressão direta, e P(≥ 18) do DEX dá a melhor AUC | B2-dex vs. B2-reg |
| H4 | Regressão + limiar ≥ binário direto | §6.6 |
| H5 | A Solução A perde mais em rostos não frontais e pequenos; a distância diminui no subconjunto frontal | métricas por faixa de yaw e de tamanho do rosto |
| H6 | O erro difere por gênero | §8.5 |

---

## 10. Registro de decisões

| Decisão | Escolha | Alternativas descartadas | Motivo |
|---|---|---|---|
| Formulação | idade (regressão e DEX) + limiar τ | binário direto (mantido só como comparação); faixas etárias | usa mais informação, separa o modelo da política e gera todas as métricas (§3.2) |
| Faixas de análise | 0–12, 13–17, 18–24, 25–39, 40–59, 60+ | 13–19, 20–29, … | nenhuma faixa atravessa os 18 |
| Dados | IMDB-clean + LAGENDA, ~29 mil rostos com cotas | datasets completos (~370 mil rostos); Adience; FG-NET | CPU e RAM; cotas equilibram as idades; Adience tem o grupo 15–20 |
| Imagens do IMDB | `imdb_crop` (7 GB) + filtro de IoU | imagens completas (≈ 265 GB) | SSD de 256 GB |
| Divisão | por identidade/imagem, estratificada por fonte e idade | aleatória por imagem; splits oficiais | evita vazamento de identidade; uma regra só para as duas fontes |
| Detector | YuNet (OpenCV) | Haar, dlib, MTCNN, RetinaFace | dá landmarks, é rápido e não traz dependências extras |
| Alinhamento | similaridade com 5 pontos | nenhum; afim completa; homografia | preserva proporções, que são pistas de idade |
| Resolução | 128 px (A), 112 px (B1) e 126 px (B2, múltiplo do patch de 14) | 224 px | custo; SSR-Net e C3AE estimam idade com 64×64 |
| Características (A) | LBP + HOG (Gabor como extra) | SIFT/SURF; pixels crus | descritores densos de textura e forma; SIFT/SURF são para pontos-chave |
| Redução | PCA ajustado no treino | nenhuma | custo do SVM e maldição da dimensionalidade no k-NN |
| Validação (A) | split fixo de validação | validação cruzada | mesma divisão da Solução B; mais barato |
| Backbone (B) | DINOv2 ViT-S/14 (genérico, auto-supervisionado) | MobileNetV3-Large (plano original), ResNet-50, VGG-Face, MiVOLO | com GPU, o custo deixou de ser o gargalo; DINOv2 tem representação mais forte e ainda cabe no navegador; MiVOLO já é um estimador de idade pronto (§7.2) |
| Cabeça (B) | DEX com rótulo suave e regressão L1 | regressão ordinal (CORAL), mean-variance | DEX foi pedido e dá P(≥ 18); as outras ficam como extras |
| Ponto de operação | τ_bal e τ_seg calibrados na validação | τ = 18 fixo | a regressão à média desloca o melhor limiar |
| Framework | PyTorch + timm (wheel de CPU ou CUDA) | TensorFlow/Keras | pesos pré-treinados prontos, API simples |
| Sementes (B) | 3 sementes (42, 43, 44), média ± desvio | uma única execução | mostra se a diferença entre modelos é maior que o ruído do treino |
| Decisão | três saídas (maior / inconclusivo / menor) com τ_inf e τ_seg | só binária | com ~5% de erro em cada sentido, a B2 decide 73% dos casos; o resto vai para documento (§3.3) |

**Histórico:** a B2 começou com a MobileNetV3-Large, escolhida para treinar em CPU; trocamos pelo DINOv2 ViT-S/14 porque, com uma GPU, o custo deixou de ser o gargalo (§7.2, §7.7). A abordagem (fine-tuning de um backbone genérico, mesmas cabeças, perdas e avaliação) não mudou.

---

## 11. Ética, privacidade e LGPD

**Contexto legal no Brasil:**

- **LGPD (Lei 13.709/2018).** Dado biométrico é **dado pessoal sensível** (art. 5º, II), e o tratamento de dados sensíveis exige base legal específica (art. 11). Dados de crianças e adolescentes devem ser tratados no seu **melhor interesse** (art. 14). Mesmo no uso exclusivamente acadêmico (art. 4º, II, "b"), os arts. 7º e 11 continuam valendo.
- **ECA Digital (Lei 15.211/2025, em vigor desde 17/03/2026).** Exige que serviços digitais usem mecanismos confiáveis de verificação de idade; a autodeclaração não basta, e a ANPD fiscaliza. A estimativa facial de idade é uma das tecnologias candidatas, por isso os seus erros e vieses têm consequência real.

**Riscos do sistema:**

| Risco | Exemplo |
|---|---|
| Falsa aceitação | um menor classificado como maior é exposto a conteúdo ou produto proibido |
| Falsa rejeição | um adulto é barrado; se o erro for maior para certos grupos (gênero, etnia, idade), isso vira discriminação |
| Desvio de finalidade | usar o sistema para vigilância ou perfilamento, além da verificação de idade |
| Vazamento ou reidentificação | fotos guardadas sem necessidade |
| Viés demográfico | o NIST (IR 8525, 2024) avaliou 6 algoritmos: nenhum foi melhor em tudo, e a precisão dependeu da qualidade da imagem, do sexo, da região de nascimento e da própria idade |

**Práticas deste trabalho:**

- Usar os datasets só para fins acadêmicos, respeitando os termos de cada um, e **não redistribuir imagens**. O `data/` fica no `.gitignore`: o repositório tem código, resultados e os modelos treinados (§0.1), mas nenhuma imagem do dataset. Os pesos derivam de dados de uso só acadêmico, então valem os mesmos termos: não usar fora do contexto da disciplina.
- **Não publicar rostos de menores** no repositório. No relatório, poucos exemplos e só os necessários.
- Demo com fotos dos membros do grupo **só com consentimento**: processar em memória e não salvar.
- Incluir no relatório um **cartão do modelo** (*model card*): uso pretendido (didático, não para decisão real), dados, métricas por grupo e limitações.
- **Recomendações para um uso real** (discussão): a estimativa nunca deve ser o único critério. Usar zona de incerteza com verificação alternativa (documento), revisão humana e direito de contestar. Aplicar minimização (processar localmente, descartar a imagem logo após a decisão, guardar só o resultado) e transparência sobre a taxa de erro.

---

## 12. Relação com o conteúdo da disciplina

Mapeamento das etapas do projeto na tabela de técnicas da disciplina (domínio × estágio) e no [programa de Reconhecimento de Padrões](https://www.inf.ufsc.br/~aldo.vw/patrec/programa.html):

| Etapa do projeto | Domínio × estágio na tabela | Técnica da tabela | Capítulo do programa |
|---|---|---|---|
| Cinza, CLAHE, normalização de intensidade | Valor × Filtragem e pré-processamento | transformações de escala, janelamento | — |
| Redimensionamento, suavização, blur da augmentation | Espaço × Filtragem e pré-processamento | filtros de convolução | — |
| Alinhamento geométrico (similaridade) | Espaço × Filtragem e pré-processamento | normalização geométrica | — |
| LBP | Valor/Espaço × Condicionamento; Rotulação e descrição | limiarização local dos vizinhos; características (histogramas) | Cap. 1, construção de padrões |
| HOG | Espaço × Condicionamento; Rotulação e descrição | detecção de bordas (gradiente, como Sobel); características | Cap. 1 |
| Gabor | Frequência × Filtragem; Rotulação e descrição | filtro passa-banda; reconhecimento de texturas: Gabor | — |
| PCA (e LDA, como extra) | Espaço × Rotulação e descrição | características, classificadores estatísticos | Cap. 5, estatística multivariada e análise discriminante |
| k-NN | Espaço × Rotulação e descrição | aprendizado de máquina: IBL | Cap. 1 (distâncias, vizinho mais próximo), Cap. 2 (IBL), Cap. 4 (RBC: recuperar casos parecidos) |
| SVM, Random Forest | Espaço × Rotulação e descrição | aprendizado de máquina: SVM, random forests | — |
| CNN (B1, B2) | Espaço × Rotulação e descrição | redes neurais (com filtros de convolução aprendidos) | Cap. 3, técnicas subsimbólicas, aprendizado supervisionado |
| Limiar τ e zona de incerteza | Interpretação e classificação | classificadores baseados em regras | — |

**Ponte entre as duas soluções** (bom para a apresentação): visualizar os filtros da primeira camada da B1 (`model.features[0][0].weight`) e os filtros de projeção de patches do DINOv2 (`model.features.patch_embed.proj.weight`) ao lado do banco de Gabor. As redes aprendem sozinhas detectores de borda e textura parecidos com os que a Solução A usa prontos.

---

## 13. Estrutura do repositório e execução

### 13.1 Estrutura

```
Age-Detection-Using-Computer-Vision/
├── README.md
├── Makefile                      # make setup | data | quick | train | eval
├── requirements.txt
├── .gitignore                    # data/, models/seeds/, docs/*.pdf, reports/quick/, figuras com rostos, .venv/, demo/node_modules/
├── configs/
│   ├── default.yaml              # fontes dos dados, caminhos, cotas, tamanhos, hiperparâmetros, sementes
│   └── imdb_crop_index.csv.gz    # offsets dos rostos amostrados dentro do imdb_crop.tar
├── data/                         # NÃO versionado
│   ├── raw/                      # imdb_clean/ (CSVs), imdb_crop/, lagenda/ (zip + CSV)
│   ├── interim/                  # unified.csv, sampled.csv
│   └── processed/
│       ├── metadata.csv          # 1 linha por rosto: fonte, idade, gênero, grupo, split, caminho
│       ├── faces128/             # rostos alinhados (JPEG)
│       └── features/             # características clássicas (.npy) e PCA
├── models/                       # VERSIONADO: YuNet .onnx, checkpoints .pt (B), modelos .joblib (A) (§0.1)
├── demo/                         # VERSIONADO: index.html, app.js, bg.js, theme.js, style.css, models/ (ONNX), vendor/ (ORT, three, Roboto)
├── src/
│   ├── common/
│   │   ├── config.py
│   │   ├── face_align.py         # FaceAligner: usado no dataset E na demo
│   │   ├── metrics.py
│   │   └── predictions.py        # formato único de predições (§13.4)
│   ├── data/
│   │   ├── download.py           # meta: rótulos e detector; images: só as imagens amostradas
│   │   ├── build_metadata.py     # CSV unificado (IMDB-clean + LAGENDA, filtros)
│   │   ├── sample_split.py       # cotas por idade + StratifiedGroupKFold
│   │   ├── eda.py                # histograma de idades, % de menores, gênero
│   │   └── preprocess_faces.py   # detecção + alinhamento + recorte
│   ├── classical/
│   │   ├── features.py           # LBP, HOG, Gabor
│   │   ├── extract_features.py
│   │   └── train.py              # scaler + PCA + SVM/RF/k-NN + grade
│   ├── deep/
│   │   ├── dataset.py            # Dataset + transforms
│   │   ├── models.py             # SimpleCNN, DINOv2, DEX
│   │   ├── train.py              # fases, early stopping, logs
│   │   └── weight_surgery.py     # ajustes do Claude Opus nos pesos do B2-dex, sem retreino (§7.9)
│   ├── eval/
│   │   ├── evaluate.py           # predictions/*.csv -> tabelas e figuras
│   │   └── benchmark.py          # tempo de inferência e tamanho
│   ├── web/
│   │   ├── export.py             # B -> demo/models/age-<versão>.onnx (opcional: 8 bits), com conferência de equivalência
│   │   ├── reference.py          # pipeline do app.js replicado em NumPy (conferência)
│   │   └── server.py             # serve demo/ em 127.0.0.1 + POST /api/classical (Solução A)
│   └── predict.py                # demo: foto -> idade estimada + decisão
├── docs/                         # artigos de referência (PDFs fora do git), relatório e slides
└── reports/
    ├── predictions/              # <modelo>.csv no formato comum
    ├── results/                  # métricas (CSV/Markdown), logs de treino
    └── figures/
```

### 13.2 Ambiente

```bash
make setup TORCH_INDEX=cu132   # GPU NVIDIA (usado nos resultados; o índice deve corresponder à versão de CUDA do driver)
make setup                     # alternativa só CPU (~200 MB em vez de vários GB); a Solução B fica bem mais lenta
```

`requirements.txt` (versões fixadas): `numpy`, `pandas`, `scipy`, `opencv-python`, `scikit-image`, `scikit-learn`, `matplotlib`, `tqdm`, `pyyaml`, `joblib`, `huggingface_hub`, `pyarrow` (espelhos do Hugging Face), `timm` (DINOv2), `onnx`, `onnxscript` e `onnxruntime` (exportação para a demo). O PyTorch é instalado à parte pelo `make setup`, porque o índice depende de CPU ou CUDA.

### 13.3 Ordem de execução

**Quem clona o repositório não recebe imagens** (licença do IMDB-WIKI e LGPD, §11). Cada pessoa baixa os dados das fontes originais com um comando, e o pipeline reconstrói **exatamente** a mesma amostra e o mesmo split:

```bash
git clone <repositório> && cd Age-Detection-Using-Computer-Vision
make setup
make data       # ~30–45 min, ~7 GB de download, ~8 GB de disco
make quick      # opcional: confere que tudo roda (~5 min)
make train      # ~45 min (A, CPU) em paralelo com ~26 min (B, GPU) (§13.6); rode dentro do tmux
make eval       # tabelas e figuras em reports/
```

O que `make data` faz, em ordem:

| Alvo | Comando | O que faz |
|---|---|---|
| `download-meta` | `python -m src.data.download meta` | detector YuNet, rótulos do IMDB-clean, `imdb.mat`, rótulos do LAGENDA (MD5 conferido) e índice dos espelhos, nas revisões fixadas |
| `metadata` | `python -m src.data.build_metadata` e `python -m src.data.sample_split` | CSV unificado, cotas e split; **compara com `reports/results/splits.csv`** e avisa se algo mudou |
| `download-images` | `python -m src.data.download images` | só as imagens amostradas: 9.142 do LAGENDA (6,5 GB) e 14.235 rostos do IMDB (218 MB, por faixas de bytes do `.tar`) |
| `faces` | `python -m src.data.eda` e `python -m src.data.preprocess_faces` | histograma de idades; detecção + alinhamento -> `faces128/` |
| `features` | `python -m src.classical.extract_features` | LBP, HOG e Gabor -> `features/*.npy` |

Os downloads são retomáveis: se cair, rode `make data` de novo e ele pula o que já existe. Se o servidor da ETH estiver fora do ar ou bloqueando (ele limita muitas requisições seguidas: responde a ping, mas recusa HTTP), os rostos do IMDB podem vir do espelho [systemk-ai/imdb-wiki](https://huggingface.co/datasets/systemk-ai/imdb-wiki) (config `face`, revisão fixada em `configs/default.yaml`), que guarda os mesmos arquivos do `imdb_crop` byte a byte: `python -m src.data.download images --imdb-mirror` (~5,6 GB em shards baixados e apagados um por vez; cada rosto é conferido pelo tamanho no índice), depois `make faces features`. Testado num clone limpo: o split saiu idêntico à referência e as imagens baixadas, idênticas byte a byte às originais.

Treino, avaliação e demo, um a um:

```bash
python -m src.classical.train                                   # A1..A6 (ou --exp A1 A2 ...)
python -m src.deep.train --model simplecnn --head reg           # B1
python -m src.deep.train --model dinov2 --head reg              # B2-reg
python -m src.deep.train --model dinov2 --head dex              # B2-dex
python -m src.eval.evaluate                                     # tabelas e figuras em reports/
python -m src.eval.benchmark                                    # tempo de inferência e tamanho
python -m src.predict caminho/da/foto.jpg                       # demo (melhor A e melhor B)
```

**Dividindo o trabalho no grupo:** como o split é o mesmo para todos, cada pessoa pode rodar uma parte (ex.: uma roda `make train-a`, outra `make train-b`) e depois juntar os arquivos de `reports/predictions/` e `reports/results/` numa única pasta antes do `make eval`. As predições são CSVs pequenos e podem ir para o git.

### 13.4 Convenções

- **Formato único de predições** (`reports/predictions/<modelo>.csv`): um arquivo por modelo, com todas as linhas de validação e de teste (a validação é usada para calibrar τ).

  ```
  face_id,split,source,gender,age_true,age_pred,p_adult,model
  lag_000123,test,lagenda,F,16,19.4,0.62,B2-dex
  ```

  `age_pred` fica vazio nos classificadores binários diretos; `p_adult` fica vazio nos modelos sem probabilidade.
- **Configuração** centralizada em `configs/default.yaml`, por exemplo:

  ```yaml
  seed: 42
  sampling: {min_face_px: 40, quota: {"0-12": 150, "13-25": 600, "26-100": 100}}
  split: {n_folds: 7, test_fold: 0, val_fold: 1}
  face: {size: 128, template_scale: 0.75, template_shift_y: -0.05, yunet: models/face_detection_yunet_2026may.onnx}
  classical: {lbp: {P: 8, R: 1, grid: 8}, hog: {cell: 8}, pca: [128, 256]}
  deep: {input: 112, batch: 64, lr_head: 1.0e-3, patience: 5,
         dinov2: {input: 126, unfreeze_blocks: 6, lr_backbone: 3.0e-5}}
  decision: {adult_age: 18, max_minors_accepted: 0.05, max_adults_blocked: 0.05}
  ```

- **Versionamento:** código, configurações, `splits.csv` (`face_id`, `split`), predições, métricas, figuras sem rostos individuais e os **modelos finais** (`models/`, `demo/models/`, `demo/vendor/`), para que ninguém precise retreinar (§0). Nada de imagens do dataset nem de características (`.npy`) no git.

### 13.5 Modo rápido (teste do pipeline)

Com `QUICK=1`, os treinos usam 2.000 rostos de treino, 500 de validação e 500 de teste, uma única combinação de hiperparâmetros, PCA de 64 componentes e 1 época por fase. As saídas vão para `reports/quick/` e `models/quick/` e não sobrescrevem os resultados completos. Serve só para verificar que tudo roda; **os números não têm valor como resultado**.

```bash
export QUICK=1
python -m src.classical.train
python -m src.deep.train --model simplecnn --head reg
python -m src.deep.train --model dinov2 --head reg
python -m src.deep.train --model dinov2 --head dex
python -m src.eval.evaluate && python -m src.eval.benchmark
unset QUICK
```

Tempo medido (versão anterior, em CPU): ~3 min de treino para os 15 modelos, mais ~2 min de avaliação.

### 13.6 Treinos completos

Rodam numa sessão que não caia (`tmux`, `screen` ou `nohup`). Tempos medidos (Ryzen 7 6800H + RTX 3060 Laptop):

| Etapa | Tempo medido |
|---|---|
| `src.classical.train` (A1–A6, grades completas, CPU, 4 threads) | ~45 min; roda em paralelo com a B, que usa a GPU |
| B1 (30 épocas, GPU) | ~4 min por semente |
| B2-reg e B2-dex (3 + até 20 épocas cada, GPU) | ~10,5–11 min cada, por semente |
| `evaluate` + `benchmark` + `explain` + exportação web | ~18 min (a oclusão da A, em CPU, é a parte lenta) |

Exemplo, com a A na CPU em paralelo com a B na GPU, e as 3 sementes da B (as sementes ≠ 42 vão para `seeds/` e só entram na tabela de média ± desvio):

```bash
tmux new -s treino
OMP_NUM_THREADS=4 python -u -m src.classical.train > reports/results/train_classical.out 2>&1 &
for seed in 42 43 44; do
  python -u -m src.deep.train --model simplecnn --head reg --seed $seed > reports/results/train_B1_s$seed.out 2>&1
  python -u -m src.deep.train --model dinov2 --head reg --seed $seed > reports/results/train_B2-reg_s$seed.out 2>&1
  python -u -m src.deep.train --model dinov2 --head dex --seed $seed > reports/results/train_B2-dex_s$seed.out 2>&1
done
wait
python -m src.eval.evaluate && python -m src.eval.benchmark && python -m src.eval.explain
python -m src.web.export        # modelo da demo (§13.7)
```

Em outra máquina, o caminho padrão é `make setup && make data` (§13.3). Para pular o download, basta copiar `data/processed/` (metadata + `faces128/` + `features/`, 1,5 GB) e `models/face_detection_yunet_2026may.onnx`. Os treinos e o `evaluate` só usam isso. O `benchmark` mede também a detecção nas imagens originais, então precisa de `data/raw/imdb_crop/` e `data/raw/lagenda/images/`.

### 13.7 Demo local (rede no navegador, clássica em Python; nada sai do computador)

A pasta `demo/` é a interface da demo: minimalista, com Roboto, área para soltar a foto, tema claro/escuro, layout que cabe numa tela sem rolagem e um fundo animado leve em `three.js` (um shader de tela cheia em resolução reduzida, a ~30 quadros/s, cuja cor acompanha a decisão; gradiente em CSS quando não há WebGL). Um seletor escolhe a abordagem: **Rede neural** (melhor B), **Clássica** (melhor A) ou **Comparar** (as duas sobre o mesmo rosto). Para cada uma, mostra a decisão em três saídas, a idade estimada, P(≥ 18) e onde o escore cai entre τ_inf e τ_seg.

- **Detecção, alinhamento e rede neural rodam no navegador**, com `onnxruntime-web` (WebGPU quando o navegador expõe a GPU; WASM na CPU como reserva).
- **A Solução A roda em Python no próprio computador** (`src/web/server.py`, preso a 127.0.0.1): ela depende do mesmo código do treino (LBP, HOG, Gabor, PCA, SVM), então o navegador manda só o rosto alinhado de 128×128 para o servidor local, que devolve a probabilidade (A6-bin) e a idade (A6-reg). O recorte não é salvo nem registrado. Conferido: o resultado pelo servidor é idêntico ao do `src.predict`.
- A política de segurança da página (`Content-Security-Policy: connect-src 'self'`) só permite falar com a própria origem, e a página mostra as requisições feitas depois de carregar. Sem o servidor Python (por exemplo, com a pasta servida como site estático), a demo funciona só no modo rede neural.

```bash
make serve-demo   # http://localhost:8000 (python -m src.web.server); basta isso, tudo já está no repositório
make web          # só para regerar: npm ci + copia ORT, three e Roboto para demo/vendor/ + exporta as duas versões da rede (original e ajustada pelo Claude Opus, §7.9) para demo/models/ e confere a equivalência
```

- `src/web/export.py` coloca o redimensionamento, a normalização e o softmax **dentro** do grafo ONNX, e confere (1) ONNX vs. PyTorch nos rostos de teste (|Δ idade| médio 0,17 ano) e (2) o pipeline da demo vs. o do treino nas imagens originais (mesma decisão em 99,3%; `src/web/reference.py` replica em NumPy a lógica do `app.js`).
- A decodificação do YuNet no JavaScript é a mesma do `cv2.FaceDetectorYN` (conferido: mesmos rostos e landmarks). O alinhamento usa mínimos quadrados em vez do LMEDS do OpenCV; a diferença está no item (2) da conferência.
- Os pesos (`demo/models/`) e as bibliotecas (`demo/vendor/`) estão no git para a demo rodar sem `npm` e sem exportar nada. Derivam de dados de uso só acadêmico (§11).
- **Limites:** é um protótipo. Um modelo que roda no cliente pode ser extraído ou ter o resultado adulterado; um uso real exigiria atestação e prova de vida.

---

## 14. Checklist de implementação

Legenda: [x] feito e executado com os dados reais; [ ] não feito.

**Etapa 0: ambiente**
- [x] Criar `.venv`, instalar o PyTorch (CPU ou CUDA) e o `requirements.txt`
- [x] Criar a estrutura de pastas e o `.gitignore`
- [x] Baixar o `face_detection_yunet_2026may.onnx` para `models/` e testar o `FaceAligner`

**Etapa 1: dados**
- [x] CSVs do IMDB-clean
- [x] `imdb_crop.tar` + `imdb.mat` (via `imdb_meta.tar`)
- [x] `lagenda_annotation.csv`; imagens dos espelhos no Hugging Face no lugar do zip (§4.7)

**Etapa 2: metadados, amostragem e divisão**
- [x] `build_metadata.py`: unificar colunas; filtrar o LAGENDA (`age != -1`, `face_x0 != -1`); filtro de IoU do IMDB; largura do rosto ≥ 40 px
- [x] Análise exploratória: histograma de idades por fonte, % de menores, gênero (`eda.py`)
- [x] `sample_split.py`: cotas, `StratifiedGroupKFold`, conferir proporções e ausência de vazamento
- [x] Congelar `metadata.csv` e salvar `splits.csv`

**Etapa 3: pré-processamento**
- [x] `preprocess_faces.py` (LAGENDA com região 2×; IMDB pelo maior rosto)
- [x] Mosaico de controle de qualidade e taxa de descarte por fonte e idade

**Etapa 4: avaliação comum**
- [x] `metrics.py` e `evaluate.py` (tabelas + figuras de §8.4)
- [x] Baselines triviais (idade média e classe majoritária)

**Etapa 5: Solução A**
- [x] Extrair e salvar LBP, HOG e Gabor
- [x] Scaler + PCA no treino; A1–A3 (SVR + SVC) e escolha da característica; A4 (RF) e A5 (k-NN)
- [x] Predições no formato comum
- [x] (extra) A6 Gabor
- [ ] (extra) A7 geométricas

**Etapa 6: Solução B**
- [x] `Dataset` + `DataLoader` com augmentation
- [x] B1 (CNN do zero), B2-reg e B2-dex (fases 1 e 2)
- [x] Curvas de treino e predições no formato comum

**Etapa 7: comparação**
- [x] τ_bal e τ_seg na validação; métricas no teste com IC por bootstrap; McNemar
- [x] MAE por faixa, aceitação por idade, matrizes de confusão, ROC, exemplos
- [x] Viés por gênero e por fonte; subconjunto frontal
- [ ] (extra) UTKFace
- [x] Benchmark de tempo e tamanho

**Etapa 7b: extras implementados**
- [x] Decisão em três saídas (τ_inf, τ_seg), tabela e figura (§3.3)
- [x] Repetições da Solução B com 3 sementes: média ± desvio (§13.6)
- [x] Mapas de sensibilidade à oclusão do melhor A e do melhor B (`src/eval/explain.py`, §8.4)
- [x] Demo no navegador com WebGPU, sem enviar a foto (`demo/`, §13.7)

**Etapa 8: relatório e demo**
- [x] Números finais em §8.3 e §16
- [ ] Cartão do modelo; relatório em PDF, pôster e vídeo (com a declaração de uso de IA generativa)
- [x] `predict.py`
- [ ] Slides

---

## 15. Referências

**Datasets e estado da arte**
- Kuprashevich, M.; Tolstykh, I. *MiVOLO: Multi-input Transformer for Age and Gender Estimation*. arXiv:2307.04616, 2023. Código e LAGENDA: <https://github.com/WildChlamydia/MiVOLO>
- Lin, Y. et al. *FP-Age: Leveraging Face Parsing Attention for Facial Age Estimation in the Wild*. arXiv:2106.11145, 2021 (IMDB-clean). <https://github.com/yiminglin-ai/imdb-clean>
- Rothe, R.; Timofte, R.; Van Gool, L. *DEX: Deep EXpectation of Apparent Age from a Single Image*. ICCV Workshops, 2015; e *Deep Expectation of Real and Apparent Age from a Single Image Without Facial Landmarks*. IJCV, 2018 (IMDB-WIKI). <https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/>
- Gao, B.-B. et al. *Deep Label Distribution Learning with Label Ambiguity*. IEEE TIP, 2017.
- Zhang, Z.; Song, Y.; Qi, H. *Age Progression/Regression by Conditional Adversarial Autoencoder*. CVPR, 2017 (UTKFace). <https://susanqq.github.io/UTKFace/>
- Agustsson, E. et al. *Apparent and Real Age Estimation in Still Images with Deep Residual Regressors on APPA-REAL Database*. FG, 2017.
- Eidinger, E.; Enbar, R.; Hassner, T. *Age and Gender Estimation of Unfiltered Faces*. IEEE TIFS, 2014 (Adience).
- Yang, T.-Y. et al. *SSR-Net: A Compact Soft Stagewise Regression Network for Age Estimation*. IJCAI, 2018; Zhang, C. et al. *C3AE: Exploring the Limits of Compact Model for Age Estimation*. CVPR, 2019.

**Visão clássica**
- Ojala, T.; Pietikäinen, M.; Mäenpää, T. *Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns*. IEEE TPAMI, 2002.
- Ahonen, T.; Hadid, A.; Pietikäinen, M. *Face Description with Local Binary Patterns: Application to Face Recognition*. IEEE TPAMI, 2006.
- Dalal, N.; Triggs, B. *Histograms of Oriented Gradients for Human Detection*. CVPR, 2005.
- Guo, G. et al. *Human Age Estimation Using Bio-Inspired Features*. CVPR, 2009.
- Kwon, Y. H.; Lobo, N. V. *Age Classification from Facial Images*. CVPR, 1994.
- Ramanathan, N.; Chellappa, R. *Modeling Age Progression in Young Faces*. CVPR, 2006.
- Zuiderveld, K. *Contrast Limited Adaptive Histogram Equalization*. Graphics Gems IV, 1994.

**Redes neurais e detecção**
- Oquab, M. et al. *DINOv2: Learning Robust Visual Features without Supervision*. TMLR, 2024.
- Howard, A. et al. *Searching for MobileNetV3*. ICCV, 2019 (backbone do plano original).
- Wu, W.; Peng, H.; Yu, S. *YuNet: A Tiny Millisecond-level Face Detector*. Machine Intelligence Research, 2023. Modelo: <https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet>
- Selvaraju, R. R. et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. ICCV, 2017.

**Ética e regulação**
- NIST IR 8525. *Face Analysis Technology Evaluation: Age Estimation and Verification*, 2024. <https://www.nist.gov/publications/face-analysis-technology-evaluation-age-estimation-and-verification>
- Brasil. Lei nº 13.709/2018 (Lei Geral de Proteção de Dados).
- Brasil. Lei nº 15.211/2025 (Estatuto Digital da Criança e do Adolescente, "ECA Digital").

**Disciplina**
- Programa de Reconhecimento de Padrões (UFSC): <https://www.inf.ufsc.br/~aldo.vw/patrec/programa.html>

**Artigos em `docs/`** (PDFs fora do git)
- Ren, S. et al. *Out of the box age estimation through facial imagery: A Comprehensive Benchmark of Vision-Language Models vs. out-of-the-box Traditional Architectures*. arXiv:2602.07815v3, 2026.
- Athar, S. et al. *Facial Age Estimation for Age Fraud Detection in National ID Systems*. arXiv:2609.05638v1, 2026.

---

## 16. Conclusão: a abordagem clássica deu certo?

> **Resposta: não.** Com os dados completos, o melhor modelo clássico (A6-bin, LBP + HOG + Gabor → SVC) teve 77,1% de acurácia balanceada e barrou 54,0% dos adultos no ponto de segurança; o critério pedia ≥ 80% e ≤ 30%. Nenhum modelo A atingiu o critério. A melhor rede (B2-dex) passou na primeira condição (84,8%) e chegou perto da segunda (31,3%).

### 16.1 Critério (fixado antes de olhar o teste)

A Solução A "dá certo" se o **melhor modelo A**, escolhido pela validação, atingir no teste **as duas** condições:

1. **acurácia balanceada ≥ 80%** no limiar τ_bal;
2. **no máximo 30% de adultos barrados** no ponto de segurança τ_seg (o limiar que deixa passar no máximo 5% dos menores na validação).

A primeira mede se o modelo separa as classes. A segunda mede se ele é **utilizável** como verificação de idade: barrar menores sem barrar a maioria dos adultos. O `evaluate.py` aplica o critério automaticamente.

### 16.2 Resultados

Teste completo (3.548 rostos), veredito automático do `evaluate.py` (tabelas completas em §8.3):

| Modelo | AUC | Acur. bal. em τ_bal (critério ≥ 80%) | Adultos barrados em τ_seg (critério ≤ 30%) | τ_bal |
|---|---|---|---|---|
| A3-reg (LBP+HOG → SVR) | 0,824 | 73,4% | 56,2% | 30,9 anos |
| A6-reg (LBP+HOG+Gabor → SVR) | 0,827 | 74,0% | 54,7% | 29,0 anos |
| **A6-bin (LBP+HOG+Gabor → SVC), melhor A na validação** | 0,860 | **77,1%** ✗ | **54,0%** ✗ | P = 0,57 |
| A4-reg (Random Forest) | 0,717 | 64,9% | 72,0% | 31,2 anos |
| A5-reg (k-NN) | 0,692 | 63,8% | 71,2% | 38,4 anos |
| B1 (CNN do zero) | 0,914 | 82,9% | 39,7% | 20,2 anos |
| B2-reg (DINOv2 + regressão) | 0,940 | 85,7% | 32,7% | 19,3 anos |
| B2-dex (DINOv2 + DEX), melhor B na validação | 0,941 | 84,8% | 31,3% | P = 0,74 |

Veredito: **NÃO DEU CERTO** para a Solução A. A diferença para a B é significativa (McNemar, p = 8,6 × 10⁻³²), e se repete nas 3 sementes (§8.3). A ordem esperada na hipótese H1 se confirmou: B2 < B1 < A em MAE (5,1 < 6,2 < 10,2 anos) e a ordem inversa em AUC.

Nenhuma solução fica perfeita perto dos 18 anos: mesmo a B2 barra ~31% dos adultos para aceitar no máximo 5% dos menores, e por isso a forma de uso recomendada é a decisão em três saídas (§3.3), em que a B2 decide sozinha ~73% dos casos com ~4–5% de erro em cada sentido.

*Registro:* no modo rápido (2 mil rostos, 1 época, versão anterior com MobileNetV3), o melhor A tinha 67% de acurácia balanceada e a B, 73%, sem diferença significativa (p = 1). Com os dados completos, a A subiu ~10 p.p. e a B ~12 p.p., e a separação ficou clara.

### 16.3 Por que a abordagem clássica não deve dar certo

1. **O sinal perto dos 18 anos é fraco, e as características manuais medem outra coisa.** Entre 16 e 20 anos o crânio já parou de crescer e a pele ainda não envelheceu (§3.4). LBP e HOG captam rugas, poros, barba e contorno do rosto, que separam bem crianças de idosos, mas quase não mudam entre 16 e 20. Em fotos "in the wild", a variação de pose, luz, expressão, maquiagem e compressão nessas mesmas características é maior que a variação por idade.
2. **Regressão à média.** Os τ_bal dos regressores clássicos ficaram entre 29 e 38 anos (o ideal seria ~18). Os modelos comprimem as previsões para o centro: um rosto de 15 anos e um de 22 recebem idades previstas parecidas, por volta de 25–30. As redes (τ_bal de 19,3 na B2-reg e 20,2 na B1) comprimem bem menos (`predito_vs_real.png`).
3. **Perda de informação no PCA.** Com 256 componentes, o PCA guarda só 47,8% da variância do LBP. O resto, muitas vezes micro-textura, é justamente onde estaria a diferença sutil entre um rosto de 17 e um de 19 anos. Sem PCA, porém, o SVM e o k-NN ficam inviáveis (§6.3).
4. **Ponto de segurança caro.** O critério 2 exige que as distribuições de escore de menores e adultos quase não se sobreponham na cauda. Com AUC de 0,69–0,86 nos modelos A, a sobreposição é grande, e qualquer limiar que barre 95% dos menores barra também a maioria dos adultos jovens.
5. **A literatura aponta na mesma direção.**
   - Ren et al. (2026, `docs/2602.07815v3.pdf`) compararam 34 modelos em 8 bases: a maioria dos modelos especializados **profundos** aceita como adultos de 39% a 100% dos menores no limiar de 18 anos; o melhor deles (MiVOLO) aceita 21,2%. Os métodos com características manuais (AAM, BIF) só aparecem como trabalhos anteriores, já superados.
   - Athar et al. (2026, `docs/2609.05638v1.pdf`) chegam a 0,4% de adultos barrados com 1% de menores aceitos em τ = 18, mas com um transformer (SwinFace) treinado em 1,45 milhão de rostos. Eles também mostram que o alinhamento por similaridade (o mesmo "warp affine" de 5 pontos usado aqui, §5.3) é um dos principais fatores de qualidade (MAE de 3,77 sem alinhamento contra 2,94 com). Ou seja, nosso pré-processamento já segue a prática deles. O que falta à Solução A é a representação aprendida e a escala de dados.
6. **Limitação dos nossos dados.** O espelho do LAGENDA tem poucos adolescentes (1.016 rostos de 13–17 anos, §4.7). Isso prejudica as duas soluções, mas pesa mais na clássica, que não aproveita conhecimento prévio de um pré-treino.

### 16.4 Onde a clássica ainda tem valor

- É rápida para treinar (30–47 s o re-treino de cada SVM; ~45 min com toda a busca) e roda em 9–16 ms por rosto com SVM, sem GPU, e é auditável: o k-NN mostra os rostos parecidos e o Random Forest mostra quais regiões pesam.
- Serve como **baseline** e como explicação didática do problema: a comparação com B mostra, com números, o ganho de aprender a representação (§9).
- Pode ajudar como **primeiro filtro** numa zona de incerteza (§3.3): decidir os casos fáceis (crianças pequenas, idosos) e mandar a faixa de 13–25 anos para um modelo neural ou para verificação de documento. Essa é a mesma lógica de triagem que Athar et al. usam (o modelo não decide sozinho; casos duvidosos vão para revisão humana).

### 16.5 Resumo

O treino completo confirmou a resposta preliminar pelos motivos de §16.3: a Solução A separa crianças de adultos (AUC 0,86), mas não separa 15 de 22 anos com segurança. A figura principal é `aceitacao_por_idade.png`: as curvas da B (B1, B2) ficam perto de 0% até os 13 anos e sobem de ~20% aos 15 para ~80% aos 25–28, enquanto as da A aceitam 10–45% das crianças e ficam entre 25% e 50% até os 30 anos. Nenhuma tem o degrau ideal nos 18: entre 14 e 17 anos, mesmo a B2 aceita 20–40% em τ_bal, o que motiva o ponto de segurança e a zona inconclusiva. O mapa de oclusão (§8.4) mostra que a rede concentra a atenção no próprio rosto.
