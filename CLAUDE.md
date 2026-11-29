# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Trabalho da disciplina de Reconhecimento de Padrões: dada uma foto de rosto, decidir se a pessoa tem 18 anos ou mais. Compara a **Solução A**, de visão clássica (LBP/HOG/Gabor → PCA → SVM/RF/k-NN, modelos A1–A6), com a **Solução B**, de aprendizado profundo (B1: CNN do zero; B2: DINOv2 ViT-S/14 com fine-tuning, cabeça de regressão `B2-reg` ou DEX `B2-dex`). O README é o documento do trabalho (plano, métodos, resultados e conclusões, em português). Código, comentários, README e commits ficam em português. O código (incluindo Makefile, `.gitignore` e `requirements.txt`) **não cita o README** nem seções dele (`§N.M`): os comentários se explicam sozinhos.

## Comandos

Python 3.14 em `.venv/`. Rode sempre da raiz do repositório, porque os caminhos de `configs/default.yaml` são relativos a ela e os módulos são chamados como `python -m src....`.

```bash
make setup                      # .venv + PyTorch CPU + requirements (GPU: make setup TORCH_INDEX=cu132)
make serve-demo                 # demo em http://localhost:8000 (src.web.server)
.venv/bin/python -m src.predict foto.jpg [--model B2-dex A6-bin] [--tres] [--seguro]

make data                       # baixa IMDB-clean + espelho HF do LAGENDA e gera data/processed/ (~30–45 min, ~7 GB)
make train-a                    # Solução A (CPU, ~45 min); só alguns: python -m src.classical.train --exp A1 A3
python -m src.deep.train --model dinov2 --head dex [--seed 43] [--epochs N] [--device cpu]
make eval                       # evaluate + benchmark + explain -> reports/
make web                        # npm ci, recopia demo/vendor/ e reexporta as duas versões da rede para demo/models/
python -m src.deep.weight_surgery   # gera B2-dex-aj (precisa de models/seeds/ e data/processed/)
```

Não há testes automatizados nem linter. Para conferir uma mudança: `python -m py_compile`, `src.predict` numa foto ou a demo com os modelos já versionados. O `src.web.export` confere, ao exportar, que o ONNX reproduz o PyTorch e que o pipeline do navegador reproduz o do treino.

Os treinos precisam de `data/processed/`, que não está no repositório (licença e LGPD). Num clone novo só dá para usar os modelos prontos.

## Arquitetura

**Fluxo de dados** (Makefile, na ordem): `src/data/download` → `build_metadata` → `sample_split` (cotas por fonte e idade e divisão 5:1:1 com `StratifiedGroupKFold` por identidade; split fixo pela semente) → `eda` + `preprocess_faces` (YuNet + alinhamento por similaridade de 5 pontos em `src/common/face_align.py`, rostos 128×128 em `data/processed/faces128`) → `src/classical/extract_features` (`.npy` em `data/processed/features`).

**Treino → predições → avaliação.** Os dois treinos (`src/classical/train.py`, `src/deep/train.py`) salvam o modelo em `models/` e escrevem `reports/predictions/<modelo>.csv` num **formato único** (`src/common/predictions.py`: `face_id,split,source,gender,age_true,age_pred,p_adult,model`, com linhas de validação e teste). O `src/eval/evaluate.py` lê todo `*.csv` no topo de `reports/predictions/` e trata todos os modelos do mesmo jeito. Por isso, um modelo novo só precisa salvar esse CSV.

**Protocolo de avaliação (não quebrar):** os limiares τ_bal (máxima acurácia balanceada), τ_seg (≤ 5% de menores aceitos) e τ_inf (decisão em três saídas: maior / menor / inconclusivo) são escolhidos **só na validação**; o teste é avaliado uma vez. O escore da decisão é `p_adult` quando existe (DEX e binários `-bin`), senão a idade prevista. As métricas e grades de limiar ficam em `src/common/metrics.py`.

**`reports/results/test_metrics.csv` é a fonte da verdade em tempo de execução.** `src.predict`, `src.web.server`, `src.web.export` e `src.eval.explain` leem dele os limiares e escolhem o "melhor A" e o "melhor B" pela coluna `val_bal_acc_%`. Retreinar sem rodar o `evaluate` deixa os τ desatualizados.

**Sementes e variantes ficam fora da tabela principal.** `--seed` diferente da do config grava modelos e predições em subpastas `seeds/` (`models/seeds/` fica fora do git), que só entram na tabela de média ± desvio. O `B2-dex-aj` (pesos ajustados sem retreino, README §7.9, feito pelo Claude Opus a pedido do grupo e declarado como uso de IA generativa) grava em `reports/predictions/ajuste/`. As tabelas oficiais usam o `B2-dex` (semente 42).

**Demo (`demo/`, `src/web/`).**
- A Solução B roda **no navegador** (`demo/app.js` + onnxruntime-web). O JavaScript refaz em JS a detecção YuNet (decodificação + NMS) e o alinhamento.
- `src/web/reference.py` é a mesma lógica em NumPy, usada pelo `export.py` para conferir a equivalência. Ao mexer no alinhamento, mantenha `face_align.py`, `reference.py` e `app.js` iguais.
- O ONNX exportado (`demo/models/age-<versão>.onnx`) recebe o rosto alinhado RGB 128×128 (0–255); redimensionamento, normalização e softmax ficam dentro do grafo. O `demo/models/config.json` guarda, por versão, arquivo, τ e MAE. Exportar uma versão atualiza só a entrada dela.
- A Solução A roda no `src.web.server` (só em 127.0.0.1): o navegador envia o recorte de 128×128 para `/api/classical`. Servida por um servidor estático, a demo fica só com a rede.
- `demo/vendor/` é copiado do npm pelo `make web` e versionado, para a demo rodar sem npm.

**Entregas (`entregas/`).** Slides (Beamer 16:9), relatório e pôster A1 em LaTeX (`make -C entregas`). Slides e pôster usam LuaLaTeX com Roboto e Material Design (precisam do pacote `luaotfload`, em `texlive-luatex`). O relatório fica no **visual padrão do LaTeX** (classe `article`, fonte padrão, sem cores nem cartões), compilado com `pdflatex` + `bibtex` (citações ABNT do abnTeX2); ele não carrega `comum/material.tex`. Fontes Roboto e Material Icons em `entregas/fontes/`; tema Material Design 2 compartilhado em `entregas/comum/material.tex`; nomes, disciplina e links (vídeo, Google Slides) só em `entregas/comum/dados.tex` (link vazio aparece no PDF como etiqueta “pendente”). As figuras vêm de `entregas/figuras/gerar_figuras.py`, que lê `reports/` e gera PDFs vetoriais em três tamanhos (relatório, slides, pôster). O `slides.pptx` é gerado do PDF por `entregas/slides/gerar_pptx.py` (imagens por slide, para importar no Google Slides). Nos slides e no pôster não se usa modo matemático (a Roboto não tem fonte matemática): as fórmulas ficam em texto. No relatório, elas usam modo matemático normal.

## Restrições do repositório

- **Nenhuma imagem de rosto no git** (podem ser de menores; README §11): `data/`, `reports/figures/exemplos*` e `reports/figures/mosaico*` ficam no `.gitignore`. Figuras versionadas só mostram agregados (o mapa de oclusão usa o rosto médio). A demo não pode salvar nem enviar a foto para fora do computador.
- **Modelos versionados sem Git LFS:** nenhum arquivo pode passar de 100 MB.
- Os `.joblib` dependem de scikit-learn 1.9.1; mude `requirements.txt` com cuidado.
- O critério de sucesso da Solução A (≥ 80% de acurácia balanceada em τ_bal **e** ≤ 30% de adultos barrados em τ_seg) foi fixado antes dos resultados (§16). Não mude o critério sem consultar o grupo; desvios do plano original ficam documentados no README (§4.7).
- Os artigos de referência (`docs/*.pdf`) não são redistribuídos.
