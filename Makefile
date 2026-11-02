# Pipeline completo. Uso típico:
#   make setup        # ambiente virtual + dependências (PyTorch só CPU)
#   make data         # baixa os dados das fontes originais e prepara rostos + características (~30–45 min)
#   make quick        # testa o pipeline inteiro em poucos minutos (QUICK=1, saídas em reports/quick/)
#   make train        # treinos completos das Soluções A e B (horas em CPU; rode dentro do tmux)
#   make eval         # tabelas, figuras e benchmark em reports/

PY ?= .venv/bin/python
THREADS ?= 8

.PHONY: help setup data download-meta metadata download-images faces features \
        train train-a train-b eval quick clean-quick

help:
	@sed -n '1,7p' Makefile

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
	.venv/bin/pip install -r requirements.txt

data: download-meta metadata download-images faces features

download-meta:
	$(PY) -m src.data.download meta

metadata:
	$(PY) -m src.data.build_metadata
	$(PY) -m src.data.sample_split

download-images:
	$(PY) -m src.data.download images

faces:
	$(PY) -m src.data.eda
	$(PY) -m src.data.preprocess_faces

features:
	$(PY) -m src.classical.extract_features

train: train-a train-b

train-a:
	OMP_NUM_THREADS=4 $(PY) -u -m src.classical.train

train-b:
	$(PY) -u -m src.deep.train --model simplecnn --head reg --threads $(THREADS)
	$(PY) -u -m src.deep.train --model mobilenet --head reg --threads $(THREADS)
	$(PY) -u -m src.deep.train --model mobilenet --head dex --threads $(THREADS)

eval:
	$(PY) -m src.eval.evaluate
	$(PY) -m src.eval.benchmark

quick:
	QUICK=1 $(MAKE) train-a train-b eval

clean-quick:
	rm -rf reports/quick models/quick
