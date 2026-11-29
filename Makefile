# Só usar (modelos já estão no repositório, README §0):
#   make setup && make serve-demo   # http://localhost:8000
#
# Pipeline completo. Uso típico:
#   make setup        # ambiente virtual + dependências (PyTorch só CPU)
#   make data         # baixa os dados das fontes originais e prepara rostos + características (~30–45 min)
#   make quick        # testa o pipeline inteiro em poucos minutos (QUICK=1, saídas em reports/quick/)
#   make train        # treinos completos das Soluções A e B (horas em CPU; rode dentro do tmux)
#   make eval         # tabelas, figuras e benchmark em reports/
#   make web          # regera demo/vendor/ (npm) e demo/models/ (exporta o melhor B); make serve-demo abre em localhost

PY ?= .venv/bin/python
THREADS ?= 8
# PyTorch: cpu (padrão) ou um índice CUDA, ex.: make setup TORCH_INDEX=cu132 (Solução B na GPU)
TORCH_INDEX ?= cpu

.PHONY: help setup data download-meta metadata download-images faces features \
        train train-a train-b eval quick clean-quick web serve-demo

help:
	@sed -n '1,11p' Makefile

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/$(TORCH_INDEX)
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
	$(PY) -u -m src.deep.train --model dinov2 --head reg --threads $(THREADS)
	$(PY) -u -m src.deep.train --model dinov2 --head dex --threads $(THREADS)

eval:
	$(PY) -m src.eval.evaluate
	$(PY) -m src.eval.benchmark
	$(PY) -m src.eval.explain

quick:
	QUICK=1 $(MAKE) train-a train-b eval

clean-quick:
	rm -rf reports/quick models/quick

web:
	cd demo && npm ci --no-audit --no-fund
	mkdir -p demo/vendor && cp demo/node_modules/onnxruntime-web/dist/ort.webgpu.bundle.min.mjs demo/node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.* demo/vendor/
	cp demo/node_modules/@fontsource/roboto/files/roboto-latin-300-normal.woff2 demo/node_modules/@fontsource/roboto/files/roboto-latin-400-normal.woff2 demo/node_modules/@fontsource/roboto/files/roboto-latin-500-normal.woff2 demo/node_modules/three/build/three.module.js demo/node_modules/three/build/three.core.js demo/vendor/
	$(PY) -m src.web.export --model B2-dex              # versão "original" da demo (32 bits)
	$(PY) -m src.web.export --model B2-dex-aj --int8    # versão "ajustado": pesos ajustados pelo Claude Opus, 8 bits (README §7.9)

serve-demo:
	$(PY) -m src.web.server --port 8000      # serve demo/ + Solução A (clássica) local; a B roda no navegador
