# Entregas do trabalho: slides (Beamer), relatório e pôster A1, em LaTeX. Slides e pôster usam LuaLaTeX
# (Roboto e Material Design); o relatório é um article padrão, compilado com pdflatex.
# Requisitos: TeX Live com LuaLaTeX e luaotfload (Debian/Ubuntu: sudo apt install texlive-luatex
# texlive-latex-extra texlive-fonts-recommended texlive-pictures) e Poppler (pdftoppm, pdftotext).
# As fontes (Roboto e Material Icons, licença Apache 2.0) já estão em fontes/.
#
#   make -C entregas            # slides.pdf, relatorio.pdf, poster.pdf e slides.pptx
#   make -C entregas slides     # só um deles (slides | relatorio | poster | pptx)
#   make -C entregas figuras    # regera as figuras a partir de reports/ (usa o .venv do projeto)
#   make -C entregas limpar     # apaga os arquivos auxiliares do LaTeX
#
# Nomes, disciplina e links (vídeo, Google Slides) ficam em comum/dados.tex.

LUALATEX ?= lualatex -interaction=nonstopmode -halt-on-error
# o relatório usa a classe article padrão (fonte padrão do LaTeX) e compila com pdflatex
PDFLATEX ?= pdflatex -interaction=nonstopmode -halt-on-error
PY ?= ../.venv/bin/python
# precisa de python-pptx e pypdf (pip install python-pptx pypdf)
PY_PPTX ?= python3

.PHONY: all figuras slides relatorio poster pptx limpar

all: slides relatorio poster pptx

figuras:
	$(PY) figuras/gerar_figuras.py

slides:
	cd slides && $(LUALATEX) slides.tex && $(LUALATEX) slides.tex

relatorio:
	cd relatorio && $(PDFLATEX) relatorio.tex && bibtex relatorio && $(PDFLATEX) relatorio.tex && $(PDFLATEX) relatorio.tex

poster:
	cd poster && $(LUALATEX) poster.tex

pptx: slides
	$(PY_PPTX) slides/gerar_pptx.py

limpar:
	rm -f */*.aux */*.log */*.nav */*.snm */*.toc */*.out */*.bbl */*.blg */*.fls */*.fdb_latexmk */*.vrb */*.synctex.gz
