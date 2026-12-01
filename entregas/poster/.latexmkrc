# O material.tex carrega fontspec, que só funciona em LuaTeX ou XeTeX: sem isto, o latexmk
# usaria o pdflatex padrão e abortaria sem gerar o PDF.
$pdf_mode = 4;      # 4 = lualatex
