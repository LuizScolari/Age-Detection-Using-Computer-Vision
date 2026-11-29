#!/usr/bin/env python3
"""Converte slides.pdf (Beamer) em slides.pptx, para entregar em PPTX e importar no Google Slides.

    python entregas/slides/gerar_pptx.py        # precisa de python-pptx e pypdf (pip) e do pdftoppm/pdftotext (poppler)

Cada slide vira uma imagem em alta resolução que ocupa a página inteira: o visual fica idêntico ao PDF
(Roboto, cores e figuras), mas o texto não é editável no PowerPoint nem no Google Slides. Por cima da
imagem, áreas transparentes repetem os links do PDF (continuam clicáveis), e o texto de cada slide vai
nas anotações do apresentador e no texto alternativo da imagem.
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from pptx.util import Emu
from pypdf import PdfReader

AQUI = Path(__file__).resolve().parent


def texto_da_pagina(pdf, n):
    """Texto de uma página do PDF, sem linhas vazias (para anotações e texto alternativo)."""
    saida = subprocess.run(["pdftotext", "-f", str(n), "-l", str(n), str(pdf), "-"],
                           capture_output=True, text=True, check=True).stdout
    saida = "".join(c for c in saida if not ("\ue000" <= c <= "\uf8ff" or c == "\ufffd"))  # sem os ícones
    return [" ".join(linha.split()) for linha in saida.splitlines() if linha.strip()]


def area_clicavel(slide, x, y, w, h, url):
    """Retângulo 100% transparente com hiperlink (sem preenchimento ele não recebe clique no PowerPoint)."""
    forma = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    forma.name = f"Link: {url}"
    forma.fill.solid()
    forma.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    srgb = forma.fill._xPr.find(qn("a:solidFill")).find(qn("a:srgbClr"))
    etree.SubElement(srgb, qn("a:alpha")).set("val", "0")
    forma.line.fill.background()
    forma.shadow.inherit = False
    forma.click_action.hyperlink.address = url


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=Path, default=AQUI / "slides.pdf")
    ap.add_argument("--saida", type=Path, default=AQUI / "slides.pptx")
    ap.add_argument("--largura", type=int, default=2400, help="largura das imagens, em pixels")
    args = ap.parse_args()

    leitor = PdfReader(str(args.pdf))
    caixa = leitor.pages[0].mediabox
    larg_pt, alt_pt = float(caixa.width), float(caixa.height)
    prs = Presentation()
    prs.slide_width = Emu(12192000)                                   # 13,333 pol. (16:9)
    prs.slide_height = Emu(round(12192000 * alt_pt / larg_pt))
    emu_por_pt = prs.slide_width / larg_pt
    prs.core_properties.title = "Maior ou menor de idade?"
    prs.core_properties.subject = "Estimativa de idade facial com visão computacional clássica e redes neurais"
    prs.core_properties.language = "pt-BR"
    em_branco = prs.slide_layouts[6]

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-png", "-scale-to-x", str(args.largura), "-scale-to-y", "-1",
                        str(args.pdf), f"{tmp}/s"], check=True)
        imagens = sorted(Path(tmp).glob("s-*.png"))
        assert len(imagens) == len(leitor.pages), "pdftoppm não gerou uma imagem por página"
        for n, (pagina, img) in enumerate(zip(leitor.pages, imagens), start=1):
            slide = prs.slides.add_slide(em_branco)
            foto = slide.shapes.add_picture(str(img), 0, 0, prs.slide_width, prs.slide_height)
            linhas = texto_da_pagina(args.pdf, n)
            foto.name = f"Slide {n}"
            foto._element.nvPicPr.cNvPr.set("descr", " ".join(linhas)[:1500] or f"Slide {n}")
            for anot in pagina.get("/Annots") or []:
                anot = anot.get_object()
                uri = (anot.get("/A") or {}).get("/URI") if anot.get("/Subtype") == "/Link" else None
                if not uri:
                    continue
                x0, y0, x1, y1 = (float(v) for v in anot["/Rect"])
                area_clicavel(slide, Emu(round(x0 * emu_por_pt)), Emu(round((alt_pt - y1) * emu_por_pt)),
                              Emu(round((x1 - x0) * emu_por_pt)), Emu(round((y1 - y0) * emu_por_pt)), str(uri))
            slide.notes_slide.notes_text_frame.text = "\n".join(linhas)
    prs.save(args.saida)
    print(f"{args.saida} ({len(leitor.pages)} slides, {args.saida.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
