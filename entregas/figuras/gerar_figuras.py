#!/usr/bin/env python3
"""Figuras do relatório, dos slides e do pôster: Roboto e paleta do Material Design 2.

    .venv/bin/python entregas/figuras/gerar_figuras.py                 # todas, nos três perfis
    .venv/bin/python entregas/figuras/gerar_figuras.py --perfil poster # só um perfil

Lê reports/ (predições e métricas) e models/B2-dex.pt (filtros da primeira camada do DINOv2).
O rosto médio, as características clássicas e o histograma de idades usam data/processed/;
sem essa pasta, essas figuras são puladas e os PDFs já gerados continuam valendo.
Saída: entregas/figuras/<perfil>/<figura>.pdf (vetorial, com as fontes embutidas).

Cores (paleta do Material Design 2, conferidas com o validador de daltonismo e contraste):
Solução A = Deep Orange 600, B1 = Light Blue 600, Solução B (B2-dex) = Indigo 500;
decisão maior / inconclusivo / menor = Teal 600 / Grey 300 / Amber 800.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common.metrics import GROUP_NAMES, age_group  # noqa: E402

FONTES = ROOT / "entregas/fontes"
SAIDA = ROOT / "entregas/figuras"
PRED = ROOT / "reports/predictions"
RES = ROOT / "reports/results"

# ---------------------------------------------------------------- paleta (Material Design 2)
INDIGO, INDIGO_100, INDIGO_900 = "#3F51B5", "#C5CAE9", "#1A237E"
DEEP_ORANGE, DEEP_ORANGE_100, DEEP_ORANGE_900 = "#F4511E", "#FFCCBC", "#BF360C"
LIGHT_BLUE = "#039BE5"
TEAL, AMBER, PURPLE = "#00897B", "#FF8F00", "#8E24AA"
GREY_200, GREY_300, GREY_400, GREY_600, GREY_700 = "#EEEEEE", "#E0E0E0", "#BDBDBD", "#757575", "#616161"
TEXTO, TEXTO_2, GRADE, SUPERFICIE = "#212121", "#616161", "#EEEEEE", "#FFFFFF"

COR = {"A6-bin": DEEP_ORANGE, "A6-reg": DEEP_ORANGE, "B1": LIGHT_BLUE, "B2-dex": INDIGO}
ROTULO = {"A6-bin": "Solução A · A6-bin (LBP+HOG+Gabor e SVM)",
          "A6-reg": "Solução A · A6-reg (LBP+HOG+Gabor e SVR)",
          "B1": "B1 · CNN treinada do zero",
          "B2-dex": "Solução B · B2-dex (DINOv2 + DEX)"}
CURTO = {"A6-bin": "A6-bin", "A6-reg": "A6-reg", "B1": "B1", "B2-dex": "B2-dex"}
ROTULO_CURTO = {"A6-bin": "A6-bin (clássica)", "A6-reg": "A6-reg (clássica)", "B1": "B1 (CNN do zero)",
                "B2-dex": "B2-dex (DINOv2 + DEX)"}


def rot(m, perfil):
    return ROTULO[m] if perfil == "relatorio" else ROTULO_CURTO[m]


def marca_18(ax, y, texto="18 anos"):
    """Linha vertical na fronteira (entre 17 e 18 anos) com o rótulo no topo, no lugar de um tique."""
    ax.axvline(17.5, color=TEXTO, lw=plt.rcParams["lines.linewidth"] * 0.5, zorder=2)
    ax.text(17.8, y, texto, color=TEXTO, va="top", ha="left", fontsize=plt.rcParams["font.size"] * 0.85)
DECISAO = {"maior": TEAL, "inconclusivo": GREY_300, "menor": AMBER}

# largura (cm), corpo da fonte (pt) e espessura de linha (pt) de cada perfil
PERFIS = {"relatorio": dict(W=16.0, fs=8.5, lw=1.5),
          "slides": dict(W=14.0, fs=8.5, lw=1.5),
          "poster": dict(W=24.2, fs=17.0, lw=2.8)}


TBAL, TSEG, TINF = r"$\tau_\mathrm{bal}$", r"$\tau_\mathrm{seg}$", r"$\tau_\mathrm{inf}$"


def br(x, nd=1):
    """Número no formato brasileiro (vírgula decimal)."""
    return f"{x:.{nd}f}".replace(".", ",")


def configurar(perfil):
    for f in FONTES.glob("Roboto*.ttf"):
        font_manager.fontManager.addfont(str(f))
    p = PERFIS[perfil]
    fs, lw = p["fs"], p["lw"]
    plt.rcParams.update({
        "font.family": "Roboto", "font.size": fs, "axes.titlesize": fs * 1.05, "axes.labelsize": fs,
        "xtick.labelsize": fs * 0.92, "ytick.labelsize": fs * 0.92, "legend.fontsize": fs * 0.92,
        "axes.titleweight": "medium", "axes.titlelocation": "left", "axes.titlepad": fs * 0.8,
        "text.color": TEXTO, "axes.labelcolor": TEXTO_2, "xtick.color": TEXTO_2, "ytick.color": TEXTO_2,
        "axes.edgecolor": GREY_400, "axes.linewidth": lw * 0.4, "xtick.major.width": lw * 0.4,
        "ytick.major.width": 0, "xtick.major.size": fs * 0.3, "ytick.major.size": 0,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRADE, "grid.linewidth": lw * 0.45,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "legend.frameon": False, "legend.handlelength": 1.4, "legend.columnspacing": 1.4,
        "lines.linewidth": lw, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "pdf.fonttype": 42, "savefig.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE,
        "figure.facecolor": SUPERFICIE, "axes.axisbelow": True,
        "mathtext.fontset": "custom", "mathtext.rm": "Roboto", "mathtext.it": "Roboto:italic",
        "mathtext.bf": "Roboto:bold", "mathtext.sf": "Roboto", "mathtext.default": "regular",
    })
    return p


def figura(perfil, razao, largura=1.0, **kw):
    """Figura com a largura do perfil (ou uma fração dela) e altura = razão × largura."""
    p = PERFIS[perfil]
    w = p["W"] * largura / 2.54
    return plt.subplots(figsize=(w, w * razao), layout="constrained", **kw)


def salvar(fig, perfil, nome):
    out = SAIDA / perfil
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{nome}.pdf")
    plt.close(fig)
    print(f"  {perfil}/{nome}.pdf")


def carregar():
    res = pd.read_csv(RES / "test_metrics.csv").set_index("model")
    preds = {m: pd.read_csv(PRED / f"{m}.csv") for m in res.index if (PRED / f"{m}.csv").exists()}
    return res, {m: df[df.split == "test"] for m, df in preds.items()}


# ---------------------------------------------------------------- ajudantes de desenho
def barras_arredondadas(ax, posicoes, valores, cor, largura, horizontal=False, raio_pt=None):
    """Barras com a ponta de dados arredondada e a base reta (especificação das marcas).
    Chamar depois de fixar os limites e de um fig.canvas.draw(), para converter pt em unidades de dados."""
    fig = ax.figure
    raio_pt = raio_pt or plt.rcParams["font.size"] * 0.33
    raio_px = raio_pt * fig.dpi / 72
    o = ax.transData.transform((0, 0))
    ux = abs(ax.transData.transform((1, 0))[0] - o[0])     # px por unidade de dados em x
    uy = abs(ax.transData.transform((0, 1))[1] - o[1])     # px por unidade de dados em y
    cores = cor if isinstance(cor, (list, tuple)) else [cor] * len(valores)
    for pos, v, c in zip(posicoes, valores, cores):
        if not np.isfinite(v) or v <= 0:
            continue
        if horizontal:
            r = min(raio_px / ux, v / 2, largura * ux / 2 / ux)
            ax.add_patch(FancyBboxPatch((0, pos - largura / 2), v, largura, linewidth=0, facecolor=c,
                                        boxstyle=f"round,pad=0,rounding_size={r}", mutation_aspect=ux / uy))
            ax.add_patch(Rectangle((0, pos - largura / 2), min(v, r), largura, linewidth=0, facecolor=c))
        else:
            r = min(raio_px / ux, largura / 2)
            ax.add_patch(FancyBboxPatch((pos - largura / 2, 0), largura, v, linewidth=0, facecolor=c,
                                        boxstyle=f"round,pad=0,rounding_size={r}", mutation_aspect=ux / uy))
            ax.add_patch(Rectangle((pos - largura / 2, 0), largura, min(v, r * ux / uy), linewidth=0,
                                   facecolor=c))


def rotulos_finais(ax, x, ys, textos, gap):
    """Rótulos diretos no fim das linhas, com fio-guia quando precisam ser afastados para não colidir."""
    ordem = np.argsort(ys)
    pos = np.array(ys, float)[ordem]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    excesso = pos[-1] - min(max(ys), 100)
    if excesso > 0:
        pos -= excesso
    dx = (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.012
    for k, i in enumerate(ordem):
        y0, y1 = ys[i], pos[k]
        if abs(y1 - y0) > 0.5:
            ax.plot([x + dx * 0.6, x + dx * 2.2], [y0, y1], color=GREY_400, lw=plt.rcParams["lines.linewidth"] * 0.4,
                    clip_on=False, solid_capstyle="butt")
        ax.text(x + dx * 2.6, y1, textos[i], va="center", ha="left", color=TEXTO,
                fontsize=plt.rcParams["font.size"] * 0.92, clip_on=False)


# ---------------------------------------------------------------- figuras de resultado
def fig_aceitacao(res, te, perfil):
    """% classificados como maiores em cada idade real (teste, limiar τ_bal): o gráfico principal."""
    razao = {"relatorio": 0.44, "slides": 0.42, "poster": 0.40}[perfil]
    fig, ax = figura(perfil, razao)
    ax.add_patch(Rectangle((12.5, 0), 13, 102, facecolor="#F5F5F5", linewidth=0, zorder=0))
    ax.plot([5, 17.5, 17.5, 35], [0, 0, 100, 100], color=GREY_400, lw=plt.rcParams["lines.linewidth"] * 0.8,
            zorder=1, solid_joinstyle="miter")
    ax.text(18.3, 95, "ideal: degrau aos 18", color=TEXTO_2, fontsize=plt.rcParams["font.size"] * 0.85, va="top")
    ax.text(25.8, 3, "zona crítica: 13–25 anos" if perfil == "relatorio" else "", color=TEXTO_2,
            fontsize=plt.rcParams["font.size"] * 0.8, ha="left")
    finais = []
    for m in ["A6-bin", "B1", "B2-dex"]:
        r = res.loc[m]
        t = te[m][te[m].age_true.between(5, 35)]
        acc = (t[r.score] >= r.tau_bal).groupby(t.age_true).mean() * 100
        ax.plot(acc.index, acc.values, color=COR[m], marker="o", ms=plt.rcParams["font.size"] * 0.42,
                mec=SUPERFICIE, mew=plt.rcParams["lines.linewidth"] * 0.45, label=rot(m, perfil), zorder=3)
        finais.append(acc.values[-3:].mean())
    marca_18(ax, 99, "")
    ax.set_xlim(4.5, 35.5)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xticks([5, 10, 15, 18, 20, 25, 30, 35] if perfil == "relatorio" else [5, 10, 15, 18, 25, 30, 35])
    ax.set_xlabel("idade real (anos)")
    ax.set_ylabel("classificados como maiores")
    ax.legend(loc="upper left", handlelength=1.8, borderaxespad=0.2)
    salvar(fig, perfil, "aceitacao_idade")


def fig_tres_saidas(res, te, perfil):
    razao = {"relatorio": 0.40, "slides": 0.40, "poster": 0.35}[perfil]
    fig, axes = figura(perfil, razao, ncols=2, sharey=True)
    for ax, m, sol in zip(axes, ["A6-bin", "B2-dex"], ["Solução A", "Solução B"]):
        r = res.loc[m]
        t = te[m][te[m].age_true.between(5, 35)]
        s = t[r.score]
        lab = np.where(s >= r.tau_seg, "maior", np.where(s < r.tau_inf, "menor", "inconclusivo"))
        frac = pd.crosstab(t.age_true, lab, normalize="index").reindex(columns=list(DECISAO), fill_value=0) * 100
        base = np.zeros(len(frac))
        for c, cor in DECISAO.items():
            ax.bar(frac.index, frac[c], bottom=base, color=cor, width=0.86, label=c, linewidth=0.6,
                   edgecolor=SUPERFICIE)
            base += frac[c].values
        ax.axvline(17.5, color=TEXTO, lw=plt.rcParams["lines.linewidth"] * 0.5)
        dec = br(r['decididos_%@3'])
        ax.set_title(f"{sol} · {m}: decide {dec}% sozinho" if perfil == "relatorio" else f"{m}: decide {dec}%")
        ax.set_xlabel("idade real (anos)")
        ax.set_xticks([5, 10, 15, 18, 25, 30, 35])
        ax.set_xlim(4.4, 35.6)
        ax.set_ylim(0, 100)
        ax.grid(False)
    axes[0].set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    axes[0].set_ylabel("rostos de cada idade")
    h, l = axes[0].get_legend_handles_labels()
    nomes = ([f"maior (escore ≥ {TSEG})", "inconclusivo: pedir documento", f"menor (escore < {TINF})"]
             if perfil == "relatorio" else ["maior", "inconclusivo (documento)", "menor"])
    fig.legend(h, nomes, loc="outside lower center", ncol=3)
    salvar(fig, perfil, "decisao_tres_saidas")


def fig_roc(res, te, perfil):
    razao = {"relatorio": 0.62, "slides": 0.70, "poster": 0.80}[perfil]
    w = {"relatorio": 0.62, "slides": 0.62, "poster": 0.62}[perfil]
    p = PERFIS[perfil]
    fig, ax = plt.subplots(figsize=(p["W"] * w / 2.54, p["W"] * w * razao / 2.54), layout="constrained")
    ax.plot([0, 100], [0, 100], color=GREY_400, lw=p["lw"] * 0.5)
    for m in ["A6-bin", "B1", "B2-dex"]:
        r = res.loc[m]
        t = te[m]
        fpr, tpr, _ = roc_curve(t.age_true >= 18, t[r.score])
        auc = roc_auc_score(t.age_true >= 18, t[r.score])
        ax.plot(fpr * 100, tpr * 100, color=COR[m], label=f"{CURTO[m]}  (AUC {br(auc, 3)})")
        fx, ty = r["menores_aceitos_%@seg"], 100 - r["adultos_barrados_%@seg"]
        ax.plot([fx], [ty], "o", color=COR[m], ms=p["fs"] * 0.5, mec=SUPERFICIE, mew=p["lw"] * 0.5, zorder=4)
    ax.annotate(f"pontos de segurança {TSEG}\n(≤ 5% de menores aceitos)", xy=(5.2, 50), xytext=(20, 50),
                fontsize=p["fs"] * 0.85, color=TEXTO_2,
                arrowprops=dict(arrowstyle="-", color=GREY_400, lw=p["lw"] * 0.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 101)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("menores aceitos (falsos positivos)")
    ax.set_ylabel("adultos aceitos")
    ax.legend(loc="lower right")
    salvar(fig, perfil, "roc")


def fig_mae_faixa(res, te, perfil):
    razao = {"relatorio": 0.40, "slides": 0.40, "poster": 0.46}[perfil]
    fig, ax = figura(perfil, razao)
    modelos = ["A6-reg", "B1", "B2-dex"]
    largura = 0.24
    vals = {}
    for m in modelos:
        t = te[m]
        g = age_group(t.age_true.values)
        err = np.abs(t.age_pred.values - t.age_true.values)
        vals[m] = np.array([err[g == i].mean() for i in range(6)])
    ax.set_xlim(-0.6, 5.6)
    ax.set_ylim(0, max(v.max() for v in vals.values()) * 1.12)
    ax.set_xticks(range(6), GROUP_NAMES)
    ax.set_xlabel("faixa etária real (anos)")
    ax.set_ylabel("MAE (anos)")
    ax.tick_params(axis="x", length=0)
    fig.canvas.draw()
    for k, m in enumerate(modelos):
        x = np.arange(6) + (k - 1) * (largura + 0.04)
        barras_arredondadas(ax, x, vals[m], COR[m], largura)
        for i in (1, 2):                                       # rótulo só na fronteira (13–17 e 18–24)
            ax.text(x[i], vals[m][i] + ax.get_ylim()[1] * 0.015, br(vals[m][i]), ha="center", va="bottom",
                    fontsize=plt.rcParams["font.size"] * 0.78, color=TEXTO)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, color=COR[m]) for m in modelos],
              labels=[rot(m, perfil) for m in modelos], loc="upper center", ncol=3,
              bbox_to_anchor=(0.5, -0.2), handlelength=1.0)
    salvar(fig, perfil, "mae_faixa")


def fig_criterio(res, te, perfil):
    """Critério de sucesso fixado antes do teste: acurácia balanceada ≥ 80% e ≤ 30% de adultos barrados."""
    exp = {"A1": "A1 · LBP", "A2": "A2 · HOG", "A3": "A3 · LBP+HOG", "A4": "A4 · Random Forest",
           "A5": "A5 · k-NN", "A6": "A6 · +Gabor"}
    curto = perfil != "relatorio"
    linhas = []
    for e, nome in exp.items():                            # variante (-bin/-reg) escolhida pela validação
        m = max([f"{e}-bin", f"{e}-reg"], key=lambda k: res.loc[k, "val_bal_acc_%"])
        linhas.append((m, nome.replace(" · ", " ").replace("Random Forest", "RF") if curto
                       else f"{nome} ({m.split('-')[1]})"))
    linhas += ([("B1", "B1 CNN"), ("B2-reg", "B2-reg"), ("B2-dex", "B2-dex")] if curto else
               [("B1", "B1 · CNN do zero"), ("B2-reg", "B2-reg · DINOv2 + regressão"),
                ("B2-dex", "B2-dex · DINOv2 + DEX")])
    razao = {"relatorio": 0.46, "slides": 0.46, "poster": 0.56}[perfil]
    fig, axes = figura(perfil, razao, ncols=2, sharey=True)
    y = np.arange(len(linhas))[::-1]
    cores = [COR.get(m, GREY_400) for m, _ in linhas]
    metricas = [("bal_acc_%@bal", f"acurácia balanceada em {TBAL}: critério ≥ 80%" if not curto
                 else "acurácia balanceada (meta ≥ 80%)", 80, "", (40, 108)),
                ("adultos_barrados_%@seg", f"adultos barrados em {TSEG}: critério ≤ 30%" if not curto
                 else "adultos barrados (meta ≤ 30%)", 30, "", (0, 88))]
    for ax, (col, titulo, lim, txt, xl) in zip(axes, metricas):
        ax.set_xlim(*xl)
        ax.set_ylim(-0.7, len(linhas) - 0.3)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_title(titulo)
        tk = np.arange(xl[0], xl[1] - 7, 20)
        ax.set_xticks(tk, [f"{v}%" for v in tk])
    axes[0].set_yticks(y, [n for _, n in linhas])
    axes[0].tick_params(axis="y", length=0)
    fig.canvas.draw()
    for ax, (col, titulo, lim, txt, xl) in zip(axes, metricas):
        v = np.array([res.loc[m, col] for m, _ in linhas])
        # barras horizontais a partir do limite esquerdo do eixo (base reta no eixo)
        base = xl[0]
        o = ax.transData.transform((0, 0))
        ux = abs(ax.transData.transform((1, 0))[0] - o[0])
        uy = abs(ax.transData.transform((0, 1))[1] - o[1])
        r = plt.rcParams["font.size"] * 0.33 * fig.dpi / 72 / ux
        for yy, vv, c in zip(y, v, cores):
            comp = vv - base
            ax.add_patch(FancyBboxPatch((base, yy - 0.3), comp, 0.6, linewidth=0, facecolor=c,
                                        boxstyle=f"round,pad=0,rounding_size={min(r, comp / 2)}",
                                        mutation_aspect=ux / uy))
            ax.add_patch(Rectangle((base, yy - 0.3), min(comp, r), 0.6, linewidth=0, facecolor=c))
            ax.text(xl[1], yy, f"{br(vv)}%", va="center", ha="right",
                    fontsize=plt.rcParams["font.size"] * 0.82, color=TEXTO)
        ax.axvline(lim, color=TEXTO, lw=plt.rcParams["lines.linewidth"] * 0.5)
    salvar(fig, perfil, "criterio")


def fig_predito_real(res, te, perfil):
    razao = {"relatorio": 0.45, "slides": 0.42, "poster": 0.50}[perfil]
    fig, axes = figura(perfil, razao, ncols=2, sharey=True)
    p = PERFIS[perfil]
    for ax, m, sol in zip(axes, ["A6-reg", "B2-dex"], ["Solução A", "Solução B"]):
        t = te[m]
        ax.scatter(t.age_true, t.age_pred, s=(p["fs"] * 0.16) ** 2, color=COR[m], alpha=0.16, linewidth=0,
                   rasterized=True)
        ax.plot([0, 95], [0, 95], color=GREY_600, lw=p["lw"] * 0.5)
        b = (t.age_true // 5) * 5 + 2.5
        med = t.groupby(b).age_pred.mean()
        ax.plot(med.index, med.values, color=TEXTO, lw=p["lw"] * 0.8, marker="o", ms=p["fs"] * 0.32,
                mec=SUPERFICIE, mew=p["lw"] * 0.4)
        ax.set_title(f"{sol} · {m} (MAE {br(res.loc[m].MAE)} anos)" if perfil == "relatorio"
                     else f"{m}: MAE {br(res.loc[m].MAE)} anos")
        ax.set_xlim(0, 95)
        ax.set_ylim(0, 95)
        ax.set_xticks(range(0, 91, 15))
        ax.set_yticks(range(0, 91, 15))
        ax.set_xlabel("idade real (anos)")
        ax.grid(axis="both")
    axes[0].set_ylabel("idade prevista (anos)")
    for ax in axes:
        ax.text(93, 84, "ŷ = y", color=GREY_600, fontsize=p["fs"] * 0.85, ha="right")
    axes[0].text(48, 22, "média por faixa de 5 anos", color=TEXTO, fontsize=p["fs"] * 0.85)
    salvar(fig, perfil, "predito_real")


def fig_dex(perfil):
    """Ilustração (não é um rosto real): a cabeça DEX dá uma distribuição sobre 0–100 anos."""
    razao = {"relatorio": 0.36, "slides": 0.42, "poster": 0.74}[perfil]
    fig, ax = figura(perfil, razao, largura=0.46 if perfil == "poster" else 1.0)
    k = np.arange(0, 41)
    p = 0.75 * np.exp(-0.5 * ((k - 19.5) / 2.6) ** 2) + 0.25 * np.exp(-0.5 * ((k - 16) / 2.0) ** 2)
    p /= p.sum()
    ax.set_xlim(4.5, 35.5)
    ax.set_ylim(0, p.max() * 1.25)
    ax.set_xticks([5, 10, 15, 18, 20, 25, 30, 35] if perfil != "poster" else [5, 18, 35])
    ax.set_yticks([])
    ax.set_xlabel("idade k (anos)")
    ax.set_ylabel("p(k)")
    ax.tick_params(axis="x", length=0)
    fig.canvas.draw()
    p = np.where(p < p.max() * 0.01, 0, p)
    barras_arredondadas(ax, k, p, [AMBER if kk < 18 else TEAL for kk in k], 0.78,
                        raio_pt=plt.rcParams["font.size"] * 0.2)
    e = (k * p).sum()
    ax.axvline(e, color=TEXTO, lw=plt.rcParams["lines.linewidth"] * 0.55)
    estreito = perfil == "poster"
    ax.text(e + 0.4, p.max() * 1.16, ("idade = " if estreito else f"idade = Σ k·p(k) = ") + f"{br(e)}",
            color=TEXTO, va="top", fontsize=plt.rcParams["font.size"] * 0.9)
    ax.text(8 if estreito else 9.5, p.max() * 0.62, f"P(< 18)\n{br(100 * p[k < 18].sum(), 0)}%" if estreito
            else f"P(< 18) = {br(100 * p[k < 18].sum(), 0)}%", color=TEXTO,
            fontsize=plt.rcParams["font.size"] * 0.95, ha="center")
    ax.text(30 if estreito else 28.5, p.max() * 0.62, f"P(≥ 18)\n{br(100 * p[k >= 18].sum(), 0)}%" if estreito
            else f"P(≥ 18) = {br(100 * p[k >= 18].sum(), 0)}%", color=TEXTO,
            fontsize=plt.rcParams["font.size"] * 0.95, ha="center", fontweight="medium")
    salvar(fig, perfil, "dex")


def fig_curvas(perfil):
    razao = {"relatorio": 0.36, "slides": 0.40, "poster": 0.44}[perfil]
    fig, axes = figura(perfil, razao, ncols=2)
    for ax, m in zip(axes, ["B1", "B2-dex"]):
        log = pd.read_csv(RES / f"log_{m}.csv").reset_index(drop=True)
        ep = np.arange(1, len(log) + 1)
        claro = [1 - 0.45 * (1 - c) for c in to_rgb(COR[m])]
        ax.plot(ep, log.train_mae, color=claro, label="treino")
        ax.plot(ep, log.val_mae, color=COR[m], label="validação")
        best = int(np.argmin(log.val_mae.values))
        ax.plot([ep[best]], [log.val_mae.iloc[best]], "o", color=COR[m], mec=SUPERFICIE,
                ms=plt.rcParams["font.size"] * 0.5, mew=plt.rcParams["lines.linewidth"] * 0.45)
        if "phase" in log and log.phase.astype(str).nunique() > 1:
            n1 = int((log.phase.astype(str) == "1").sum())
            ax.axvline(n1 + 0.5, color=GREY_400, lw=plt.rcParams["lines.linewidth"] * 0.5)
            ax.text(n1 + 0.8, log.train_mae.min(), "fase 2: últimos 6 blocos liberados",
                    color=TEXTO_2, fontsize=plt.rcParams["font.size"] * 0.8, va="bottom")
            ax.text(n1 + 0.2, log.train_mae.min(), "fase 1 ", color=TEXTO_2,
                    fontsize=plt.rcParams["font.size"] * 0.8, va="bottom", ha="right")
        ax.set_title(f"{m}: MAE por época")
        ax.set_xlabel("época")
        ax.legend(loc="upper right")
    axes[0].set_ylabel("MAE (anos)")
    salvar(fig, perfil, "curvas_treino")


# ---------------------------------------------------------------- figuras de método
def fig_oclusao(perfil):
    """Recorta os painéis de reports/figures/mapa_oclusao.png (gerada por src.eval.explain) e refaz os rótulos."""
    png = ROOT / "reports/figures/mapa_oclusao.png"
    im = np.asarray(Image.open(png).convert("RGB"))
    paineis = [im[85:381, 161:456], im[97:369, 516:787], im[97:369, 842:1113]]
    titulos = ["rosto médio (n = 200)", "Solução A · A6-bin", "Solução B · B2-dex"]
    razao = {"relatorio": 0.36, "slides": 0.38, "poster": 0.31}[perfil]
    p = PERFIS[perfil]
    fig = plt.figure(figsize=(p["W"] / 2.54, p["W"] * razao / 2.54), layout="constrained")
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.06])
    for k, (img, tit) in enumerate(zip(paineis, titulos)):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(img, interpolation="lanczos")
        ax.set_title(tit, fontsize=p["fs"] * 0.95)
        ax.axis("off")
    cax = fig.add_subplot(gs[0, 3])
    inferno = plt.get_cmap("inferno")(np.linspace(0, 1, 256))[:, :3]
    misturado = 0.6 * inferno + 0.4 * np.array(to_rgb("#6F6A62"))      # o mapa foi desenhado com alpha 0,6
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=LinearSegmentedColormap.from_list("x", misturado)), cax=cax)
    cb.set_label("mudança relativa do escore", color=TEXTO_2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    salvar(fig, perfil, "oclusao")


def fig_filtros(perfil):
    """Ponte entre as soluções: banco de Gabor (fixo, Solução A) × filtros 14×14 aprendidos pelo DINOv2 (Solução B)."""
    import torch
    from src.classical.features import gabor_bank
    banco = gabor_bank()
    sd = torch.load(ROOT / "models/B2-dex.pt", map_location="cpu", weights_only=True)
    w = sd["features.patch_embed.proj.weight"].numpy()                   # (384, 3, 14, 14)
    x = w.reshape(len(w), -1)
    _, _, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)         # componentes principais dos 384 filtros
    comps = vt[:32].reshape(32, 3, 14, 14)
    razao = {"relatorio": 0.30, "slides": 0.32, "poster": 0.34}[perfil]
    p = PERFIS[perfil]
    fig = plt.figure(figsize=(p["W"] / 2.54, p["W"] * razao / 2.54), layout="constrained")
    sub = fig.subfigures(1, 2, wspace=0.04)
    for sf, titulo in zip(sub, ["Solução A: banco de Gabor (projetado à mão)",
                                "Solução B: 1ª camada do DINOv2 (aprendida)"]):
        sf.suptitle(titulo, fontsize=p["fs"] * 0.95, x=0.02, ha="left", fontweight="medium", color=TEXTO)
    axa = sub[0].subplots(4, 8)
    for ax, (par, _) in zip(axa.ravel(), banco):
        k = par[8:23, 8:23]
        ax.imshow(k, cmap="gray", vmin=-np.abs(k).max(), vmax=np.abs(k).max(), interpolation="lanczos")
        ax.axis("off")
    axb = sub[1].subplots(4, 8)
    for ax, c in zip(axb.ravel(), comps):
        f = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]                # luminância: realça a estrutura espacial
        ax.imshow(f, cmap="gray", vmin=-np.abs(f).max(), vmax=np.abs(f).max(), interpolation="lanczos")
        ax.axis("off")
    salvar(fig, perfil, "filtros")


def rosto_medio(n=500, seed=42):
    meta = pd.read_csv(ROOT / "data/processed/metadata.csv")
    meta = meta[(meta.status == "ok") & (meta.split == "test") & meta.age.between(10, 30)]
    sel = meta.sample(min(n, len(meta)), random_state=seed)
    import cv2
    acc = np.zeros((128, 128, 3), np.float64)
    for f in sel.face_path:
        acc += cv2.imread(str(ROOT / f)).astype(np.float64)
    return (acc / len(sel)).astype(np.uint8)                           # BGR


def fig_caracteristicas(perfil):
    """Características da Solução A calculadas sobre o rosto médio (não identifica ninguém)."""
    import cv2
    from skimage.feature import hog, local_binary_pattern
    from src.classical.features import gabor_bank, to_gray
    face = rosto_medio()
    g = to_gray(face)
    lbp = local_binary_pattern(g, 8, 1, method="nri_uniform")
    _, hog_img = hog(g, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
    banco = gabor_bank()
    gf = g.astype(np.float32) / 255
    mag = np.zeros_like(gf)
    for par, impar in banco[16:24]:                                     # uma escala, 8 orientações
        mag += cv2.magnitude(cv2.filter2D(gf, cv2.CV_32F, par), cv2.filter2D(gf, cv2.CV_32F, impar))
    razao = {"relatorio": 0.30, "slides": 0.31, "poster": 0.27}[perfil]
    p = PERFIS[perfil]
    fig, axes = plt.subplots(1, 4, figsize=(p["W"] / 2.54, p["W"] * razao / 2.54), layout="constrained")
    itens = [(cv2.cvtColor(face, cv2.COLOR_BGR2RGB), None, "rosto médio alinhado"),
             (g, "gray", "cinza + CLAHE"), (lbp, "gray", "LBP (códigos uniformes)"),
             ((hog_img / hog_img.max()) ** 0.45, "gray", "HOG (orientações)")]
    for ax, (img, cmap, tit) in zip(axes, itens):
        ax.imshow(img, cmap=cmap, interpolation="lanczos")
        ax.set_title(tit, fontsize=p["fs"] * 0.9)
        ax.axis("off")
    salvar(fig, perfil, "caracteristicas")
    # o rosto médio também vai para o diagrama do pipeline (PNG pequeno, sem identificar ninguém)
    Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB)).save(SAIDA / "rosto_medio.png")


def fig_histograma(perfil):
    meta = pd.read_csv(ROOT / "data/processed/metadata.csv")
    meta = meta[meta.status == "ok"]
    razao = {"relatorio": 0.36, "slides": 0.40, "poster": 0.66}[perfil]
    fig, ax = figura(perfil, razao, largura=0.55 if perfil == "poster" else 1.0)
    idades = np.arange(0, 81)
    cont = {s: meta[meta.source == s].age.clip(upper=80).value_counts().reindex(idades, fill_value=0)
            for s in ["imdb", "lagenda"]}
    ax.set_xlim(-1, 81)
    topo = (cont["imdb"] + cont["lagenda"]).max() * 1.1
    ax.set_ylim(0, topo)
    ax.axvspan(12.5, 25.5, color="#F5F5F5", lw=0, zorder=0)
    ax.bar(idades, cont["imdb"], width=0.82, color=PURPLE, label="IMDB-clean (idade real)", linewidth=0)
    ax.bar(idades, cont["lagenda"], bottom=cont["imdb"], width=0.82, color=TEAL,
           label="LAGENDA (idade aparente)", linewidth=0.5, edgecolor=SUPERFICIE)
    ax.axvline(17.5, color=TEXTO, lw=plt.rcParams["lines.linewidth"] * 0.5)
    ax.text(18.2, topo * 0.95, "18 anos", color=TEXTO, va="top", fontsize=plt.rcParams["font.size"] * 0.85)
    ax.text(19, topo * 1.01, "zona crítica (13–25 anos)" if perfil != "poster" else "13–25 anos", color=TEXTO_2,
            ha="center", va="bottom", fontsize=plt.rcParams["font.size"] * 0.8)
    ax.set_xticks([0, 12, 25, 40, 60, 80], ["0", "12", "25", "40", "60", "80+"])
    ax.set_xlabel("idade (anos)")
    ax.set_ylabel("rostos")
    h, rotulos = ax.get_legend_handles_labels()                       # só as barras têm rótulo
    ax.legend(h, ["IMDB-clean", "LAGENDA"] if perfil == "poster" else rotulos, loc="upper right")
    salvar(fig, perfil, "histograma")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perfil", choices=list(PERFIS), nargs="+", default=list(PERFIS))
    args = ap.parse_args()
    res, te = carregar()
    tem_dados = (ROOT / "data/processed/metadata.csv").exists()
    for perfil in args.perfil:
        print(perfil)
        configurar(perfil)
        fig_aceitacao(res, te, perfil)
        fig_tres_saidas(res, te, perfil)
        fig_roc(res, te, perfil)
        fig_mae_faixa(res, te, perfil)
        fig_criterio(res, te, perfil)
        fig_predito_real(res, te, perfil)
        fig_dex(perfil)
        fig_curvas(perfil)
        fig_oclusao(perfil)
        fig_filtros(perfil)
        if tem_dados:
            fig_caracteristicas(perfil)
            fig_histograma(perfil)
        else:
            print("  sem data/processed/: rosto médio, características e histograma mantidos como estão")


if __name__ == "__main__":
    main()
