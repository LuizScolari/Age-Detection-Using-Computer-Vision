"""Etapa 2c: análise exploratória do metadata.csv (histograma de idades por fonte, % de menores, gênero)."""
import matplotlib
import pandas as pd

from src.common.config import load_config

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {"imdb": "#2a78d6", "lagenda": "#eb6834"}     # paleta categórica de referência, ordem fixa


def main():
    cfg = load_config()
    meta = pd.read_csv(cfg["paths"]["metadata"])
    if "status" in meta:
        meta = meta[meta.status == "ok"]

    fig, ax = plt.subplots(figsize=(9, 3.8))
    bins = range(0, 97)
    for src, g in meta.groupby("source"):
        ax.hist(g.age, bins=bins, histtype="step", lw=2, color=PALETTE[src], label=f"{src} (n = {len(g)})")
    ax.axvline(17.5, color="#0b0b0b", lw=1, ls="--")
    ax.text(28, ax.get_ylim()[1] * 0.55, "← 18 anos", color="#0b0b0b")
    ax.set_xlabel("idade")
    ax.set_ylabel("rostos")
    ax.set_title("Idades na amostra com cotas, por fonte", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(cfg["paths"]["figures"] / "histograma_idades.png", dpi=120)

    summary = meta.groupby(["source", "split"]).agg(
        rostos=("age", "size"), menores_pct=("age", lambda a: round(100 * (a < 18).mean(), 1)),
        mulheres_pct=("gender", lambda g: round(100 * (g == "F").mean(), 1)), idade_media=("age", "mean")).round(1)
    summary.to_csv(cfg["paths"]["results"] / "eda_resumo.csv")
    print(summary)


if __name__ == "__main__":
    main()
