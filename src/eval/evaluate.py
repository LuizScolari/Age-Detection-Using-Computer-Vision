"""Etapa 7: predictions/*.csv -> métricas de teste, tabelas e figuras (§8).

Protocolo: τ_bal (máx. acurácia balanceada) e τ_seg (≤ 5% de menores aceitos) escolhidos SÓ na validação;
teste avaliado uma vez, com IC de 95% por bootstrap. Escore da decisão: P(≥18) quando existe
(DEX e binários), senão a idade prevista.
"""
import cv2
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_curve

from src.common.config import ROOT, load_config
from src.common.metrics import (GROUP_NAMES, age_group, binary_metrics, bootstrap_ci, regression_metrics,
                                three_way_metrics, tune_lower_threshold, tune_threshold)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Paleta categórica de referência (skill dataviz), em ordem fixa; cor segue o modelo, nunca o ranking
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MAIN_MODELS = ["A3-reg", "A4-reg", "A5-reg", "B1", "B2-reg", "B2-dex"]     # modelos dos gráficos comparativos
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10, "legend.frameon": False, "figure.dpi": 120})


def color_of(model, order):
    return PALETTE[order.index(model) % len(PALETTE)] if model in order else MUTED


def score_grid(s):
    """Limiar candidato em cada quantil do escore de validação (serve para idade e para probabilidade)."""
    return np.unique(np.quantile(s, np.linspace(0, 1, 2001)))


def load_predictions(cfg):
    preds = {}
    for f in sorted(cfg["paths"]["predictions"].glob("*.csv")):
        df = pd.read_csv(f)
        preds[df.model.iloc[0]] = df
    return preds


def add_baseline(preds, cfg):
    """Baselines triviais: idade média do treino (MAE) e classe majoritária (decisão)."""
    meta = pd.read_csv(cfg["paths"]["metadata"])
    meta = meta[meta.status == "ok"]
    mean_age = meta[meta.split == "train"].age.mean()
    ref = next(iter(preds.values())).copy()
    ref["age_pred"], ref["p_adult"], ref["model"] = mean_age, 1.0, "baseline"
    preds["baseline"] = ref
    return mean_age


def mcnemar(y, a, b):
    """Teste exato de McNemar sobre acertos pareados de duas decisões nos mesmos rostos."""
    ca, cb = a == y, b == y
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    return n01, n10, binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0


def evaluate_model(name, df, max_minors, max_adults=0.05):
    va, te = df[df.split == "val"], df[df.split == "test"]
    use_p = df.p_adult.notna().all()
    col = "p_adult" if use_p else "age_pred"
    sv, st = va[col].values, te[col].values
    av, at = va.age_true.values, te.age_true.values
    grid = score_grid(sv)
    tau_bal = tune_threshold(av, sv, grid) if name != "baseline" else 0.5
    tau_seg = tune_threshold(av, sv, grid, max_minors) if name != "baseline" else 0.5
    row = {"model": name, "score": col, "tau_bal": tau_bal, "tau_seg": tau_seg}
    # Decisão em três saídas (§3.3): "maior" acima de τ_seg (≤ 5% de menores aceitos na validação), "menor" abaixo
    # de τ_inf (≤ 5% de adultos barrados na validação) e "inconclusivo" entre os dois (vai para documento)
    tau_inf = min(tune_lower_threshold(av, sv, grid, max_adults), tau_seg) if name != "baseline" else 0.5
    row["tau_inf"] = tau_inf
    row.update({f"{k}@3": v for k, v in three_way_metrics(at, st, tau_inf, tau_seg).items()})
    if df.age_pred.notna().all():
        row.update(regression_metrics(at, te.age_pred.values))
        row["MAE_ci"] = bootstrap_ci(at, te.age_pred.values, lambda a, p: np.abs(p - a).mean())
        g_true, g_pred = age_group(at), age_group(te.age_pred.values)
        row["faixas_acc_%"] = 100 * np.mean(g_true == g_pred)
        row["faixas_f1_macro"] = f1_score(g_true, g_pred, average="macro")
    bal = binary_metrics(at, st, tau_bal)
    seg = binary_metrics(at, st, tau_seg)
    row.update({f"{k}@bal": v for k, v in bal.items()})
    row.update({f"{k}@seg": v for k, v in seg.items() if k != "auc"})
    row["auc"] = bal.pop("auc")
    row["bal_acc_ci"] = bootstrap_ci(at, st, lambda a, s: 100 * balanced_accuracy_score(a >= 18, s >= tau_bal))
    row["val_bal_acc_%"] = 100 * balanced_accuracy_score(av >= 18, sv >= tau_bal)
    row["val_auc"] = binary_metrics(av, sv, tau_bal)["auc"]
    return row


def subgroup_table(preds, results):
    """Métricas no teste por fonte, gênero e subconjunto frontal (|yaw|, |pitch| ≤ 15°, só IMDB)."""
    meta = pd.read_csv(load_config()["paths"]["metadata"]).set_index("face_id")
    rows = []
    for name, df in preds.items():
        if name == "baseline":
            continue
        r = results.loc[name]
        te = df[df.split == "test"].copy()
        te["s"] = te[r.score]
        frontal = (meta.loc[te.face_id, "yaw"].abs().values <= 15) & (meta.loc[te.face_id, "pitch"].abs().values <= 15)
        groups = {"fonte=imdb": te.source == "imdb", "fonte=lagenda": te.source == "lagenda",
                  "gênero=F": te.gender == "F", "gênero=M": te.gender == "M", "frontal (IMDB)": frontal}
        for g, mask in groups.items():
            sub = te[np.asarray(mask)]
            m = binary_metrics(sub.age_true.values, sub.s.values, r.tau_bal)
            ci = bootstrap_ci(sub.age_true.values, sub.s.values,
                              lambda a, s: 100 * balanced_accuracy_score(a >= 18, s >= r.tau_bal), n=500)
            row = {"model": name, "grupo": g, "n": len(sub), "bal_acc_%": m["bal_acc_%"], "bal_acc_ci": ci,
                   "menores_aceitos_%": m["menores_aceitos_%"], "adultos_barrados_%": m["adultos_barrados_%"]}
            if sub.age_pred.notna().all():
                row["MAE"] = np.abs(sub.age_pred - sub.age_true).mean()
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figuras
def fig_mae_by_group(preds, models, out):
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.8 / len(models)
    for k, m in enumerate(models):
        te = preds[m][preds[m].split == "test"]
        g = age_group(te.age_true.values)
        mae = [np.abs(te.age_pred.values - te.age_true.values)[g == i].mean() for i in range(6)]
        ax.bar(np.arange(6) + (k - (len(models) - 1) / 2) * w, mae, w * 0.9, color=color_of(m, models), label=m)
    ax.set_xticks(range(6), GROUP_NAMES)
    ax.set_xlabel("faixa etária real")
    ax.set_ylabel("MAE (anos)")
    ax.set_title("MAE por faixa etária (teste)", loc="left")
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(out / "mae_por_faixa.png")
    plt.close(fig)


def fig_pred_vs_true(preds, models, out):
    ncols = int(np.ceil(len(models) / 2))
    fig, axes = plt.subplots(2, ncols, figsize=(3.7 * ncols, 7), sharex=True, sharey=True, squeeze=False)
    for ax, m in zip(axes.ravel(), models):
        te = preds[m][preds[m].split == "test"]
        ax.scatter(te.age_true, te.age_pred, s=3, alpha=0.25, color=color_of(m, models), linewidths=0)
        means = te.groupby("age_true").age_pred.mean()
        ax.plot(means.index, means.values, color=TEXT, lw=1.5, label="média por idade")
        ax.plot([0, 100], [0, 100], color=MUTED, lw=1, ls="--", label="identidade")
        ax.axhline(18, color=MUTED, lw=0.8, ls=":")
        ax.axvline(18, color=MUTED, lw=0.8, ls=":")
        ax.set_title(m, loc="left")
        ax.set_xlim(0, 95)
        ax.set_ylim(0, 95)
    for ax in axes.ravel()[len(models):]:
        ax.set_visible(False)
    axes[0, 0].legend(loc="upper left")
    fig.supxlabel("idade real")
    fig.supylabel("idade prevista")
    fig.tight_layout()
    fig.savefig(out / "predito_vs_real.png")
    plt.close(fig)


def fig_acceptance(preds, results, models, out):
    """O gráfico mais importante (§8.4): % classificados como maiores em cada idade real, em τ_bal."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for m in models:
        r = results.loc[m]
        te = preds[m][preds[m].split == "test"]
        te = te[te.age_true.between(5, 35)]
        acc = (te[r.score] >= r.tau_bal).groupby(te.age_true).mean() * 100
        ax.plot(acc.index, acc.values, color=color_of(m, models), lw=2, marker="o", ms=3, label=m)
    ax.axvline(17.5, color=TEXT, lw=1, ls="--")
    ax.text(17.7, 3, "18 anos", color=TEXT)
    ax.set_xlabel("idade real")
    ax.set_ylabel("% classificados como maiores")
    ax.set_title("Aceitação por idade no teste (limiar τ_bal)", loc="left")
    ax.set_ylim(0, 102)
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    fig.savefig(out / "aceitacao_por_idade.png")
    plt.close(fig)


def fig_roc(preds, results, models, out):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for m in models:
        te = preds[m][preds[m].split == "test"]
        fpr, tpr, _ = roc_curve(te.age_true >= 18, te[results.loc[m].score])
        ax.plot(fpr * 100, tpr * 100, color=color_of(m, models), lw=2, label=f"{m} (AUC {results.loc[m].auc:.3f})")
    ax.plot([0, 100], [0, 100], color=MUTED, lw=1, ls="--")
    ax.set_xlabel("% de menores aceitos")
    ax.set_ylabel("% de adultos aceitos")
    ax.set_title("Curvas ROC (teste)", loc="left")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "roc.png")
    plt.close(fig)


def fig_confusions(preds, results, models, out):
    fig, axes = plt.subplots(2, len(models), figsize=(3 * len(models), 6))
    for k, m in enumerate(models):
        r = results.loc[m]
        te = preds[m][preds[m].split == "test"]
        y = (te.age_true >= 18).astype(int)
        for row, (tau, lab) in enumerate([(r.tau_bal, "τ_bal"), (r.tau_seg, "τ_seg")]):
            cm = confusion_matrix(y, (te[r.score] >= tau).astype(int), labels=[0, 1], normalize="true") * 100
            ax = axes[row, k]
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]:.1f}%", ha="center", va="center", color="white" if cm[i, j] > 60 else TEXT)
            ax.set_xticks([0, 1], ["menor", "maior"])
            ax.set_yticks([0, 1], ["menor", "maior"])
            ax.grid(False)
            ax.set_title(f"{m}, {lab}", loc="left", fontsize=9)
            if k == 0:
                ax.set_ylabel("real")
            if row == 1:
                ax.set_xlabel("previsto")
    fig.tight_layout()
    fig.savefig(out / "confusao_binaria.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.8))
    for ax, m in zip(axes, models):
        te = preds[m][preds[m].split == "test"]
        cm = confusion_matrix(age_group(te.age_true.values), age_group(te.age_pred.values), labels=range(6),
                              normalize="true") * 100
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 60 else TEXT)
        ax.set_xticks(range(6), GROUP_NAMES, rotation=45, fontsize=7)
        ax.set_yticks(range(6), GROUP_NAMES, fontsize=7)
        ax.grid(False)
        ax.set_title(m, loc="left", fontsize=9)
    axes[0].set_ylabel("faixa real")
    fig.supxlabel("faixa prevista (% por linha)")
    fig.tight_layout()
    fig.savefig(out / "confusao_faixas.png")
    plt.close(fig)


def fig_curves(cfg, out):
    for log in sorted(cfg["paths"]["results"].glob("log_*.csv")):
        name = log.stem[4:]
        df = pd.read_csv(log).reset_index(drop=True)
        x = np.arange(1, len(df) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, (a, b, lab) in zip(axes, [("train_loss", "val_loss", "perda"), ("train_mae", "val_mae", "MAE (anos)")]):
            ax.plot(x, df[a], color=PALETTE[0], lw=2, marker="o", ms=3, label="treino")
            ax.plot(x, df[b], color=PALETTE[1], lw=2, marker="o", ms=3, label="validação")
            for i in np.flatnonzero(df.lr.diff().fillna(0) < 0):
                ax.axvline(x[i], color=MUTED, lw=0.8, ls=":")
            if "phase" in df and df.phase.nunique() > 1:
                ax.axvline(x[np.argmax(df.phase.astype(str).values == "2")] - 0.5, color=TEXT, lw=1, ls="--")
            ax.set_xlabel("época")
            ax.set_ylabel(lab)
        best = int(np.argmin(df.val_mae.values))
        axes[1].scatter([x[best]], [df.val_mae[best]], s=60, facecolors="none", edgecolors=TEXT, zorder=3,
                        label="época escolhida")
        axes[1].legend()
        axes[0].set_title(f"{name}: curvas de treino (pontilhado: redução da taxa; tracejado: fase 2)",
                          loc="left", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"curvas_{name}.png")
        plt.close(fig)


def fig_examples(preds, results, model, out, n=6):
    """Piores erros (menores aceitos, adultos barrados) e acertos. Não versionado (rostos; README §11)."""
    r = results.loc[model]
    te = preds[model][preds[model].split == "test"].copy()
    te["dec"] = te[r.score] >= r.tau_bal
    sets = {"menores aceitos": te[(te.age_true < 18) & te.dec].sort_values("age_true").head(n),
            "adultos barrados": te[(te.age_true >= 18) & ~te.dec].sort_values("age_true", ascending=False).head(n),
            "acertos": te[(te.age_true >= 18) == te.dec].sample(n, random_state=0)}
    meta = pd.read_csv(load_config()["paths"]["metadata"]).set_index("face_id")
    fig, axes = plt.subplots(3, n, figsize=(1.8 * n, 6.4))
    for i, (lab, d) in enumerate(sets.items()):
        for j in range(n):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(d):
                rr = d.iloc[j]
                img = cv2.cvtColor(cv2.imread(str(ROOT / meta.loc[rr.face_id, "face_path"])), cv2.COLOR_BGR2RGB)
                ax.imshow(img)
                pred = f"{rr.age_pred:.0f}" if pd.notna(rr.age_pred) else f"p={rr.p_adult:.2f}"
                ax.set_title(f"real {rr.age_true} | prev {pred}", fontsize=7)
        axes[i, 0].text(-10, 64, lab, rotation=90, va="center", ha="right", fontsize=9)
    fig.suptitle(f"{model}: exemplos do teste", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / f"exemplos_{model}.png")
    plt.close(fig)


def fig_three_way(preds, results, models, out):
    """Decisão em três saídas por idade real (teste): % maior / inconclusivo / menor, melhor A e melhor B."""
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 3.8), sharey=True, squeeze=False)
    colors = {"maior": PALETTE[0], "inconclusivo": GRID, "menor": PALETTE[1]}
    for ax, m in zip(axes[0], models):
        r = results.loc[m]
        te = preds[m][preds[m].split == "test"]
        te = te[te.age_true.between(5, 35)]
        s = te[r.score]
        lab = np.where(s >= r.tau_seg, "maior", np.where(s < r.tau_inf, "menor", "inconclusivo"))
        frac = pd.crosstab(te.age_true, lab, normalize="index").reindex(columns=list(colors), fill_value=0) * 100
        bottom = np.zeros(len(frac))
        for c, col in colors.items():
            ax.bar(frac.index, frac[c], bottom=bottom, color=col, width=0.85, label=c)
            bottom += frac[c].values
        ax.axvline(17.5, color=TEXT, lw=1, ls="--")
        ax.set_title(f"{m}: decisão em três saídas (teste)", loc="left", fontsize=10)
        ax.set_xlabel("idade real")
        ax.grid(False)
    axes[0, 0].set_ylabel("% dos rostos")
    axes[0, -1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    fig.tight_layout()
    fig.savefig(out / "decisao_tres_saidas.png")
    plt.close(fig)


def seeds_table(cfg, results, max_minors, max_adults):
    """Média ± desvio entre a semente principal e as repetições em predictions/seeds/ (só modelos B)."""
    seed_dir = cfg["paths"]["predictions"] / "seeds"
    files = sorted(seed_dir.glob("*_s*.csv")) if seed_dir.exists() else []
    if not files:
        return ""
    rows = []
    for f in files:
        df = pd.read_csv(f)
        base = f.stem.rsplit("_s", 1)[0]
        rows.append({"base": base, **evaluate_model(f.stem, df, max_minors, max_adults)})
    for base in {r["base"] for r in rows}:
        if base in results.index:
            rows.append({"base": base, **results.loc[base].to_dict(), "model": base})
    df = pd.DataFrame(rows)
    cols = {"MAE": "MAE", "auc": "AUC", "bal_acc_%@bal": "Acur. bal. em τ_bal (%)",
            "adultos_barrados_%@seg": "Adultos barrados em τ_seg (%)", "decididos_%@3": "Decididos, 3 saídas (%)"}
    lines = ["| Modelo | n sementes | " + " | ".join(cols.values()) + " |", "|" + "---|" * (len(cols) + 2)]
    for base, g in df.groupby("base"):
        cells = [f"{g[c].mean():.3f} ± {g[c].std(ddof=1):.3f}" if c == "auc" else f"{g[c].mean():.2f} ± {g[c].std(ddof=1):.2f}"
                 for c in cols]
        lines.append(f"| {base} | {len(g)} | " + " | ".join(cells) + " |")
    df.drop(columns=[c for c in df.columns if c.endswith("_ci")]).round(4).to_csv(
        cfg["paths"]["results"] / "test_metrics_seeds.csv", index=False)
    return "\n".join(lines)


def fmt_ci(ci, d=1):
    return f"[{ci[0]:.{d}f}, {ci[1]:.{d}f}]"


def main():
    cfg = load_config()
    out_fig, out_res = cfg["paths"]["figures"], cfg["paths"]["results"]
    preds = load_predictions(cfg)
    add_baseline(preds, cfg)
    max_minors = cfg["decision"]["max_minors_accepted"]
    max_adults = cfg["decision"]["max_adults_blocked"]
    results = pd.DataFrame([evaluate_model(n, d, max_minors, max_adults) for n, d in preds.items()]).set_index("model")
    results.drop(columns=["MAE_ci", "bal_acc_ci"]).round(4).to_csv(out_res / "test_metrics.csv")

    # Tabela de qualidade (§8.3)
    order = ["baseline"] + sorted(m for m in results.index if m.startswith("A")) + \
        sorted(m for m in results.index if m.startswith("B"))
    lines = ["| Modelo | Escore | MAE ↓ [IC 95%] | RMSE ↓ | CS(5) ↑ | AUC ↑ | Acur. bal. em τ_bal ↑ [IC 95%] | "
             "Menores aceitos em τ_bal ↓ | Adultos barrados em τ_bal ↓ | Adultos barrados em τ_seg ↓ | "
             "Menores aceitos em τ_seg | τ_bal | τ_seg |", "|" + "---|" * 13]
    for m in order:
        r = results.loc[m]
        has_age = isinstance(r.get("MAE_ci"), np.ndarray)
        cells = [m, "P(≥18)" if r.score == "p_adult" else "idade"]
        cells += ([f"{r.MAE:.2f} {fmt_ci(r.MAE_ci, 2)}", f"{r.RMSE:.2f}", f"{r['CS5_%']:.1f}%"] if has_age
                  else ["—"] * 3)
        cells += [f"{r.auc:.3f}", f"{r['bal_acc_%@bal']:.1f}% {fmt_ci(r.bal_acc_ci)}",
                  f"{r['menores_aceitos_%@bal']:.1f}%", f"{r['adultos_barrados_%@bal']:.1f}%",
                  f"{r['adultos_barrados_%@seg']:.1f}%", f"{r['menores_aceitos_%@seg']:.1f}%",
                  f"{r.tau_bal:.3g}", f"{r.tau_seg:.3g}"]
        lines.append("| " + " | ".join(cells) + " |")
    table = "\n".join(lines)

    # Melhor A e melhor B escolhidos pela VALIDAÇÃO (acurácia balanceada em τ_bal), nunca pelo teste
    a_models = [m for m in results.index if m.startswith("A")]
    b_models = [m for m in results.index if m.startswith("B")]
    best_a = results.loc[a_models, "val_bal_acc_%"].idxmax() if a_models else None
    best_b = results.loc[b_models, "val_bal_acc_%"].idxmax() if b_models else None
    extra = [f"\nMelhor A (validação): **{best_a}**; melhor B (validação): **{best_b}**."]
    if best_a and best_b:
        ra, rb = results.loc[best_a], results.loc[best_b]
        ta = preds[best_a].set_index("face_id")
        tb = preds[best_b].set_index("face_id").loc[ta.index]
        te = ta.split == "test"
        y = (ta.age_true[te] >= 18).values
        n01, n10, p = mcnemar(y, (ta[ra.score][te] >= ra.tau_bal).values, (tb[rb.score][te] >= rb.tau_bal).values)
        extra.append(f"McNemar (decisão em τ_bal, teste): só {best_a} acerta = {n01}; só {best_b} acerta = {n10}; "
                     f"p = {p:.2g}.")
    if best_a:
        ra = results.loc[best_a]
        ok = ra["bal_acc_%@bal"] >= 80 and ra["adultos_barrados_%@seg"] <= 30
        extra.append(f"Critério de sucesso da Solução A (acur. bal. ≥ 80% em τ_bal e ≤ 30% de adultos barrados em "
                     f"τ_seg): {best_a} tem {ra['bal_acc_%@bal']:.1f}% e {ra['adultos_barrados_%@seg']:.1f}% "
                     f"-> **{'DEU CERTO' if ok else 'NÃO DEU CERTO'}**.")
        passing = [m for m in a_models if results.loc[m, "bal_acc_%@bal"] >= 80
                   and results.loc[m, "adultos_barrados_%@seg"] <= 30]
        extra.append(f"Modelos A que atingem o critério no teste: {', '.join(passing) if passing else 'nenhum'}.")

    lines3 = ["| Modelo | Decididos ↑ | Menores aceitos ↓ | Adultos barrados ↓ | Inconclusivos (menores) | "
              "Inconclusivos (adultos) ↓ | Acerto entre decididos ↑ | τ_inf | τ_seg |", "|" + "---|" * 9]
    for m in order[1:]:
        r = results.loc[m]
        lines3.append(f"| {m} | {r['decididos_%@3']:.1f}% | {r['menores_aceitos_%@3']:.1f}% | "
                      f"{r['adultos_barrados_%@3']:.1f}% | {r['inconclusivos_menores_%@3']:.1f}% | "
                      f"{r['inconclusivos_adultos_%@3']:.1f}% | {r['acerto_decididos_%@3']:.1f}% | "
                      f"{r.tau_inf:.3g} | {r.tau_seg:.3g} |")
    table3 = "\n".join(lines3)

    seeds_md = seeds_table(cfg, results, max_minors, max_adults)

    sub = subgroup_table(preds, results)
    sub_out = sub.copy()
    sub_out["bal_acc_ci"] = sub_out.bal_acc_ci.map(fmt_ci)
    sub_out.round(2).to_csv(out_res / "test_subgroups.csv", index=False)
    sub_lines = ["| Modelo | Grupo | n | Acur. bal. [IC 95%] | Menores aceitos | Adultos barrados | MAE |",
                 "|---|---|---|---|---|---|---|"]
    for _, r in sub.iterrows():                       # acesso por nome (colunas com "%" não viram atributos)
        if r.model in (best_a, best_b) or r.model in MAIN_MODELS:
            mae = f"{r['MAE']:.2f}" if pd.notna(r.get("MAE", np.nan)) else "—"
            sub_lines.append(f"| {r.model} | {r.grupo} | {r.n} | {r['bal_acc_%']:.1f}% {fmt_ci(r.bal_acc_ci)} | "
                             f"{r['menores_aceitos_%']:.1f}% | {r['adultos_barrados_%']:.1f}% | {mae} |")

    (out_res / "resultados.md").write_text(
        "## Teste\n\n" + table + "\n" + "\n".join(extra) +
        "\n\n## Decisão em três saídas (teste)\n\n\"Maior\" se o escore ≥ τ_seg; \"menor\" se < τ_inf; senão "
        "\"inconclusivo\" (verificação com documento). Limiares da validação: ≤ 5% de menores aceitos e ≤ 5% de "
        "adultos barrados. Taxas em % de cada classe real.\n\n" + table3 +
        ("\n\n## Repetições com outras sementes (teste)\n\n" + seeds_md if seeds_md else "") +
        "\n\n## Subgrupos (teste, τ_bal)\n\n" + "\n".join(sub_lines) + "\n")
    print(table)
    print("\n".join(extra))

    models = [m for m in MAIN_MODELS if m in preds]
    fig_mae_by_group(preds, models, out_fig)
    fig_pred_vs_true(preds, models, out_fig)
    fig_acceptance(preds, results, models, out_fig)
    fig_roc(preds, results, models, out_fig)
    fig_confusions(preds, results, models, out_fig)
    fig_curves(cfg, out_fig)
    fig_three_way(preds, results, [m for m in (best_a, best_b) if m], out_fig)
    for m in {best_a, best_b} - {None}:
        fig_examples(preds, results, m, out_fig)


if __name__ == "__main__":
    main()
