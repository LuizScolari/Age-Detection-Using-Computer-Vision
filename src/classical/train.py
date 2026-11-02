"""Etapa 5b: Solução A (§6). Para cada experimento: StandardScaler + PCA (ajustados no treino),
busca de hiperparâmetros na validação fixa, re-treino da melhor combinação no treino completo
e predições de validação + teste no formato comum.

    python -m src.classical.train                 # A1..A6 em ordem
    python -m src.classical.train --exp A4 A5     # só alguns

Cada experimento gera duas versões (§6.6): regressão da idade (<ID>-reg) e binário direto (<ID>-bin).
A4, A5 e A6 usam a melhor característica de A1–A3 (menor MAE de validação da regressão).
"""
import argparse
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from src.common.config import load_config, quick_subset, seed_everything
from src.common.predictions import save_predictions

EXPERIMENTS = {"A1": (["lbp"], "svm"), "A2": (["hog"], "svm"), "A3": (["lbp", "hog"], "svm"),
               "A4": ("best", "rf"), "A5": ("best", "knn"), "A6": ("best+gabor", "svm")}
FEATURE_EXPS = ["A1", "A2", "A3"]


def make_model(kind, task, p, g0):
    """Modelo do scikit-learn a partir de uma combinação da grade. gamma é relativo a g0 (= 'scale')."""
    if kind == "svm":
        if task == "reg":
            return SVR(C=p["C"], gamma=p["gamma_x"] * g0, epsilon=p["epsilon"], cache_size=2000)
        return SVC(C=p["C"], gamma=p["gamma_x"] * g0, class_weight="balanced", cache_size=2000)
    if kind == "rf":
        cls = RandomForestRegressor if task == "reg" else RandomForestClassifier
        extra = {} if task == "reg" else {"class_weight": "balanced_subsample"}
        return cls(n_estimators=300, max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                   max_features="sqrt" if task == "bin" else 1 / 3, n_jobs=-1, random_state=0, **extra)
    cls = KNeighborsRegressor if task == "reg" else KNeighborsClassifier
    return cls(n_neighbors=p["k"], weights=p["weights"], n_jobs=-1)


def grid(kind, task, quick=False):
    if quick:                                                  # modo rápido: uma combinação só
        return ParameterGrid({"svm": {"C": [10], "gamma_x": [1], **({"epsilon": [3]} if task == "reg" else {})},
                              "rf": {"max_depth": [20], "min_samples_leaf": [5]},
                              "knn": {"k": [15], "weights": ["distance"]}}[kind])
    if kind == "svm":
        g = {"C": [1, 10, 100], "gamma_x": [1 / 3, 1, 3]}
        return ParameterGrid({**g, "epsilon": [1, 3]} if task == "reg" else g)
    if kind == "rf":
        return ParameterGrid({"max_depth": [None, 20], "min_samples_leaf": [1, 5]})
    return ParameterGrid({"k": [5, 15, 31, 61], "weights": ["uniform", "distance"]})


def score_of(model, task, Z):
    """Regressão: idade prevista. Binário: P(maior) (sigmoide da margem no SVC, que é monotônica)."""
    if task == "reg":
        return model.predict(Z)
    if hasattr(model, "predict_proba") and not isinstance(model, SVC):
        return model.predict_proba(Z)[:, 1]
    return 1 / (1 + np.exp(-model.decision_function(Z)))


class Data:
    """Características carregadas sob demanda e PCA em cache (PCA-256 ajustado uma vez; PCA-128 = 128 primeiros)."""

    def __init__(self, cfg):
        self.cfg, self.dir = cfg, cfg["paths"]["features"]
        ids = pd.read_csv(self.dir / "ids.csv")
        meta = pd.read_csv(cfg["paths"]["metadata"]).set_index("face_id").loc[ids.face_id].reset_index()
        self.meta = meta
        self.idx = quick_subset({s: np.flatnonzero(meta.split.values == s) for s in ["train", "val", "test"]}, cfg)
        self.age = {s: meta.age.values[i].astype(np.float32) for s, i in self.idx.items()}
        self.adult = {s: (a >= 18).astype(int) for s, a in self.age.items()}
        self._pca = {}

    def reduced(self, feats, n_comp):
        key = tuple(feats)
        if key not in self._pca:
            X = np.hstack([np.load(self.dir / f"{f}.npy", mmap_mode="r") for f in feats]).astype(np.float32)
            t = time.perf_counter()
            sc = StandardScaler().fit(X[self.idx["train"]])
            k = max(self.cfg["classical"]["pca"])
            pca = PCA(k, svd_solver="randomized", random_state=self.cfg["seed"]).fit(sc.transform(X[self.idx["train"]]))
            Z = pca.transform(sc.transform(X)).astype(np.float32)
            print(f"  scaler+PCA {'+'.join(feats)}: {X.shape[1]} -> {k} dims, "
                  f"{100 * pca.explained_variance_ratio_.sum():.1f}% da variância, {time.perf_counter() - t:.0f} s")
            self._pca[key] = (Z, sc, pca)
            del X
        Z, sc, pca = self._pca[key]
        return {s: Z[i, :n_comp] for s, i in self.idx.items()}, sc, pca


def run(exp, feats, kind, data, cfg, search_n, log_rows):
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(data.idx["train"]), min(search_n, len(data.idx["train"])), replace=False) \
        if kind == "svm" else np.arange(len(data.idx["train"]))
    summary = []
    for task in ["reg", "bin"]:
        y = data.age if task == "reg" else data.adult
        best = None
        for n_comp in cfg["classical"]["pca"]:
            Z, sc, pca = data.reduced(feats, n_comp)
            g0 = 1.0 / (n_comp * Z["train"].var())                # igual ao gamma="scale" do scikit-learn
            for p in grid(kind, task, cfg["quick"]):
                t = time.perf_counter()
                m = make_model(kind, task, p, g0).fit(Z["train"][sub], y["train"][sub])
                fit_s = time.perf_counter() - t
                s = score_of(m, task, Z["val"])
                val = (np.abs(s - y["val"]).mean() if task == "reg"
                       else balanced_accuracy_score(y["val"], m.predict(Z["val"])))
                log_rows.append({"exp": exp, "features": "+".join(feats), "model": kind, "task": task,
                                 "n_comp": n_comp, **{k: str(v) for k, v in p.items()},
                                 "n_train": len(sub), "val_MAE" if task == "reg" else "val_bal_acc": val,
                                 "fit_s": round(fit_s, 2)})
                better = best is None or (val < best[0] if task == "reg" else val > best[0])
                if better:
                    best = (val, n_comp, p, g0)
                print(f"  {exp}-{task} pca={n_comp} {p}: {'MAE' if task == 'reg' else 'bal_acc'}={val:.4f} ({fit_s:.1f} s)")

        val, n_comp, p, g0 = best
        Z, sc, pca = data.reduced(feats, n_comp)
        t = time.perf_counter()
        m = make_model(kind, task, p, g0).fit(Z["train"], y["train"])      # melhor combinação, treino completo
        fit_s = time.perf_counter() - t
        ev = np.concatenate([data.idx["val"], data.idx["test"]])
        s = score_of(m, task, np.vstack([Z["val"], Z["test"]]))
        name = f"{exp}-{task}"
        save_predictions(data.meta.iloc[ev], name, cfg["paths"]["predictions"],
                         age_pred=s if task == "reg" else None, p_adult=s if task == "bin" else None)
        joblib.dump({"features": feats, "scaler": sc, "pca": pca, "n_comp": n_comp, "model": m, "task": task},
                    cfg["paths"]["models"] / f"{name}.joblib", compress=3)
        n_sv = int(m.support_vectors_.shape[0]) if kind == "svm" else None
        summary.append({"model": name, "features": "+".join(feats), "classifier": kind, "n_comp": n_comp,
                        "params": str(p), "val_score": val, "fit_full_s": round(fit_s, 1), "n_support": n_sv})
        print(f"  => {name}: melhor pca={n_comp} {p}, re-treino completo em {fit_s:.0f} s")
    return summary


def best_features(cfg):
    log = pd.read_csv(cfg["paths"]["results"] / "classical_best.csv")
    reg = log[log.model.isin([f"{e}-reg" for e in FEATURE_EXPS])]
    return reg.loc[reg.val_score.idxmin(), "features"].split("+")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=list(EXPERIMENTS))
    ap.add_argument("--search-n", type=int, default=8000, help="amostras de treino na busca do SVM (custo ~n²)")
    args = ap.parse_args()
    cfg = load_config()
    seed_everything(cfg["seed"])
    data = Data(cfg)
    res_dir = cfg["paths"]["results"]
    for exp in args.exp:
        feats, kind = EXPERIMENTS[exp]
        if feats == "best":
            feats = best_features(cfg)
        elif feats == "best+gabor":
            feats = best_features(cfg) + ["gabor"]
        print(f"== {exp}: {'+'.join(feats)} -> {kind}")
        log_rows = []
        summary = run(exp, feats, kind, data, cfg, args.search_n, log_rows)
        for fname, rows in [("val_classical.csv", log_rows), ("classical_best.csv", summary)]:
            path = res_dir / fname
            old = pd.read_csv(path) if path.exists() else pd.DataFrame()
            if len(old):
                key = "exp" if fname == "val_classical.csv" else "model"
                old = old[~old[key].astype(str).str.startswith(exp)]
            pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(path, index=False)


if __name__ == "__main__":
    main()
