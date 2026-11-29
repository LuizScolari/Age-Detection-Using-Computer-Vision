import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

GROUP_EDGES = [13, 18, 25, 40, 60]                     # 0–12 | 13–17 | 18–24 | 25–39 | 40–59 | 60+
GROUP_NAMES = ["0–12", "13–17", "18–24", "25–39", "40–59", "60+"]
AGE_GRID = np.arange(10, 35.01, 0.25)                  # limiares candidatos sobre a idade prevista
PROB_GRID = np.linspace(0, 1, 201)                     # limiares candidatos sobre P(>=18)


def age_group(age):
    return np.digitize(age, GROUP_EDGES)                # 0..5


def regression_metrics(age, pred):
    err = np.abs(pred - age)
    return {"MAE": err.mean(), "RMSE": np.sqrt(np.mean((pred - age) ** 2)), "CS5_%": 100 * np.mean(err <= 5)}


def binary_metrics(age, score, tau):
    """score = idade prevista (ou P(idade>=18)); decide 'maior' se score >= tau."""
    y, yhat = (age >= 18).astype(int), (score >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"acc_%": 100 * (tp + tn) / len(y),
            "bal_acc_%": 100 * balanced_accuracy_score(y, yhat),
            "f1_macro": f1_score(y, yhat, average="macro"),
            "f1_menor": f1_score(y, yhat, pos_label=0),
            "f1_maior": f1_score(y, yhat, pos_label=1),
            "auc": roc_auc_score(y, score),
            "menores_aceitos_%": 100 * fp / max(fp + tn, 1),     # erro crítico: menor -> "maior"
            "adultos_barrados_%": 100 * fn / max(fn + tp, 1)}


def tune_threshold(age, score, grid, max_minors_accepted=None):
    """Escolhe τ NA VALIDAÇÃO. Sem restrição: maximiza a acurácia balanceada.
    Com restrição (ex.: 0.05): menor τ com no máximo 5% de menores aceitos (barra menos adultos)."""
    y = age >= 18
    if max_minors_accepted is not None:
        for t in np.sort(grid):
            if np.mean(score[~y] >= t) <= max_minors_accepted:
                return float(t)
        return float(np.max(grid))
    return float(max(grid, key=lambda t: balanced_accuracy_score(y, score >= t)))


def tune_lower_threshold(age, score, grid, max_adults_blocked):
    """Limiar inferior da decisão em três saídas, NA VALIDAÇÃO: o maior τ_inf com no máximo
    `max_adults_blocked` dos adultos abaixo dele (decididos como "menor")."""
    adult = score[age >= 18]
    ok = [t for t in np.sort(grid) if np.mean(adult < t) <= max_adults_blocked]
    return float(max(ok)) if ok else float(np.min(grid))


def three_way_metrics(age, score, lo, hi):
    """Decisão em três saídas: "maior" se score >= hi; "menor" se score < lo; senão "inconclusivo"
    (encaminhar para verificação com documento). Taxas em % de cada classe real."""
    y = age >= 18
    maior, menor = score >= hi, score < lo
    inc = ~maior & ~menor
    dec = ~inc
    return {"decididos_%": 100 * dec.mean(),
            "inconclusivos_menores_%": 100 * inc[~y].mean(), "inconclusivos_adultos_%": 100 * inc[y].mean(),
            "menores_aceitos_%": 100 * maior[~y].mean(),            # erro crítico, entre TODOS os menores
            "adultos_barrados_%": 100 * menor[y].mean(),
            "acerto_decididos_%": 100 * np.mean((maior == y)[dec]) if dec.any() else np.nan}


def bootstrap_ci(age, pred, metric, n=1000, seed=0):
    """IC de 95% por bootstrap no teste, ex.: metric=lambda a, p: np.abs(p - a).mean()."""
    rng = np.random.default_rng(seed)
    vals = [metric(age[i], pred[i]) for i in (rng.integers(0, len(age), len(age)) for _ in range(n))]
    return np.percentile(vals, [2.5, 97.5])
