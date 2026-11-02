"""Etapa 2b: amostragem com cotas por (fonte, ano de idade) e divisão 5:1:1 por identidade/imagem (§4.4–4.5)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.common.config import load_config, quota_for_age

BAND_EDGES = [-1, 12, 17, 25, 39, 59, 200]


def sample_quota(df, quota, seed):
    """Até `quota` rostos por (fonte, idade), sorteados com semente fixa."""
    parts = []
    for (_, age), g in df.groupby(["source", "age"]):
        n = min(len(g), quota_for_age(age, quota))
        if n:
            parts.append(g.sample(n, random_state=seed))
    return pd.concat(parts).sort_values("face_id").reset_index(drop=True)


def split(df, n_folds, test_fold, val_fold, seed):
    band = pd.cut(df.age, BAND_EDGES, labels=False)
    strata = df.source + "_" + band.astype(str)
    fold = np.empty(len(df), int)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(sgkf.split(df, strata, groups=df.group_id)):
        fold[idx] = k
    return np.select([fold == test_fold, fold == val_fold], ["test", "val"], "train")


def main():
    cfg = load_config()
    df = pd.read_csv(cfg["paths"]["interim"] / "unified.csv")
    df = sample_quota(df, cfg["sampling"]["quota"], cfg["seed"])
    df.to_csv(cfg["paths"]["interim"] / "sampled.csv", index=False)
    df["split"] = split(df, **cfg["split"], seed=cfg["seed"])
    assert df.groupby("group_id").split.nunique().max() == 1   # nenhuma pessoa/imagem em dois splits

    out = cfg["paths"]["metadata"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    df[["face_id", "split"]].to_csv(cfg["paths"]["results"] / "splits.csv", index=False)

    minor = df.age < 18
    print(f"{len(df)} rostos -> {out}")
    print(pd.crosstab(df.source, minor.map({True: "menor", False: "maior"}), margins=True))
    print("zona crítica 13–22:", df.age.between(13, 22).sum(), "| gênero:", df.gender.value_counts().to_dict())
    print(df.groupby("split").agg(rostos=("age", "size"), menores_pct=("age", lambda a: 100 * (a < 18).mean())))


if __name__ == "__main__":
    main()
