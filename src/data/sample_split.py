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


def check_reference(df, ref_path):
    """O splits.csv versionado é a referência: em outra máquina, a amostra e o split devem sair idênticos."""
    if not ref_path.exists():
        df[["face_id", "split"]].to_csv(ref_path, index=False)
        print(f"referência criada: {ref_path}")
        return
    ref = pd.read_csv(ref_path)
    same = len(ref) == len(df) and (ref.face_id.values == df.face_id.values).all() \
        and (ref.split.values == df.split.values).all()
    if same:
        print(f"amostra e split idênticos à referência ({ref_path.name}, {len(ref)} rostos)")
    else:
        print(f"ATENÇÃO: amostra/split diferentes de {ref_path.name} ({len(df)} vs {len(ref)} rostos). "
              "Os resultados não serão comparáveis com os do repositório.")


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
    check_reference(df, cfg["paths"]["results"] / "splits.csv")

    minor = df.age < 18
    print(f"{len(df)} rostos -> {out}")
    print(pd.crosstab(df.source, minor.map({True: "menor", False: "maior"}), margins=True))
    print("zona crítica 13–22:", df.age.between(13, 22).sum(), "| gênero:", df.gender.value_counts().to_dict())
    print(df.groupby("split").agg(rostos=("age", "size"), menores_pct=("age", lambda a: 100 * (a < 18).mean())))


if __name__ == "__main__":
    main()
