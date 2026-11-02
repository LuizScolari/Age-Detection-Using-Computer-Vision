import numpy as np
import pandas as pd

COLS = ["face_id", "split", "source", "gender", "age_true", "age_pred", "p_adult", "model"]


def save_predictions(meta, model, out_dir, age_pred=None, p_adult=None):
    """Formato único (§13.4): uma linha por rosto de validação/teste. `meta` alinhado com as predições."""
    n = len(meta)
    df = pd.DataFrame({
        "face_id": meta.face_id.values, "split": meta.split.values, "source": meta.source.values,
        "gender": meta.gender.values, "age_true": meta.age.values,
        "age_pred": np.round(age_pred, 3) if age_pred is not None else np.full(n, np.nan),
        "p_adult": np.round(p_adult, 5) if p_adult is not None else np.full(n, np.nan),
        "model": model})
    out_dir.mkdir(parents=True, exist_ok=True)
    df[COLS].to_csv(out_dir / f"{model}.csv", index=False)
