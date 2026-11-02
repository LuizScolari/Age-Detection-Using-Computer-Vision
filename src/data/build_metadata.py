"""Etapa 2a: CSV unificado (IMDB-clean + LAGENDA) com os filtros do README §4.3–4.4.

IMDB-clean: mantém só os rostos cuja caixa coincide (IoU >= imdb_min_iou) com a face_location
do IMDB-WIKI, garantindo que o recorte do imdb_crop é da pessoa rotulada.
LAGENDA: filtra age != -1 e face_x0 != -1 e mantém só imagens presentes no espelho do Hugging Face.
"""
import json

import numpy as np
import pandas as pd
from scipy.io import loadmat

from src.common.config import load_config

COLS = ["face_id", "source", "src_path", "x0", "y0", "x1", "y1", "age", "gender", "group_id", "yaw", "pitch"]


def iou_xyxy(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def load_imdb(cfg):
    m = loadmat(cfg["paths"]["imdb_mat"])["imdb"][0, 0]
    paths = [p[0] for p in m["full_path"][0]]
    face_loc = {p: l[0].astype(np.float64) for p, l in zip(paths, m["face_location"][0])}  # imagem ORIGINAL

    clean = pd.concat(pd.read_csv(cfg["paths"]["imdb_clean"] / f"imdb_{s}_new.csv") for s in ["train", "valid", "test"])
    boxes = clean[["filename", "x_min", "y_min", "x_max", "y_max"]].itertuples(index=False)
    iou = np.array([iou_xyxy(face_loc[fn], (x0, y0, x1, y1)) if fn in face_loc else 0.0
                    for fn, x0, y0, x1, y1 in boxes])
    n0 = len(clean)
    clean = clean[iou >= cfg["sampling"]["imdb_min_iou"]]
    print(f"IMDB-clean: {n0} rostos, {len(clean)} com IoU >= {cfg['sampling']['imdb_min_iou']}")
    return pd.DataFrame({
        "source": "imdb", "src_path": clean.filename.values,
        "x0": clean.x_min.values, "y0": clean.y_min.values, "x1": clean.x_max.values, "y1": clean.y_max.values,
        "age": clean.age.values.astype(int), "gender": clean.gender.values,
        "group_id": "imdb:" + clean.filename.str.extract(r"(nm\d+)")[0].values,
        "yaw": clean.head_yaw.values, "pitch": clean.head_pitch.values})


def load_lagenda(cfg):
    lag = pd.read_csv(cfg["paths"]["lagenda_csv"])
    lag = lag[(lag.age != -1) & (lag.face_x0 != -1)]
    n0 = len(lag)
    mirror = json.load(open(cfg["paths"]["lagenda_mirror_index"]))
    fn = lag.img_name.str.split("/").str[-1]
    lag = lag[fn.isin(mirror)]
    print(f"LAGENDA: {n0} rostos rotulados, {len(lag)} em imagens do espelho HF")
    return pd.DataFrame({
        "source": "lagenda", "src_path": lag.img_name.values,
        "x0": lag.face_x0.values, "y0": lag.face_y0.values, "x1": lag.face_x1.values, "y1": lag.face_y1.values,
        "age": lag.age.round().astype(int).values, "gender": lag.gender.values,
        "group_id": "lagenda:" + lag.img_name.str.split("/").str[-1].values,
        "yaw": np.nan, "pitch": np.nan})


def main():
    cfg = load_config()
    df = pd.concat([load_imdb(cfg), load_lagenda(cfg)], ignore_index=True)
    df = df[(df.x1 - df.x0) >= cfg["sampling"]["min_face_px"]].reset_index(drop=True)
    df["face_id"] = [f"{s[:3]}_{i:06d}" for s, i in zip(df.source, df.groupby("source").cumcount())]
    out = cfg["paths"]["interim"] / "unified.csv"
    df[COLS].to_csv(out, index=False)
    print(f"largura >= {cfg['sampling']['min_face_px']} px: {len(df)} rostos -> {out}")
    print(df.groupby("source").agg(rostos=("age", "size"), menores=("age", lambda a: (a < 18).sum()),
                                   grupos=("group_id", "nunique")))


if __name__ == "__main__":
    main()
