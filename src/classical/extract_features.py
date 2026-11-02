"""Etapa 5a: LBP, HOG e Gabor de todos os rostos alinhados -> data/processed/features/{lbp,hog,gabor}.npy.

A ordem das linhas segue features/ids.csv (face_id), igual para todas as características.
"""
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from src.common.config import ROOT, load_config
from src.classical.features import extract_all, gabor_bank

NAMES = ["lbp", "hog", "gabor"]
_state = {}


def _init(cfg):
    cv2.setNumThreads(1)
    _state["cfg"], _state["bank"] = cfg, gabor_bank()


def _extract(path):
    f = extract_all(cv2.imread(str(ROOT / path)), _state["cfg"], _state["bank"])
    return [f[n] for n in NAMES]


def main():
    cfg = load_config()
    meta = pd.read_csv(cfg["paths"]["metadata"])
    meta = meta[meta.status == "ok"]
    out = cfg["paths"]["features"]
    out.mkdir(parents=True, exist_ok=True)
    with Pool(14, initializer=_init, initargs=(cfg,)) as pool:
        feats = pool.map(_extract, meta.face_path, chunksize=64)
    for k, n in enumerate(NAMES):
        X = np.stack([f[k] for f in feats])
        np.save(out / f"{n}.npy", X)
        print(n, X.shape)
    meta[["face_id"]].to_csv(out / "ids.csv", index=False)


if __name__ == "__main__":
    main()
