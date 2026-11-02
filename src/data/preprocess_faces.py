"""Etapa 3: detecção (YuNet) + alinhamento por 5 landmarks + recorte 128x128 (§5).

Retomável: só processa linhas com status vazio ou 'missing' (imagem original ainda não baixada).
Status final por rosto: ok | no_face (descarte) | missing.
"""
from multiprocessing import Pool

import cv2
import matplotlib
import numpy as np
import pandas as pd

from src.common.config import ROOT, load_config
from src.common.face_align import FaceAligner

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_aligner = None


def crop_region(img, box, pad=1.0):
    """Quadrado de lado (1+pad)*max(w,h) em volta da caixa anotada (x0, y0, x1, y1).
    Devolve o recorte e a caixa em coordenadas do recorte, no formato (x, y, w, h)."""
    x0, y0, x1, y1 = box
    cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * (1 + pad)
    X0, Y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    X1, Y1 = int(min(img.shape[1], cx + s / 2)), int(min(img.shape[0], cy + s / 2))
    return img[Y0:Y1, X0:X1], (x0 - X0, y0 - Y0, x1 - x0, y1 - y0)


def _init(cfg):
    global _aligner
    cv2.setNumThreads(1)
    f = cfg["face"]
    _aligner = FaceAligner(f["yunet"], size=f["size"], scale=f["template_scale"], shift_y=f["template_shift_y"])


def process(job):
    """(face_id, source, src_file, box, out) -> (face_id, status, det_score, det_w)."""
    face_id, source, src_file, box, out = job
    img = cv2.imread(src_file)
    if img is None:
        return face_id, "missing", np.nan, np.nan
    if source == "lagenda":                       # rosto pequeno em cena grande: recorta região 2x
        region, ref = crop_region(img, box)
        face, det = _aligner(region, ref_box=ref)
    else:                                         # imdb_crop já é um recorte centrado no rosto
        face, det = _aligner(img)
    if face is None:
        return face_id, "no_face", np.nan, np.nan
    cv2.imwrite(out, face, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return face_id, "ok", float(det[-1]), float(det[2])


def mosaic(meta, cfg, n=100, seed=0):
    """Controle de qualidade (§5.6): 100 rostos alinhados aleatórios por fonte."""
    for source, g in meta[meta.status == "ok"].groupby("source"):
        g = g.sample(min(n, len(g)), random_state=seed)
        side = int(np.ceil(np.sqrt(len(g))))
        canvas = np.zeros((side * 128, side * 128, 3), np.uint8)
        for k, p in enumerate(g.face_path):
            i, j = divmod(k, side)
            canvas[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128] = cv2.imread(str(ROOT / p))
        cv2.imwrite(str(cfg["paths"]["figures"] / f"mosaico_{source}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])


def discard_report(meta, cfg):
    done = meta[meta.status.isin(["ok", "no_face"])]
    band = pd.cut(done.age, [-1, 12, 17, 25, 39, 59, 200], labels=["0–12", "13–17", "18–24", "25–39", "40–59", "60+"])
    rate = (done.status == "no_face").groupby([done.source, band], observed=True).mean().unstack() * 100
    rate.round(1).to_csv(cfg["paths"]["results"] / "descarte_por_faixa.csv")
    print("taxa de descarte (%) por fonte e faixa:\n", rate.round(1))


def main():
    cfg = load_config()
    meta = pd.read_csv(cfg["paths"]["metadata"])
    for c in ["status", "face_path"]:
        if c not in meta:
            meta[c] = pd.Series(dtype=object)
    for c in ["det_score", "det_w"]:
        if c not in meta:
            meta[c] = np.nan
    meta[["status", "face_path"]] = meta[["status", "face_path"]].astype(object)

    p = cfg["paths"]
    p["faces"].mkdir(parents=True, exist_ok=True)
    todo = meta[meta.status.isna() | (meta.status == "missing")]
    jobs = []
    for r in todo.itertuples():
        src = (p["lagenda_images"] / r.src_path.split("/")[-1] if r.source == "lagenda"
               else p["imdb_crop"] / r.src_path)
        jobs.append((r.face_id, r.source, str(src), (r.x0, r.y0, r.x1, r.y1), str(p["faces"] / f"{r.face_id}.jpg")))
    print(f"{len(jobs)} rostos a processar")

    with Pool(processes=14, initializer=_init, initargs=(cfg,)) as pool:
        res = pool.map(process, jobs, chunksize=64)
    res = pd.DataFrame(res, columns=["face_id", "status", "det_score", "det_w"]).set_index("face_id")
    idx = meta.face_id.isin(res.index)
    meta.loc[idx, ["status", "det_score", "det_w"]] = res.loc[meta.face_id[idx]].values
    ok = meta.status == "ok"
    meta.loc[ok, "face_path"] = "data/processed/faces128/" + meta.face_id[ok] + ".jpg"
    meta.to_csv(p["metadata"], index=False)

    print(meta.groupby(["source", "status"]).size())
    discard_report(meta, cfg)
    mosaic(meta, cfg)


if __name__ == "__main__":
    main()
