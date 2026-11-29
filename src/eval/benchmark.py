"""Custo (§8.1/§8.3): CPU, batch 1, 200 imagens do teste após 10 de aquecimento, mediana em ms.
Separado em detecção + alinhamento (imagem original) e características + modelo (rosto alinhado)."""
import time

import cv2
import joblib
import numpy as np
import pandas as pd
import torch

from src.common.config import ROOT, load_config
from src.classical.features import gabor_bank, vectorize
from src.common.face_align import FaceAligner
from src.data.preprocess_faces import crop_region
from src.deep.dataset import make_transforms
from src.deep.models import build_model, input_size


def median_ms(fn, items, warmup=10):
    for x in items[:warmup]:
        fn(x)
    ts = []
    for x in items[warmup:]:
        t = time.perf_counter()
        fn(x)
        ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts))


def classical_predictor(path, cfg, bank):
    b = joblib.load(path)
    if hasattr(b["model"], "n_jobs"):                  # batch 1: paralelismo só adiciona overhead
        b["model"].n_jobs = 1

    def run(face):
        return b["model"].predict(vectorize(face, b, cfg, bank))
    m = b["model"]
    n = int(m.support_vectors_.shape[0]) if hasattr(m, "support_vectors_") else None
    return run, n


def deep_predictor(name, cfg):
    model = build_model(name, pretrained=False, cfg=cfg)
    model.load_state_dict(torch.load(cfg["paths"]["models"] / f"{name}.pt", map_location="cpu"))
    model.eval()
    _, eval_tf = make_transforms(input_size(name, cfg))

    @torch.no_grad()
    def run(face):
        return model(eval_tf(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))[None])
    return run, sum(p.numel() for p in model.parameters())


def main():
    cfg = load_config()
    torch.set_num_threads(8)
    meta = pd.read_csv(cfg["paths"]["metadata"])
    te = meta[(meta.split == "test") & (meta.status == "ok")]
    te = te.sample(min(210, len(te)), random_state=0)
    faces = [cv2.imread(str(ROOT / p)) for p in te.face_path]

    f = cfg["face"]
    aligner = FaceAligner(f["yunet"], size=f["size"], scale=f["template_scale"], shift_y=f["template_shift_y"])
    raws = []
    for r in te.itertuples():
        if r.source == "lagenda":
            img = cv2.imread(str(cfg["paths"]["lagenda_images"] / r.src_path.split("/")[-1]))
            raws.append(("lag", img, (r.x0, r.y0, r.x1, r.y1)))
        else:
            raws.append(("imdb", cv2.imread(str(cfg["paths"]["imdb_crop"] / r.src_path)), None))

    def detect_align(x):
        src, img, box = x
        if src == "lag":
            region, ref = crop_region(img, box)
            return aligner(region, ref_box=ref)
        return aligner(img)
    det_ms = median_ms(detect_align, raws)
    print(f"detecção + alinhamento: {det_ms:.1f} ms")

    bank = gabor_bank()
    rows = []
    best = pd.read_csv(cfg["paths"]["results"] / "classical_best.csv").set_index("model")
    for path in sorted(cfg["paths"]["models"].glob("A*.joblib")):
        name = path.stem
        run, n_sv = classical_predictor(path, cfg, bank)
        ms = median_ms(run, faces)
        rows.append({"model": name, "train_s": best.loc[name, "fit_full_s"], "model_ms": ms, "total_ms": ms + det_ms,
                     "size_MB": path.stat().st_size / 1e6, "params_or_sv": f"{n_sv} vetores de suporte" if n_sv else ""})
    deep = pd.read_csv(cfg["paths"]["results"] / "deep_summary.csv").set_index("model")
    for name in deep.index:
        run, n_params = deep_predictor(name, cfg)
        ms = median_ms(run, faces)
        path = cfg["paths"]["models"] / f"{name}.pt"
        rows.append({"model": name, "train_s": deep.loc[name, "train_s"], "model_ms": ms, "total_ms": ms + det_ms,
                     "size_MB": path.stat().st_size / 1e6, "params_or_sv": f"{n_params / 1e6:.2f} M parâmetros"})
    df = pd.DataFrame(rows).round(2)
    df.to_csv(cfg["paths"]["results"] / "benchmark.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
