"""Explicabilidade (§8.4): mapas de sensibilidade à oclusão do melhor modelo A e do melhor modelo B.

Para cada rosto alinhado do teste, um quadrado cinza percorre a imagem e mede-se quanto o escore da decisão
muda (idade prevista ou P(≥18)). A média sobre muitos rostos mostra QUAIS REGIÕES do rosto cada solução usa.
O método é o mesmo para as duas soluções (não depende de gradientes), então a comparação é justa.

    python -m src.eval.explain                  # melhor A e melhor B (pela validação)
    python -m src.eval.explain --n 300          # mais rostos (mais lento na Solução A)

A figura mostra só o rosto MÉDIO do conjunto (não identifica ninguém) e pode ser versionada.
"""
import argparse
from multiprocessing import Pool

import cv2
import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch

from src.common.config import ROOT, load_config
from src.classical.features import gabor_bank, vectorize
from src.classical.train import score_of
from src.deep.dataset import make_transforms
from src.deep.models import build_model, dex_predict, input_size

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PATCH, STRIDE = 24, 8                                # quadrado de oclusão (px no rosto de 128) e passo


def occlusions(face):
    """Rosto original + uma cópia por posição do quadrado cinza; devolve as imagens e as posições."""
    h, w = face.shape[:2]
    pos = [(y, x) for y in range(0, h - PATCH + 1, STRIDE) for x in range(0, w - PATCH + 1, STRIDE)]
    imgs = [face]
    for y, x in pos:
        f = face.copy()
        f[y:y + PATCH, x:x + PATCH] = 128
        imgs.append(f)
    return imgs, pos


def to_map(delta, pos, shape):
    """Espalha |Δescore| de cada posição sobre os pixels cobertos (média onde os quadrados se sobrepõem)."""
    acc, cnt = np.zeros(shape, np.float64), np.zeros(shape, np.float64)
    for d, (y, x) in zip(delta, pos):
        acc[y:y + PATCH, x:x + PATCH] += d
        cnt[y:y + PATCH, x:x + PATCH] += 1
    return acc / np.maximum(cnt, 1)


# ---------------------------------------------------------------- Solução A (CPU, em paralelo por rosto)
_A = {}


def _init_a(path, cfg):
    cv2.setNumThreads(1)
    b = joblib.load(path)
    if hasattr(b["model"], "n_jobs"):
        b["model"].n_jobs = 1
    _A.update(b=b, cfg=cfg, bank=gabor_bank())


def _score_a(face):
    b = _A["b"]
    imgs, pos = occlusions(face)
    z = np.vstack([vectorize(f, b, _A["cfg"], _A["bank"]) for f in imgs])
    s = b["model"].predict(z) if b["task"] == "reg" else score_of(b["model"], "bin", z)
    return to_map(np.abs(s[1:] - s[0]), pos, face.shape[:2])


def maps_classical(name, faces, cfg, workers):
    with Pool(workers, initializer=_init_a, initargs=(cfg["paths"]["models"] / f"{name}.joblib", cfg)) as pool:
        return np.stack(pool.map(_score_a, faces, chunksize=4))


# ---------------------------------------------------------------- Solução B (GPU se houver)
@torch.no_grad()
def maps_deep(name, faces, cfg, score_col):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(name, pretrained=False, cfg=cfg)
    model.load_state_dict(torch.load(cfg["paths"]["models"] / f"{name}.pt", map_location="cpu"))
    model.to(dev).eval()
    _, eval_tf = make_transforms(input_size(name, cfg))
    out = []
    for face in faces:
        imgs, pos = occlusions(face)
        x = torch.stack([eval_tf(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in imgs]).to(dev)
        y = model(x)
        if y.shape[1] > 1:                                       # DEX
            age, p = dex_predict(y)
            s = p if score_col == "p_adult" else age
        else:
            s = y.squeeze(1)
        s = s.float().cpu().numpy()
        out.append(to_map(np.abs(s[1:] - s[0]), pos, face.shape[:2]))
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None, help="padrão: melhor A e melhor B na validação")
    ap.add_argument("--n", type=int, default=200, help="rostos de teste (amostra fixa, faixa 10–30 anos)")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    cfg = load_config()

    res = pd.read_csv(cfg["paths"]["results"] / "test_metrics.csv").set_index("model")
    models = args.models or [res.filter(regex=f"^{s}", axis=0)["val_bal_acc_%"].idxmax() for s in "AB"]
    meta = pd.read_csv(cfg["paths"]["metadata"])
    te = meta[(meta.split == "test") & (meta.status == "ok") & meta.age.between(10, 30)]   # perto dos 18 anos
    te = te.sample(min(args.n, len(te)), random_state=0)
    faces = [cv2.imread(str(ROOT / p)) for p in te.face_path]
    mean_face = cv2.cvtColor(np.mean(faces, axis=0).astype(np.uint8), cv2.COLOR_BGR2RGB)

    maps = {}
    for m in models:
        col = res.loc[m, "score"]
        print(f"{m}: oclusão em {len(faces)} rostos ({'P(≥18)' if col == 'p_adult' else 'idade'})")
        per_face = maps_classical(m, faces, cfg, args.workers) if m.startswith("A") else maps_deep(m, faces, cfg, col)
        per_face /= per_face.reshape(len(per_face), -1).max(1)[:, None, None] + 1e-9   # cada rosto pesa igual
        maps[m] = per_face.mean(0)
    np.savez(cfg["paths"]["results"] / "mapas_oclusao.npz", **maps)

    fig, axes = plt.subplots(1, len(models) + 1, figsize=(3.6 * (len(models) + 1), 3.8))
    axes[0].imshow(mean_face)
    axes[0].set_title(f"rosto médio (n = {len(faces)})", loc="left", fontsize=9)
    for ax, m in zip(axes[1:], models):
        ax.imshow(mean_face)
        im = ax.imshow(maps[m] / maps[m].max(), cmap="inferno", alpha=0.6, vmin=0, vmax=1)
        ax.set_title(f"{m}: sensibilidade à oclusão", loc="left", fontsize=9)
    for ax in axes:
        ax.axis("off")
        ax.grid(False)
    fig.colorbar(im, ax=axes[1:], fraction=0.03, label="mudança relativa do escore")
    fig.suptitle("Onde cada solução olha (teste, 10–30 anos)", x=0.01, ha="left")
    fig.savefig(cfg["paths"]["figures"] / "mapa_oclusao.png", dpi=120, bbox_inches="tight")
    print(f"-> {cfg['paths']['figures'] / 'mapa_oclusao.png'}")


if __name__ == "__main__":
    main()
