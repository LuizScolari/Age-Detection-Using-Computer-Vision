"""Demo: foto (ex.: 3x4) -> idade estimada + decisão maior/menor, com o limiar τ_bal calibrado na validação.

    python -m src.predict caminho/da/foto.jpg                  # melhor A e melhor B
    python -m src.predict foto.jpg --model B2-dex --seguro     # usa τ_seg (≤ 5% de menores aceitos)

A imagem é processada só em memória e não é salva (README §11).
"""
import argparse

import cv2
import joblib
import pandas as pd
import torch

from src.classical.features import gabor_bank, vectorize
from src.classical.train import score_of
from src.common.config import load_config
from src.common.face_align import FaceAligner
from src.deep.dataset import make_transforms
from src.deep.models import build_model, dex_predict, input_size


def run_model(name, face, cfg):
    """Devolve (idade estimada ou None, P(maior) ou None)."""
    if name.startswith("A"):
        b = joblib.load(cfg["paths"]["models"] / f"{name}.joblib")
        z = vectorize(face, b, cfg, gabor_bank())
        if b["task"] == "reg":
            return float(b["model"].predict(z)[0]), None
        return None, float(score_of(b["model"], "bin", z)[0])
    head = "dex" if name.endswith("dex") else "reg"
    model = build_model(name, pretrained=False, cfg=cfg)
    model.load_state_dict(torch.load(cfg["paths"]["models"] / f"{name}.pt", map_location="cpu"))
    model.eval()
    _, eval_tf = make_transforms(input_size(name, cfg))
    with torch.no_grad():
        out = model(eval_tf(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))[None])
    if head == "dex":
        age, p = dex_predict(out)
        return float(age[0]), float(p[0])
    return float(out[0, 0]), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", nargs="+", default=None, help="padrão: melhor A e melhor B na validação")
    ap.add_argument("--seguro", action="store_true", help="usa τ_seg em vez de τ_bal")
    ap.add_argument("--tres", action="store_true",
                    help="decisão em três saídas: maior (≥ τ_seg), menor (< τ_inf) ou inconclusivo (pedir documento)")
    args = ap.parse_args()
    cfg = load_config()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"não consegui ler {args.image}")
    f = cfg["face"]
    aligner = FaceAligner(f["yunet"], size=f["size"], scale=f["template_scale"], shift_y=f["template_shift_y"])
    face, det = aligner(img)
    if face is None:
        raise SystemExit("nenhum rosto detectado")

    res = pd.read_csv(cfg["paths"]["results"] / "test_metrics.csv").set_index("model")
    models = args.model or [res.filter(regex=f"^{s}", axis=0)["val_bal_acc_%"].idxmax() for s in "AB"]
    for name in models:
        r = res.loc[name]
        age, p = run_model(name, face, cfg)
        tau = r.tau_seg if args.seguro else r.tau_bal
        score = p if r.score == "p_adult" else age
        decision = "MAIOR de idade" if score >= tau else "MENOR de idade"
        if args.tres:
            decision = ("MAIOR de idade" if score >= r.tau_seg else "MENOR de idade" if score < r.tau_inf
                        else "INCONCLUSIVO: verificar documento")
            tau = f"{r.tau_inf:.3g}–{r.tau_seg:.3g}"
        desc = []
        if age is not None:
            desc.append(f"idade estimada {age:.1f} anos")
        if p is not None:
            desc.append(f"P(≥18) = {p:.2f}")
        print(f"{name}: {', '.join(desc)} -> {decision} (limiar {tau if isinstance(tau, str) else f'{tau:.3g}'} sobre {r.score})")


if __name__ == "__main__":
    main()
