"""Exporta o melhor modelo da Solução B para a demo do navegador (demo/, README §13.7) e confere a equivalência.

    python -m src.web.export                 # melhor B pela validação
    python -m src.web.export --model B2-reg

Gera em demo/models/ (fora do git: os pesos derivam de dados de uso acadêmico):
  age.onnx     rosto alinhado RGB 128x128 (0–255) -> idade estimada e P(≥18). Redimensionamento, normalização
               e softmax ficam DENTRO do grafo, então o JavaScript só entrega os pixels.
  yunet.onnx   o mesmo detector do treino.
  config.json  limiares τ_inf / τ_seg da decisão em três saídas (calibrados na validação), erro médio da idade
               no teste (MAE, usado na faixa de idade da demo) e o template do rosto.

Conferências: (1) ONNX vs. PyTorch nos rostos de teste; (2) pipeline da demo (src/web/reference.py, mesma
lógica do app.js) vs. pipeline do treino (OpenCV), nas imagens originais do teste.
"""
import argparse
import json
import shutil

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.config import ROOT, load_config
from src.common.face_align import FaceAligner
from src.data.preprocess_faces import crop_region
from src.deep.dataset import MEAN, STD, make_transforms
from src.deep.models import AGES, build_model, input_size
from src.web.reference import align, detect_largest

OUT = ROOT / "demo" / "models"


class WebModel(nn.Module):
    """Pré-processamento + rede + pós-processamento num único grafo."""

    def __init__(self, net, size, dex):
        super().__init__()
        self.net, self.size, self.dex = net, size, dex
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.register_buffer("ages", AGES.clone())

    def forward(self, face):
        x = F.interpolate(face / 255.0, size=(self.size, self.size), mode="bilinear", align_corners=False)
        y = self.net((x - self.mean) / self.std)
        if self.dex:
            p = y.softmax(1)
            return (p * self.ages).sum(1), p[:, 18:].sum(1)
        age = y[:, 0]
        return age, torch.full_like(age, float("nan"))


def export(name, cfg):
    net = build_model(name, pretrained=False, cfg=cfg)
    net.load_state_dict(torch.load(cfg["paths"]["models"] / f"{name}.pt", map_location="cpu"))
    model = WebModel(net, input_size(name, cfg), name.endswith("dex")).eval()
    OUT.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(1, 3, 128, 128) * 255
    torch.onnx.export(model, (dummy,), OUT / "age.onnx", input_names=["face"], output_names=["age", "p_adult"],
                      opset_version=18, dynamo=True, external_data=False)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="padrão: melhor B na validação")
    ap.add_argument("--n", type=int, default=300, help="rostos de teste nas conferências")
    args = ap.parse_args()
    cfg = load_config()
    res = pd.read_csv(cfg["paths"]["results"] / "test_metrics.csv").set_index("model")
    name = args.model or res.filter(regex="^B", axis=0)["val_bal_acc_%"].idxmax()
    r = res.loc[name]
    print(f"exportando {name} (decisão sobre {r.score}; τ_inf = {r.tau_inf:.4g}, τ_seg = {r.tau_seg:.4g})")

    model = export(name, cfg)
    shutil.copy(cfg["face"]["yunet"], OUT / "yunet.onnx")
    desc = {"B1": "CNN treinada do zero", "B2-reg": "DINOv2 ViT-S/14 + regressão",
            "B2-dex": "DINOv2 ViT-S/14 + DEX"}.get(name, name)
    f = cfg["face"]
    (OUT / "config.json").write_text(json.dumps({
        "model": name, "description": desc, "score": r.score, "tau_inf": float(r.tau_inf), "tau_seg": float(r.tau_seg),
        "tau_bal": float(r.tau_bal), "mae": round(float(r.MAE), 2), "model_mb": (OUT / "age.onnx").stat().st_size / 1e6,
        "face": {"size": f["size"], "template_scale": f["template_scale"], "template_shift_y": f["template_shift_y"]},
    }, indent=2))
    print(f"-> {OUT}: age.onnx ({(OUT / 'age.onnx').stat().st_size / 1e6:.0f} MB), yunet.onnx, config.json")

    # (1) ONNX vs. PyTorch (com o mesmo eval_tf do treino) nos rostos alinhados do teste
    meta = pd.read_csv(cfg["paths"]["metadata"])
    te = meta[(meta.split == "test") & (meta.status == "ok")].sample(args.n, random_state=0)
    sess = ort.InferenceSession(str(OUT / "age.onnx"), providers=["CPUExecutionProvider"])
    _, eval_tf = make_transforms(input_size(name, cfg))
    d_age, d_p = [], []
    with torch.no_grad():
        for p in te.face_path:
            rgb = cv2.cvtColor(cv2.imread(str(ROOT / p)), cv2.COLOR_BGR2RGB)
            out = model.net(eval_tf(rgb)[None])
            if model.dex:
                pr = out.softmax(1)
                a_t, p_t = float((pr * AGES).sum()), float(pr[0, 18:].sum())
            else:
                a_t, p_t = float(out[0, 0]), np.nan
            a_o, p_o = sess.run(None, {"face": rgb.transpose(2, 0, 1)[None].astype(np.float32)})
            d_age.append(abs(a_o[0] - a_t))
            d_p.append(abs(p_o[0] - p_t))
    print(f"(1) ONNX vs. PyTorch em {args.n} rostos: |Δ idade| médio {np.mean(d_age):.3f} anos (máx {np.max(d_age):.3f})"
          + (f", |Δ P(≥18)| médio {np.nanmean(d_p):.4f}" if model.dex else ""))

    # (2) pipeline da demo vs. pipeline do treino, a partir das imagens originais
    yun = ort.InferenceSession(str(OUT / "yunet.onnx"), providers=["CPUExecutionProvider"])
    aligner = FaceAligner(f["yunet"], size=f["size"], scale=f["template_scale"], shift_y=f["template_shift_y"])
    s_col = r.score
    agree, n, diffs = 0, 0, []
    for row in te.itertuples():
        if row.source == "lagenda":
            img = cv2.imread(str(cfg["paths"]["lagenda_images"] / row.src_path.split("/")[-1]))
            img, _ = crop_region(img, (row.x0, row.y0, row.x1, row.y1))
        else:
            img = cv2.imread(str(cfg["paths"]["imdb_crop"] / row.src_path))
        face_cv, _ = aligner(img)
        det = detect_largest(yun, img)
        if face_cv is None or det is None:
            continue
        outs = [sess.run(None, {"face": cv2.cvtColor(fc, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32)})
                for fc in (face_cv, align(img, det[4:14], f["size"], f["template_scale"], f["template_shift_y"]))]
        sc = [o[1][0] if s_col == "p_adult" else o[0][0] for o in outs]
        lab = [("maior" if s >= r.tau_seg else "menor" if s < r.tau_inf else "inc") for s in sc]
        agree += lab[0] == lab[1]
        diffs.append(abs(outs[0][0][0] - outs[1][0][0]))
        n += 1
    print(f"(2) demo vs. treino em {n} imagens originais: mesma decisão em {100 * agree / n:.1f}%, "
          f"|Δ idade| médio {np.mean(diffs):.2f} anos (alinhamento por mínimos quadrados vs. LMEDS do OpenCV)")


if __name__ == "__main__":
    main()
