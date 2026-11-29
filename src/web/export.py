"""Exporta o melhor modelo da Solução B para a demo do navegador (demo/, README §13.7) e confere a equivalência.

    python -m src.web.export --model B2-dex                     # versão "original" da demo (32 bits)
    python -m src.web.export --model B2-dex-aj --int8           # versão "ajustado": pesos ajustados pelo Claude Opus
                                                                # sem retreino, em 8 bits (README §7.9)
    python -m src.web.export --model B2-reg --variant regressao # qualquer outro B, como uma versão a mais

Gera em demo/models/ (versionado, para a demo rodar sem exportar nada):
  age-<versão>.onnx  rosto alinhado RGB 128x128 (0–255) -> idade estimada e P(≥18). Redimensionamento, normalização
               e softmax ficam DENTRO do grafo, então o JavaScript só entrega os pixels.
  yunet.onnx   o mesmo detector do treino.
  config.json  template do rosto e, para cada versão da rede (chave "models"), arquivo, limiares τ_inf / τ_seg
               (calibrados na validação), erro médio da idade no teste (MAE, faixa de idade na demo) e descrição.
               Exportar uma versão atualiza só a entrada dela; "default" é a versão que a página abre.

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


def export(name, cfg, path):
    net = build_model(name, pretrained=False, cfg=cfg)
    net.load_state_dict(torch.load(cfg["paths"]["models"] / f"{name}.pt", map_location="cpu"))
    model = WebModel(net, input_size(name, cfg), "-dex" in name).eval()
    OUT.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(1, 3, 128, 128) * 255
    torch.onnx.export(model, (dummy,), path, input_names=["face"], output_names=["age", "p_adult"],
                      opset_version=18, dynamo=True, external_data=False)
    return model


def calibrate(sess, cfg, name):
    """Roda o ONNX exportado em toda a validação e o teste e recalcula τ e MAE com ELE (não com o PyTorch): usado
    quando o grafo muda as saídas (quantização em 8 bits) ou quando o modelo não está em test_metrics.csv.
    Os limiares continuam escolhidos só na validação (src.eval.evaluate.evaluate_model)."""
    from src.eval.evaluate import evaluate_model
    meta = pd.read_csv(cfg["paths"]["metadata"])
    meta = meta[(meta.status == "ok") & meta.split.isin(["val", "test"])].reset_index(drop=True)
    ages, ps = [], []
    for p in meta.face_path:
        rgb = cv2.cvtColor(cv2.imread(str(ROOT / p)), cv2.COLOR_BGR2RGB)
        a, pa = sess.run(None, {"face": rgb.transpose(2, 0, 1)[None].astype(np.float32)})
        ages.append(float(a[0])); ps.append(float(pa[0]))
    df = pd.DataFrame({"face_id": meta.face_id, "split": meta.split, "source": meta.source, "gender": meta.gender,
                       "age_true": meta.age, "age_pred": ages, "p_adult": ps, "model": name})
    (ROOT / "reports/predictions/ajuste").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / f"reports/predictions/ajuste/{name}-web.csv", index=False, float_format="%.4f")
    return pd.Series(evaluate_model(name, df, cfg["decision"]["max_minors_accepted"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="padrão: melhor B na validação")
    ap.add_argument("--n", type=int, default=300, help="rostos de teste nas conferências")
    ap.add_argument("--int8", action="store_true", help="quantiza os pesos em 8 bits (~4x menor) e recalibra τ na validação")
    ap.add_argument("--variant", default=None, help='nome da versão na demo (padrão: "ajustado" para *-aj, senão "original")')
    args = ap.parse_args()
    cfg = load_config()
    res = pd.read_csv(cfg["paths"]["results"] / "test_metrics.csv").set_index("model")
    name = args.model or res.filter(regex="^B", axis=0)["val_bal_acc_%"].idxmax()
    variant = args.variant or ("ajustado" if name.endswith("-aj") else "original")
    onnx_path = OUT / f"age-{variant}.onnx"
    print(f"exportando {name} como a versão \"{variant}\"" + (" em 8 bits" if args.int8 else ""))

    OUT.mkdir(parents=True, exist_ok=True)
    model = export(name, cfg, onnx_path)
    if args.int8:                                # pesos das camadas lineares em int8; ativações quantizadas na hora
        from onnxruntime.quantization import QuantType, quantize_dynamic
        fp32 = OUT / "age_fp32.onnx"
        onnx_path.rename(fp32)
        quantize_dynamic(str(fp32), str(onnx_path), weight_type=QuantType.QInt8)
        fp32.unlink()
    if args.int8 or name not in res.index:
        r = calibrate(ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]), cfg, name)
    else:
        r = res.loc[name]
    print(f"decisão sobre {r.score}; τ_inf = {r.tau_inf:.4g}, τ_seg = {r.tau_seg:.4g}; teste: "
          f"AUC {r.auc:.4f}, MAE {r.MAE:.2f}, decididos {r['decididos_%@3']:.1f}%, menores aceitos {r['menores_aceitos_%@3']:.1f}%")
    shutil.copy(cfg["face"]["yunet"], OUT / "yunet.onnx")
    desc = {"B1": "CNN treinada do zero", "B2-reg": "DINOv2 ViT-S/14 + regressão",
            "B2-dex": "DINOv2 ViT-S/14 + DEX, como saiu do treino",
            "B2-dex-aj": "DINOv2 ViT-S/14 + DEX, pesos ajustados pelo Claude Opus sem retreino"}.get(name, name)
    desc += " (8 bits)" if args.int8 else " (32 bits)"
    label = {"original": "Original", "ajustado": "Ajustada pelo Claude Opus"}.get(variant, variant.capitalize())
    f = cfg["face"]
    cpath = OUT / "config.json"
    conf = json.loads(cpath.read_text()) if cpath.exists() else {}
    if "models" not in conf:                     # formato antigo (uma versão só) ou primeiro export
        conf = {"default": variant, "models": {}}
    conf["face"] = {"size": f["size"], "template_scale": f["template_scale"], "template_shift_y": f["template_shift_y"]}
    conf["models"][variant] = {
        "model": name, "score": r.score, "tau_inf": float(r.tau_inf), "tau_seg": float(r.tau_seg),
        "tau_bal": float(r.tau_bal), "mae": round(float(r.MAE), 2), "model_mb": onnx_path.stat().st_size / 1e6,
        "file": onnx_path.name, "label": label, "description": desc}
    if variant == "ajustado" or conf.get("default") not in conf["models"]:
        conf["default"] = variant
    cpath.write_text(json.dumps({"face": conf["face"], "default": conf["default"], "models": conf["models"]},
                                indent=2, ensure_ascii=False))
    print(f"-> {OUT}: {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.0f} MB), yunet.onnx, config.json")

    # (1) ONNX vs. PyTorch (com o mesmo eval_tf do treino) nos rostos alinhados do teste
    meta = pd.read_csv(cfg["paths"]["metadata"])
    te = meta[(meta.split == "test") & (meta.status == "ok")].sample(args.n, random_state=0)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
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
