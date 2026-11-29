"""Servidor local da demo (README §13.7): serve demo/ e roda a Solução A (clássica) em Python.

    python -m src.web.server            # http://localhost:8000
    python -m src.web.server --port 8080

A Solução B roda no navegador (ONNX). A Solução A depende de scikit-image/scikit-learn e do mesmo código do
treino (LBP, HOG, Gabor, PCA, SVM), então roda aqui, neste processo: o navegador detecta e alinha o rosto e
manda só o recorte de 128x128 para 127.0.0.1. Nada sai do computador, e o recorte não é salvo.

Rotas: GET /api/classical (modelos e limiares) e POST /api/classical (corpo: 128*128*3 bytes RGB).
"""
import argparse
import json
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import joblib
import numpy as np
import pandas as pd

from src.classical.features import gabor_bank, vectorize
from src.classical.train import score_of
from src.common.config import ROOT, load_config

DESC = {"A1": "LBP", "A2": "HOG", "A3": "LBP + HOG", "A6": "LBP + HOG + Gabor"}


class Classical:
    """Melhor A pela validação (decisão) + o regressor com as mesmas características (idade estimada)."""

    def __init__(self, cfg):
        self.cfg = cfg
        res = pd.read_csv(cfg["paths"]["results"] / "test_metrics.csv").set_index("model")
        self.name = res.filter(regex="^A", axis=0)["val_bal_acc_%"].idxmax()
        self.r = res.loc[self.name]
        age_name = self.name[:2] + "-reg"
        self.bank = gabor_bank()
        self.dec = joblib.load(cfg["paths"]["models"] / f"{self.name}.joblib")
        self.age = joblib.load(cfg["paths"]["models"] / f"{age_name}.joblib") if age_name != self.name else None
        feats = " + ".join(f.upper() if f != "gabor" else "Gabor" for f in self.dec["features"])
        clf = {"SVC": "SVM", "SVR": "SVM", "RandomForestClassifier": "Random Forest",
               "RandomForestRegressor": "Random Forest"}.get(type(self.dec["model"]).__name__, type(self.dec["model"]).__name__)
        self.info = {
            "model": self.name, "age_model": age_name if self.age else None,
            "description": f"{feats} → PCA → {clf}", "score": self.r.score,
            "tau_inf": float(self.r.tau_inf), "tau_seg": float(self.r.tau_seg), "tau_bal": float(self.r.tau_bal),
            "mae": round(float(res.loc[age_name].MAE), 2) if self.age is not None else None,   # faixa de idade na demo
        }

    def __call__(self, rgb):
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        t = time.perf_counter()
        z = vectorize(bgr, self.dec, self.cfg, self.bank)
        if self.dec["task"] == "reg":
            age, p = float(self.dec["model"].predict(z)[0]), None
        else:
            age, p = None, float(score_of(self.dec["model"], "bin", z)[0])
        if self.age is not None:
            age = float(self.age["model"].predict(vectorize(bgr, self.age, self.cfg, self.bank))[0])
        return {"age": age, "p_adult": p, "ms": (time.perf_counter() - t) * 1000}


class Handler(SimpleHTTPRequestHandler):
    classical = None
    size = 128

    def log_message(self, fmt, *args):            # sem log de cada requisição (e sem conteúdo de imagens)
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/classical":
            return self._json(200, self.classical.info)
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/classical":
            return self._json(404, {"error": "rota desconhecida"})
        n = self.size * self.size * 3
        if int(self.headers.get("Content-Length", 0)) != n:
            return self._json(400, {"error": f"esperado {n} bytes (rosto RGB {self.size}x{self.size})"})
        rgb = np.frombuffer(self.rfile.read(n), np.uint8).reshape(self.size, self.size, 3)
        return self._json(200, self.classical(rgb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    cfg = load_config()
    Handler.classical = Classical(cfg)
    Handler.size = cfg["face"]["size"]
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(ROOT / "demo")))
    print(f"Solução A carregada ({Handler.classical.name}). Abra http://localhost:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
