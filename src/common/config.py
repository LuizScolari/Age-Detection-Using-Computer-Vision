import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=ROOT / "configs/default.yaml"):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: ROOT / v for k, v in cfg["paths"].items()}
    cfg["face"]["yunet"] = ROOT / cfg["face"]["yunet"]
    # Modo rápido (QUICK=1): subconjunto pequeno, grade mínima e poucas épocas, só para testar o pipeline.
    # Saídas em pastas separadas para não sobrescrever os resultados completos.
    cfg["quick"] = os.environ.get("QUICK") == "1"
    if cfg["quick"]:
        for k in ["predictions", "results", "figures"]:
            cfg["paths"][k] = ROOT / "reports/quick" / k
        cfg["paths"]["models"] = ROOT / "models/quick"
        for k in ["predictions", "results", "figures", "models"]:
            cfg["paths"][k].mkdir(parents=True, exist_ok=True)
        cfg["classical"]["pca"] = [64]
    for k in ["interim", "faces", "features", "models", "predictions", "results", "figures"]:
        cfg["paths"][k].mkdir(parents=True, exist_ok=True)       # num clone novo, nada disso existe
    return cfg


def quick_subset(idx, cfg, n={"train": 2000, "val": 500, "test": 500}):
    """No modo rápido, reduz cada split a uma amostra fixa; fora dele, devolve os índices intactos."""
    if not cfg["quick"]:
        return idx
    rng = np.random.default_rng(cfg["seed"])
    return {s: np.sort(rng.choice(i, min(n[s], len(i)), replace=False)) for s, i in idx.items()}


def quota_for_age(age, quota):
    """Cota por ano de idade, a partir de faixas 'a-b' do config."""
    for band, q in quota.items():
        lo, hi = map(int, band.split("-"))
        if lo <= age <= hi:
            return q
    return 0


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
