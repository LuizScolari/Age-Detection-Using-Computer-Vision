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
    for k in ["interim", "faces", "features", "models", "predictions", "results", "figures"]:
        cfg["paths"][k].mkdir(parents=True, exist_ok=True)       # num clone novo, nada disso existe
    return cfg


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
