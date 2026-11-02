"""Etapa 6: Solução B (§7).

    python -m src.deep.train --model simplecnn --head reg     # B1: CNN do zero, L1, até 30 épocas
    python -m src.deep.train --model mobilenet --head reg     # B2-reg: fase 1 (cabeça) + fase 2 (5 blocos)
    python -m src.deep.train --model mobilenet --head dex     # B2-dex

Log por época em reports/results/log_<modelo>.csv; melhor checkpoint em models/<modelo>.pt;
predições de validação + teste no formato comum.
"""
import argparse
import csv
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.common.config import load_config, quick_subset, seed_everything
from src.common.predictions import save_predictions
from src.deep.dataset import FaceDataset, load_faces, make_transforms
from src.deep.models import (SimpleCNN, build_mobilenet, dex_loss, dex_predict, freeze_backbone, l1_loss,
                             train_mode)

LOG_HEADER = ["phase", "epoch", "lr", "train_loss", "val_loss", "train_mae", "val_mae", "s"]


def run_epoch(model, loader, loss_fn, opt=None):
    training = opt is not None
    train_mode(model) if training else model.eval()
    total, preds, ages = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, age in loader:
            out = model(x)
            loss = loss_fn(out, age)
            if training:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += loss.item() * len(x)
            preds.append(dex_predict(out)[0] if out.shape[1] > 1 else out.detach().squeeze(1))
            ages.append(age)
    preds, ages = torch.cat(preds), torch.cat(ages)
    return total / len(ages), (preds - ages).abs().mean().item()


def fit(model, train_dl, val_dl, loss_fn, param_groups, max_epochs, ckpt, log_csv, phase, patience=5):
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.3, patience=2)
    best, bad = float("inf"), 0
    with open(log_csv, "a", newline="") as f:
        log = csv.writer(f)
        for epoch in range(max_epochs):
            t0 = time.time()
            tr_loss, tr_mae = run_epoch(model, train_dl, loss_fn, opt)
            va_loss, va_mae = run_epoch(model, val_dl, loss_fn)
            sched.step(va_mae)
            log.writerow([phase, epoch, opt.param_groups[0]["lr"], tr_loss, va_loss, tr_mae, va_mae, time.time() - t0])
            f.flush()
            print(f"  [{phase}] época {epoch}: treino MAE {tr_mae:.2f} | val MAE {va_mae:.2f} | {time.time() - t0:.0f} s")
            if va_mae < best - 0.01:
                best, bad = va_mae, 0
                torch.save(model.state_dict(), ckpt)
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(torch.load(ckpt))
    return best


@torch.no_grad()
def predict(model, loader, head):
    model.eval()
    ages, p_adult = [], []
    for x, _ in loader:
        out = model(x)
        if head == "dex":
            a, p = dex_predict(out)
            p_adult.append(p)
        else:
            a = out.squeeze(1)
        ages.append(a)
    return torch.cat(ages).numpy(), (torch.cat(p_adult).numpy() if p_adult else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["simplecnn", "mobilenet"], required=True)
    ap.add_argument("--head", choices=["reg", "dex"], default="reg")
    ap.add_argument("--epochs", type=int, default=None, help="máximo de épocas (fase 2 na MobileNet)")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config()
    seed_everything(cfg["seed"])
    torch.set_num_threads(args.threads)
    d = cfg["deep"]
    name = "B1" if args.model == "simplecnn" else f"B2-{args.head}"
    ckpt, log_csv = cfg["paths"]["models"] / f"{name}.pt", cfg["paths"]["results"] / f"log_{name}.csv"
    with open(log_csv, "w", newline="") as f:
        csv.writer(f).writerow(LOG_HEADER)

    meta = pd.read_csv(cfg["paths"]["metadata"])
    meta = meta[meta.status == "ok"].reset_index(drop=True)
    t = time.time()
    images = load_faces(meta.face_path)
    print(f"{len(meta)} rostos carregados em {time.time() - t:.0f} s")
    train_tf, eval_tf = make_transforms(d["input"])
    idx = quick_subset({s: np.flatnonzero(meta.split.values == s) for s in ["train", "val", "test"]}, cfg)
    if cfg["quick"]:                                                # modo rápido: 1 época por fase
        args.epochs = 1
    ds = {s: FaceDataset(images[i], meta.age.values[i], train_tf if s == "train" else eval_tf) for s, i in idx.items()}
    kw = dict(batch_size=d["batch"], num_workers=d["num_workers"], persistent_workers=True)
    train_dl = DataLoader(ds["train"], shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(ds["val"], **kw)

    loss_fn = dex_loss if args.head == "dex" else l1_loss
    mean_age = float(meta.age.values[idx["train"]].mean())
    t0 = time.time()
    if args.model == "simplecnn":
        model = SimpleCNN(out_dim=101 if args.head == "dex" else 1)
        if args.head == "reg":
            nn.init.constant_(model.head[-1].bias, mean_age)       # evita começar prevendo ~0 anos
        fit(model, train_dl, val_dl, loss_fn, [{"params": model.parameters(), "lr": d["lr_head"]}],
            max_epochs=args.epochs or 30, ckpt=ckpt, log_csv=log_csv, phase="B1", patience=d["patience"])
    else:
        model = build_mobilenet(args.head)
        if args.head == "reg":
            nn.init.constant_(model.classifier[-1].bias, mean_age)
        freeze_backbone(model, 0)                                  # fase 1: só a cabeça
        fit(model, train_dl, val_dl, loss_fn, [{"params": model.classifier.parameters(), "lr": d["lr_head"]}],
            max_epochs=1 if cfg["quick"] else 3, ckpt=ckpt, log_csv=log_csv, phase="1", patience=99)
        freeze_backbone(model, 5)                                  # fase 2: 5 últimos blocos + cabeça
        fit(model, train_dl, val_dl, loss_fn,
            [{"params": model.classifier.parameters(), "lr": d["lr_head"]},
             {"params": [p for p in model.features.parameters() if p.requires_grad], "lr": d["lr_backbone"]}],
            max_epochs=args.epochs or 20, ckpt=ckpt, log_csv=log_csv, phase="2", patience=d["patience"])
    train_s = time.time() - t0

    ev = np.concatenate([idx["val"], idx["test"]])
    ev_dl = DataLoader(FaceDataset(images[ev], meta.age.values[ev], eval_tf), batch_size=d["batch"], num_workers=2)
    age_pred, p_adult = predict(model, ev_dl, args.head)
    save_predictions(meta.iloc[ev], name, cfg["paths"]["predictions"], age_pred=age_pred, p_adult=p_adult)
    n_params = sum(p.numel() for p in model.parameters())
    row = pd.DataFrame([{"model": name, "train_s": round(train_s), "n_params": n_params,
                         "val_MAE": float(np.abs(age_pred[:len(idx['val'])] - meta.age.values[idx['val']]).mean())}])
    path = cfg["paths"]["results"] / "deep_summary.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    pd.concat([old[old.model != name] if len(old) else old, row], ignore_index=True).to_csv(path, index=False)
    print(f"{name}: treino em {train_s / 60:.1f} min, val MAE {row.val_MAE[0]:.2f}")


if __name__ == "__main__":
    main()
