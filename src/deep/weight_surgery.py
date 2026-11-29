"""Ajustes do Claude Opus nos pesos do B2-dex, SEM retreinar (README §7.9): operações diretas no espaço de pesos,
escolhidas só na validação. Proposto, escrito e executado pelo Claude Opus 5.5 (IA da Anthropic, via Claude Code),
a pedido do grupo; entra na declaração de uso de IA generativa do trabalho.

    python -m src.deep.weight_surgery              # precisa de models/seeds/ (as 3 sementes) e data/processed/

1. Média de pesos ("model soup", Wortsman et al., 2022): as 3 sementes partem do mesmo DINOv2 pré-treinado, então a
   média dos pesos costuma cair num ponto melhor do que cada uma. Gulosa: uma semente só entra se melhorar a validação.
2. Interpolação com o pré-treino (WiSE-FT, Wortsman et al., 2022): backbone = α·ajustado + (1-α)·DINOv2 original.
3. Reescrita da última camada (DEX, 101 logits): W' = W/T e b'_i = b_i/T + β·i. T (temperatura) deixa a
   distribuição de idades mais larga ou estreita; β inclina-a para idades maiores ou menores (corrige viés sistemático).
   É uma mudança exata dos pesos, sem camada nova.
Critério na validação: maior AUC de P(≥18) (não depende de limiar); empate -> menor MAE. O teste roda uma vez no fim.
Saídas: models/B2-dex-aj.pt, reports/results/ajuste_pesos.csv (todas as variantes, validação e teste)
e reports/predictions/ajuste/B2-dex-aj.csv (formato comum, §13.4).
"""
import copy

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import roc_auc_score

from src.common.config import ROOT, load_config
from src.deep.dataset import load_faces, make_transforms
from src.deep.models import AGES, DinoV2Age, input_size

torch.backends.cuda.matmul.allow_tf32 = False          # comparação justa entre variantes: fp32 de verdade
torch.backends.cudnn.allow_tf32 = False


def logits_of(model, x, device, bs=256):
    model.eval().to(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(model(x[i:i + bs].to(device)).float().cpu())
    return torch.cat(out)


def readout(logits):
    p = logits.softmax(1)
    return (p * AGES).sum(1).numpy(), p[:, 18:].sum(1).numpy()


def score(logits, age):
    a, p = readout(logits)
    return {"auc": roc_auc_score(age >= 18, p), "MAE": float(np.abs(a - age).mean())}


def better(s, ref, tol_auc=5e-4, tol_mae=0.02):
    """Melhora uma métrica sem piorar a outra (além de uma tolerância pequena): não troca AUC por erro de idade."""
    return ((s["auc"] > ref["auc"] and s["MAE"] <= ref["MAE"] + tol_mae) or
            (s["MAE"] < ref["MAE"] and s["auc"] >= ref["auc"] - tol_auc))


def average(states):
    return {k: sum(s[k].float() for s in states) / len(states) for k in states[0]}


def main():
    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mdir = cfg["paths"]["models"]
    meta = pd.read_csv(ROOT / "data/processed/metadata.csv")
    meta = meta[(meta.status == "ok") & meta.split.isin(["val", "test"])].reset_index(drop=True)
    size = input_size("B2-dex", cfg)
    _, tf = make_transforms(size)
    imgs = load_faces(meta.face_path)
    x = torch.stack([tf(im) for im in imgs])
    age = meta.age.values.astype(float)
    val, test = (meta.split == "val").values, (meta.split == "test").values
    print(f"{val.sum()} rostos de validação, {test.sum()} de teste, entrada {size}px, {dev}")

    net = DinoV2Age("dex", pretrained=False, img_size=size)
    paths = [mdir / "B2-dex.pt", mdir / "seeds/B2-dex_s43.pt", mdir / "seeds/B2-dex_s44.pt"]
    states = [torch.load(p, map_location="cpu") for p in paths]

    rows, cache = [], {}

    def run(name, state):
        net.load_state_dict(state)
        lg = logits_of(net, x, dev)
        cache[name] = (lg, state)
        sv, st = score(lg[val], age[val]), score(lg[test], age[test])
        rows.append({"variante": name, "val_auc": sv["auc"], "val_MAE": sv["MAE"], "test_auc": st["auc"], "test_MAE": st["MAE"]})
        print(f"  {name:34s} val AUC {sv['auc']:.4f} MAE {sv['MAE']:.3f}")
        return sv

    # 0) ponto de partida e cada semente
    base = run("B2-dex (semente 42)", states[0])
    for s, st in zip((43, 44), states[1:]):
        run(f"semente {s}", st)

    # 1) média de pesos: uniforme e gulosa (ordem: melhor semente na validação primeiro)
    run("média uniforme (42, 43, 44)", average(states))
    order = sorted(range(3), key=lambda i: (-rows[i]["val_auc"], rows[i]["val_MAE"]))
    soup, best = [states[order[0]]], {"auc": rows[order[0]]["val_auc"], "MAE": rows[order[0]]["val_MAE"]}
    for i in order[1:]:
        net.load_state_dict(average(soup + [states[i]]))
        s = score(logits_of(net, x[val], dev), age[val])
        if better(s, best):
            soup.append(states[i]); best = s
    greedy = average(soup)
    seeds = [42, 43, 44]
    gname = (f"média gulosa ({', '.join(str(seeds[i]) for i in order[:len(soup)])})" if len(soup) > 1
             else f"melhor semente na validação ({seeds[order[0]]})")
    run(gname, greedy)
    cand = max(("média uniforme (42, 43, 44)", gname, "B2-dex (semente 42)"),
               key=lambda n: (next(r for r in rows if r["variante"] == n)["val_auc"],
                              -next(r for r in rows if r["variante"] == n)["val_MAE"]))
    cur_name, cur = cand, cache[cand][1]
    cur_s = {"auc": next(r for r in rows if r["variante"] == cand)["val_auc"],
             "MAE": next(r for r in rows if r["variante"] == cand)["val_MAE"]}
    print(f"-> melhor média: {cur_name}")

    # 2) WiSE-FT: só o backbone recua em direção ao DINOv2 original (a cabeça não existe no pré-treino)
    # no state_dict, os blocos aparecem duas vezes: features.blocks.* e stages.* (o mesmo módulo); os dois recuam igual
    pk = lambda k: k[len("features."):] if k.startswith("features.") else ("blocks." + k[len("stages."):] if k.startswith("stages.") else None)
    pre = timm.create_model(DinoV2Age.TIMM_NAME, pretrained=True, num_classes=0, img_size=size).state_dict()
    start_name, start = cur_name, cur                   # cada α parte do mesmo modelo (não acumula)
    for a in (0.97, 0.95, 0.9, 0.85, 0.8):
        st = {k: (a * v + (1 - a) * pre[pk(k)].float()) if pk(k) in pre else v for k, v in start.items()}
        s = run(f"{start_name} + WiSE-FT α={a}", st)
        if better(s, cur_s):
            cur_name, cur, cur_s = f"{start_name} + WiSE-FT α={a}", st, s
    print(f"-> melhor até aqui: {cur_name}")

    # 3) reescrita da última camada: W' = W/T, b' = b/T + β·i (grade pequena, só validação)
    lg_val = cache[cur_name][0][val] if cur_name in cache else None
    net.load_state_dict(cur)
    feats = []
    with torch.no_grad():                                   # entrada da última camada, para testar a grade rápido
        net.eval().to(dev)
        h = []
        for i in range(0, len(x), 256):
            z = net.features(x[i:i + 256].to(dev))
            h.append(net.classifier[:-1](z).float().cpu())
        h = torch.cat(h)
    last = net.classifier[-1]
    W, b = last.weight.detach().cpu().float(), last.bias.detach().cpu().float()
    ages = AGES
    best_tb, best_s = (1.0, 0.0), cur_s
    for T in (0.8, 0.9, 1.0, 1.1, 1.25, 1.5):
        for beta in np.linspace(-0.03, 0.03, 13):
            lg = (h[val] @ W.T + b) / T + beta * ages
            s = score(lg, age[val])
            if better(s, best_s):
                best_tb, best_s = (T, float(beta)), s
    T, beta = best_tb
    if (T, beta) != (1.0, 0.0):
        cur = copy.deepcopy(cur)
        key = "classifier.3"
        cur[f"{key}.weight"] = cur[f"{key}.weight"] / T
        cur[f"{key}.bias"] = cur[f"{key}.bias"] / T + beta * ages
        cur_name = f"{cur_name} + última camada (T={T:g}, β={beta:+.3f})"
        run(cur_name, cur)
    print(f"-> final: {cur_name}")

    # salva o modelo ajustado, a tabela de variantes e as predições no formato comum
    net.load_state_dict(cur)                             # salvar pelo módulo: features.blocks e stages voltam a
    torch.save(net.state_dict(), mdir / "B2-dex-aj.pt")  # compartilhar memória (senão o arquivo dobra, ~170 MB)
    out = pd.DataFrame(rows)
    out["escolhida"] = out.variante == cur_name
    out.to_csv(cfg["paths"]["results"] / "ajuste_pesos.csv", index=False, float_format="%.4f")
    a, p = readout(cache[cur_name][0])
    pred = pd.DataFrame({"face_id": meta.face_id, "split": meta.split, "source": meta.source, "gender": meta.gender,
                         "age_true": meta.age, "age_pred": a, "p_adult": p, "model": "B2-dex-aj"})
    (ROOT / "reports/predictions/ajuste").mkdir(parents=True, exist_ok=True)
    pred.to_csv(ROOT / "reports/predictions/ajuste/B2-dex-aj.csv", index=False, float_format="%.4f")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
