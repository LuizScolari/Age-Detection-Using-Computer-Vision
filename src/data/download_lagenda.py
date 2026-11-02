"""Imagens do LAGENDA a partir dos espelhos comunitários no Hugging Face.

O zip oficial (47 GB, Google Drive) ficou bloqueado por cota. Os espelhos têm ~22 mil das 67 mil
imagens, com os mesmos nomes de arquivo; baixamos só as imagens dos rostos amostrados.
    python -m src.data.download_lagenda --index    # antes do build_metadata
    python -m src.data.download_lagenda            # depois do sample_split
"""
import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from huggingface_hub import HfApi
from tqdm import tqdm

from src.common.config import load_config


def build_index(cfg):
    """{nome_do_arquivo: (repo, caminho_no_repo, bytes)} da união dos espelhos."""
    api, index = HfApi(), {}
    for repo in cfg["lagenda_mirrors"]:
        for f in api.list_repo_tree(repo, repo_type="dataset", recursive=True):
            if hasattr(f, "size") and f.path.endswith(".jpg"):
                index.setdefault(f.path.rsplit("/", 1)[-1], (repo, f.path, f.size))
    json.dump(index, open(cfg["paths"]["lagenda_mirror_index"], "w"))
    print(f"{len(index)} imagens nos espelhos -> {cfg['paths']['lagenda_mirror_index']}")


def fetch(args):
    (repo, path, size), out = args
    if out.exists() and out.stat().st_size == size:
        return
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"
    tmp = out.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        f.write(r.read())
    tmp.rename(out)


def download(cfg, workers=16):
    index = json.load(open(cfg["paths"]["lagenda_mirror_index"]))
    df = pd.read_csv(cfg["paths"]["interim"] / "sampled.csv")
    names = df[df.source == "lagenda"].src_path.str.split("/").str[-1].unique()
    out_dir = cfg["paths"]["lagenda_images"]
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(index[n], out_dir / n) for n in names]
    print(f"{len(jobs)} imagens, {sum(j[0][2] for j in jobs) / 1e9:.1f} GB")
    with ThreadPoolExecutor(workers) as ex:
        list(tqdm(ex.map(fetch, jobs), total=len(jobs)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", action="store_true", help="só monta o índice dos espelhos")
    cfg = load_config()
    build_index(cfg) if ap.parse_args().index else download(cfg)
