"""Etapas 0–1: baixa tudo o que o pipeline precisa, das fontes originais (nada é redistribuído).

    python -m src.data.download meta      # YuNet, rótulos do IMDB-clean, imdb.mat, rótulos e índice do LAGENDA
    python -m src.data.download images    # depois do sample_split: só as imagens dos rostos amostrados

IMDB: em vez do imdb_crop.tar inteiro (7 GB), baixa só os bytes de cada rosto amostrado com requisições
HTTP Range, usando os offsets de configs/imdb_crop_index.csv.gz (~220 MB, ~15 min). Se a amostra tiver
rostos fora do índice (ex.: cotas alteradas), use --full-imdb para baixar e extrair o .tar inteiro.
LAGENDA: o zip oficial (47 GB, Google Drive) costuma ser bloqueado por cota; usamos os espelhos no
Hugging Face, fixados num commit (configs/default.yaml), e baixamos só as imagens amostradas.
"""
import argparse
import hashlib
import io
import json
import shutil
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from tqdm import tqdm

from src.common.config import ROOT, load_config


def http_get(url, headers=None, timeout=60):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def save_url(url, out):
    if out.exists():
        print(f"  já existe: {out.relative_to(ROOT)}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(out)
    print(f"  ok: {out.relative_to(ROOT)}")


def hf_url(repo, revision, path):
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"


def build_lagenda_index(cfg):
    """{nome_do_arquivo: (repo, revisão, caminho_no_repo, bytes)} da união dos espelhos, nas revisões fixadas."""
    from huggingface_hub import HfApi
    api, index = HfApi(), {}
    for repo, rev in cfg["lagenda_mirrors"].items():
        for f in api.list_repo_tree(repo, repo_type="dataset", recursive=True, revision=rev):
            if hasattr(f, "size") and f.path.endswith(".jpg"):
                index.setdefault(f.path.rsplit("/", 1)[-1], (repo, rev, f.path, f.size))
    json.dump(index, open(cfg["paths"]["lagenda_mirror_index"], "w"))
    print(f"  ok: {len(index)} imagens nos espelhos do LAGENDA")


def meta(cfg):
    d, p = cfg["downloads"], cfg["paths"]
    print("detector YuNet")
    save_url(d["yunet"], cfg["face"]["yunet"])

    print("rótulos do IMDB-clean")
    for s in ["train", "valid", "test"]:
        save_url(d["imdb_clean_csv"].format(split=s), p["imdb_clean"] / f"imdb_{s}_new.csv")

    print("metadados do IMDB-WIKI (imdb.mat)")
    if not p["imdb_mat"].exists():
        with tarfile.open(fileobj=io.BytesIO(http_get(d["imdb_meta_tar"], timeout=600))) as tf:
            tf.extractall(p["imdb_meta"], filter="data")
    print(f"  ok: {p['imdb_mat'].relative_to(ROOT)}")

    print("rótulos do LAGENDA")
    a = d["lagenda_annotation"]
    save_url(hf_url(a["repo"], cfg["lagenda_mirrors"][a["repo"]], a["file"]), p["lagenda_csv"])
    md5 = hashlib.md5(p["lagenda_csv"].read_bytes()).hexdigest()
    assert md5 == a["md5"], f"lagenda_annotation.csv diferente do oficial (md5 {md5})"

    print("índice dos espelhos do LAGENDA")
    if not p["lagenda_mirror_index"].exists():
        build_lagenda_index(cfg)


def _fetch_lagenda(job):
    (repo, rev, path, size), out = job
    if out.exists() and out.stat().st_size == size:
        return
    tmp = out.with_suffix(".part")
    tmp.write_bytes(http_get(hf_url(repo, rev, path)))
    tmp.rename(out)


def _fetch_imdb(job):
    url, offset, size, out = job
    if out.exists() and out.stat().st_size == size:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    data = http_get(url, headers={"Range": f"bytes={offset}-{offset + size - 1}"})
    assert len(data) == size, f"{out.name}: recebi {len(data)} de {size} bytes"
    tmp = out.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(out)


def run_jobs(fn, jobs, workers, desc):
    with ThreadPoolExecutor(workers) as ex:
        list(tqdm(ex.map(fn, jobs), total=len(jobs), desc=desc))


def full_imdb(cfg):
    """Plano B: baixa o imdb_crop.tar inteiro (7 GB; o servidor da ETH às vezes entrega só ~0,3 MB/s) e extrai."""
    tar = cfg["paths"]["imdb_crop"].parent / "imdb_crop.tar"
    save_url(cfg["downloads"]["imdb_crop_tar"], tar)
    with tarfile.open(tar) as tf:
        tf.extractall(cfg["paths"]["imdb_crop"].parent, filter="data")


def images(cfg, full, limit):
    p = cfg["paths"]
    sampled = pd.read_csv(p["interim"] / "sampled.csv")

    index = json.load(open(p["lagenda_mirror_index"]))
    names = sampled[sampled.source == "lagenda"].src_path.str.split("/").str[-1].unique()[:limit]
    p["lagenda_images"].mkdir(parents=True, exist_ok=True)
    jobs = [(index[n], p["lagenda_images"] / n) for n in names]
    print(f"LAGENDA: {len(jobs)} imagens, {sum(j[0][3] for j in jobs) / 1e9:.1f} GB")
    run_jobs(_fetch_lagenda, jobs, 16, "LAGENDA")

    if full:
        full_imdb(cfg)
        return
    offsets = pd.read_csv(ROOT / cfg["downloads"]["imdb_crop_index"]).set_index("path")
    need = sampled[sampled.source == "imdb"].src_path.unique()[:limit]
    missing = set(need) - set(offsets.index)
    if missing:
        raise SystemExit(f"{len(missing)} rostos do IMDB fora do índice de offsets (cotas alteradas?). "
                         "Rode com --full-imdb.")
    url = cfg["downloads"]["imdb_crop_tar"]
    jobs = [(url, int(offsets.offset[n]), int(offsets["size"][n]), p["imdb_crop"] / n) for n in need]
    print(f"IMDB: {len(jobs)} imagens, {sum(j[2] for j in jobs) / 1e6:.0f} MB por faixas de bytes do .tar")
    run_jobs(_fetch_imdb, jobs, 32, "IMDB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["meta", "images"])
    ap.add_argument("--full-imdb", action="store_true", help="baixa o imdb_crop.tar inteiro em vez das faixas")
    ap.add_argument("--limit", type=int, default=None, help="só as N primeiras imagens de cada fonte (teste)")
    args = ap.parse_args()
    cfg = load_config()
    meta(cfg) if args.what == "meta" else images(cfg, args.full_imdb, args.limit)


if __name__ == "__main__":
    main()
