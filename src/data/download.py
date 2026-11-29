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
import pathlib
import shutil
import http.client
import tarfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from tqdm import tqdm

from src.common.config import ROOT, load_config


def http_get(url, headers=None, timeout=60, retries=8):
    """GET com novas tentativas (espera crescente): os servidores da ETH e do Hugging Face às vezes
    derrubam conexões ou demoram a responder quando há muitos downloads em paralelo."""
    req = urllib.request.Request(url, headers=headers or {})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException):
            if attempt == retries - 1:
                raise
            time.sleep(min(2 ** attempt, 60))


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


def imdb_from_hf_mirror(cfg, need, offsets):
    """Plano C: o servidor da ETH às vezes bloqueia por excesso de requisições. O espelho do Hugging Face
    (config "face", revisão fixada) guarda os mesmos arquivos do imdb_crop, byte a byte, em parquet: baixa um
    shard por vez (~0,3 GB), extrai só os rostos amostrados que faltam e apaga o shard.
    Cada arquivo é conferido pelo tamanho registrado no índice de offsets do imdb_crop.tar."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    m = cfg["downloads"]["imdb_mirror"]
    out_dir = cfg["paths"]["imdb_crop"]
    todo = {n for n in need if not ((out_dir / n).exists() and (out_dir / n).stat().st_size == int(offsets["size"][n]))}
    print(f"IMDB (espelho {m['repo']}): faltam {len(todo)} rostos")
    shards = sorted(f.path for f in HfApi().list_repo_tree(m["repo"], path_in_repo=m["config"], repo_type="dataset",
                                                             revision=m["revision"]) if f.path.endswith(".parquet"))
    tmp = cfg["paths"]["imdb_crop"].parent / "_hf_mirror"
    for sh in tqdm(shards, desc="shards"):
        if not todo:
            break
        f = hf_hub_download(m["repo"], sh, repo_type="dataset", revision=m["revision"], local_dir=tmp)
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(columns=["full_path", "face_image"], batch_size=2000):
            for path, img in zip(batch.column("full_path").to_pylist(), batch.column("face_image").to_pylist()):
                if path in todo:
                    data = img["bytes"]
                    assert len(data) == int(offsets["size"][path]), f"{path}: tamanho diferente do imdb_crop.tar"
                    (out_dir / path).parent.mkdir(parents=True, exist_ok=True)
                    (out_dir / path).write_bytes(data)
                    todo.discard(path)
        pathlib.Path(f).unlink()
    shutil.rmtree(tmp, ignore_errors=True)
    if todo:
        _imdb_from_full_mirror(m, todo, offsets, out_dir)
    if todo:
        raise SystemExit(f"{len(todo)} rostos não estão no espelho; tente o servidor da ETH mais tarde.")
    print("  ok: todos os rostos do IMDB, conferidos pelo tamanho")


def _imdb_from_full_mirror(m, todo, offsets, out_dir, workers=16):
    """O config "face" do espelho é filtrado; o config completo ("imdb", 1.410 parquets, ~290 GB) tem todos.
    Lê por requisições parciais só a coluna de nomes de cada parquet e, nos que têm rostos que faltam,
    só a coluna face_image dos row groups necessários (alguns MB, nunca as fotos inteiras)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem
    fs = HfFileSystem()
    files = sorted(f.path for f in HfApi().list_repo_tree(m["repo"], path_in_repo=m["full_config"], repo_type="dataset",
                                                            revision=m["revision"]) if f.path.endswith(".parquet"))
    print(f"IMDB (espelho completo): procurando {len(todo)} rostos em {len(files)} parquets")
    need = set(todo)

    def scan(path):
        for attempt in range(5):
            try:
                pf = pq.ParquetFile(fs.open(f"datasets/{m['repo']}@{m['revision']}/{path}", block_size=1 << 20))
                found = []
                for rg in range(pf.num_row_groups):
                    names = pf.read_row_group(rg, columns=["full_path"]).column(0).to_pylist()
                    if need.intersection(names):
                        tb = pf.read_row_group(rg, columns=["full_path", "face_image"])
                        found += [(p, im["bytes"]) for p, im in zip(tb.column(0).to_pylist(), tb.column(1).to_pylist())
                                  if p in need]
                return found
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(workers) as ex:
        for found in tqdm(ex.map(scan, files), total=len(files), desc="parquets"):
            for path, data in found:
                assert len(data) == int(offsets["size"][path]), f"{path}: tamanho diferente do imdb_crop.tar"
                (out_dir / path).parent.mkdir(parents=True, exist_ok=True)
                (out_dir / path).write_bytes(data)
                todo.discard(path)


def full_imdb(cfg):
    """Plano B: baixa o imdb_crop.tar inteiro (7 GB; o servidor da ETH às vezes entrega só ~0,3 MB/s) e extrai."""
    tar = cfg["paths"]["imdb_crop"].parent / "imdb_crop.tar"
    save_url(cfg["downloads"]["imdb_crop_tar"], tar)
    with tarfile.open(tar) as tf:
        tf.extractall(cfg["paths"]["imdb_crop"].parent, filter="data")


def images(cfg, full, limit, mirror=False):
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
    if mirror:
        imdb_from_hf_mirror(cfg, need, offsets)
        return
    missing = set(need) - set(offsets.index)
    if missing:
        raise SystemExit(f"{len(missing)} rostos do IMDB fora do índice de offsets (cotas alteradas?). "
                         "Rode com --full-imdb.")
    url = cfg["downloads"]["imdb_crop_tar"]
    jobs = [(url, int(offsets.offset[n]), int(offsets["size"][n]), p["imdb_crop"] / n) for n in need]
    print(f"IMDB: {len(jobs)} imagens, {sum(j[2] for j in jobs) / 1e6:.0f} MB por faixas de bytes do .tar")
    run_jobs(_fetch_imdb, jobs, 8, "IMDB")         # poucas conexões: o servidor da ETH limita muitas em paralelo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["meta", "images"])
    ap.add_argument("--full-imdb", action="store_true", help="baixa o imdb_crop.tar inteiro em vez das faixas")
    ap.add_argument("--imdb-mirror", action="store_true",
                    help="rostos do IMDB pelo espelho do Hugging Face (se o servidor da ETH estiver fora/bloqueando)")
    ap.add_argument("--limit", type=int, default=None, help="só as N primeiras imagens de cada fonte (teste)")
    args = ap.parse_args()
    cfg = load_config()
    meta(cfg) if args.what == "meta" else images(cfg, args.full_imdb, args.limit, args.imdb_mirror)


if __name__ == "__main__":
    main()
