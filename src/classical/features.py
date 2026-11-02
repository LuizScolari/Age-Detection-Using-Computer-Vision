import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def to_gray(face_bgr, size=128):
    """Cinza + CLAHE (equalização local de histograma): reduz o efeito da iluminação."""
    g = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    if g.shape[0] != size:
        g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
    return _CLAHE.apply(g)


def lbp_grid(gray, P=8, R=1, grid=8):
    """Histogramas de LBP uniforme (59 padrões para P=8) numa grade grid x grid: 64*59 = 3776 dims."""
    codes = local_binary_pattern(gray, P, R, method="nri_uniform")
    n_bins = P * (P - 1) + 3
    ch, cw = gray.shape[0] // grid, gray.shape[1] // grid
    hists = []
    for i in range(grid):
        for j in range(grid):
            cell = codes[i * ch:(i + 1) * ch, j * cw:(j + 1) * cw]
            h, _ = np.histogram(cell, bins=n_bins, range=(0, n_bins))
            hists.append(h / (h.sum() + 1e-7))
    return np.sqrt(np.concatenate(hists)).astype(np.float32)   # raiz (Hellinger): ajuda SVM e PCA em histogramas


def hog_feat(gray, cell=8):
    """HOG: 9 orientações, células cell x cell, blocos 2x2 (norma L2-Hys). 128 px com cell=8: 8100 dims."""
    return hog(gray, orientations=9, pixels_per_cell=(cell, cell), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True).astype(np.float32)


def gabor_bank(sigmas=(2, 3, 4, 6), n_theta=8, ksize=31):
    """Pares (par, ímpar) de filtros de Gabor: 4 escalas x 8 orientações."""
    bank = []
    for s in sigmas:
        lambd = s / 0.56                                  # ~1 oitava de largura de banda
        for k in range(n_theta):
            th = np.pi * k / n_theta
            even = cv2.getGaborKernel((ksize, ksize), s, th, lambd, 0.5, 0)
            odd = cv2.getGaborKernel((ksize, ksize), s, th, lambd, 0.5, np.pi / 2)
            bank.append((even - even.mean(), odd))
    return bank


def gabor_feat(gray, bank, grid=4):
    """Magnitude da resposta de cada filtro; média e desvio numa grade 4x4: 32*16*2 = 1024 dims."""
    g = gray.astype(np.float32) / 255.0
    ch, cw = g.shape[0] // grid, g.shape[1] // grid
    feats = []
    for even, odd in bank:
        mag = cv2.magnitude(cv2.filter2D(g, cv2.CV_32F, even), cv2.filter2D(g, cv2.CV_32F, odd))
        blocks = mag[:grid * ch, :grid * cw].reshape(grid, ch, grid, cw)
        feats += [blocks.mean(axis=(1, 3)).ravel(), blocks.std(axis=(1, 3)).ravel()]
    return np.concatenate(feats).astype(np.float32)


def extract_all(face_bgr, cfg, bank, names=("lbp", "hog", "gabor")):
    """Características pedidas de um rosto alinhado (usado na extração em lote, no benchmark e na demo)."""
    g = to_gray(face_bgr, cfg["face"]["size"])
    c = cfg["classical"]
    fns = {"lbp": lambda: lbp_grid(g, **c["lbp"]), "hog": lambda: hog_feat(g, **c["hog"]),
           "gabor": lambda: gabor_feat(g, bank)}
    return {n: fns[n]() for n in names}


def vectorize(face_bgr, bundle, cfg, bank):
    """Rosto alinhado -> vetor reduzido (scaler + PCA) pronto para o modelo de um .joblib da Solução A."""
    f = extract_all(face_bgr, cfg, bank, bundle["features"])
    x = np.concatenate([f[n] for n in bundle["features"]])[None]
    return bundle["pca"].transform(bundle["scaler"].transform(x))[:, :bundle["n_comp"]]
