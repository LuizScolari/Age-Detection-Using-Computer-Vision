"""Versão de referência, em NumPy + onnxruntime, do pipeline que a demo do navegador (demo/app.js) executa:
YuNet (decodificação das saídas + NMS), alinhamento por similaridade (mínimos quadrados) e o modelo exportado.

Serve para conferir que a demo reproduz o pipeline do treino (src/common/face_align.py, OpenCV):
`python -m src.web.export` compara as duas versões em rostos do teste.
"""
import numpy as np

from src.common.face_align import make_template

STRIDES = (8, 16, 32)


def yunet_input(img_bgr, max_side=320):
    """Mesma redução do FaceAligner (lado maior ≤ max_side) e preenchimento até múltiplo de 32.
    Entrada do YuNet: BGR, float 0–255, NCHW (igual ao cv2.dnn.blobFromImage padrão)."""
    import cv2
    h, w = img_bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    small = cv2.resize(img_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img_bgr
    sh, sw = small.shape[:2]
    ph, pw = (sh - 1) // 32 * 32 + 32, (sw - 1) // 32 * 32 + 32
    pad = np.zeros((ph, pw, 3), np.uint8)
    pad[:sh, :sw] = small
    return pad.transpose(2, 0, 1)[None].astype(np.float32), s


def nms(boxes, scores, iou_thr=0.3):
    order, keep = np.argsort(-scores), []
    while len(order):
        i = order[0]
        keep.append(i)
        b = boxes[order[1:]]
        x0 = np.maximum(boxes[i, 0], b[:, 0]); y0 = np.maximum(boxes[i, 1], b[:, 1])
        x1 = np.minimum(boxes[i, 0] + boxes[i, 2], b[:, 0] + b[:, 2])
        y1 = np.minimum(boxes[i, 1] + boxes[i, 3], b[:, 1] + b[:, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        iou = inter / (boxes[i, 2] * boxes[i, 3] + b[:, 2] * b[:, 3] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def yunet_decode(outs, ph, pw, score_thr=0.7):
    """Saídas do YuNet -> (N, 15): x, y, w, h, 5 landmarks (x, y), score (como cv2.FaceDetectorYN)."""
    dets = []
    for s in STRIDES:
        cls, obj = outs[f"cls_{s}"][0, :, 0], outs[f"obj_{s}"][0, :, 0]
        bbox, kps = outs[f"bbox_{s}"][0], outs[f"kps_{s}"][0]
        cols = pw // s
        idx = np.arange(len(cls))
        r, c = idx // cols, idx % cols
        score = np.sqrt(np.clip(cls, 0, 1) * np.clip(obj, 0, 1))
        cx, cy = (c + bbox[:, 0]) * s, (r + bbox[:, 1]) * s
        w, h = np.exp(bbox[:, 2]) * s, np.exp(bbox[:, 3]) * s
        lm = np.empty((len(cls), 10), np.float32)
        lm[:, 0::2] = (kps[:, 0::2] + c[:, None]) * s
        lm[:, 1::2] = (kps[:, 1::2] + r[:, None]) * s
        dets.append(np.column_stack([cx - w / 2, cy - h / 2, w, h, lm, score]))
    d = np.vstack(dets)
    d = d[d[:, 14] >= score_thr]
    return d[nms(d[:, :4], d[:, 14])] if len(d) else d


def similarity_lstsq(src, dst):
    """Similaridade (rotação + escala uniforme + translação) por mínimos quadrados (Umeyama sem reflexão)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    a = (s[:, 0] * d[:, 0] + s[:, 1] * d[:, 1]).sum() / (s ** 2).sum()
    b = (s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0]).sum() / (s ** 2).sum()
    M = np.array([[a, -b, 0], [b, a, 0]], np.float64)
    M[:, 2] = mu_d - M[:, :2] @ mu_s
    return M


def align(img_bgr, lm5, size=128, scale=0.75, shift_y=-0.05):
    import cv2
    lm5 = lm5.reshape(5, 2).astype(np.float64)
    tpl = make_template(size, scale, shift_y).astype(np.float64)
    iod, iod_t = np.linalg.norm(lm5[0] - lm5[1]), np.linalg.norm(tpl[0] - tpl[1])
    if iod > 2 * iod_t:                                    # igual ao FaceAligner: reduz antes (anti-serrilhado)
        f = 2 * iod_t / iod
        img_bgr = cv2.resize(img_bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        lm5 = lm5 * f
    M = similarity_lstsq(lm5, tpl)
    return cv2.warpAffine(img_bgr, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def detect_largest(sess, img_bgr):
    x, s = yunet_input(img_bgr)
    names = [o.name for o in sess.get_outputs()]
    outs = dict(zip(names, sess.run(None, {"input": x})))
    d = yunet_decode(outs, x.shape[2], x.shape[3])
    if not len(d):
        return None
    d[:, :14] /= s
    return d[int(np.argmax(d[:, 2] * d[:, 3]))]
