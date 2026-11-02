import cv2
import numpy as np

# Template de 5 pontos do ArcFace (imagem 112x112), na MESMA ordem da saída do YuNet:
# olho direito*, olho esquerdo*, ponta do nariz, canto direito* e esquerdo* da boca
# (*da pessoa: o "direito" aparece à ESQUERDA na imagem)
ARCFACE_5PTS = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                         [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def make_template(size=128, scale=0.75, shift_y=-0.05):
    """Template com margem: scale < 1 'afasta a câmera' (entram testa, queixo e contorno do rosto);
    shift_y < 0 sobe o rosto (mais testa, onde aparecem rugas horizontais)."""
    t = (ARCFACE_5PTS - 56.0) / 112.0                       # coordenadas normalizadas, centro em 0
    t = t * scale + np.array([0.5, 0.5 + shift_y], np.float32)
    return (t * size).astype(np.float32)


def iou_xywh(a, b):
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    iw = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    ih = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = iw * ih
    return inter / (aw * ah + bw * bh - inter + 1e-9)


class FaceAligner:
    def __init__(self, model_path, size=128, score_threshold=0.7, max_side=320, scale=0.75, shift_y=-0.05):
        self.det = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), score_threshold, 0.3, 5000)
        self.size, self.max_side = size, max_side
        self.template = make_template(size, scale, shift_y)

    def detect(self, img):
        """(N, 15): x, y, w, h, 5 landmarks (x, y), score, em coordenadas da imagem ORIGINAL.
        O YuNet detecta bem rostos de ~10 a ~300 px, por isso a imagem é reduzida antes."""
        h, w = img.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
        self.det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.det.detect(small)
        if faces is None:
            return np.empty((0, 15), np.float32)
        faces[:, :14] /= s
        return faces

    def align(self, img, lm5):
        """Similaridade (rotação + escala uniforme + translação) que leva os 5 landmarks
        detectados ao template; devolve o recorte size x size já alinhado."""
        lm5 = lm5.reshape(5, 2).astype(np.float32)
        iod = np.linalg.norm(lm5[0] - lm5[1])
        iod_t = np.linalg.norm(self.template[0] - self.template[1])
        if iod > 2 * iod_t:                                   # rosto muito grande: reduz antes (anti-serrilhado)
            f = 2 * iod_t / iod
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            lm5 = lm5 * f
        M, _ = cv2.estimateAffinePartial2D(lm5, self.template, method=cv2.LMEDS)
        return cv2.warpAffine(img, M, (self.size, self.size), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

    def __call__(self, img, ref_box=None, min_iou=0.3):
        """Devolve (rosto_alinhado, deteccao) ou (None, None).
        ref_box (x, y, w, h): caixa anotada no dataset; escolhe a detecção de maior IoU com ela.
        Sem ref_box (foto 3x4 na inferência): escolhe o maior rosto."""
        faces = self.detect(img)
        if len(faces) == 0:
            return None, None
        if ref_box is None:
            i = int(np.argmax(faces[:, 2] * faces[:, 3]))
        else:
            ious = [iou_xywh(f[:4], ref_box) for f in faces]
            i = int(np.argmax(ious))
            if ious[i] < min_iou:
                return None, None
        return self.align(img, faces[i, 4:14]), faces[i]
