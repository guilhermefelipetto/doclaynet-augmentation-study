"""Augmentations do experimento (as 3 famílias do relatório).

geometric   - afim leve (rotação ±3°, escala, deslocamento) com fundo branco,
              imitando scan torto. Papel é branco; preencher com preto criaria
              borda que não existe em documento real.
photometric - brilho, contraste, gamma, ruído gaussiano. Não mexe em geometria.
conv        - filtros por kernel: blur gaussiano, sharpen, erosão/dilatação
              (tinta espalhada / toner fraco). Gancho com a matéria.

Sem flip e sem rotação grande: documento tem orientação canônica.
"""
import random

import cv2
import numpy as np
from detectron2.data import transforms as T
from fvcore.transforms.transform import Transform, NoOpTransform


class WhiteAffineTransform(Transform):
    """Afim 2x3 com preenchimento branco. As coords passam pela mesma matriz,
    então caixas/polígonos acompanham a imagem."""

    def __init__(self, M, w, h):
        super().__init__()
        self._set_attributes(locals())

    def apply_image(self, img):
        return cv2.warpAffine(img, self.M, (self.w, self.h),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(255, 255, 255))

    def apply_coords(self, coords):
        return coords @ self.M[:, :2].T + self.M[:, 2]

    def apply_segmentation(self, seg):
        return cv2.warpAffine(seg, self.M, (self.w, self.h),
                              flags=cv2.INTER_NEAREST, borderValue=0)


class RandomDocAffine(T.Augmentation):
    def __init__(self, max_angle=3.0, scale=(0.95, 1.05), max_shift=0.02):
        super().__init__()
        self.max_angle = max_angle
        self.scale = scale
        self.max_shift = max_shift

    def get_transform(self, image):
        h, w = image.shape[:2]
        ang = random.uniform(-self.max_angle, self.max_angle)
        sc = random.uniform(*self.scale)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
        M[0, 2] += random.uniform(-1, 1) * self.max_shift * w
        M[1, 2] += random.uniform(-1, 1) * self.max_shift * h
        return WhiteAffineTransform(M, w, h)


class PixelOp(Transform):
    """Só mexe nos valores de pixel; geometria fica intacta."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def apply_image(self, img):
        dt = img.dtype
        out = self.fn(img.astype(np.float32))
        return np.clip(out, 0, 255).astype(dt)

    def apply_coords(self, coords):
        return coords

    def apply_segmentation(self, seg):
        return seg


def _gamma(g):
    return PixelOp(lambda im: 255.0 * np.power(im / 255.0, g))


def _noise(sigma):
    return PixelOp(lambda im: im + np.random.normal(0, sigma, im.shape))


def _blur(sigma):
    k = 2 * int(2 * sigma) + 1
    return PixelOp(lambda im: cv2.GaussianBlur(im, (k, k), sigma))


_SHARPEN = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)


def _sharpen(_=None):
    return PixelOp(lambda im: cv2.filter2D(im, -1, _SHARPEN))


def _morph(p):
    # p < 0.5: erosão (min local -> texto escuro engorda, "tinta espalhada")
    # p >= 0.5: dilatação (max local -> texto afina, "toner fraco")
    k = np.ones((2, 2), np.uint8)
    fn = cv2.erode if p < 0.5 else cv2.dilate
    return PixelOp(lambda im: fn(im, k, iterations=1))


class RandomPixel(T.Augmentation):
    """Aplica um PixelOp com probabilidade `prob`, parâmetro sorteado no range."""

    def __init__(self, make, param_range, prob=0.5):
        super().__init__()
        self.make = make
        self.param_range = param_range
        self.prob = prob

    def get_transform(self, image):
        if random.random() > self.prob:
            return NoOpTransform()
        return self.make(random.uniform(*self.param_range))


def build_augmentations(family, cfg, is_train=True, prob=0.5):
    """prob vale para as ops de pixel; o preview usa prob=1 pra ficar visível."""
    resize = T.ResizeShortestEdge(
        cfg.INPUT.MIN_SIZE_TRAIN, cfg.INPUT.MAX_SIZE_TRAIN,
        cfg.INPUT.MIN_SIZE_TRAIN_SAMPLING,
    )
    if not is_train or family == "none":
        return [resize]

    augs = [resize]

    if family in ("geometric", "all"):
        augs.append(RandomDocAffine(max_angle=3.0, scale=(0.95, 1.05),
                                    max_shift=0.02))

    if family in ("photometric", "all"):
        augs.append(T.RandomBrightness(0.8, 1.2))
        augs.append(T.RandomContrast(0.8, 1.2))
        augs.append(RandomPixel(_gamma, (0.8, 1.2), prob))
        augs.append(RandomPixel(_noise, (5, 15), prob))

    if family in ("conv", "all"):
        augs.append(RandomPixel(_blur, (0.6, 1.4), prob))
        augs.append(RandomPixel(_sharpen, (0, 1), prob * 0.6))
        augs.append(RandomPixel(_morph, (0, 1), prob * 0.6))

    return augs
